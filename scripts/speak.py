"""Hear a trained checkpoint: each text spoken in the style of an example clip -> OUT/*.wav

uv run --group train python scripts/speak.py CHECKPOINT CONFIG EXAMPLE OUT TEXT...
"""

import argparse
import os
import sys
from pathlib import Path

import soundfile as sf
import torch
import yaml

from baboons.symbols import to_ids, to_symbols

CODE = Path(__file__).resolve().parents[1] / "third_party" / "StyleTTS2"


def load(checkpoint: Path, config: Path):
    from models import build_model, load_ASR_models, load_F0_models
    from utils import recursive_munch
    from Utils.PLBERT.util import load_plbert

    c = yaml.safe_load(config.read_text(encoding="utf-8"))
    aligner = load_ASR_models(c["ASR_path"], c["ASR_config"])
    pitch, bert = load_F0_models(c["F0_path"]), load_plbert(c["PLBERT_dir"])
    model = build_model(recursive_munch(c["model_params"]), aligner, pitch, bert)
    net = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)["net"]
    for key in model:
        state = {k.removeprefix("module."): v for k, v in net[key].items()}
        absent, _ = model[key].load_state_dict(state, strict=False)
        if set(absent) - {"embeddings.position_ids"}:
            raise ValueError(f"{key} lacks {absent}")
        model[key].eval()
    return model


def shift(x: torch.Tensor) -> torch.Tensor:
    """One frame later, as the hifigan decoder was trained."""
    return torch.cat([x[:, :, :1], x[:, :, :-1]], dim=2)


@torch.no_grad()
def style(model, example: Path) -> torch.Tensor:
    from meldataset import preprocess

    wave, sr = sf.read(example)
    if sr != 24000:
        raise ValueError(f"{example} is {sr} Hz, not 24000")
    mel = preprocess(wave).unsqueeze(1)
    return torch.cat([model.style_encoder(mel), model.predictor_encoder(mel)], dim=1)


@torch.no_grad()
def speak(model, symbols: str, ref: torch.Tensor):
    x = torch.tensor([[0, *to_ids(symbols), 0]])
    n, mask = torch.tensor([x.shape[1]]), torch.zeros_like(x, dtype=torch.bool)
    text = model.text_encoder(x, n, mask)
    bert = model.bert_encoder(model.bert(x, attention_mask=(~mask).int())).transpose(1, 2)
    voice, melody = ref[:, :128], ref[:, 128:]
    d = model.predictor.text_encoder(bert, melody, n, mask)
    length = torch.sigmoid(model.predictor.duration_proj(model.predictor.lstm(d)[0])).sum(-1)
    frames = length[0].round().clamp(min=1).long()
    path = torch.eye(len(frames)).repeat_interleave(frames, dim=1)[None]
    f0, energy = model.predictor.F0Ntrain(shift(d.transpose(1, 2) @ path), melody)
    y = model.decoder(shift(text @ path), f0, energy, voice).squeeze()
    return y[:-50].numpy()  # the model ends on a small click


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("config", type=Path)
    ap.add_argument("example", type=Path, help="24 kHz clip whose voice and melody are copied")
    ap.add_argument("out", type=Path)
    ap.add_argument("texts", nargs="*")
    ap.add_argument("--list", type=Path, help="a training list, to speak its first lines")
    ap.add_argument("--count", type=int, default=8)
    a = ap.parse_args()
    lines = {}
    for i, text in enumerate(a.texts):
        lines[f"text{i}"], missing = to_symbols(text)
        if missing:
            ap.error(f"no pronunciation for {missing}")
    if a.list:
        for row in a.list.read_text(encoding="utf-8").splitlines()[: a.count]:
            clip, symbols, _ = row.split("|")
            lines[Path(clip).stem] = symbols
    checkpoint, config, example, out = (
        p.resolve() for p in (a.checkpoint, a.config, a.example, a.out)
    )
    os.chdir(CODE)
    sys.path.insert(0, str(CODE))
    model = load(checkpoint, config)
    ref = style(model, example)
    out.mkdir(parents=True, exist_ok=True)
    for name, symbols in lines.items():
        sf.write(out / f"{name}.wav", speak(model, symbols, ref), 24000)
    print(f"{len(lines)} clips in {out}")


if __name__ == "__main__":
    main()
