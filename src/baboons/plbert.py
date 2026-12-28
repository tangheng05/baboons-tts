"""Teach StyleTTS 2's language model (PL-BERT) to read Khmer.

It starts from the copy inside the pretrained voice, not from the original English PL-BERT, so the
parts of the voice that already understand it stay compatible.

uv run python -m baboons.plbert TEXTS OUT --init epochs_2nd_00020.pth
"""

import argparse
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch import nn
from transformers import AlbertConfig, AlbertModel

from baboons.symbols import MASK, TABLE, to_ids

SIZE = {
    "vocab_size": 178, "hidden_size": 768, "num_attention_heads": 12, "intermediate_size": 2048,
    "max_position_embeddings": 512, "num_hidden_layers": 12, "dropout": 0.1,
}  # fmt: skip
PAD, HIDDEN, IGNORE = 0, TABLE[MASK], -100


def hide(ids: list[int], rng: random.Random, share: float = 0.2) -> tuple[list[int], list[int]]:
    """Hide short runs of symbols, about a syllable or word each; targets are the hidden ones."""
    x, y = list(ids), [IGNORE] * len(ids)
    goal = max(1, round(share * len(ids)))
    for _ in range(4 * goal):
        if sum(t != IGNORE for t in y) >= goal:
            break
        start = rng.randrange(len(ids))
        noise = rng.random()
        for i in range(start, min(len(ids), start + rng.randint(1, 6))):
            y[i] = ids[i]
            x[i] = HIDDEN if noise < 0.8 else rng.randrange(1, 178) if noise < 0.9 else ids[i]
    return x, y


def batch(lines: list[list[int]], rng: random.Random, device: str) -> tuple[torch.Tensor, ...]:
    pairs = [hide([PAD, *ids, PAD], rng) for ids in lines]
    n = max(len(x) for x, _ in pairs)
    x = torch.tensor([x + [PAD] * (n - len(x)) for x, _ in pairs], device=device)
    y = torch.tensor([y + [IGNORE] * (n - len(y)) for _, y in pairs], device=device)
    mask = torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x, _ in pairs], device=device)
    return x, y, mask


class Reader(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = AlbertModel(AlbertConfig(**SIZE))
        self.guess = nn.Linear(SIZE["hidden_size"], SIZE["vocab_size"])

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.guess(self.encoder(x, attention_mask=mask).last_hidden_state)


def load_voice_bert(model: Reader, checkpoint: Path) -> None:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    bert = {k.removeprefix("module."): v for k, v in state["net"]["bert"].items()}
    absent, extra = model.encoder.load_state_dict(bert, strict=False)
    if set(absent) - {"embeddings.position_ids"} or set(extra) - {"embeddings.position_ids"}:
        raise ValueError(f"checkpoint does not fit: missing {absent}, unexpected {extra}")


def save(model: Reader, out: Path, step: int) -> None:
    """In the layout StyleTTS 2 loads: step_N.t7 next to config.yml, one checkpoint per folder."""
    out.mkdir(parents=True, exist_ok=True)
    net = {f"module.encoder.{k}": v.cpu().clone() for k, v in model.encoder.state_dict().items()}
    net["module.encoder.embeddings.position_ids"] = torch.arange(512)[None]
    part = out / "part"
    torch.save({"net": net, "step": step}, part)
    for old in out.glob("step_*.t7"):
        old.unlink()
    part.rename(out / f"step_{step}.t7")
    (out / "config.yml").write_text(yaml.safe_dump({"model_params": SIZE}))


@torch.no_grad()
def accuracy(model: Reader, lines: list[list[int]], device: str, size: int = 32) -> float:
    """Share of hidden symbols guessed right, always on the same hidden places."""
    model.eval()
    rng, right, total = random.Random(0), 0, 0
    for i in range(0, len(lines), size):
        x, y, mask = batch(lines[i : i + size], rng, device)
        hidden = y != IGNORE
        right += int((model(x, mask).argmax(-1)[hidden] == y[hidden]).sum())
        total += int(hidden.sum())
    model.train()
    return right / max(1, total)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("texts", type=Path, help="one line of symbols per line")
    ap.add_argument("out", type=Path)
    ap.add_argument("--init", type=Path, help="pretrained StyleTTS 2 checkpoint")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument(
        "--warm-head", type=int, default=300, help="steps that train only the new output"
    )
    ap.add_argument("--held-out", type=int, default=500)
    ap.add_argument("--check-every", type=int, default=1000)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()

    torch.manual_seed(0)
    rng = random.Random(1)
    texts = sorted(set(a.texts.read_text(encoding="utf-8").splitlines()) - {""})
    lines = [to_ids(t)[:510] for t in texts]
    rng.shuffle(lines)
    held, lines = lines[: a.held_out], lines[a.held_out :]
    model = Reader()
    if a.init:
        load_voice_bert(model, a.init)
    model.to(a.device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    print(f"{len(lines)} lines, {len(held)} held out", flush=True)
    best, start = 0.0, time.time()
    for step in range(1, a.steps + 1):
        warm = step <= a.warm_head
        model.encoder.requires_grad_(not warm)
        for g in opt.param_groups:
            g["lr"] = 1e-3 if warm else a.lr * (1 - step / (a.steps + 1))
        x, y, mask = batch(rng.sample(lines, min(a.batch_size, len(lines))), rng, a.device)
        loss = F.cross_entropy(model(x, mask).transpose(1, 2), y, ignore_index=IGNORE)
        if not torch.isfinite(loss):
            raise RuntimeError(f"loss is {loss.item()} at step {step}")
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % a.check_every == 0 or step in (a.warm_head, a.steps):
            acc = accuracy(model, held, a.device)
            took = (time.time() - start) / step
            print(
                f"step {step} loss {loss.item():.3f} held-out {acc:.1%} {took:.2f} s/step",
                flush=True,
            )
            if acc > best and not warm:
                best = acc
                save(model, a.out, step)


if __name__ == "__main__":
    main()
