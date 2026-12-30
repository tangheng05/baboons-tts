"""Does a lighter fine-tuning fit a 16 GB Mac? Times a few steps of each setting -> runs/light/report.md

python scripts/light_trial.py [--device-check]   (one CPU step of the smallest setting, to test the code)
"""

import argparse
import itertools
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CODE, OUT = ROOT / "third_party" / "StyleTTS2", ROOT / "runs" / "light"
# name: (clips per step, training piece in frames of 12.5 ms, discriminators on)
SETTINGS = {
    "small": (2, 100, False),
    "small_gan": (2, 100, True),
    "medium_gan": (2, 200, True),
    "wide_gan": (4, 100, True),
    "large_gan": (4, 200, True),
}
LONGEST = 5.0  # seconds; whole clips go through the aligner and both style encoders


def lists(out: Path) -> None:
    """Short clips only."""
    import soundfile as sf

    data = ROOT / "data" / "pilot"
    for name in ("train", "val"):
        lines = (data / f"{name}.txt").read_text(encoding="utf-8").splitlines()
        short = [x for x in lines if sf.info(data / "wavs" / x.split("|")[0]).duration <= LONGEST]
        if name == "val":
            short = short[: len(short) // 2 * 2]  # validation fails on a batch of one clip
        (out / f"{name}.txt").write_text("\n".join(short) + "\n", encoding="utf-8")
        print(name, len(short), "of", len(lines), "clips", flush=True)


def config(name: str, steps: int, plbert: str) -> Path:
    clips, piece, gan = SETTINGS[name]
    c = yaml.safe_load((ROOT / "configs" / "pilot.yml").read_text(encoding="utf-8"))
    c |= {"batch_size": clips, "max_len": piece, "max_steps": steps, "time_steps": True}
    c |= {"log_dir": str(OUT / name), "PLBERT_dir": plbert, "log_interval": 10000}
    c["data_params"] |= {"train_data": str(OUT / "train.txt"), "val_data": str(OUT / "val.txt")}
    c["loss_params"] |= {"lambda_slm": 0.0, "lambda_gen": float(gan)}
    c["loss_params"] |= {"diff_epoch": 999, "joint_epoch": 999}
    f = OUT / f"{name}.yml"
    f.write_text(yaml.safe_dump(c))
    return f


def mac_env(cpu: bool) -> dict[str, str]:
    env = os.environ | {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}
    # Stop at the GPU's recommended memory instead of swapping until the Mac crawls.
    env |= {"PYTORCH_MPS_HIGH_WATERMARK_RATIO": "1.0", "PYTORCH_MPS_LOW_WATERMARK_RATIO": "0.8"}
    return env | ({"ACCELERATE_USE_CPU": "true"} if cpu else {})


def run(name: str, steps: int, limit: int, plbert: str, cpu: bool) -> dict:
    log = OUT / f"{name}.log"
    cmd = [sys.executable, "train_finetune_accelerate.py", "-p", str(config(name, steps, plbert))]
    with log.open("w") as f:
        try:
            code = subprocess.run(
                cmd, cwd=CODE, env=mac_env(cpu), stdout=f, stderr=f, timeout=limit
            ).returncode
        except subprocess.TimeoutExpired:
            code = "timeout"
    text = log.read_text(errors="replace")
    rows = re.findall(r"STEP (\d+) at ([\d.]+) mel ([\d.]+) gb ([\d.]+)", text)
    at = [float(r[1]) for r in rows]
    gaps = [b - a for a, b in itertools.pairwise(at)][2:]
    why = "" if code == 0 else " / ".join(text.strip().splitlines()[-2:])[-300:]
    return {
        "steps": len(rows),
        "s/step": round(statistics.median(gaps), 2) if gaps else None,
        "GB": max((float(r[3]) for r in rows), default=None),
        "mel": f"{rows[0][2]} -> {rows[-1][2]}" if rows else None,
        "exit": code,
        "why": why.replace("|", "/"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device-check", action="store_true")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--limit", type=int, default=210, help="seconds per setting")
    ap.add_argument("--plbert", default=str(CODE / "Utils" / "PLBERT"))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lists(OUT)
    if a.device_check:
        print(run("small", 1, 600, a.plbert, cpu=True))
        return
    heads = ["setting", "steps", "s/step", "GB", "mel", "exit", "why"]
    report = OUT / "report.md"
    report.write_text(
        f"# {time.strftime('%F %H:%M')}\n|{'|'.join(heads)}|\n|{'---|' * len(heads)}\n"
    )
    for name in SETTINGS:
        r = {"setting": name} | run(name, a.steps, a.limit, a.plbert, cpu=False)
        with report.open("a") as f:
            f.write("|" + "|".join(str(r[h]) for h in heads) + "|\n")
        print(r, flush=True)


if __name__ == "__main__":
    main()
