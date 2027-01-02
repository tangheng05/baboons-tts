"""A small, free pilot voice on a 16 GB Mac: short clips, 2 per step, no WavLM judge -> runs/mini/

uv run --group train python scripts/mini_pilot.py --check   (a few steps, a restart, a spoken line)
uv run --group train python scripts/mini_pilot.py           (start, or go on after a stop)
"""

import argparse
import random
import shutil
import subprocess
import sys
from pathlib import Path

import soundfile as sf
import yaml
from light_trial import CODE, ROOT, lists, mac_env

PASSES, LISTEN_EVERY = 25, 5
PARTS = 7  # restarts per pass (150 steps): each new clip length keeps GPU memory until the end
TRIES = 2
STYLE_FROM = 5  # pass where the model starts to learn a melody from the text
WAVS = ROOT / "data" / "pilot" / "wavs"
FREE_GB = 9  # three checkpoints of about 2.2 GB, one of them half written, and some room


def newest(run: Path) -> Path | None:
    return max(run.glob("epoch_2nd_*.pth"), default=None)


def done(run: Path) -> int:
    """Finished parts; the trainer calls each one an epoch."""
    f = newest(run)
    return int(f.stem.split("_")[-1]) + 1 if f else 0


def part(out: Path, n: int, parts: int) -> None:
    """Writes the clips of part n. Every pass has its own order and uses each clip once."""
    rows = (out / "train.txt").read_text(encoding="utf-8").splitlines()
    random.Random(n // parts).shuffle(rows)
    (out / "part.txt").write_text("\n".join(rows[n % parts :: parts]) + "\n", encoding="utf-8")


def config(out: Path, epochs: int, style_from: int) -> Path:
    c = yaml.safe_load((ROOT / "configs" / "pilot.yml").read_text(encoding="utf-8"))
    c |= {"batch_size": 2, "max_len": 100, "epochs": epochs, "time_steps": True}
    c |= {"log_dir": str(out / "run"), "save_freq": 1, "keep_checkpoints": 2, "log_interval": 50}
    c["data_params"] |= {"train_data": str(out / "part.txt"), "val_data": str(out / "val.txt")}
    c["loss_params"] |= {"lambda_slm": 0.0, "diff_epoch": style_from, "joint_epoch": 999}
    f = out / "mini.yml"
    f.write_text(yaml.safe_dump(c))
    return f


def train(out: Path, passes: int, style_from: int, cpu: bool, parts: int) -> None:
    """Up to this many passes, one process per part; stops when a part fails TRIES times in a row."""
    failed = 0
    while (before := done(out / "run")) < passes * parts:
        part(out, before, parts)
        f = config(out, before + 1, style_from * parts)
        cmd = [sys.executable, "train_finetune_accelerate.py", "-p", str(f)]
        with (out / "train.log").open("a") as log:
            code = subprocess.run(cmd, cwd=CODE, env=mac_env(cpu), stdout=log, stderr=log)
        print(f"parts {before} -> {done(out / 'run')}, exit {code.returncode}", flush=True)
        failed = failed + 1 if done(out / "run") == before else 0
        if failed == TRIES:
            tail = (out / "train.log").read_text(errors="replace").splitlines()[-12:]
            sys.exit("no part finished:\n" + "\n".join(tail))


def listen(out: Path, parts: int) -> None:
    run = out / "run"
    rows = [x.split("|")[0] for x in (out / "train.txt").read_text(encoding="utf-8").splitlines()]
    example = max(rows, key=lambda x: sf.info(WAVS / x).duration)
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "speak.py"),
        str(newest(run)),
        str(out / "mini.yml"),
    ]
    cmd += [str(WAVS / example), str(out / "clips" / f"epoch{done(run) // parts:02}")]
    subprocess.run([*cmd, "--list", str(out / "val.txt")], check=True)


def check(cpu: bool) -> None:
    """The longest clips, with the melody part on: the most memory a step can need."""
    out = ROOT / "runs" / "mini_check"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    lists(out)
    for name, n in (("train", 8), ("val", 2)):
        f = out / f"{name}.txt"
        rows = f.read_text(encoding="utf-8").splitlines()
        rows.sort(key=lambda x: -sf.info(WAVS / x.split("|")[0]).duration)
        f.write_text("\n".join(rows[:n]) + "\n", encoding="utf-8")
    for epochs in (1, 2):
        train(out, epochs, 0, cpu, 1)
    listen(out, 1)
    shutil.rmtree(out / "run")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if not list((ROOT / "runs" / "plbert").glob("step_*.t7")):
        sys.exit("train the Khmer PL-BERT first")
    free = shutil.disk_usage(ROOT).free / 1e9
    if free < FREE_GB:
        sys.exit(f"{free:.0f} GB free, {FREE_GB} needed")
    if a.check:
        check(a.cpu)
        return
    out = ROOT / "runs" / "mini"
    out.mkdir(parents=True, exist_ok=True)
    lists(out)
    for passes in range(LISTEN_EVERY, PASSES + 1, LISTEN_EVERY):
        if done(out / "run") < passes * PARTS:
            train(out, passes, STYLE_FROM, a.cpu, PARTS)
            listen(out, PARTS)


if __name__ == "__main__":
    main()
