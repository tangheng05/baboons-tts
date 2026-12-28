"""Samleng's clean takes → StyleTTS 2 training lists, with every line checked before any GPU time.

uv run python -m baboons.data MANIFEST OUT --samleng ~/code/samleng-tts --hours 2
"""

import argparse
import heapq
import json
import random
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import soundfile as sf

from baboons.audio import SR, prepare
from baboons.symbols import to_symbols

# The third column of a StyleTTS 2 list names the speaker, and the example clip of a line is drawn
# from the same speaker. We have one speaker, so the column holds the situation instead.
SITUATIONS = {"lively": 0, "calm": 1, "happy": 2, "serious": 3, "story": 4, "asking": 5}

ALIGNER_RATE = 40  # aligner frames per second
PADDING = 10000 / SR  # silence the loader adds around each clip
# Samleng needed about 3 frames per letter to say every sound; below 2 the aligner has no room.
MIN_FRAMES_PER_SYMBOL = 2.0
MAX_SYMBOLS = 500  # PL-BERT reads at most 512
# The shortest clip of a batch sets the crop for all of it, and under 1 s the batch is skipped.
MIN_SECONDS, MAX_SECONDS = 1.2, 12.0


def problem(symbols: str, missing: list[str], seconds: float) -> str | None:
    """Why a line can't be trained on, or None."""
    if missing:
        return "unknown English word"
    if not MIN_SECONDS <= seconds <= MAX_SECONDS:
        return "length"
    if not 3 <= len(symbols) <= MAX_SYMBOLS:
        return "symbols"
    if (seconds + PADDING) * ALIGNER_RATE / (len(symbols) + 2) < MIN_FRAMES_PER_SYMBOL:
        return "too fast"
    return None


def best_takes(rows: list[dict], max_cer: float) -> list[dict]:
    """The cleanest take of each sentence. Rows spelled out in Khmer script (-km) repeat a clip."""
    best: dict[str, dict] = {}
    for r in rows:
        if r["id"].endswith("-km"):
            continue
        old = best.get(r["text"])
        if old is None or r["cer"] < old["cer"]:
            best[r["text"]] = r
    english = re.compile("[A-Za-z]")
    # The Khmer recognizer can't spell English, so its error says nothing about mixed lines.
    return [r for r in best.values() if english.search(r["text"]) or r["cer"] <= max_cer]


def cover(rows: list[dict], seconds: float, enough: int = 40, seed: int = 0) -> list[dict]:
    """Lines that together hear every pair of neighbouring sounds often, up to a total length."""
    rows = sorted(rows, key=lambda r: r["id"])
    random.Random(seed).shuffle(rows)
    pairs = [Counter(zip(r["symbols"], r["symbols"][1:], strict=False)) for r in rows]
    heard: Counter = Counter()

    def gain(i: int) -> float:
        new = sum(min(n, max(0, enough - heard[p])) / (1 + heard[p]) for p, n in pairs[i].items())
        return new / rows[i]["seconds"]

    heap = [(-gain(i), i) for i in range(len(rows))]
    heapq.heapify(heap)
    picked, total = [], 0.0
    while heap and total < seconds:
        _, i = heapq.heappop(heap)
        now = gain(i)
        if heap and now < -heap[0][0]:
            heapq.heappush(heap, (-now, i))
            continue
        picked.append(rows[i])
        total += rows[i]["seconds"]
        heard.update(pairs[i])
    return picked


def raw_path(row: dict, samleng: Path) -> Path:
    """The untouched recording behind a 22 kHz training clip."""
    batch, _, name = row["audio"].split("/distill/")[1].split("/")
    folder = samleng / "outputs" / "distill" / batch
    small = folder / "raw24" / f"{Path(name).stem}.flac"
    return small if small.exists() else folder / "voxcpm2" / name


def export(job: tuple[Path, Path]) -> float:
    src, dst = job
    if not dst.exists():
        y, sr = sf.read(src)
        part = dst.with_suffix(".part")
        sf.write(part, prepare(y, sr), SR, format="FLAC", subtype="PCM_16")
        part.rename(dst)
    return sf.info(dst).duration


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--samleng", type=Path, required=True)
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--max-cer", type=float, default=0.05)
    ap.add_argument("--val", type=int, default=60)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    rows = best_takes([json.loads(x) for x in a.manifest.open(encoding="utf-8")], a.max_cer)
    dropped: Counter = Counter()
    good = []
    for r in rows:
        r["symbols"], missing = to_symbols(r["text"])
        why = problem(r["symbols"], missing, r["seconds"])
        if why is None and not raw_path(r, a.samleng).exists():
            why = "recording gone"
        if why:
            dropped[why] += 1
        else:
            good.append(r)
    picked = cover(good, a.hours * 3600)
    random.Random(1).shuffle(picked)

    wavs = a.out / "wavs"
    wavs.mkdir(parents=True, exist_ok=True)
    jobs = []
    for r in picked:
        src = raw_path(r, a.samleng)
        batch = r["audio"].split("/distill/")[1].split("/")[0]
        r["clip"] = f"{batch}-{src.stem}.flac"
        jobs.append((src, wavs / r["clip"]))
    with ProcessPoolExecutor(a.workers) as pool:
        for r, seconds in zip(picked, pool.map(export, jobs, chunksize=16), strict=True):
            r["seconds"] = round(seconds, 3)
    kept = [r for r in picked if problem(r["symbols"], [], r["seconds"]) is None]
    dropped["after trimming"] = len(picked) - len(kept)

    def line(r: dict) -> str:
        return f"{r['clip']}|{r['symbols']}|{SITUATIONS[r.get('situation', 'lively')]}\n"

    (a.out / "val.txt").write_text("".join(map(line, kept[: a.val])), encoding="utf-8")
    (a.out / "train.txt").write_text("".join(map(line, kept[a.val :])), encoding="utf-8")
    # Sentences without audio, for the training stage that listens to unseen text.
    used = {r["text"] for r in picked}
    unseen = [r["symbols"] for r in good if r["text"] not in used and len(r["symbols"]) >= 50]
    # The loader takes the second column only if the first names a .wav.
    lines = "".join(f"unseen.wav|{x}|0\n" for x in unseen)
    (a.out / "unseen.txt").write_text(lines, encoding="utf-8")
    hours = sum(r["seconds"] for r in kept) / 3600
    english = sum(bool(re.search("[A-Za-z]", r["text"])) for r in kept)
    print(f"{len(kept)} clips, {hours:.2f} h, {english} with English; {len(unseen)} unseen lines")
    print("dropped:", dict(dropped))


if __name__ == "__main__":
    main()
