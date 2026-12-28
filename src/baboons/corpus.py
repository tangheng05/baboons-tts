"""Sentences → one line of symbols each, the reading material for the Khmer PL-BERT.

uv run python -m baboons.corpus OUT FILES...   (.jsonl with "text", or plain text)
"""

import argparse
import json
from pathlib import Path

from baboons.symbols import to_symbols


def sentences(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if path.suffix != ".jsonl":
        return [x for x in lines if not x.startswith("#")]
    rows = map(json.loads, lines)
    return [r["text"] for r in rows if not r["id"].endswith("-km")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("files", type=Path, nargs="+")
    a = ap.parse_args()
    out, unknown = set(), 0
    for text in {t for f in a.files for t in sentences(f)}:
        symbols, missing = to_symbols(text)
        if missing:
            unknown += 1
        elif len(symbols) >= 5:
            out.add(symbols)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(sorted(out)) + "\n", encoding="utf-8")
    print(f"{len(out)} lines, {sum(map(len, out))} symbols; {unknown} with an unknown English word")


if __name__ == "__main__":
    main()
