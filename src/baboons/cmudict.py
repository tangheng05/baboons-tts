"""The CMU pronouncing dictionary, fetched once at a fixed commit, plus the words it lacks."""

import hashlib
import os
import urllib.request
from functools import cache
from pathlib import Path

COMMIT = "74790861f652b15e4ac49015a90074ad62a27690"
SHA256 = "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22"
URL = f"https://raw.githubusercontent.com/cmusphinx/cmudict/{COMMIT}/cmudict.dict"

# Everyday words of the training text that CMUdict does not have.
PARTS = {
    "aircon": "air con", "chatbot": "chat bot", "heatwave": "heat wave", "homestay": "home stay",
    "livestream": "live stream", "minimart": "mini mart", "smartwatch": "smart watch",
    "touchscreen": "touch screen", "webcam": "web cam", "whiteboard": "white board",
}  # fmt: skip
EXTRA = {
    "chatgpt": "CH AE1 T JH IY1 P IY1 T IY1",
    "covid": "K OW1 V IH0 D",
    "emoji": "IH0 M OW1 JH IY0",
    "influencer": "IH1 N F L UW0 AH0 N S ER0",
    "litre": "L IY1 T ER0",
    "pics": "P IH1 K S",
    "prof": "P R AA1 F",
    "ramen": "R AA1 M AH0 N",
    "remix": "R IY1 M IH0 K S",
    "smoothie": "S M UW1 DH IY0",
    "unmute": "AH0 N M Y UW1 T",
    "vlog": "V L AO1 G",
}


def _path() -> Path:
    root = Path(os.environ.get("BABOONS_CACHE", Path.home() / ".cache" / "baboons"))
    return root / "cmudict.dict"


def _fetch(path: Path) -> bytes:
    with urllib.request.urlopen(URL, timeout=60) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("cmudict.dict checksum mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


@cache
def pronunciations() -> dict[str, list[str]]:
    """First pronunciation of each word, in ARPAbet."""
    path = _path()
    data = path.read_bytes() if path.exists() else _fetch(path)
    out = {}
    for line in data.decode("utf-8").splitlines():
        word, *phones = line.split("#")[0].split()
        if phones and "(" not in word:
            out[word] = phones
    out |= {w: p.split() for w, p in EXTRA.items()}
    out |= {w: [x for p in parts.split() for x in out[p]] for w, parts in PARTS.items()}
    return out
