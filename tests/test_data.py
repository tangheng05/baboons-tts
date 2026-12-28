import numpy as np

from baboons.audio import SR, prepare
from baboons.data import best_takes, cover, problem


def test_problem_lines_are_named():
    assert problem("ʔaʋneħ", [], 2.0) is None
    assert problem("ʔaʋneħ", ["qzxv"], 2.0) == "unknown English word"
    assert problem("ʔaʋneħ", [], 0.8) == "length"
    assert problem("a" * 120, [], 2.0) == "too fast"


def test_one_clean_take_per_sentence():
    rows = [
        {"id": "a-1g", "text": "ក", "cer": 0.04},
        {"id": "a-1h", "text": "ក", "cer": 0.01},
        {"id": "a-1h-km", "text": "ខ", "cer": 0.0},
        {"id": "a-2g", "text": "គ", "cer": 0.3},
        {"id": "a-3g", "text": "គ cash", "cer": 0.3},
    ]
    assert [r["id"] for r in best_takes(rows, 0.05)] == ["a-1h", "a-3g"]


def test_cover_prefers_new_sounds():
    rows = [{"id": str(i), "symbols": "aaaa", "seconds": 1.0} for i in range(50)]
    rows.append({"id": "rare", "symbols": "xyzw", "seconds": 1.0})
    assert "rare" in {r["id"] for r in cover(rows, 5, enough=3)}


def test_prepare_trims_and_levels():
    tone = 0.02 * np.sin(np.arange(48000) * 2 * np.pi * 220 / 48000)
    y = prepare(np.concatenate([np.zeros(48000), tone, np.zeros(48000)]), 48000)
    assert 1.0 <= len(y) / SR <= 1.15
    assert abs(20 * np.log10(np.sqrt(np.mean(y[2400:-2400] ** 2))) + 26) < 0.5
