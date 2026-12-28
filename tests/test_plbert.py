import random

import pytest
import torch

from baboons import plbert
from baboons.plbert import HIDDEN, IGNORE, Reader, hide, load_voice_bert, save


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setitem(plbert.SIZE, "num_hidden_layers", 1)
    monkeypatch.setitem(plbert.SIZE, "hidden_size", 24)
    monkeypatch.setitem(plbert.SIZE, "intermediate_size", 32)


def test_hide_keeps_answers_only_for_hidden_places():
    ids = list(range(20, 120))
    x, y = hide(ids, random.Random(0))
    assert 15 <= sum(t != IGNORE for t in y) <= 30
    assert HIDDEN in x
    assert all(t in (IGNORE, i) for t, i in zip(y, ids, strict=True))
    assert all(a == b for a, b, t in zip(x, ids, y, strict=True) if t == IGNORE)


def test_saved_weights_come_back(tmp_path):
    model = Reader()
    save(model, tmp_path, 5)
    save(model, tmp_path, 9)
    assert [f.name for f in tmp_path.glob("*.t7")] == ["step_9.t7"]
    net = torch.load(tmp_path / "step_9.t7", weights_only=True)["net"]
    voice = {"net": {"bert": {k.replace("module.encoder.", "module."): v for k, v in net.items()}}}
    torch.save(voice, tmp_path / "voice.pth")
    other = Reader()
    load_voice_bert(other, tmp_path / "voice.pth")
    for a, b in zip(model.encoder.parameters(), other.encoder.parameters(), strict=True):
        assert torch.equal(a, b)
