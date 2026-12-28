import torch

from baboons.weights import clean


class Command:
    def __init__(self, target):
        self.target = str(target)

    def __reduce__(self):
        return open, (self.target, "w")


def test_code_in_the_file_never_runs(tmp_path):
    f, trace = tmp_path / "a.pth", tmp_path / "trace"
    torch.save({"model": {"w": torch.ones(2)}, "x": Command(trace)}, f)
    assert clean(f)
    assert not trace.exists()
    assert torch.load(f, weights_only=True).keys() == {"model"}


def test_clean_file_is_left_alone(tmp_path):
    torch.save({"model": {"w": torch.ones(2)}}, tmp_path / "a.pth")
    assert not clean(tmp_path / "a.pth")
