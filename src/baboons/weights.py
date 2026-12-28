"""StyleTTS 2's text aligner comes in an old file that current PyTorch refuses to open.

This reads the tensors, puts an empty stand-in for everything else (so no code in the file can run),
and writes a clean copy with the weights alone. uv run python -m baboons.weights PATH
"""

import argparse
import pickle
import types
from pathlib import Path

import torch

ALLOWED = {
    ("__builtin__", "dict"),
    ("collections", "OrderedDict"),
    ("collections", "defaultdict"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch", "FloatStorage"),
    ("torch", "LongStorage"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
}


class Nothing:
    """Takes any arguments and does nothing with them."""

    def __init__(self, *args, **kwargs) -> None: ...

    def __setstate__(self, state) -> None: ...


class PlainUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        return super().find_class(module, name) if (module, name) in ALLOWED else Nothing


# The module interface torch.load expects of `pickle_module`.
plain = types.ModuleType("plain")
plain.Unpickler = PlainUnpickler
plain.load = lambda f, **kw: PlainUnpickler(f, **kw).load()


def clean(path: Path) -> bool:
    """Rewrite the file with its weights only; False if it already loads."""
    try:
        torch.load(path, map_location="cpu", weights_only=True)
        return False
    except pickle.UnpicklingError:
        state = torch.load(path, map_location="cpu", weights_only=False, pickle_module=plain)
    part = path.with_suffix(".part")
    torch.save({"model": {k: v.clone() for k, v in state["model"].items()}}, part)
    torch.load(part, map_location="cpu", weights_only=True)
    part.replace(path)
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    print("cleaned" if clean(ap.parse_args().path) else "already clean")
