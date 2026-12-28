"""One teacher recording → a trimmed, level 24 kHz clip."""

import numpy as np
import soxr

SR = 24000


def level(y: np.ndarray, sr: int, target_db: float = -26.0) -> np.ndarray:
    """Scale speech to one active level, never past -0.1 dBFS peak."""
    frame = sr // 50
    n = len(y) // frame * frame
    energy = (y[:n].reshape(-1, frame) ** 2).mean(axis=1)
    if not n or energy.max() <= 0:
        return y
    active = energy[energy > energy.max() * 1e-4]
    gain = 10 ** ((target_db - 10 * np.log10(active.mean())) / 20)
    return y * min(gain, 0.99 / np.abs(y).max())


def trim(y: np.ndarray, sr: int, top_db: float = 40.0, pad: float = 0.05) -> np.ndarray:
    """Cut silence at both ends, keeping a short pad."""
    frame = sr // 100
    n = len(y) // frame * frame
    energy = (y[:n].reshape(-1, frame) ** 2).mean(axis=1)
    if not n or energy.max() <= 0:
        return y
    loud = np.flatnonzero(energy > energy.max() * 10 ** (-top_db / 10))
    p = int(pad * sr)
    return y[max(0, loud[0] * frame - p) : (loud[-1] + 1) * frame + p]


def prepare(y: np.ndarray, sr: int) -> np.ndarray:
    if y.ndim == 2:
        y = y.mean(axis=1)
    return level(trim(soxr.resample(y.astype(np.float32), sr, SR), SR), SR)
