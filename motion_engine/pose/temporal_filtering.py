"""Zero-phase smoothing on irregular timestamps.

Each function takes one gap-free segment: ``t`` [N] seconds and ``x`` [N, C].
Windows are in seconds and use the real sample times.
"""

from __future__ import annotations

import numpy as np

from ..config import FilterConfig


def _window(t: np.ndarray, i: int, cfg: FilterConfig) -> np.ndarray:
    d = np.abs(t - t[i])
    inside = np.flatnonzero(d <= cfg.window_s / 2 + 1e-9)
    need = min(cfg.min_window_samples, len(t))
    return inside if len(inside) >= need else np.sort(np.argsort(d, kind="stable")[:need])


def moving_average(t: np.ndarray, x: np.ndarray, cfg: FilterConfig) -> np.ndarray:
    """Centred mean. The half-width shrinks at the ends so no lag is introduced."""
    out = np.empty_like(x)
    for i in range(len(t)):
        w = _window(t, i, cfg)
        half = min(i - w[0], w[-1] - i)
        out[i] = x[i - half:i + half + 1].mean(axis=0)
    return out


def savgol(t: np.ndarray, x: np.ndarray, cfg: FilterConfig) -> np.ndarray:
    """Savitzky-Golay generalised to irregular sampling: a local polynomial fit per sample."""
    out = x.copy()
    for i in range(len(t)):
        w = _window(t, i, cfg)
        if len(w) > cfg.polyorder + 1:
            vander = np.vander(t[w] - t[i], cfg.polyorder + 1, increasing=True)
            out[i] = np.linalg.lstsq(vander, x[w], rcond=None)[0][0]
    return out


def _one_euro_pass(t: np.ndarray, x: np.ndarray, cfg: FilterConfig) -> np.ndarray:
    def alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1 / (2 * np.pi * np.asarray(cutoff))
        return 1 / (1 + tau / dt)

    out = x.copy()
    dx = np.zeros(x.shape[1])
    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        a_d = alpha(1.0, dt)
        dx = a_d * (x[i] - x[i - 1]) / dt + (1 - a_d) * dx
        a = alpha(cfg.one_euro_min_cutoff_hz + cfg.one_euro_beta * np.abs(dx), dt)
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def one_euro(t: np.ndarray, x: np.ndarray, cfg: FilterConfig) -> np.ndarray:
    """Mean of a forward and a backward pass, which cancels most of the lag."""
    fwd = _one_euro_pass(t, x, cfg)
    bwd = _one_euro_pass(-t[::-1], x[::-1], cfg)[::-1]
    return (fwd + bwd) / 2


_METHODS = {"none": lambda t, x, cfg: x.copy(), "moving_average": moving_average, "savgol": savgol,
            "one_euro": one_euro}


def smooth(t: np.ndarray, x: np.ndarray, cfg: FilterConfig) -> np.ndarray:
    return _METHODS[cfg.method](t, x, cfg) if len(t) > 1 else x.copy()


def fill_short_gaps(t: np.ndarray, x: np.ndarray, max_gap_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Linearly fill interior gaps spanning at most ``max_gap_s``; returns (filled, mask of filled)."""
    out, filled = x.copy(), np.zeros(len(t), dtype=bool)
    good = np.flatnonzero(np.isfinite(x).all(axis=1))
    for a, b in zip(good, good[1:]):
        if b - a > 1 and t[b] - t[a] <= max_gap_s + 1e-9:
            w = ((t[a + 1:b] - t[a]) / (t[b] - t[a]))[:, None]
            out[a + 1:b] = (1 - w) * x[a] + w * x[b]
            filled[a + 1:b] = True
    return out, filled


def derivative(t: np.ndarray, x: np.ndarray, breaks: np.ndarray) -> np.ndarray:
    """d(x)/dt with real sample times; never across missing samples or a break before sample f."""
    out = np.full_like(x, np.nan, dtype=float)
    ok = np.isfinite(x).all(axis=1)
    start = 0
    for f in range(1, len(t) + 1):
        if f == len(t) or breaks[f] or not ok[f] or not ok[f - 1]:
            if f - start >= 2 and ok[start:f].all():
                out[start:f] = np.gradient(x[start:f], t[start:f], axis=0)
            start = f
    return out
