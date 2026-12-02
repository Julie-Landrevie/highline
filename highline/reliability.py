"""Reliability layer: how much confidence to give an extrapolated position, hence a line height?

A player whose is_detected is false has an estimated position. Their typical error (sigma) grows with the length of the extrapolation gap;
plausible positions are simulated and the uncertainty of the line (4 deepest outfield defenders) is reported."""
import numpy as np

from . import config as cfg


def gap_lengths(D):
    """Length (in frames) of the extrapolation gap that contains each frame; 0 if detected."""
    n, m = D.shape
    G = np.zeros((n, m), dtype=np.int32)
    for j in range(m):
        miss = (D[:, j] == 0).astype(int)
        idx = np.flatnonzero(np.diff(np.r_[0, miss, 0]))
        for s, e in zip(idx[::2], idx[1::2]):
            G[s:e, j] = e - s
    return G


def sigma_of(gap_frames):
    """Standard deviation of the error (m) of a position according to the gap length, in frames at 10 Hz."""
    return np.interp(np.asarray(gap_frames) / cfg.FPS, cfg.SIG_T, cfg.SIG_V)


def radius90(gap_frames):
    """90% radius of the position error (m)."""
    return cfg.R90 * sigma_of(gap_frames)


def line_of(dist_to_goal):
    """Line height = mean of the 4 smallest distances to goal (outfield players)."""
    return float(np.sort(dist_to_goal)[:4].mean())


def line_uncertainty(dist_to_goal, gaps, k=100, rng=None):
    """Uncertainty (SD, m) of the line height: k draws of plausible positions for the 10 outfield players."""
    rng = rng or np.random.default_rng(0)
    d = np.asarray(dist_to_goal, float)
    sd = sigma_of(gaps)
    sims = d[None, :] + rng.normal(size=(k, len(d))) * sd[None, :]
    lines = np.sort(sims, axis=1)[:, :4].mean(axis=1)
    return float(lines.std())
