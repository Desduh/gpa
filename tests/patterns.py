"""Canonical patterns used by the tests (and by the tutorial notebook)."""
import numpy as np

from gpa import GPA


def laminar(n):
    """Values increasing row by row: the same gradient everywhere."""
    return np.arange(1, n * n + 1, dtype=float).reshape(n, n)


def pyramid(n):
    """Square pyramid centred in the matrix: every vector has an opposite partner."""
    c = (n - 1) / 2
    i, j = np.indices((n, n))
    return (c + 1 - np.maximum(np.abs(i - c), np.abs(j - c))).astype(float)


def gaussian(n, sigma=4.0, center=None):
    c = (n - 1) / 2 if center is None else center
    y, x = np.indices((n, n))
    cx, cy = (c, c) if np.ndim(c) == 0 else c
    return np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sigma**2))


def radial(n, center, outwards=True):
    """Distance to `center`: the gradient points away from it (or towards it)."""
    y, x = np.indices((n, n))
    r = np.hypot(x - center[0], y - center[1])
    return r if outwards else -r


def spiral(n, arms=1, k=0.8, core=2.0):
    """Real part of a spiral wave of the complex Ginzburg-Landau equation."""
    c = (n - 1) / 2
    y, x = np.indices((n, n))
    r = np.hypot(x - c, y - c)
    theta = np.arctan2(y - c, x - c)
    return np.tanh(r / core) * np.cos(arms * theta - k * r)


def edge(n, column):
    """Step in x: gradient only in the two columns next to the step."""
    m = np.zeros((n, n))
    m[:, column:] = 1.0
    return m


def shuffled(n, seed):
    """Values 0 .. n^2-1 in random order (random pattern)."""
    return np.random.default_rng(seed).permutation(n * n).reshape(n, n).astype(float)


def rotational_vortex_gpa(n, center_offset=0.0):
    """
    GPA object whose gradient lattice is a counter-clockwise rotation about the
    center. A gradient lattice cannot circulate, so the lattice is given by
    replacing GPA.gradient.
    """
    c = (n - 1) / 2
    y, x = np.indices((n, n))
    theta = np.arctan2(y - c, x - c)
    r = np.hypot(x - c, y - c)
    gx = np.where(r > 0, -np.sin(theta), 0.0).astype(np.float32)
    gy = np.where(r > 0, np.cos(theta), 0.0).astype(np.float32)
    g = GPA(np.zeros((n, n)))
    g.gradient = lambda matrix: (gy, gx)
    if center_offset:
        g.setPosition(c + center_offset, c + center_offset)
    return g
