"""
Tests for bad-pixel handling and per-pixel noise in GPA.evaluate().

Run from the repository root with:  python -m pytest tests -q
"""
import warnings

import numpy as np
import pytest

from gpa import GPA

warnings.filterwarnings("ignore", category=UserWarning)

N = 41
Y, X = np.indices((N, N))
C = (N - 1) / 2


def gaussian(amplitude=100.0, sigma=6.0):
    return amplitude * np.exp(-((X - C) ** 2 + (Y - C) ** 2) / (2 * sigma**2))


def evaluate(lattice, **kwargs):
    g = GPA(np.asarray(lattice, dtype=np.float64))
    res = g.evaluate(**kwargs)
    return g, res


# ---------------------------------------------------------------- bad pixels

@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_non_finite_pixel_does_not_break_the_analysis(bad_value):
    lattice = gaussian()
    lattice[5, 5] = bad_value
    g, res = evaluate(lattice)
    assert all(np.isfinite(res[k]) for k in ("G1", "G2", "G3", "G4"))
    assert g.n_bad_pixels == 1
    # The pixel and its 4 neighbours (central-difference stencil) ...
    assert g.bad_pixel_footprint.sum() == 5
    assert not g.mask[5, 5] and not g.mask[4, 5] and not g.mask[5, 6]
    # ... and their 5 mirrored positions about the center are removed.
    assert g.bad_pixel_excluded.sum() == 10
    assert not g.mask[35, 35] and not g.mask[36, 35] and not g.mask[35, 34]


@pytest.mark.parametrize("size", [41, 40])
@pytest.mark.parametrize("position", [(5, 5), (14, 22), (19, 20), (0, 13)])
def test_bad_pixel_does_not_create_asymmetry(size, position):
    """A symmetric lattice stays symmetric (G2 = 0) with a NaN anywhere."""
    yy, xx = np.indices((size, size))
    c = (size - 1) / 2
    lattice = 100 * np.exp(-((xx - c) ** 2 + (yy - c) ** 2) / 72.0)
    lattice[position] = np.nan
    g = GPA(lattice)
    res = g.evaluate(moments=["G2", "G3"])
    assert g.totalAssimetric == 0
    assert res["G2"] == 0.0 and res["G3"] == 0.0


def test_bad_pixel_mirror_follows_the_analysis_center():
    """Off-center analysis: the mirror is taken about setPosition()."""
    yy, xx = np.indices((N, N))
    lattice = 100 * np.exp(-((xx - 17) ** 2 + (yy - 23) ** 2) / 72.0)
    lattice[30, 20] = np.nan
    g = GPA(lattice)
    g.setPosition(17, 23)
    g.evaluate(moments="G2")
    assert not g.mask[2 * 23 - 30, 2 * 17 - 20]


def test_masking_only_the_stencil_would_leave_unpaired_vectors():
    """Why the mirror is needed: without it, the partners count as asymmetric."""
    stencil = np.zeros((N, N), dtype=bool)
    for dy, dx in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]:
        stencil[14 + dy, 24 + dx] = True
    g, res = evaluate(gaussian(), mask=(~stencil).astype(float), magnitude_threshold=0, magnitude_tolerance=0)
    assert g.totalAssimetric > 0 and res["G2"] > 0


def test_non_finite_pixel_equals_masking_its_stencil_and_mirror():
    """A NaN must give exactly the result of masking the same 10 pixels."""
    lattice = gaussian() + np.random.default_rng(1).normal(0, 1, (N, N))
    with_nan = lattice.copy()
    with_nan[12, 30] = np.nan

    stencil = np.zeros((N, N), dtype=bool)
    for dy, dx in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]:
        stencil[12 + dy, 30 + dx] = True
        stencil[int(2 * C) - 12 - dy, int(2 * C) - 30 - dx] = True
    clean = lattice.copy()
    clean[12, 30] = 0.0  # any finite value: this pixel is masked

    kw = dict(magnitude_tolerance=0.25, noise_sigma=1.0, noise_threshold=3)
    _, a = evaluate(with_nan, **kw)
    _, b = evaluate(clean, mask=(~stencil).astype(float), **kw)
    for k in ("G1", "G2", "G3", "G4"):
        assert a[k] == pytest.approx(b[k], rel=1e-12)


def test_user_mask_is_kept():
    lattice = gaussian()
    lattice[5, 5] = np.nan
    mask = np.ones((N, N))
    mask[:, :3] = 0
    g, _ = evaluate(lattice, mask=mask)
    assert np.array_equal(g.user_mask, mask.astype(np.float32))
    assert not g.mask[:, :3].any()


# ---------------------------------------------------------------- per-pixel noise

def test_constant_map_equals_single_value_inside_the_image():
    lattice = gaussian() + np.random.default_rng(3).normal(0, 1, (N, N))
    g1, _ = evaluate(lattice, noise_sigma=1.0, noise_threshold=3)
    g2, _ = evaluate(lattice, noise_sigma=np.full((N, N), 1.0), noise_threshold=3)
    inner = (slice(1, -1), slice(1, -1))
    assert np.allclose(g1.gradient_noise[inner], g2.gradient_noise[inner])
    assert np.array_equal(g1.above_threshold[inner], g2.above_threshold[inner])
    # At the top/bottom border gy is a one-sided difference: var(gy) = 2
    # instead of 1/2, so the rms of the two components is sqrt(1.25).
    # Only the map accounts for that; the single value keeps 1/sqrt(2).
    assert g2.gradient_noise[0, 20] == pytest.approx(np.sqrt(1.25), rel=1e-6)
    assert g1.gradient_noise[0, 20] == pytest.approx(1 / np.sqrt(2), rel=1e-6)


@pytest.mark.parametrize("k", [2.0, 3.0])
def test_map_gives_the_expected_false_positive_rate_everywhere(k):
    """
    Pure noise whose sigma grows from the center outwards (symmetric about
    the center, like sky plus a central source). A vector passes the
    threshold k with probability exp(-k^2/2) (Rayleigh distribution) at
    every radius, only if the noise map is used.
    """
    n = 301
    yy, xx = np.indices((n, n))
    r = np.hypot(xx - 150, yy - 150)
    sigma = 1.0 + 4.0 * (r < 60)                    # 5 inside, 1 outside
    inner = r < 55
    outer = (r > 65) & (xx > 0) & (xx < n - 1) & (yy > 0) & (yy < n - 1)
    expected = np.exp(-k**2 / 2)

    # Mean over 5 realisations: one realisation of the inner region
    # (~9,500 pixels) scatters by ~10 % at k = 3.
    rates = {"inner": [], "outer": []}
    for seed in range(5):
        noise = np.random.default_rng(40 + seed).normal(0, 1, (n, n)) * sigma
        g = GPA(noise)
        g.evaluate(moments="G2", noise_sigma=sigma, noise_threshold=k)
        rates["inner"].append(g.above_threshold[inner].mean())
        rates["outer"].append(g.above_threshold[outer].mean())
    for values in rates.values():
        assert np.mean(values) == pytest.approx(expected, rel=0.15)

    # A single value cannot do both: sigma=1 lets the inner noise through.
    g = GPA(noise)
    g.evaluate(moments="G2", noise_sigma=1.0, noise_threshold=k)
    assert g.above_threshold[inner].mean() > 5 * expected


def test_structure_in_a_quiet_region_survives_a_noisy_mirror():
    """
    The noise threshold of a vector depends only on the noise at its own
    position: a real structure on the quiet side (sigma=1) is kept even
    though the mirrored side is noisy (sigma=5).
    """
    sigma = np.where(X < C, 1.0, 5.0)
    bump = 15.0 * np.exp(-((X - 10) ** 2 + (Y - 20) ** 2) / (2 * 2.0**2))
    g, _ = evaluate(bump, noise_sigma=sigma, noise_threshold=3, moments="G2")
    near_bump = np.hypot(X - 10, Y - 20) < 4
    mirror = np.hypot(X - 30, Y - 20) < 4
    assert g.above_threshold[near_bump].sum() > 10
    assert g.gradient_noise[near_bump].max() < g.gradient_noise[mirror].min()


def test_bad_noise_values_are_bad_pixels():
    lattice = gaussian()
    sigma = np.ones((N, N))
    sigma[3, 3] = 0.0
    sigma[7, 9] = np.nan
    g, res = evaluate(lattice, noise_sigma=sigma, noise_threshold=3)
    assert g.n_bad_pixels == 2
    assert np.isfinite(res["G2"])


def test_invalid_noise_map_raises():
    with pytest.raises(ValueError):
        GPA(gaussian()).evaluate(noise_sigma=np.ones((N, N + 1)))
    with pytest.raises(ValueError):
        GPA(gaussian()).evaluate(noise_sigma=np.zeros((N, N)))


def test_estimate_noise_sigma():
    rng = np.random.default_rng(5)
    lattice = gaussian() + rng.normal(0, 2.0, (N, N))
    assert GPA.estimate_noise_sigma(lattice, order=2) == pytest.approx(2.0, rel=0.15)