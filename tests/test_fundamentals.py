"""The building blocks: gradient lattice, thresholds and symmetry removal."""
import numpy as np
import pytest

from gpa import GPA

from patterns import gaussian, laminar, pyramid, radial


# ---------------------------------------------------------------- gradient

def test_gradient_uses_central_differences_inside_and_one_sided_at_borders():
    y, x = np.indices((6, 7)).astype(float)
    image = x**2 + 3 * y
    dy, dx = GPA(image).gradient(image)
    # x^2: central differences are exact inside (2x), one-sided at the borders.
    assert np.allclose(dx[:, 1:-1], 2 * x[:, 1:-1])
    assert np.allclose(dx[:, 0], 1.0) and np.allclose(dx[:, -1], 11.0)
    assert np.allclose(dy, 3.0)


def test_gradient_is_float32():
    dy, dx = GPA(laminar(5)).gradient(laminar(5))
    assert dy.dtype == np.float32 and dx.dtype == np.float32


def test_moduli_and_phases():
    g = GPA(laminar(5))
    g.evaluate()
    assert np.allclose(g.mods, np.hypot(g.gradient_dx, g.gradient_dy))
    assert np.all((g.phases >= 0) & (g.phases < 2 * np.pi))
    # Rows grow by n=5 and columns by 1: phase = atan2(5, 1).
    assert np.allclose(g.phases, np.arctan2(5, 1))


# ---------------------------------------------------------------- thresholds

def test_magnitude_threshold_is_relative_to_the_maximum_inside_the_mask():
    image = gaussian(21)
    image[0, 0] = 100.0                        # bright pixel outside the mask
    mask = np.ones((21, 21))
    mask[:3, :3] = 0
    g = GPA(image)
    g.evaluate(mask=mask, magnitude_threshold=0.1)
    inside = mask != 0
    assert g.maxGrad == pytest.approx(g.mods[inside].max())
    expected = (g.mods / g.maxGrad) > 0.1
    assert np.array_equal(g.above_threshold, expected)


def test_single_noise_threshold_rule():
    rng = np.random.default_rng(0)
    image = rng.normal(0, 2.0, (40, 40))
    g = GPA(image)
    g.evaluate(noise_sigma=2.0, noise_threshold=3)
    expected = g.mods > np.float32(3) * np.float32(2.0 / np.sqrt(2))
    assert np.array_equal(g.above_threshold, expected)


def test_counts_are_consistent():
    g = GPA(gaussian(21) + np.random.default_rng(1).normal(0, 0.01, (21, 21)))
    g.evaluate(magnitude_tolerance=0.25)
    valid = (g.mask != 0) & g.above_threshold
    assert g.totalVet == valid.sum()
    assert g.totalAssimetric == len(g.nremovedP)
    assert g.totalAssimetric + g.symmetric_map[valid].sum() == g.totalVet
    # Removed vectors are zero in the asymmetric lattice, the others are kept.
    r, c = g.removedP.T
    assert np.all(g.gradient_asymmetric_dx[r, c] == 0)
    r, c = g.nremovedP.T
    assert np.array_equal(g.gradient_asymmetric_dx[r, c], g.gradient_dx[r, c])


# ---------------------------------------------------------------- symmetry removal

@pytest.mark.parametrize("image", [pyramid(11), gaussian(21), radial(21, (10, 10))],
                         ids=["pyramid", "gaussian", "cone"])
def test_symmetric_patterns_are_removed_completely(image):
    g = GPA(image)
    g.evaluate()
    assert g.totalVet > 0
    assert g.totalAssimetric == 0


def test_parallel_vectors_are_never_paired():
    g = GPA(laminar(11))
    g.evaluate()
    assert g.totalAssimetric == g.totalVet == 121


def test_a_local_perturbation_leaves_asymmetric_vectors_only_near_it():
    image = gaussian(31, sigma=5)
    image[5:8, 20:23] += 0.3                  # small blob away from the center
    g = GPA(image)
    g.evaluate()
    rows, cols = g.nremovedP.T
    near_blob = np.hypot(rows - 6, cols - 21) <= 3
    near_mirror = np.hypot(rows - (30 - 6), cols - (30 - 21)) <= 3
    assert g.totalAssimetric > 0
    assert np.all(near_blob | near_mirror)


def test_symmetry_relation_is_mutual():
    """If p is removed as symmetric, its mirror 2c - p is removed too."""
    rng = np.random.default_rng(2)
    image = gaussian(25) + rng.normal(0, 0.02, (25, 25))
    g = GPA(image)
    g.evaluate(magnitude_tolerance=0.2, symmetric_position_tolerance=0)
    assert np.array_equal(g.symmetric_map, g.symmetric_map[::-1, ::-1])


def test_magnitude_tolerance_controls_the_pairing():
    image = gaussian(21)
    image[:, 11:] *= 1.05                      # right half 5 % brighter
    g0, g1 = GPA(image), GPA(image)
    g0.evaluate(magnitude_tolerance=0)
    g1.evaluate(magnitude_tolerance=0.1)
    assert g0.totalAssimetric > 0
    assert g1.totalAssimetric < g0.totalAssimetric


def test_angle_tolerance_controls_the_pairing():
    n = 21
    y, x = np.indices((n, n))
    # Radial lattice whose direction is rotated by 10 degrees on one side.
    image = radial(n, (10, 10))
    rot = np.deg2rad(10)
    xr = np.cos(rot) * (x - 10) - np.sin(rot) * (y - 10)
    yr = np.sin(rot) * (x - 10) + np.cos(rot) * (y - 10)
    image = np.where(x > 10, np.hypot(xr, yr) + 0.3 * xr, image)
    tight, loose = GPA(image), GPA(image)
    tight.evaluate(angle_tolerance=1, magnitude_tolerance=1)
    loose.evaluate(angle_tolerance=60, magnitude_tolerance=1)
    assert loose.totalAssimetric < tight.totalAssimetric


def test_partner_search_needs_a_pixel_near_the_mirror():
    """With the center between pixels and no search window, nothing is paired."""
    image = gaussian(21)
    g = GPA(image)
    g.setPosition(10.25, 10.25)
    g.evaluate(symmetric_position_tolerance=0, moments="G2")
    assert g.totalAssimetric == g.totalVet


# ---------------------------------------------------------------- mask

def test_mask_restricts_the_analysis():
    image = laminar(11)
    mask = np.zeros((11, 11))
    mask[3:8, 3:8] = 1
    g = GPA(image)
    g.evaluate(mask=mask)
    assert g.totalVet == 25
    rows, cols = g.nremovedP.T
    assert np.all(mask[rows, cols] == 1)


def test_empty_mask_gives_nan_with_a_warning():
    from gpa import GPAWarning
    with pytest.warns(GPAWarning):
        res = GPA(laminar(5)).evaluate(mask=np.zeros((5, 5)))
    assert np.isnan(res["G2"]) and np.isnan(res["G3"]) and np.isnan(res["G4"])


# ---------------------------------------------------------------- noise estimate

@pytest.mark.parametrize("order", [1, 2])
def test_estimate_noise_sigma_on_pure_noise(order):
    noise = np.random.default_rng(3).normal(0, 1.5, (200, 200))
    assert GPA.estimate_noise_sigma(noise, order=order) == pytest.approx(1.5, rel=0.05)


def test_estimate_noise_sigma_order2_ignores_a_smooth_profile():
    rng = np.random.default_rng(4)
    image = 100 * gaussian(101, sigma=15) + rng.normal(0, 1.0, (101, 101))
    assert GPA.estimate_noise_sigma(image, order=2) == pytest.approx(1.0, rel=0.1)


def test_estimate_noise_sigma_region_and_errors():
    noise = np.random.default_rng(5).normal(0, 1.0, (50, 50))
    region = np.zeros((50, 50), dtype=bool)
    region[:25] = True
    assert GPA.estimate_noise_sigma(noise, region=region) == pytest.approx(1.0, rel=0.15)
    assert np.isnan(GPA.estimate_noise_sigma(noise, region=np.zeros((50, 50), bool)))
    with pytest.raises(ValueError):
        GPA.estimate_noise_sigma(noise, order=3)
