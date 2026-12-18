"""
Canonical patterns with known gradient moments.

Expected values (default parameters):

| pattern                     | G1             | G2  | G3   | G4       |
|-----------------------------|----------------|-----|------|----------|
| symmetric (pyramid, cone)   | 0              | 0   | 0    | 0        |
| laminar N x N               | 2 - 4/N + 1/N^2| 1   | 1.5  | ln(VA)   |
| one-armed spiral            | -              | -   | 1.5  | -        |
| two-armed spiral            | 0              | 0   | 0    | 0        |
| rotational vortex           | 0              | 0   | 0    | 0        |
| radial, no symmetry removal | -              | -   | 2 / 1 (out / in) |

G1 for the laminar pattern is Eq. 2.10 of Sautter (2023); G3 = 1.5 is twice
the 0.750 of Tables 2.2 and 2.3 of the same thesis.
"""
import numpy as np
import pytest

from gpa import GPA, GPAWarning

from patterns import (edge, gaussian, laminar, pyramid, radial,
                      rotational_vortex_gpa, shuffled, spiral)

MOMENTS = ("G1", "G2", "G3", "G4")


def run(image, center=None, **kwargs):
    g = GPA(np.asarray(image, dtype=float))
    if center is not None:
        g.setPosition(*center)
    return g, g.evaluate(**kwargs)


# ---------------------------------------------------------------- symmetric: all zero

@pytest.mark.parametrize("image", [pyramid(11), gaussian(21), radial(21, (10, 10)),
                                   spiral(21, arms=2)],
                         ids=["pyramid", "gaussian", "cone", "two-armed spiral"])
def test_symmetric_patterns_give_zero(image):
    g, res = run(image)
    assert g.totalAssimetric == 0
    for k in MOMENTS:
        assert res[k] == 0.0


def test_rotational_vortex_is_point_symmetric():
    g = rotational_vortex_gpa(21)
    res = g.evaluate()
    assert g.totalAssimetric == 0
    for k in MOMENTS:
        assert res[k] == 0.0


# ---------------------------------------------------------------- laminar

@pytest.mark.parametrize("n", [3, 5, 9, 11, 17, 33])
def test_laminar(n):
    g, res = run(laminar(n))
    assert g.totalAssimetric == g.totalVet == n * n
    assert res["G1"] == pytest.approx(2 - 4 / n + 1 / n**2)
    assert res["G2"] == pytest.approx(1.0, abs=1e-6)
    assert res["G3"] == pytest.approx(1.5)
    assert res["G4"] == pytest.approx(np.log(n * n))


def test_laminar_in_any_direction():
    y, x = np.indices((15, 15))
    for image in (x, -x, y, x + y, 3 * x - 2 * y):
        g, res = run(image)
        assert res["G2"] == pytest.approx(1.0, abs=1e-6)
        assert res["G3"] == pytest.approx(1.5)


# ---------------------------------------------------------------- G3

def test_one_armed_spiral_is_asymmetric_with_cancelling_alignment():
    g, res = run(spiral(21, arms=1), magnitude_threshold=0, magnitude_tolerance=0)
    assert g.totalAssimetric == g.totalVet
    assert res["G3"] == pytest.approx(1.5)


@pytest.mark.parametrize("outwards, expected", [(True, 2.0), (False, 1.0)])
def test_radial_lattice_without_symmetry_removal(outwards, expected):
    """Center between pixels and no search window: no vector is paired."""
    c = (10.25, 10.25)
    g, res = run(radial(21, c, outwards), center=c, symmetric_position_tolerance=0)
    assert g.totalAssimetric == g.totalVet
    assert res["G3"] == pytest.approx(expected, abs=1e-4)


def test_rotational_vortex_without_symmetry_removal():
    g = rotational_vortex_gpa(21, center_offset=0.25)
    res = g.evaluate(symmetric_position_tolerance=0, moments=["G2", "G3"])
    assert g.totalAssimetric == g.totalVet
    assert res["G3"] == pytest.approx(1.5, abs=1e-6)   # tangential: u . v = 0
    assert res["G2"] == pytest.approx(2.0, abs=1e-6)   # vectors cancel: D = 0


def test_g3_normalized_is_half_of_g3():
    g, res = run(shuffled(21, seed=0))
    assert g.G3_normalized == pytest.approx(res["G3"] / 2)


# ---------------------------------------------------------------- G4

@pytest.mark.parametrize("n", [11, 21])
def test_edge_counts_the_vectors_that_carry_the_gradient(n):
    g, res = run(edge(n, column=n // 2 + 2))
    assert g.totalAssimetric == 2 * n
    assert res["G4"] == pytest.approx(np.log(2 * n))


def test_g4_of_parallel_vectors_with_unequal_moduli_is_their_shannon_entropy():
    y, x = np.indices((11, 11))
    g, res = run(np.exp(x / 2.0))
    mods = g.mods[g.nremovedP[:, 0], g.nremovedP[:, 1]].astype(float)
    w = mods / mods.sum()
    assert res["G4"] == pytest.approx(-np.sum(w * np.log(w)), rel=1e-6)
    assert res["G4"] < np.log(g.totalAssimetric)


def test_g4_is_nan_when_the_vectors_cancel():
    g = rotational_vortex_gpa(21, center_offset=0.25)
    with pytest.warns(GPAWarning):
        res = g.evaluate(symmetric_position_tolerance=0)
    assert np.isnan(res["G4"])


# ---------------------------------------------------------------- random

def test_random_pattern_is_close_to_maximal_asymmetry():
    res = [run(shuffled(33, seed=s), magnitude_threshold=0, magnitude_tolerance=0)[1] for s in range(5)]
    assert 1.9 < np.mean([r["G1"] for r in res]) <= 2.0
    assert 1.9 < np.mean([r["G2"] for r in res]) <= 2.0
    assert np.mean([r["G3"] for r in res]) == pytest.approx(1.5, abs=0.02)


def test_g1_g2_g3_stay_in_0_2():
    rng = np.random.default_rng(10)
    y, x = np.indices((25, 25))
    for _ in range(30):
        image = rng.random((25, 25)) * rng.uniform(0, 1) \
            + rng.uniform(-1, 1) * np.hypot(x - 12, y - 12) + rng.uniform(-1, 1) * x
        _, res = run(image)
        for k in ("G1", "G2", "G3"):
            assert 0.0 <= res[k] <= 2.0


# ---------------------------------------------------------------- edge cases

def test_flat_image():
    """No gradient at all: G2, G3 and G4 are undefined (NaN); G1 is 0."""
    with pytest.warns(GPAWarning):
        g, res = run(np.ones((7, 7)))
    assert res["G1"] == 0.0
    assert np.isnan(res["G2"]) and np.isnan(res["G3"]) and np.isnan(res["G4"])


# ---------------------------------------------------------------- invariances

@pytest.mark.parametrize("transform", [
    lambda m: np.rot90(m), lambda m: np.rot90(m, 2), lambda m: m.T,
    lambda m: m[:, ::-1], lambda m: 7.3 * m, lambda m: m + 100,
], ids=["rot90", "rot180", "transpose", "mirror", "scale", "offset"])
def test_moments_are_invariant(transform):
    rng = np.random.default_rng(11)
    y, x = np.indices((25, 25))
    image = rng.random((25, 25)) + 0.3 * np.exp(-((x - 8) ** 2 + (y - 16) ** 2) / 20)
    _, a = run(image, magnitude_tolerance=0.25)
    _, b = run(transform(image), magnitude_tolerance=0.25)
    for k in ("G2", "G3", "G4"):
        assert b[k] == pytest.approx(a[k], rel=1e-4)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("transform", [np.rot90, np.fliplr, np.flipud, np.transpose])
def test_g1_is_invariant_under_rotations_and_reflections(seed, transform):
    """The vertex scale of G1 must not depend on the orientation of the axes."""
    img = shuffled(21, seed=seed)
    g0, r0 = run(img, magnitude_threshold=0, magnitude_tolerance=0)
    g1, r1 = run(transform(img), magnitude_threshold=0, magnitude_tolerance=0)
    assert g1.n_edges == g0.n_edges
    assert r1["G1"] == pytest.approx(r0["G1"])