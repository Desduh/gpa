"""Input validation, options and the format of the results."""
import numpy as np
import pytest

from gpa import GPA, GPAWarning

from patterns import laminar

M = laminar(7)


# ---------------------------------------------------------------- the matrix

def test_complex_matrix_is_rejected():
    with pytest.raises(TypeError):
        GPA(np.ones((5, 5), dtype=complex))


def test_non_numeric_matrix_is_rejected():
    with pytest.raises(TypeError):
        GPA(np.full((5, 5), "a"))


@pytest.mark.parametrize("shape", [(5,), (3, 3, 3)])
def test_matrix_must_be_2d(shape):
    with pytest.raises(ValueError):
        GPA(np.ones(shape))


@pytest.mark.parametrize("shape", [(2, 5), (5, 2)])
def test_matrix_must_be_at_least_3x3(shape):
    with pytest.raises(ValueError):
        GPA(np.ones(shape))


def test_integer_matrix_is_accepted():
    res = GPA(np.arange(25).reshape(5, 5)).evaluate()
    assert set(res) >= {"G1", "G2", "G3", "G4"}


# ---------------------------------------------------------------- the center

def test_default_center_is_the_geometric_center():
    g = GPA(np.ones((5, 8)))
    assert (g.cx, g.cy) == (3.5, 2.0)


def test_set_position():
    g = GPA(M)
    g.setPosition(2, 4.5)
    assert (g.cx, g.cy) == (2.0, 4.5)
    g.evaluate()
    assert g.settings["center"] == (2.0, 4.5)


# ---------------------------------------------------------------- parameters

@pytest.mark.parametrize("kwargs", [
    {"magnitude_threshold": -0.1},
    {"magnitude_threshold": 1.5},
    {"magnitude_tolerance": -0.1},
    {"magnitude_tolerance": 1.5},
    {"magnitude_tolerance": None},
    {"angle_tolerance": -1},
    {"symmetric_position_tolerance": -1},
    {"noise_sigma": 0.0},
    {"noise_sigma": -1.0},
    {"noise_sigma": np.nan},
    {"noise_sigma": 1.0, "noise_threshold": -1},
    {"mask": np.ones((3, 3))},
    {"moments": ["G5"]},
])
def test_invalid_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        GPA(M).evaluate(**kwargs)


def test_moments_of_a_wrong_type_raise():
    with pytest.raises(TypeError):
        GPA(M).evaluate(moments=1)


@pytest.mark.parametrize("kwargs", [
    {"magnitude_threshold": 0.2},
    {"angle_tolerance": 200},
    {"symmetric_position_tolerance": 10},
    {"noise_threshold": 3},                    # without noise_sigma
    {"noise_sigma": 1.0, "noise_threshold": 4},
    {"noise_sigma": 1.0, "noise_threshold": 6},
])
def test_risky_parameters_warn(kwargs):
    with pytest.warns(GPAWarning):
        GPA(M).evaluate(**kwargs)


def test_default_parameters_do_not_warn(recwarn):
    GPA(M).evaluate()
    assert not [w for w in recwarn if issubclass(w.category, GPAWarning)]


# ---------------------------------------------------------------- results

@pytest.mark.parametrize("moments, keys", [
    (None, {"G1", "G2", "G3", "G4", "G4_complex"}),
    ("G2", {"G2"}),
    (("G1", "G3"), {"G1", "G3"}),
    (["G4"], {"G4", "G4_complex"}),
])
def test_requested_moments_are_returned(moments, keys):
    assert set(GPA(M).evaluate(moments=moments)) == keys


def test_results_are_python_numbers():
    res = GPA(M).evaluate()
    for k in ("G1", "G2", "G3", "G4"):
        assert isinstance(res[k], float)
    assert isinstance(res["G4_complex"], complex)


def test_settings_record_the_options_used():
    g = GPA(M)
    g.evaluate(magnitude_tolerance=0.25, noise_sigma=2.0, noise_threshold=3)
    s = g.settings
    assert s["magnitude_tolerance"] == 0.25
    assert s["noise_sigma"] == 2.0
    assert s["noise_threshold"] == 3
    assert s["n_bad_pixels"] == 0


def test_evaluate_can_be_called_again():
    g = GPA(M)
    first = g.evaluate()
    g.evaluate(noise_sigma=1.0, noise_threshold=3)
    assert g.evaluate() == first


def test_noise_sigma_without_threshold_applies_no_noise_cut():
    """noise_threshold=None: noise_sigma does not filter any vector."""
    rng = np.random.default_rng(0)
    img = rng.normal(0, 1, (21, 21))
    plain = GPA(img)
    plain.evaluate(magnitude_threshold=0)
    with_sigma = GPA(img)
    with_sigma.evaluate(magnitude_threshold=0, noise_sigma=1.0)
    assert with_sigma.totalVet == plain.totalVet
    assert with_sigma.settings["noise_threshold"] is None
    assert with_sigma.gradient_noise is None