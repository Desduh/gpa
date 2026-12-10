"""The plotting methods run with every option and do not change global settings."""
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from gpa import GPA

from patterns import gaussian, laminar, shuffled

PLOTS = ["plot_gradient_lattice", "plot_asymmetric_gradient_lattice", "plot_delaunay_triangulation"]


@pytest.fixture
def evaluated():
    g = GPA(shuffled(15, seed=0))
    g.evaluate()
    return g


@pytest.fixture
def no_show(monkeypatch):
    """Keep the figures open after plt.show() so that they can be inspected."""
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)


@pytest.mark.parametrize("method", PLOTS)
@pytest.mark.parametrize("options", [
    {},
    {"show_image": False, "show_scale": False, "show_center": False},
    {"title": "My title"},
    {"title": False},
])
def test_plot_methods_run(evaluated, no_show, method, options):
    getattr(evaluated, method)(**options)
    fig = plt.gcf()
    ax = fig.axes[0]
    if options.get("title") == "My title":
        assert ax.get_title() == "My title"
    if options.get("title") is False:
        assert ax.get_title() == ""


@pytest.mark.parametrize("method", ["plot_gradient_lattice", "plot_asymmetric_gradient_lattice"])
def test_vector_length_option(evaluated, no_show, method):
    getattr(evaluated, method)(fixed_length=False, color="black")
    assert plt.get_fignums()


@pytest.mark.parametrize("method", ["plot_asymmetric_gradient_lattice", "plot_delaunay_triangulation"])
def test_nothing_to_plot_for_a_symmetric_pattern(no_show, capsys, method):
    g = GPA(gaussian(21))
    g.evaluate()
    getattr(g, method)()
    assert "No asymmetric gradient vectors" in capsys.readouterr().out
    assert not plt.get_fignums()


def test_plots_with_bad_pixels_and_mask(no_show):
    image = laminar(15)
    image[3, 4] = np.nan
    mask = np.ones((15, 15))
    mask[:, :2] = 0
    g = GPA(image)
    g.evaluate(mask=mask)
    for method in PLOTS:
        getattr(g, method)()


def test_style_is_not_applied_globally(evaluated, no_show):
    before = dict(matplotlib.rcParams)
    evaluated.plot_gradient_lattice()
    assert dict(matplotlib.rcParams) == before
    assert isinstance(GPA.STYLE, dict) and "font.family" in GPA.STYLE
