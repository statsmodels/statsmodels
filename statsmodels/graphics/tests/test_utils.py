import sys

import numpy as np
from numpy.testing import assert_allclose
import pytest

from statsmodels.graphics.utils import (
    _import_mpl,
    annotate_axes,
    create_mpl_ax,
    create_mpl_fig,
    maybe_name_or_idx,
)

try:
    import matplotlib as mpl  # noqa: F401
    import matplotlib.pyplot as plt

    HAVE_MATPLOTLIB = True
except ImportError:
    HAVE_MATPLOTLIB = False


def _call_import_mpl():
    # A plain module-level function that calls _import_mpl directly, so
    # the expected caller name in the error message below is deterministic.
    return _import_mpl()


class _ImportMplCaller:
    def call_import_mpl(self):
        return _import_mpl()


def _call_import_mpl_stacklevel_2():
    # Simulates a wrapper (like create_mpl_ax) that calls _import_mpl on
    # behalf of its own caller, one frame further up.
    return _via_wrapper()


def _via_wrapper():
    # Mirrors how create_mpl_ax/create_mpl_fig call _import_mpl on behalf
    # of their own caller, via stacklevel=2.
    return _import_mpl(stacklevel=2)


@pytest.mark.xfail(
    HAVE_MATPLOTLIB,
    reason="matplotlib is installed, so _import_mpl succeeds and never raises",
    strict=True,
)
def test_import_mpl_error_names_calling_function():
    with pytest.raises(ImportError) as exc_info:
        _call_import_mpl()
    expected = (
        f"{__name__}._call_import_mpl requires matplotlib "
        "but matplotlib is not installed."
    )
    assert str(exc_info.value) == expected


@pytest.mark.xfail(
    HAVE_MATPLOTLIB,
    reason="matplotlib is installed, so _import_mpl succeeds and never raises",
    strict=True,
)
def test_import_mpl_error_names_calling_method():
    caller = _ImportMplCaller()
    with pytest.raises(ImportError) as exc_info:
        caller.call_import_mpl()
    expected = (
        f"{__name__}._ImportMplCaller.call_import_mpl requires matplotlib "
        "but matplotlib is not installed."
    )
    assert str(exc_info.value) == expected


@pytest.mark.xfail(
    HAVE_MATPLOTLIB,
    reason="matplotlib is installed, so _import_mpl succeeds and never raises",
    strict=True,
)
def test_import_mpl_stacklevel_names_grandcaller():
    with pytest.raises(ImportError) as exc_info:
        _call_import_mpl_stacklevel_2()
    expected = (
        f"{__name__}._call_import_mpl_stacklevel_2 requires matplotlib "
        "but matplotlib is not installed."
    )
    assert str(exc_info.value) == expected


# The tests below hide pyplot from the import system, so that they check the
# error message also where matplotlib is installed.
@pytest.fixture
def no_pyplot(monkeypatch):
    # a None entry makes ``import matplotlib.pyplot`` raise an ImportError
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)


@pytest.mark.thread_unsafe(reason="Changes sys.modules")
def test_import_mpl_stacklevel_beyond_stack_names_caller(no_pyplot):
    # A stacklevel that is deeper than the stack names the direct caller
    with pytest.raises(ImportError) as exc_info:
        _import_mpl(stacklevel=100_000)
    expected = (
        f"{__name__}.test_import_mpl_stacklevel_beyond_stack_names_caller "
        "requires matplotlib but matplotlib is not installed."
    )
    assert str(exc_info.value) == expected


@pytest.mark.thread_unsafe(reason="Changes sys.modules")
@pytest.mark.parametrize("func", [create_mpl_ax, create_mpl_fig])
def test_create_mpl_without_pyplot_names_caller(no_pyplot, func):
    # The message names the function that called create_mpl_ax/fig
    with pytest.raises(ImportError) as exc_info:
        func()
    expected = (
        f"{__name__}.test_create_mpl_without_pyplot_names_caller "
        "requires matplotlib but matplotlib is not installed."
    )
    assert str(exc_info.value) == expected


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_import_mpl_returns_pyplot():
    assert _import_mpl() is plt


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_create_mpl_ax_new_figure(close_figures):
    fig, ax = create_mpl_ax()
    assert ax.figure is fig
    assert fig.axes == [ax]
    # a single subplot filling the figure
    assert ax.get_subplotspec().get_geometry() == (1, 1, 0, 0)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_create_mpl_ax_existing_axes(close_figures):
    fig0, axes = plt.subplots(1, 2)
    nfigs = len(plt.get_fignums())
    fig, ax = create_mpl_ax(axes[1])
    assert fig is fig0
    assert ax is axes[1]
    # no new figure or axes
    assert len(plt.get_fignums()) == nfigs
    assert len(fig.axes) == 2


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_create_mpl_fig_new_figure(close_figures):
    fig = create_mpl_fig()
    assert fig.axes == []
    assert fig in [plt.figure(num) for num in plt.get_fignums()]
    assert_allclose(fig.get_size_inches(), plt.rcParams["figure.figsize"])
    fig = create_mpl_fig(figsize=(3, 4))
    assert_allclose(fig.get_size_inches(), (3, 4))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_create_mpl_fig_existing_figure(close_figures):
    # figsize is ignored for a figure that is passed in
    fig0 = plt.figure(figsize=(5, 6))
    nfigs = len(plt.get_fignums())
    fig = create_mpl_fig(fig0, figsize=(3, 4))
    assert fig is fig0
    assert_allclose(fig.get_size_inches(), (5, 6))
    assert len(plt.get_fignums()) == nfigs


class _Model:
    exog_names = ["const", "x1", "x2"]
    exog = np.zeros((4, 3))


@pytest.mark.parametrize(
    "idx, name, loc",
    [
        (None, ["const", "x1", "x2"], [0, 1, 2]),
        (1, "x1", 1),
        (np.int64(2), "x2", 2),
        (np.array(1), "x1", 1),
        (-1, "x2", -1),
        ("x2", "x2", 2),
        ([0, "x2"], ["const", "x2"], [0, 2]),
        (("x1", np.int32(0)), ["x1", "const"], [1, 0]),
    ],
    ids=[
        "none",
        "int",
        "numpy_int",
        "zero_dim_array",
        "negative",
        "name",
        "list",
        "tuple",
    ],
)
def test_maybe_name_or_idx(idx, name, loc):
    assert maybe_name_or_idx(idx, _Model()) == (name, loc)


def test_maybe_name_or_idx_bool_is_not_a_location():
    # True is not the location 1: it is looked up as a name
    with pytest.raises(ValueError):
        maybe_name_or_idx(True, _Model())


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_annotate_axes(close_figures):
    fig, ax = plt.subplots()
    labels = ["first", "second", "third"]
    points = [(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)]
    offsets = [(1, 2), (3, 4), (5, 6)]
    # only the observations in index are annotated, in that order
    out = annotate_axes([2, 0], labels, points, offsets, 7, ax, color="r")
    assert out is ax
    assert len(ax.texts) == 2
    for ann, k in zip(ax.texts, [2, 0], strict=True):
        assert ann.get_text() == labels[k]
        assert_allclose(ann.xy, points[k])
        assert_allclose(ann.xyann, offsets[k])
        assert ann.get_fontsize() == 7
        assert ann.get_color() == "r"
        assert ann.anncoords == "offset points"
