import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
from pandas import Series
import pytest

from statsmodels import option_context
from statsmodels.graphics.factorplots import _recode, interaction_plot
from statsmodels.tools.sm_exceptions import LabelMatchingWarning

try:
    from matplotlib.colors import to_rgba
    from matplotlib.markers import MarkerStyle
    import matplotlib.pyplot as plt
except ImportError:
    pass


class TestInteractionPlot:

    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(12345)
        cls.weight = rs.randint(1, 4, size=60)
        cls.duration = rs.randint(1, 3, size=60)
        cls.days = np.log(rs.randint(1, 30, size=60))

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_plot_both(self, close_figures):
        interaction_plot(
            self.weight,
            self.duration,
            self.days,
            colors=["red", "blue"],
            markers=["D", "^"],
            ms=10,
        )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_plot_rainbow(self, close_figures):
        interaction_plot(
            self.weight, self.duration, self.days, markers=["D", "^"], ms=10
        )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize("astype", ["str", "int"])
    def test_plot_pandas(self, astype, close_figures):
        weight = Series(self.weight, name="Weight").astype(astype)
        duration = Series(self.duration, name="Duration")
        days = Series(self.days, name="Days")
        fig = interaction_plot(weight, duration, days, markers=["D", "^"], ms=10)
        ax = fig.axes[0]
        trace = ax.get_legend().get_title().get_text()
        assert_equal(trace, "Duration")
        assert_equal(ax.get_ylabel(), "mean of Days")
        assert_equal(ax.get_xlabel(), "Weight")

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize(
        "names, expected",
        [
            pytest.param(
                ("Weight", "Duration", "Days"),
                ("Weight", "mean of Days", "Duration"),
                id="named",
            ),
            pytest.param(
                (None, None, None), ("X", "mean of response", "Trace"), id="unnamed"
            ),
            pytest.param((0, 1, 2), ("0", "mean of 2", "1"), id="integer-names"),
        ],
    )
    def test_series_names(self, names, expected, close_figures):
        weight = Series(self.weight, name=names[0])
        duration = Series(self.duration, name=names[1])
        days = Series(self.days, name=names[2])
        fig = interaction_plot(weight, duration, days)
        ax = fig.axes[0]
        assert_equal(ax.get_xlabel(), expected[0])
        assert_equal(ax.get_ylabel(), expected[1])
        assert_equal(ax.get_legend().get_title().get_text(), expected[2])

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_formatting(self, close_figures):
        fig = interaction_plot(
            self.weight,
            self.duration,
            self.days,
            colors=["r", "g"],
            linestyles=["--", "-."],
        )
        assert_equal(isinstance(fig, plt.Figure), True)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_formatting_errors(self, close_figures):
        with pytest.raises(ValueError):
            interaction_plot(self.weight, self.duration, self.days, markers=["D"])
        with pytest.raises(ValueError):
            interaction_plot(
                self.weight, self.duration, self.days, colors=["b", "r", "g"]
            )
        with pytest.raises(ValueError):
            interaction_plot(
                self.weight, self.duration, self.days, linestyles=["--", "-.", ":"]
            )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize(
        "kind, levels",
        [
            ("offset-index", "str"),
            ("offset-index", "int"),
            ("list", "str"),
            ("list", "int"),
            ("categorical", "str"),
            ("categorical-offset-index", "str"),
        ],
    )
    def test_x_array_like(self, kind, levels, close_figures):
        # x is documented as array_like: lists and Series with any index
        # (for example the rows kept by a filter) are as good as arrays.
        if levels == "str":
            x = np.array(["lo", "mid", "hi"])[self.weight - 1]
            codes = {"hi": 0, "lo": 1, "mid": 2}
            coded = np.array([codes[v] for v in x])
        else:
            x = self.weight
            coded = x
        index = np.arange(10, 10 + x.shape[0]) if "offset" in kind else None
        if kind == "list":
            arg = list(x)
        elif kind.startswith("categorical"):
            arg = Series(x, index=index, dtype="category", name="Level")
        else:
            arg = Series(x, index=index, name="Level")
        response = Series(self.days, index=index, name="Days")
        trace = Series(self.duration, index=index, name="Duration")
        fig = interaction_plot(arg, trace, response)
        ax = fig.axes[0]

        assert len(ax.lines) == 2
        for line, level in zip(ax.lines, np.unique(self.duration), strict=True):
            in_trace = self.duration == level
            xs = np.unique(coded[in_trace])
            means = [self.days[in_trace & (coded == v)].mean() for v in xs]
            assert_allclose(line.get_xydata(), np.column_stack([xs, means]))
        if levels == "str":
            assert_allclose(ax.get_xticks(), [0, 1, 2])
            fig.canvas.draw()
            assert [t.get_text() for t in ax.get_xticklabels()] == ["hi", "lo", "mid"]

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_plottype(self, close_figures):
        fig = interaction_plot(self.weight, self.duration, self.days, plottype="line")
        assert_equal(isinstance(fig, plt.Figure), True)
        fig = interaction_plot(
            self.weight, self.duration, self.days, plottype="scatter"
        )
        assert_equal(isinstance(fig, plt.Figure), True)
        with pytest.raises(ValueError):
            interaction_plot(self.weight, self.duration, self.days, plottype="unknown")

    @staticmethod
    def _group_stat(x, trace, response, func):
        # For each level of trace (sorted), the levels of x that occur in
        # it and the statistic of the response in each (trace, x) cell.
        out = []
        for level in np.unique(trace):
            in_trace = trace == level
            xs = np.unique(x[in_trace])
            stat = [func(response[in_trace & (x == v)]) for v in xs]
            out.append((level, xs, np.array(stat)))
        return out

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize("plottype", ["b", "both", "l", "line", "s", "scatter"])
    @pytest.mark.parametrize(
        "func, stat",
        [
            ("mean", np.mean),
            ("median", np.median),
            (lambda s: s.max() - s.min(), np.ptp),
        ],
        ids=["mean", "median", "callable"],
    )
    def test_plotted_statistics(self, plottype, func, stat, close_figures):
        colors = ["red", "blue"]
        markers = ["D", "^"]
        linestyles = ["--", ":"]
        fig, ax = plt.subplots()
        out = interaction_plot(
            self.weight,
            self.duration,
            self.days,
            func=func,
            ax=ax,
            plottype=plottype,
            colors=colors,
            markers=markers,
            linestyles=linestyles,
        )
        assert out is fig
        expected = self._group_stat(self.weight, self.duration, self.days, stat)
        if plottype in ("s", "scatter"):
            artists = ax.collections
            data = [a.get_offsets() for a in artists]
        else:
            artists = ax.lines
            data = [a.get_xydata() for a in artists]
        assert len(artists) == 2
        for i, (artist, xy, (level, xs, values)) in enumerate(
            zip(artists, data, expected, strict=True)
        ):
            assert_allclose(xy, np.column_stack([xs, values]), rtol=1e-12)
            assert artist.get_label() == str(level)
            if plottype in ("s", "scatter"):
                assert_allclose(artist.get_facecolor()[0], to_rgba(colors[i]))
                marker = MarkerStyle(markers[i])
                outline = marker.get_path().transformed(marker.get_transform())
                assert_allclose(
                    artist.get_paths()[0].vertices, outline.vertices, atol=1e-12
                )
            else:
                assert artist.get_color() == colors[i]
                assert artist.get_linestyle() == linestyles[i]
                if plottype in ("b", "both"):
                    assert artist.get_marker() == markers[i]
                else:
                    assert artist.get_marker() == "None"
        assert [t.get_text() for t in ax.get_legend().get_texts()] == ["1", "2"]
        assert_allclose(ax.margins(), (0.1, 0.1))
        name = func if isinstance(func, str) else "<lambda>"
        assert ax.get_ylabel() == f"{name} of response"
        assert ax.get_xlabel() == "X"
        assert ax.get_legend().get_title().get_text() == "Trace"

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_labels(self, close_figures):
        fig = interaction_plot(
            self.weight,
            self.duration,
            self.days,
            xlabel="Weight",
            ylabel="Days",
            legendtitle="Duration",
        )
        ax = fig.axes[0]
        assert ax.get_xlabel() == "Weight"
        # `ylabel` replaces the name of the response in "<func> of <name>"
        assert ax.get_ylabel() == "mean of Days"
        assert ax.get_legend().get_title().get_text() == "Duration"

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize("container", ["ndarray", "series", "named series"])
    def test_string_levels(self, container, close_figures):
        # The levels of x are coded 0, 1, ... in sorted order of the labels
        # and the ticks carry the labels.
        names = np.array(["lo", "mid", "hi"])
        x = names[self.weight - 1]
        if container == "series":
            x = Series(x)
        elif container == "named series":
            x = Series(x, name="Level")
        fig = interaction_plot(x, self.duration, self.days)
        ax = fig.axes[0]
        x = np.asarray(x)
        codes = {"hi": 0, "lo": 1, "mid": 2}
        coded = np.array([codes[v] for v in x])
        expected = self._group_stat(coded, self.duration, self.days, np.mean)
        assert len(ax.lines) == len(expected)
        for line, (_, xs, values) in zip(ax.lines, expected, strict=True):
            assert_allclose(line.get_xydata(), np.column_stack([xs, values]))
        assert_allclose(ax.get_xticks(), [0, 1, 2])
        fig.canvas.draw()
        assert [t.get_text() for t in ax.get_xticklabels()] == ["hi", "lo", "mid"]
        if container == "named series":
            assert ax.get_xlabel() == "Level"
        elif container == "ndarray":
            assert ax.get_xlabel() == "X"

    def test_recode_series(self):
        series = Series(["a", "b"] * 10, index=np.arange(0, 40, 2), name="index_test")
        series_ = _recode(series, {"a": 0, "b": 1})
        assert_equal(
            series_.index.values,
            series.index.values,
            err_msg="_recode changed the index",
        )


# Labelled inputs. x, trace and response are matched by label whatever the
# option future.match_labels says: pandas aligned them with the union of their
# indexes, partly by label and partly by position. The expected lines are
# those of the inputs put in order by hand.
LABEL_INDEX = pd.Index([f"r{i}" for i in range(24)])
LABEL_PERM = np.random.default_rng(1221).permutation(24)


def _interaction_label_data():
    rng = np.random.default_rng(20261221)
    x = np.repeat(["lo", "hi"], 12)
    trace = np.tile(["a", "b", "c"], 8)
    response = np.arange(24.0) ** 1.5 + rng.standard_normal(24)
    return x, trace, response


def _lines(x, trace, response, func="mean"):
    fig = interaction_plot(x, trace, response, func=func)
    lines = {line.get_label(): line.get_xydata() for line in fig.axes[0].lines}
    plt.close(fig)
    return lines


def _assert_lines_equal(actual, expected):
    assert list(actual) == list(expected)
    for key in expected:
        assert_allclose(actual[key], expected[key], rtol=1e-12)


def _interaction_cases(case):
    x, trace, response = _interaction_label_data()
    labelled = [pd.Series(v, index=LABEL_INDEX) for v in (x, trace, response)]
    if case == "response reordered":
        labelled[2] = labelled[2].iloc[LABEL_PERM]
    elif case == "trace and response reordered":
        labelled[1] = labelled[1].iloc[LABEL_PERM]
        labelled[2] = labelled[2].iloc[LABEL_PERM]
    elif case == "array x":
        labelled[0] = x
        labelled[2] = labelled[2].iloc[LABEL_PERM]
    elif case == "default index":
        labelled[1] = pd.Series(trace)
    elif case == "named x":
        labelled[0] = labelled[0].rename("level")
        labelled[2] = labelled[2].iloc[LABEL_PERM]
    elif case == "shuffled default index":
        labelled = [pd.Series(v) for v in (x, trace, response)]
        labelled[2] = labelled[2].iloc[LABEL_PERM]
    return labelled


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize(
    "case",
    [
        "identical",
        "response reordered",
        "trace and response reordered",
        "array x",
        "default index",
        "named x",
        "shuffled default index",
    ],
)
def test_interaction_plot_labels(close_figures, case, option):
    expected = _lines(*_interaction_label_data())
    inputs = _interaction_cases(case)
    with option_context("future.match_labels", option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        actual = _lines(*inputs)
    _assert_lines_equal(actual, expected)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("option", [False, True])
def test_interaction_plot_labels_different(close_figures, option):
    x, trace, response = _interaction_label_data()
    other = pd.Index([f"s{i}" for i in range(24)])
    with option_context("future.match_labels", option):
        with pytest.raises(ValueError, match=r"response\.index and x\.index"):
            interaction_plot(
                pd.Series(x, index=LABEL_INDEX),
                pd.Series(trace, index=LABEL_INDEX),
                pd.Series(response, index=other),
            )


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_interaction_plot_labels_categorical(close_figures):
    # A categorical trace keeps its dtype
    x, trace, response = _interaction_label_data()
    categories = pd.Categorical(trace, categories=["a", "b", "c"])
    actual = _lines(
        pd.Series(x, index=LABEL_INDEX),
        pd.Series(categories, index=LABEL_INDEX).iloc[LABEL_PERM],
        pd.Series(response, index=LABEL_INDEX),
    )
    _assert_lines_equal(actual, _lines(x, trace, response))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("str_x", [False, True])
@pytest.mark.parametrize("missing", ["response", "x", "x and response"])
def test_interaction_plot_rows_missing_deprecated(close_figures, missing, str_x):
    x, trace, response = _interaction_label_data()
    if str_x:
        x = np.array([f"x{v}" for v in x])
    x = pd.Series(x, index=LABEL_INDEX)
    trace = pd.Series(trace, index=LABEL_INDEX)
    response = pd.Series(response, index=LABEL_INDEX)
    keep = np.ones(24, dtype=bool)
    keep[[1, 5, 6]] = False
    # a row without x or without the response is not used
    expected = _lines(x[keep], trace[keep], response[keep])
    if "x" in missing:
        x = x[keep]
    if "response" in missing:
        response = response[keep]
    with pytest.warns(FutureWarning, match="with different rows are deprecated"):
        actual = _lines(x, trace, response)
    _assert_lines_equal(actual, expected)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("func", [np.median, len, max, "mean"])
def test_interaction_plot_rows_missing_func(close_figures, func):
    # A row without a response does not reach func, which would count it or
    # return NaN
    x, trace, response = _interaction_label_data()
    x = pd.Series(x, index=LABEL_INDEX)
    trace = pd.Series(trace, index=LABEL_INDEX)
    response = pd.Series(response, index=LABEL_INDEX)
    keep = np.ones(24, dtype=bool)
    keep[[1, 2, 14]] = False
    expected = _lines(x[keep], trace[keep], response[keep], func=func)
    with pytest.warns(FutureWarning, match="with different rows are deprecated"):
        actual = _lines(x, trace, response[keep], func=func)
    _assert_lines_equal(actual, expected)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_interaction_plot_rows_missing_default_index(close_figures):
    # The labels of the shorter Series say nothing about which rows it holds
    x, trace, response = _interaction_label_data()
    response = pd.Series(response[3:])
    with pytest.raises(ValueError, match="All arrays must be of the same length"):
        interaction_plot(pd.Series(x), pd.Series(trace), response)
    with pytest.raises(ValueError, match="All arrays must be of the same length"):
        interaction_plot(
            pd.Series(x, index=LABEL_INDEX),
            pd.Series(trace, index=LABEL_INDEX),
            response,
        )
