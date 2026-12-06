import numpy as np
from numpy.testing import assert_allclose, assert_equal
from pandas import Series
import pytest

from statsmodels.graphics.factorplots import _recode, interaction_plot

try:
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

    def test_recode_series(self):
        series = Series(["a", "b"] * 10, index=np.arange(0, 40, 2), name="index_test")
        series_ = _recode(series, {"a": 0, "b": 1})
        assert_equal(
            series_.index.values,
            series.index.values,
            err_msg="_recode changed the index",
        )
