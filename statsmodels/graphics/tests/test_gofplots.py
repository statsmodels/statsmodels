from statsmodels.compat.python import PYTHON_IMPL_WASM

import warnings

import numpy as np
import numpy.testing as nptest
from numpy.testing import assert_allclose, assert_equal
import pytest
from scipy import stats

import statsmodels.api as sm
from statsmodels.graphics import gofplots
from statsmodels.graphics.gofplots import (
    ProbPlot,
    qqline,
    qqplot,
    qqplot_2samples,
)
from statsmodels.graphics.utils import _import_mpl


class BaseProbplotMixin:
    def setup_method(self):
        try:
            import matplotlib.pyplot as plt

            self.fig, self.ax = plt.subplots()
        except ImportError:
            pass
        rs = np.random.RandomState(988745672)
        self.other_array = rs.normal(size=self.prbplt.data.shape)
        self.other_prbplot = ProbPlot(self.other_array)
        self.plot_options = dict(
            marker="d",
            markerfacecolor="cornflowerblue",
            markeredgecolor="white",
            alpha=0.5,
        )

    @property
    def ppplot_line(self):
        # the "s" and "q" lines are deprecated in ppplot, see TestPPPlotLines
        return "r" if self.line in ("s", "q") else self.line

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_qqplot(self, close_figures):
        self.prbplt.qqplot(ax=self.ax, line=self.line, **self.plot_options)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_ppplot(self, close_figures):
        self.prbplt.ppplot(ax=self.ax, line=self.ppplot_line)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_probplot(self, close_figures):
        self.prbplt.probplot(ax=self.ax, line=self.line, **self.plot_options)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_probplot_exceed(self, close_figures):
        self.prbplt.probplot(
            ax=self.ax, exceed=True, line=self.line, **self.plot_options
        )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_qqplot_other_array(self, close_figures):
        self.prbplt.qqplot(
            ax=self.ax,
            line=self.line,
            other=self.other_array,
            **self.plot_options,
        )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_ppplot_other_array(self, close_figures):
        self.prbplt.ppplot(
            ax=self.ax,
            line=self.ppplot_line,
            other=self.other_array,
            **self.plot_options,
        )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.skipif(
        PYTHON_IMPL_WASM, reason="Matplotlib uses different backend in WASM/Pyodide"
    )
    def test_probplot_other_array(self, close_figures):
        self.prbplt.probplot(
            ax=self.ax,
            line=self.line,
            **self.plot_options,
        )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_qqplot_other_prbplt(self, close_figures):
        self.prbplt.qqplot(
            ax=self.ax,
            line=self.line,
            other=self.other_prbplot,
            **self.plot_options,
        )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_ppplot_other_prbplt(self, close_figures):
        self.prbplt.ppplot(
            ax=self.ax,
            line=self.ppplot_line,
            other=self.other_prbplot,
            **self.plot_options,
        )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.skipif(
        PYTHON_IMPL_WASM, reason="Matplotlib uses different backend in WASM/Pyodide"
    )
    def test_probplot_other_prbplt(self, close_figures):
        self.prbplt.probplot(
            ax=self.ax,
            line=self.line,
            **self.plot_options,
        )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_qqplot_custom_labels(self, close_figures):
        self.prbplt.qqplot(
            ax=self.ax,
            line=self.line,
            xlabel="Custom X-Label",
            ylabel="Custom Y-Label",
            **self.plot_options,
        )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_ppplot_custom_labels(self, close_figures):
        self.prbplt.ppplot(
            ax=self.ax,
            line=self.ppplot_line,
            xlabel="Custom X-Label",
            ylabel="Custom Y-Label",
            **self.plot_options,
        )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_probplot_custom_labels(self, close_figures):
        self.prbplt.probplot(
            ax=self.ax,
            line=self.line,
            xlabel="Custom X-Label",
            ylabel="Custom Y-Label",
            **self.plot_options,
        )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_qqplot_pltkwargs(self, close_figures):
        self.prbplt.qqplot(
            ax=self.ax,
            line=self.line,
            marker="d",
            markerfacecolor="cornflowerblue",
            markeredgecolor="white",
            alpha=0.5,
        )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_ppplot_pltkwargs(self, close_figures):
        self.prbplt.ppplot(
            ax=self.ax,
            line=self.ppplot_line,
            marker="d",
            markerfacecolor="cornflowerblue",
            markeredgecolor="white",
            alpha=0.5,
        )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_probplot_pltkwargs(self, close_figures):
        self.prbplt.probplot(
            ax=self.ax,
            line=self.line,
            marker="d",
            markerfacecolor="cornflowerblue",
            markeredgecolor="white",
            alpha=0.5,
        )

    def test_fit_params(self, close_figures):
        assert self.prbplt.fit_params[-2] == self.prbplt.loc
        assert self.prbplt.fit_params[-1] == self.prbplt.scale


@pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Matplotlib uses different backend in WASM/Pyodide"
)
class TestProbPlotLongelyNoFit(BaseProbplotMixin):
    def setup_method(self):
        self.data = sm.datasets.longley.load()
        self.data.exog = sm.add_constant(self.data.exog, prepend=False)
        self.mod_fit = sm.OLS(self.data.endog, self.data.exog).fit()
        self.prbplt = ProbPlot(
            self.mod_fit.resid, dist=stats.t, distargs=(4,), fit=False
        )
        self.line = "r"
        super().setup_method()


class TestProbPlotLongelyWithFit(BaseProbplotMixin):
    def setup_method(self):
        self.data = sm.datasets.longley.load()
        self.data.exog = sm.add_constant(self.data.exog, prepend=False)
        self.mod_fit = sm.OLS(self.data.endog, self.data.exog).fit()
        self.prbplt = ProbPlot(
            self.mod_fit.resid, dist=stats.t, distargs=(4,), fit=True
        )
        self.line = "r"
        super().setup_method()


class TestProbPlotRandomNormalMinimal(BaseProbplotMixin):
    def setup_method(self):
        rs = np.random.RandomState(5)
        self.data = rs.normal(loc=8.25, scale=3.25, size=37)
        self.prbplt = ProbPlot(self.data)
        self.line = None
        super().setup_method()


class TestProbPlotRandomNormalWithFit(BaseProbplotMixin):
    def setup_method(self):
        rs = np.random.RandomState(5)
        self.data = rs.normal(loc=8.25, scale=3.25, size=37)
        self.prbplt = ProbPlot(self.data, fit=True)
        self.line = "q"
        super().setup_method()


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "data, loc, scale",
    [
        # a fitted location of exactly 0
        ([-2.25, -1.25, -0.5, -0.25, 0.25, 0.5, 1.25, 2.25, 0.75, -0.75], 0.0, None),
        # a fitted scale of exactly 1
        ([2.0, 4.0, 2.0, 4.0, 2.0, 4.0, 2.0, 4.0, 2.0, 4.0], 3.0, 1.0),
    ],
)
def test_fit_sample_quantiles_exact_loc_or_scale(close_figures, data, loc, scale):
    # The fitted data are always standardized by the fitted loc and scale,
    # also when one of them is exactly 0 or 1
    data = np.array(data)
    pp = ProbPlot(data, fit=True)
    assert pp.loc == loc
    assert pp.scale == (data.std() if scale is None else scale)
    expected = (np.sort(data) - data.mean()) / data.std()
    assert_allclose(pp.sample_quantiles, expected, rtol=1e-12)
    fig = pp.qqplot()
    x, y = fig.axes[0].lines[0].get_xydata().T
    assert_allclose(y, expected, rtol=1e-12)


class TestProbPlotRandomNormalFullDist(BaseProbplotMixin):
    def setup_method(self):
        rs = np.random.RandomState(5)
        self.data = rs.normal(loc=8.25, scale=3.25, size=37)
        self.prbplt = ProbPlot(self.data, dist=stats.norm(loc=8.5, scale=3.0))
        self.line = "45"
        super().setup_method()

    def test_loc_set(self, close_figures):
        assert self.prbplt.loc == 8.5

    def test_scale_set(self, close_figures):
        assert self.prbplt.scale == 3.0

    def test_exceptions(self, close_figures):
        with pytest.raises(ValueError):
            ProbPlot(self.data, dist=stats.norm(loc=8.5, scale=3.0), fit=True)
        with pytest.raises(ValueError):
            ProbPlot(
                self.data,
                dist=stats.norm(loc=8.5, scale=3.0),
                distargs=(8.5, 3.0),
            )
        with pytest.raises(ValueError):
            ProbPlot(self.data, dist=stats.norm(loc=8.5, scale=3.0), loc=8.5)
        with pytest.raises(ValueError):
            ProbPlot(self.data, dist=stats.norm(loc=8.5, scale=3.0), scale=3.0)


class TestCompareSamplesDifferentSize:
    def setup_method(self):
        rs = np.random.RandomState(973771)
        self.data1 = ProbPlot(rs.normal(loc=8.25, scale=3.25, size=37))
        self.data2 = ProbPlot(rs.normal(loc=8.25, scale=3.25, size=55))

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_qqplot(self, close_figures):
        self.data1.qqplot(other=self.data2)
        with pytest.raises(ValueError):
            self.data2.qqplot(other=self.data1)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_ppplot(self, close_figures):
        self.data1.ppplot(other=self.data2)
        self.data2.ppplot(other=self.data1)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
class TestPPPlotLines:
    @pytest.fixture
    def pp(self):
        rng = np.random.default_rng(6001)
        return ProbPlot(rng.normal(loc=8.25, scale=3.25, size=60), fit=True)

    @pytest.mark.parametrize("line", ["s", "q"])
    def test_deprecated_lines(self, close_figures, pp, line):
        # the lines are those of a Q-Q plot, not a line in probability space
        msg = f'line="{line}" is not a reference line for a P-P plot'
        with pytest.warns(FutureWarning, match=msg) as record:
            fig = pp.ppplot(line=line)
        assert "after statsmodels 0.18 is released" in str(record[0].message)
        # the warning points at the caller of ppplot
        assert record[0].filename == __file__
        with pytest.warns(FutureWarning, match=msg):
            pp.ppplot(line=line, other=pp.data[::-1])
        x, y = fig.axes[0].lines[0].get_xydata().T
        xl, yl = fig.axes[0].lines[1].get_xydata().T
        assert_allclose(xl, x, rtol=1e-12)
        if line == "s":
            expected = np.mean(y) + np.std(y) * x
        else:
            q25, q75 = np.percentile(y, [25, 75])
            t25, t75 = stats.norm.ppf([0.25, 0.75])
            expected = q25 + (q75 - q25) * (x - t25) / (t75 - t25)
        assert_allclose(yl, expected, rtol=1e-8)

    @pytest.mark.parametrize("line", [None, "45", "r"])
    def test_other_lines(self, close_figures, pp, line):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            pp.ppplot(line=line)

    @pytest.mark.parametrize("line", ["s", "q", "45", "r"])
    @pytest.mark.parametrize("method", ["qqplot", "probplot"])
    def test_other_methods(self, close_figures, pp, method, line):
        # qqplot and probplot use the lines as documented
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            getattr(pp, method)(line=line)


class TestProbPlotRandomNormalLocScaleDist(BaseProbplotMixin):
    def setup_method(self):
        rs = np.random.RandomState(5)
        self.data = rs.normal(loc=8.25, scale=3.25, size=37)
        self.prbplt = ProbPlot(self.data, loc=8, scale=3)
        self.line = "45"
        super().setup_method()

    def test_loc_set(self, close_figures):
        assert self.prbplt.loc == 8

    def test_scale_set(self, close_figures):
        assert self.prbplt.scale == 3

    def test_loc_set_in_dist(self, close_figures):
        assert self.prbplt.dist.mean() == 8.0

    def test_scale_set_in_dist(self, close_figures):
        assert self.prbplt.dist.var() == 9.0


# (dist, distargs, loc, scale) of the non-frozen distributions
DIST_CASES = [
    pytest.param(stats.norm, (), 0, 1, id="norm"),
    pytest.param(stats.norm, (), 8, 3, id="norm-loc-scale"),
    pytest.param(stats.t, (4,), 0, 1, id="t"),
    pytest.param(stats.t, (4,), 3, 10, id="t-loc-scale"),
    pytest.param(stats.gamma, (2.5,), 1.0, 2.0, id="gamma-loc-scale"),
]


class TestProbPlotAttributes:
    @pytest.fixture
    def data(self):
        rng = np.random.default_rng(20261206)
        return rng.normal(loc=8.25, scale=3.25, size=37)

    @pytest.mark.parametrize("a", [0, 0.375, 0.5])
    def test_theoretical_percentiles(self, data, a):
        # (i - a) / (nobs + 1 - 2 * a) for i = 1, ..., nobs
        nobs = data.shape[0]
        expected = (np.arange(1, nobs + 1) - a) / (nobs + 1 - 2 * a)
        pp = ProbPlot(data, a=a)
        assert_allclose(pp.theoretical_percentiles, expected, rtol=1e-12)
        assert_allclose(pp.theoretical_quantiles, stats.norm.ppf(expected), rtol=1e-12)

    @pytest.mark.parametrize("dist, distargs, loc, scale", DIST_CASES)
    @pytest.mark.parametrize("frozen", [False, True])
    def test_theoretical_quantiles(self, data, dist, distargs, loc, scale, frozen):
        expected = dist.ppf(
            np.arange(1.0, data.shape[0] + 1) / (data.shape[0] + 1),
            *distargs,
            loc=loc,
            scale=scale,
        )
        if frozen:
            pp = ProbPlot(data, dist=dist(*distargs, loc=loc, scale=scale))
        else:
            pp = ProbPlot(data, dist=dist, distargs=distargs, loc=loc, scale=scale)
        assert_allclose(pp.theoretical_quantiles, expected, rtol=1e-12)

    def test_sorted_data(self, data):
        pp = ProbPlot(data)
        assert_equal(pp.sorted_data, np.sort(data))
        # the input is not modified
        assert not np.all(np.diff(data) >= 0)

    def test_sample_quantiles(self, data):
        # the quantiles of the data are the sorted data unless fit is True,
        # then the data are standardized by the fitted location and scale
        pp = ProbPlot(data, loc=2, scale=5)
        assert_equal(pp.sample_quantiles, np.sort(data))
        pp = ProbPlot(data, fit=True)
        # the normal fit is the mean and the standard deviation (ddof=0)
        assert_allclose(pp.loc, data.mean(), rtol=1e-12)
        assert_allclose(pp.scale, data.std(), rtol=1e-12)
        expected = (np.sort(data) - data.mean()) / data.std()
        assert_allclose(pp.sample_quantiles, expected, rtol=1e-12)
        # standardized theoretical quantiles are those of the standard normal
        nobs = data.shape[0]
        expected_q = stats.norm.ppf(np.arange(1.0, nobs + 1) / (nobs + 1))
        assert_allclose(pp.theoretical_quantiles, expected_q, rtol=1e-12)

    def test_sample_percentiles_default(self, data):
        pp = ProbPlot(data)
        assert_allclose(pp.sample_percentiles, stats.norm.cdf(np.sort(data)))

    def test_sample_percentiles_distargs(self, data):
        pp = ProbPlot(data, dist=stats.t, distargs=(4,))
        assert_allclose(pp.sample_percentiles, stats.t.cdf(np.sort(data), 4))

    def test_sample_percentiles_frozen(self, data):
        pp = ProbPlot(data, dist=stats.t(4, loc=8, scale=3))
        expected = stats.t.cdf((np.sort(data) - 8) / 3, 4)
        assert_allclose(pp.sample_percentiles, expected, rtol=1e-12)

    @pytest.mark.parametrize("dist", [stats.norm, stats.t])
    def test_sample_percentiles_fit(self, data, dist):
        pp = ProbPlot(data, dist=dist, fit=True)
        params = dist.fit(data)
        assert_allclose(pp.fit_params, params, rtol=1e-12)
        expected = dist.cdf((np.sort(data) - params[-2]) / params[-1], *params[:-2])
        assert_allclose(pp.sample_percentiles, expected, rtol=1e-12)

    def test_missing_distargs(self, data):
        pp = ProbPlot(data, dist=stats.t)
        with pytest.raises(TypeError, match="t requires more parameters"):
            _ = pp.theoretical_quantiles

    def test_ppf_failure(self, data):
        class FailingPPF(stats.rv_continuous):
            def _ppf(self, q):
                raise ValueError("not available")

        pp = ProbPlot(data, dist=FailingPPF(name="failing"))
        with pytest.raises(ValueError, match="failed to compute the ppf of failing"):
            _ = pp.theoretical_quantiles


class TestTopLevel:
    def setup_method(self):
        rs = np.random.RandomState(5885739)
        self.data = sm.datasets.longley.load()
        self.data.exog = sm.add_constant(self.data.exog, prepend=False)
        self.mod_fit = sm.OLS(self.data.endog, self.data.exog).fit()
        self.res = self.mod_fit.resid
        self.prbplt = ProbPlot(self.mod_fit.resid, dist=stats.t, distargs=(4,))
        self.other_array = rs.normal(size=self.prbplt.data.shape)
        self.other_prbplot = ProbPlot(self.other_array)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_qqplot(self, close_figures):
        qqplot(self.res, line="r")

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_qqplot_pltkwargs(self, close_figures):
        qqplot(
            self.res,
            line="r",
            marker="d",
            markerfacecolor="cornflowerblue",
            markeredgecolor="white",
            alpha=0.5,
        )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_qqplot_2samples_prob_plot_objects(self, close_figures):
        # also tests all valuesg for line
        for line in ["r", "q", "45", "s"]:
            # test with `ProbPlot` instances
            qqplot_2samples(self.prbplt, self.other_prbplot, line=line)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_qqplot_2samples_arrays(self, close_figures):
        # also tests all values for line
        for line in ["r", "q", "45", "s"]:
            # test with arrays
            qqplot_2samples(self.res, self.other_array, line=line)


def as_data_input(x, kind):
    import pandas as pd

    if kind == "list":
        return list(x)
    elif kind == "series":
        return pd.Series(x)
    elif kind == "column-array":
        return x[:, None]
    return pd.DataFrame(x)


DATA_KINDS = ["list", "series", "column-array", "column-frame"]


@pytest.mark.parametrize("kind", DATA_KINDS)
def test_data_array_like(kind):
    # data is array_like with 1 dimension: a list, a Series, or a column
    rng = np.random.default_rng(2105)
    x = rng.normal(loc=5.0, scale=2.0, size=30)
    pp = ProbPlot(as_data_input(x, kind))
    assert pp.nobs == 30
    assert_equal(pp.sorted_data, np.sort(x))
    assert_equal(pp.sample_quantiles, np.sort(x))
    nobs = x.shape[0]
    assert_allclose(
        pp.theoretical_quantiles,
        stats.norm.ppf(np.arange(1, nobs + 1) / (nobs + 1)),
        rtol=1e-12,
    )
    assert_allclose(pp.sample_percentiles, stats.norm.cdf(np.sort(x)), rtol=1e-12)
    pp_fit = ProbPlot(as_data_input(x, kind), fit=True)
    assert_allclose(pp_fit.loc, x.mean(), rtol=1e-12)
    assert_allclose(pp_fit.scale, x.std(), rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("kind", ["list", "column-frame"])
def test_qqplot_data_array_like(close_figures, kind):
    rng = np.random.default_rng(2106)
    x = rng.normal(size=25)
    fig = qqplot(as_data_input(x, kind))
    xd, yd = fig.axes[0].lines[0].get_xydata().T
    assert_allclose(yd, np.sort(x), rtol=1e-12)
    assert_allclose(xd, stats.norm.ppf(np.arange(1, 26) / 26), rtol=1e-12)
    fig = qqplot_2samples(as_data_input(x, kind), as_data_input(x[::-1], kind))
    xd, yd = fig.axes[0].lines[0].get_xydata().T
    assert_allclose(xd, np.sort(x), rtol=1e-12)
    assert_allclose(yd, np.sort(x), rtol=1e-12)


def test_data_ndim():
    with pytest.raises(ValueError, match="data is required to have ndim 1"):
        ProbPlot(np.arange(10.0).reshape(5, 2))


def _data_with_nan():
    rng = np.random.default_rng(12267)
    x = rng.normal(loc=5.0, scale=2.0, size=40)
    x_nan = x.copy()
    x_nan[[3, 17, 28]] = np.nan
    return x_nan, np.delete(x, [3, 17, 28])


@pytest.mark.parametrize("fit", [False, True])
def test_data_nan_ignored(fit):
    # NaN values are ignored: the result is that of the other values
    x_nan, x = _data_with_nan()
    pp_nan = ProbPlot(x_nan, fit=fit)
    pp = ProbPlot(x, fit=fit)
    assert pp_nan.nobs == pp.nobs == 37
    assert_allclose(pp_nan.fit_params, pp.fit_params, rtol=1e-12)
    for attr in [
        "sorted_data",
        "theoretical_percentiles",
        "theoretical_quantiles",
        "sample_quantiles",
        "sample_percentiles",
    ]:
        assert_allclose(getattr(pp_nan, attr), getattr(pp, attr), rtol=1e-12)


def test_data_na_ignored(nullable_dtype):
    # pd.NA is ignored as NaN is
    import pandas as pd

    x = pd.Series([3.0, 1.0, np.nan, 4.0, 1.0, 5.0, np.nan, 9.0, 2.0, 6.0])
    pp_na = ProbPlot(x.astype(nullable_dtype))
    pp = ProbPlot(x.dropna().to_numpy())
    assert pp_na.nobs == pp.nobs == 8
    assert_allclose(pp_na.sample_quantiles, pp.sample_quantiles, rtol=1e-12)
    assert_allclose(pp_na.theoretical_quantiles, pp.theoretical_quantiles, rtol=1e-12)


METHOD_LINES = [
    (method, line)
    for method in ("qqplot", "probplot", "ppplot")
    for line in (None, "45", "s", "r", "q")
    # "s" and "q" are deprecated in ppplot
    if not (method == "ppplot" and line in ("s", "q"))
]


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("fit", [False, True])
@pytest.mark.parametrize("method, line", METHOD_LINES)
def test_plot_data_nan_ignored(close_figures, method, line, fit):
    # the points and every reference line are those of the data without NaN
    x_nan, x = _data_with_nan()
    if method == "qqplot":
        figs = [qqplot(data, line=line, fit=fit) for data in (x_nan, x)]
    else:
        figs = [
            getattr(ProbPlot(data, fit=fit), method)(line=line) for data in (x_nan, x)
        ]
    lines_nan, lines = (fig.axes[0].lines for fig in figs)
    assert len(lines_nan) == len(lines) == (1 if line is None else 2)
    assert lines_nan[0].get_xydata().shape == (37, 2)
    for line_nan, line_ in zip(lines_nan, lines, strict=True):
        assert_allclose(line_nan.get_xydata(), line_.get_xydata(), rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_qqplot_2samples_nan_ignored(close_figures):
    # the sample sizes and quantiles are those of the data without NaN
    x_nan, x = _data_with_nan()
    y = np.random.default_rng(12268).standard_t(5, size=50)
    y_nan = y.copy()
    y_nan[[0, 9]] = np.nan
    fig_nan = qqplot_2samples(x_nan, y_nan, line="r")
    fig = qqplot_2samples(x, np.delete(y, [0, 9]), line="r")
    lines_nan, lines = fig_nan.axes[0].lines, fig.axes[0].lines
    assert lines_nan[0].get_xydata().shape == (37, 2)
    for line_nan, line_ in zip(lines_nan, lines, strict=True):
        assert_allclose(line_nan.get_xydata(), line_.get_xydata(), rtol=1e-12)


def test_invalid_dist_config(close_figures):
    # GH 4226
    data = sm.datasets.longley.load()
    data.exog = sm.add_constant(data.exog, prepend=False)
    mod_fit = sm.OLS(data.endog, data.exog).fit()
    with pytest.raises(TypeError, match=r"dist\(0, 1, 4, loc=0, scale=1\)"):
        ProbPlot(mod_fit.resid, stats.t, distargs=(0, 1, 4))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_qqplot_unequal(close_figures):
    rs = np.random.RandomState(0)
    data1 = rs.standard_normal(100)
    data2 = rs.standard_normal(200)
    fig1 = qqplot_2samples(data1, data2)
    fig2 = qqplot_2samples(data2, data1)
    x1, y1 = fig1.get_axes()[0].get_children()[0].get_data()
    x2, y2 = fig2.get_axes()[0].get_children()[0].get_data()
    np.testing.assert_allclose(x1, x2)
    np.testing.assert_allclose(y1, y2)
    numobj1 = len(fig1.get_axes()[0].get_children())
    numobj2 = len(fig2.get_axes()[0].get_children())
    assert numobj1 == numobj2


def reference_line(line, x, y):
    """Reference line of a Q-Q plot computed from its definition"""
    if line == "r":
        slope, intercept = np.polyfit(x, y, 1)
        return intercept + slope * x
    if line == "s":
        return np.mean(y) + np.std(y) * x
    assert line == "q"
    q25, q75 = np.percentile(y, [25, 75])
    t25, t75 = stats.norm.ppf([0.25, 0.75])
    return q25 + (q75 - q25) * (x - t25) / (t75 - t25)


def line_xy(line2d):
    x, y = line2d.get_xydata().T
    return x, y


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
class TestProbPlotDrawn:
    @pytest.fixture
    def data(self):
        rng = np.random.default_rng(20261207)
        return rng.normal(loc=8.25, scale=3.25, size=40)

    @pytest.fixture
    def other(self):
        rng = np.random.default_rng(20261208)
        return rng.standard_t(5, size=40)

    @pytest.mark.parametrize("fit", [False, True])
    @pytest.mark.parametrize("a", [0, 0.5])
    @pytest.mark.parametrize("use_function", [False, True])
    def test_qqplot_points(self, close_figures, data, fit, a, use_function):
        nobs = data.shape[0]
        if use_function:
            fig = qqplot(data, fit=fit, a=a)
        else:
            fig = ProbPlot(data, fit=fit, a=a).qqplot()
        ax = fig.axes[0]
        x, y = line_xy(ax.lines[0])
        p = (np.arange(1, nobs + 1) - a) / (nobs + 1 - 2 * a)
        assert_allclose(x, stats.norm.ppf(p), rtol=1e-12)
        expected = np.sort(data)
        if fit:
            expected = (expected - data.mean()) / data.std()
        assert_allclose(y, expected, rtol=1e-12)
        assert ax.get_xlabel() == "Theoretical Quantiles"
        assert ax.get_ylabel() == "Sample Quantiles"
        assert len(ax.lines) == 1

    @pytest.mark.parametrize("fit", [False, True])
    def test_ppplot_points(self, close_figures, data, fit):
        nobs = data.shape[0]
        fig = ProbPlot(data, fit=fit).ppplot()
        ax = fig.axes[0]
        x, y = line_xy(ax.lines[0])
        assert_allclose(x, np.arange(1, nobs + 1) / (nobs + 1), rtol=1e-12)
        z = np.sort(data)
        if fit:
            z = (z - data.mean()) / data.std()
        assert_allclose(y, stats.norm.cdf(z), rtol=1e-12)
        assert ax.get_xlabel() == "Theoretical Probabilities"
        assert ax.get_ylabel() == "Sample Probabilities"
        assert tuple(ax.get_xlim()) == (0.0, 1.0)
        assert tuple(ax.get_ylim()) == (0.0, 1.0)

    @pytest.mark.parametrize("line", ["r", "s", "q"])
    @pytest.mark.parametrize("method", ["qqplot", "probplot"])
    def test_reference_line(self, close_figures, data, line, method):
        fig = getattr(ProbPlot(data), method)(line=line)
        ax = fig.axes[0]
        assert len(ax.lines) == 2
        x, y = line_xy(ax.lines[0])
        xl, yl = line_xy(ax.lines[1])
        assert_allclose(xl, x, rtol=1e-12)
        assert_allclose(yl, reference_line(line, x, y), rtol=1e-8)

    @pytest.mark.parametrize("line", ["r", "45"])
    def test_ppplot_reference_line(self, close_figures, data, line):
        fig = ProbPlot(data, fit=True).ppplot(line=line)
        ax = fig.axes[0]
        x, y = line_xy(ax.lines[0])
        xl, yl = line_xy(ax.lines[1])
        if line == "r":
            assert_allclose(xl, x, rtol=1e-12)
            assert_allclose(yl, reference_line(line, x, y), rtol=1e-8)
        else:
            assert_allclose(xl, yl, rtol=1e-12)

    @pytest.mark.parametrize("method", ["qqplot", "probplot"])
    def test_45_line(self, close_figures, data, method):
        import matplotlib.pyplot as plt

        fig = getattr(ProbPlot(data), method)(line="45")
        ax = fig.axes[0]
        x, y = line_xy(ax.lines[0])
        xl, yl = line_xy(ax.lines[1])
        # the line spans the common range of the axis limits that autoscale
        # sets from the data, a margin of 2% on x and the default on y
        xmargin, ymargin = 0.02, plt.rcParams["axes.ymargin"]
        lo = min(x.min() - xmargin * np.ptp(x), y.min() - ymargin * np.ptp(y))
        hi = max(x.max() + xmargin * np.ptp(x), y.max() + ymargin * np.ptp(y))
        assert_allclose(xl, [lo, hi], rtol=1e-10)
        assert_allclose(yl, [lo, hi], rtol=1e-10)
        assert_allclose(ax.get_ylim(), [lo, hi], rtol=1e-10)
        if method == "qqplot":
            # probplot sets the x limits to those of the labelled quantiles
            assert_allclose(ax.get_xlim(), [lo, hi], rtol=1e-10)

    @pytest.mark.parametrize("method", ["qqplot", "ppplot", "probplot"])
    @pytest.mark.parametrize("line", ["junk", "R"])
    def test_unknown_line(self, close_figures, data, method, line):
        with pytest.raises(ValueError, match="line must be one of"):
            getattr(ProbPlot(data), method)(line=line)

    @pytest.mark.parametrize("line", [45, True, b"r"])
    def test_line_not_a_string(self, close_figures, data, line):
        with pytest.raises(TypeError, match="line must be a string"):
            ProbPlot(data).qqplot(line=line)

    @pytest.mark.parametrize("line", [None, False, ""])
    def test_falsy_line_draws_no_line(self, close_figures, data, line):
        fig = ProbPlot(data).qqplot(line=line)
        assert len(fig.axes[0].lines) == 1

    @pytest.mark.parametrize("other_is_probplot", [False, True])
    def test_ppplot_other(self, close_figures, data, other, other_is_probplot):
        pp_other = ProbPlot(other) if other_is_probplot else other
        fig = ProbPlot(data).ppplot(other=pp_other)
        ax = fig.axes[0]
        x, y = line_xy(ax.lines[0])
        nobs = data.shape[0]
        assert_allclose(x, np.arange(1, nobs + 1) / (nobs + 1), rtol=1e-12)
        # empirical cdf of the other sample at the sorted data
        expected = (other[None, :] <= np.sort(data)[:, None]).mean(axis=1)
        assert_allclose(y, expected, rtol=1e-12)
        assert ax.get_xlabel() == "Probabilities of 2nd Sample"
        assert ax.get_ylabel() == "Probabilities of 1st Sample"

    def test_ppplot_other_different_size(self, close_figures, data, other):
        fig = ProbPlot(data).ppplot(other=other[:25])
        x, y = line_xy(fig.axes[0].lines[0])
        nobs = data.shape[0]
        assert_allclose(x, np.arange(1, nobs + 1) / (nobs + 1), rtol=1e-12)
        expected = (other[None, :25] <= np.sort(data)[:, None]).mean(axis=1)
        assert_allclose(y, expected, rtol=1e-12)

    @pytest.mark.parametrize(
        "labels, expected",
        [
            ({}, ("Probabilities of 2nd Sample", "Probabilities of 1st Sample")),
            ({"xlabel": "X"}, ("X", "Probabilities of 1st Sample")),
            ({"ylabel": "Y"}, ("Probabilities of 2nd Sample", "Y")),
            ({"xlabel": "X", "ylabel": "Y"}, ("X", "Y")),
        ],
    )
    def test_ppplot_other_labels(self, close_figures, data, other, labels, expected):
        fig = ProbPlot(data).ppplot(other=other, **labels)
        ax = fig.axes[0]
        assert (ax.get_xlabel(), ax.get_ylabel()) == expected

    @pytest.mark.parametrize("a", [0, 0.5])
    @pytest.mark.parametrize("nother", [40, 90])
    def test_qqplot_other(self, close_figures, data, a, nother):
        rng = np.random.default_rng(20261209)
        other = rng.standard_t(5, size=nother)
        nobs = data.shape[0]
        fig = ProbPlot(data, a=a).qqplot(other=other)
        ax = fig.axes[0]
        x, y = line_xy(ax.lines[0])
        assert_allclose(y, np.sort(data), rtol=1e-12)
        if nother == nobs:
            expected = np.sort(other)
        else:
            # quantiles of the larger sample at the plotting positions of the
            # smaller one, interpolated linearly between order statistics at
            # position nother * p + 0.4 + 0.2 * p (alpha = beta = 0.4)
            p = (np.arange(1, nobs + 1) - a) / (nobs + 1 - 2 * a)
            pos = nother * p + 0.4 + 0.2 * p
            expected = np.interp(pos, np.arange(1, nother + 1), np.sort(other))
        assert_allclose(x, expected, rtol=1e-10)
        assert ax.get_xlabel() == "Quantiles of 2nd Sample"
        assert ax.get_ylabel() == "Quantiles of 1st Sample"

    @pytest.mark.parametrize(
        "labels, swap, expected",
        [
            ({}, False, ("Quantiles of 2nd Sample", "Quantiles of 1st Sample")),
            ({}, True, ("Quantiles of 1st Sample", "Quantiles of 2nd Sample")),
            ({"xlabel": "X"}, False, ("X", "Quantiles of 1st Sample")),
            ({"ylabel": "Y"}, False, ("Quantiles of 2nd Sample", "Y")),
            ({"xlabel": "X", "ylabel": "Y"}, True, ("Y", "X")),
        ],
    )
    def test_qqplot_other_labels(
        self, close_figures, data, other, labels, swap, expected
    ):
        fig = ProbPlot(data).qqplot(other=ProbPlot(other), swap=swap, **labels)
        ax = fig.axes[0]
        assert (ax.get_xlabel(), ax.get_ylabel()) == expected

    @pytest.mark.parametrize("exceed", [False, True])
    @pytest.mark.parametrize(
        "labels, xlabel, ylabel",
        [
            ({}, None, "Sample Quantiles"),
            ({"xlabel": "X"}, "X", "Sample Quantiles"),
            ({"ylabel": "Y"}, None, "Y"),
        ],
    )
    def test_probplot_labels(self, close_figures, data, exceed, labels, xlabel, ylabel):
        fig = ProbPlot(data).probplot(exceed=exceed, **labels)
        ax = fig.axes[0]
        if xlabel is None:
            xlabel = (
                "Probability of Exceedance (%)"
                if exceed
                else "Non-exceedance Probability (%)"
            )
        assert ax.get_xlabel() == xlabel
        assert ax.get_ylabel() == ylabel

    @pytest.mark.parametrize("exceed", [False, True])
    def test_probplot_points(self, close_figures, data, exceed):
        nobs = data.shape[0]
        fig = ProbPlot(data).probplot(exceed=exceed)
        x, y = line_xy(fig.axes[0].lines[0])
        expected = stats.norm.ppf(np.arange(1, nobs + 1) / (nobs + 1))
        # the sample quantiles are not standardized, the theoretical
        # quantiles are reversed to show the probability of exceedance
        assert_allclose(x, expected[::-1] if exceed else expected, rtol=1e-12)
        assert_allclose(y, np.sort(data), rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("exceed", [False, True])
@pytest.mark.parametrize("nobs", [30, 49, 50, 499, 500])
def test_probplot_axis_ticks(close_figures, nobs, exceed):
    # The probabilities used to label the x axis depend on the number of
    # observations, the axis shows the quantiles at these probabilities
    probs = [1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 98, 99]
    if nobs >= 50:
        probs = [0.1, 0.2, 0.5] + probs + [99.5, 99.8, 99.9]
    if nobs >= 500:
        probs = [0.01, 0.02, 0.05] + probs + [99.95, 99.98, 99.99]
    probs = np.array(probs)
    rng = np.random.default_rng(20261210)
    fig = ProbPlot(rng.normal(size=nobs)).probplot(exceed=exceed)
    ax = fig.axes[0]
    fig.canvas.draw()
    expected_ticks = stats.norm.ppf(probs / 100)
    assert_allclose(ax.get_xticks(), expected_ticks, rtol=1e-12)
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert_allclose([float(lbl) for lbl in labels], probs, rtol=1e-12)
    assert_allclose(ax.get_xlim(), expected_ticks[[0, -1]], rtol=1e-12)
    for tick_label in ax.get_xticklabels():
        assert tick_label.get_rotation() == 45


class TestCheckDist:
    def test_good(self):
        gofplots._check_for(stats.norm, "ppf")
        gofplots._check_for(stats.norm, "cdf")

    def test_bad(self):
        with pytest.raises(AttributeError):
            gofplots._check_for("junk", "ppf")
        with pytest.raises(AttributeError):
            gofplots._check_for("junk", "cdf")


class TestDoPlot:
    def setup_method(self):
        try:
            import matplotlib.pyplot as plt

            self.fig, self.ax = plt.subplots()
        except ImportError:
            pass

        self.x = [0.2, 0.6, 2.0, 4.5, 10.0, 50.0, 83.0, 99.1, 99.7]
        self.y = [1.2, 1.4, 1.7, 2.1, 3.2, 3.7, 4.5, 5.1, 6.3]
        self.full_options = {
            "marker": "s",
            "markerfacecolor": "cornflowerblue",
            "markeredgecolor": "firebrick",
            "markeredgewidth": 1.25,
            "linestyle": "--",
        }
        self.step_options = {"linestyle": "-", "where": "mid"}

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_baseline(self, close_figures):
        plt = _import_mpl()
        fig, ax = gofplots._do_plot(self.x, self.y)
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        assert self.fig is not fig
        assert self.ax is not ax

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_with_ax(self, close_figures):
        plt = _import_mpl()
        fig, ax = gofplots._do_plot(self.x, self.y, ax=self.ax)
        assert isinstance(fig, plt.Figure)
        assert isinstance(ax, plt.Axes)
        assert self.fig is fig
        assert self.ax is ax

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_plot_full_options(self, close_figures):
        gofplots._do_plot(
            self.x,
            self.y,
            ax=self.ax,
            step=False,
            **self.full_options,
        )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_step_baseline(self, close_figures):
        gofplots._do_plot(
            self.x,
            self.y,
            ax=self.ax,
            step=True,
            **self.step_options,
        )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_step_full_options(self, close_figures):
        gofplots._do_plot(
            self.x,
            self.y,
            ax=self.ax,
            step=True,
            **self.full_options,
        )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_plot_qq_line(self, close_figures):
        gofplots._do_plot(self.x, self.y, ax=self.ax, line="r")

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_step_qq_line(self, close_figures):
        gofplots._do_plot(self.x, self.y, ax=self.ax, step=True, line="r")


class TestQQLine:
    def setup_method(self):
        rs = np.random.RandomState(0)
        self.x = np.sort(rs.normal(loc=2.9, scale=1.2, size=37))
        self.y = np.sort(rs.normal(loc=3.0, scale=1.1, size=37))
        try:
            import matplotlib.pyplot as plt

            self.fig, self.ax = plt.subplots()
            self.ax.plot(self.x, self.y, "ko")
        except ImportError:
            pass

        self.lineoptions = {
            "linewidth": 2,
            "dashes": (10, 1, 3, 4),
            "color": "green",
        }
        self.fmt = "bo-"

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_badline(self, close_figures):
        with pytest.raises(ValueError):
            qqline(self.ax, "junk")

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_badline_with_x_y(self, close_figures):
        # Previously, an unrecognized `line` with valid x/y silently did
        # nothing instead of raising (test_badline above only happened to
        # raise because x and y were both left as None).
        with pytest.raises(ValueError, match="line"):
            qqline(self.ax, "junk", x=self.x, y=self.y)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_non45_no_x(self, close_figures):
        with pytest.raises(ValueError):
            qqline(self.ax, "s", y=self.y)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_non45_no_y(self, close_figures):
        with pytest.raises(ValueError):
            qqline(self.ax, "s", x=self.x)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_non45_no_x_no_y(self, close_figures):
        with pytest.raises(ValueError):
            qqline(self.ax, "s")

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_45(self, close_figures):
        nchildren = len(self.ax.get_children())
        qqline(self.ax, "45")
        assert len(self.ax.get_children()) > nchildren

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_45_fmt(self, close_figures):
        qqline(self.ax, "45", fmt=self.fmt)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_45_fmt_lineoptions(self, close_figures):
        qqline(self.ax, "45", fmt=self.fmt, **self.lineoptions)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize("line", ["45", "r"])
    @pytest.mark.parametrize(
        "fmt, color, linestyle, marker",
        [
            ("k-", "k", "-", "None"),
            ("k--", "k", "--", "None"),
            ("r-.", "r", "-.", "None"),
            ("g:", "g", ":", "None"),
            ("b--o", "b", "--", "o"),
            ("m-.s", "m", "-.", "s"),
        ],
    )
    def test_fmt_linestyle(self, close_figures, line, fmt, color, linestyle, marker):
        from matplotlib.colors import to_rgba

        qqline(self.ax, line, x=self.x, y=self.y, fmt=fmt)
        drawn = self.ax.lines[1]
        assert drawn.get_linestyle() == linestyle
        assert drawn.get_marker() == marker
        assert to_rgba(drawn.get_color()) == to_rgba(color)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_r(self, close_figures):
        nchildren = len(self.ax.get_children())
        qqline(self.ax, "r", x=self.x, y=self.y)
        assert len(self.ax.get_children()) > nchildren

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_r_fmt(self, close_figures):
        qqline(self.ax, "r", x=self.x, y=self.y, fmt=self.fmt)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_r_fmt_lineoptions(self, close_figures):
        qqline(self.ax, "r", x=self.x, y=self.y, fmt=self.fmt, **self.lineoptions)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_s(self, close_figures):
        nchildren = len(self.ax.get_children())
        qqline(self.ax, "s", x=self.x, y=self.y)
        assert len(self.ax.get_children()) > nchildren

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_s_fmt(self, close_figures):
        qqline(self.ax, "s", x=self.x, y=self.y, fmt=self.fmt)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_s_fmt_lineoptions(self, close_figures):
        qqline(self.ax, "s", x=self.x, y=self.y, fmt=self.fmt, **self.lineoptions)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_q(self, close_figures):
        nchildren = len(self.ax.get_children())
        qqline(self.ax, "q", dist=stats.norm, x=self.x, y=self.y)
        assert len(self.ax.get_children()) > nchildren

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_q_fmt(self, close_figures):
        qqline(self.ax, "q", dist=stats.norm, x=self.x, y=self.y, fmt=self.fmt)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_q_fmt_lineoptions(self, close_figures):
        qqline(
            self.ax,
            "q",
            dist=stats.norm,
            x=self.x,
            y=self.y,
            fmt=self.fmt,
            **self.lineoptions,
        )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize("line", ["r", "s", "q"])
    def test_line_data(self, close_figures, line):
        qqline(self.ax, line, x=self.x, y=self.y, dist=stats.norm)
        assert len(self.ax.lines) == 2
        xl, yl = line_xy(self.ax.lines[1])
        assert_allclose(xl, self.x, rtol=1e-12)
        assert_allclose(yl, reference_line(line, self.x, self.y), rtol=1e-8)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_q_dist_scale(self, close_figures):
        # the quartiles of the reference distribution are used
        dist = stats.t(4, loc=1.0, scale=2.0)
        qqline(self.ax, "q", dist=dist, x=self.x, y=self.y)
        xl, yl = line_xy(self.ax.lines[1])
        q25, q75 = np.percentile(self.y, [25, 75])
        t25, t75 = stats.t.ppf([0.25, 0.75], 4, loc=1.0, scale=2.0)
        expected = q25 + (q75 - q25) * (self.x - t25) / (t75 - t25)
        assert_allclose(yl, expected, rtol=1e-8)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_45_data(self, close_figures):
        # the line spans the common range of the current axis limits and the
        # limits of both axes are set to it
        self.ax.set_xlim(0.5, 10.0)
        self.ax.set_ylim(-2.0, 5.0)
        qqline(self.ax, "45")
        xl, yl = line_xy(self.ax.lines[1])
        assert_allclose(xl, [-2.0, 10.0], rtol=1e-12)
        assert_allclose(yl, [-2.0, 10.0], rtol=1e-12)
        assert_allclose(self.ax.get_xlim(), [-2.0, 10.0], rtol=1e-12)
        assert_allclose(self.ax.get_ylim(), [-2.0, 10.0], rtol=1e-12)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize(
        "fmt, color, linestyle, marker",
        [
            ("k", "k", "-", "None"),
            ("r-", "r", "-", "None"),
            ("g:", "g", ":", "None"),
            ("ro", "r", "-", "o"),
            ("bs:", "b", ":", "s"),
            ("-", None, "-", "None"),
            (":", None, ":", "None"),
            ("x", None, "-", "x"),
        ],
    )
    def test_fmt(self, close_figures, fmt, color, linestyle, marker):
        from matplotlib.colors import to_rgba

        qqline(self.ax, "r", x=self.x, y=self.y, fmt=fmt)
        line = self.ax.lines[1]
        assert line.get_linestyle() == linestyle
        assert line.get_marker() == marker
        if color is not None:
            assert to_rgba(line.get_color()) == to_rgba(color)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_fmt_overridden_by_lineoptions(self, close_figures):
        from matplotlib.colors import to_rgba

        qqline(
            self.ax,
            "r",
            x=self.x,
            y=self.y,
            fmt="b:",
            linestyle="--",
            marker="^",
            color="green",
        )
        line = self.ax.lines[1]
        assert line.get_linestyle() == "--"
        assert line.get_marker() == "^"
        assert to_rgba(line.get_color()) == to_rgba("green")


class TestPlottingPosition:
    def setup_method(self):
        self.N = 13
        self.data = np.arange(self.N)

    def do_test(self, alpha, beta):
        smpp = gofplots.plotting_pos(self.N, a=alpha, b=beta)
        # Code below replaces the call to the deprecated plotting_positions function
        # stats.mstats.plotting_positions(self.data, alpha=alpha, beta=beta)
        n = len(self.data)
        i = np.arange(1, n + 1)
        sppp = (i - alpha) / (n + 1 - alpha - beta)
        nptest.assert_array_almost_equal(smpp, sppp, decimal=5)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_weibull(self, close_figures):
        self.do_test(0, 0)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_lininterp(self, close_figures):
        self.do_test(0, 1)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_piecewise(self, close_figures):
        self.do_test(0.5, 0.5)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_approx_med_unbiased(self, close_figures):
        self.do_test(1.0 / 3.0, 1.0 / 3.0)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_cunnane(self, close_figures):
        self.do_test(0.4, 0.4)

    def test_known_values(self):
        # Weibull, i / (n + 1)
        assert_allclose(gofplots.plotting_pos(4), [0.2, 0.4, 0.6, 0.8], rtol=1e-12)
        # Hazen, (i - 0.5) / n
        assert_allclose(
            gofplots.plotting_pos(4, 0.5), [0.125, 0.375, 0.625, 0.875], rtol=1e-12
        )
        # Blom, (i - 3/8) / (n + 1/4)
        expected = np.array([0.625, 1.625, 2.625]) / 3.25
        assert_allclose(gofplots.plotting_pos(3, 0.375), expected, rtol=1e-12)

    def test_b_defaults_to_a(self):
        assert_allclose(
            gofplots.plotting_pos(7, a=0.3), gofplots.plotting_pos(7, 0.3, 0.3)
        )
        # a != b: (i - a) / (n + 1 - a - b)
        expected = (np.arange(1, 6) - 0.25) / (5 + 1 - 0.25 - 0.75)
        assert_allclose(gofplots.plotting_pos(5, 0.25, 0.75), expected, rtol=1e-12)


def test_param_unpacking():
    expected = np.array([2.0, 3, 0, 1])
    pp = ProbPlot(np.empty(100), dist=stats.beta(2, 3))
    assert_equal(pp.fit_params, expected)
    pp = ProbPlot(np.empty(100), stats.beta(2, b=3))
    assert_equal(pp.fit_params, expected)
    pp = ProbPlot(np.empty(100), stats.beta(a=2, b=3))
    assert_equal(pp.fit_params, expected)

    expected = np.array([2.0, 3, 4, 1])
    pp = ProbPlot(np.empty(100), stats.beta(2, 3, 4))
    assert_equal(pp.fit_params, expected)
    pp = ProbPlot(np.empty(100), stats.beta(a=2, b=3, loc=4))
    assert_equal(pp.fit_params, expected)

    expected = np.array([2.0, 3, 4, 5])
    pp = ProbPlot(np.empty(100), stats.beta(2, 3, 4, 5))
    assert_equal(pp.fit_params, expected)
    pp = ProbPlot(np.empty(100), stats.beta(2, 3, 4, scale=5))
    assert_equal(pp.fit_params, expected)
    pp = ProbPlot(np.empty(100), stats.beta(2, 3, loc=4, scale=5))
    assert_equal(pp.fit_params, expected)
    pp = ProbPlot(np.empty(100), stats.beta(2, b=3, loc=4, scale=5))
    assert_equal(pp.fit_params, expected)
    pp = ProbPlot(np.empty(100), stats.beta(a=2, b=3, loc=4, scale=5))
    assert_equal(pp.fit_params, expected)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("dist, distargs", [(stats.norm, ()), (stats.t, (4,))])
@pytest.mark.parametrize("loc, scale", [(8, 3), (8, 1), (0, 3)])
def test_ppplot_loc_scale(close_figures, dist, distargs, loc, scale):
    # The sample percentiles are the cdf of the distribution with the given
    # loc and scale at the data
    rng = np.random.default_rng(8210)
    data = rng.normal(loc=8.25, scale=3.25, size=60)
    expected = dist.cdf((np.sort(data) - loc) / scale, *distargs)
    pp = ProbPlot(data, dist=dist, distargs=distargs, loc=loc, scale=scale)
    assert_allclose(pp.sample_percentiles, expected, rtol=1e-12)
    fig = pp.ppplot()
    x, y = fig.axes[0].lines[0].get_xydata().T
    assert_allclose(x, np.arange(1, 61) / 61, rtol=1e-12)
    assert_allclose(y, expected, rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("labels", [{}, {"xlabel": "X", "ylabel": "Y"}])
@pytest.mark.parametrize("x_size", [30, 50])
@pytest.mark.parametrize("y_size", [30, 50])
@pytest.mark.parametrize("line", [None, "45", "s", "r", "q"])
def test_correct_labels(close_figures, line, x_size, y_size, labels):
    rs = np.random.RandomState(9876554)
    x = rs.normal(loc=0, scale=0.1, size=x_size)
    y = rs.standard_t(3, size=y_size)
    pp_x = sm.ProbPlot(x)
    pp_y = sm.ProbPlot(y)
    fig = qqplot_2samples(pp_x, pp_y, line=line, **labels)
    ax = fig.get_axes()[0]
    x_label = ax.get_xlabel()
    y_label = ax.get_ylabel()
    if x_size < y_size:
        if not labels:
            assert "2nd" in x_label
            assert "1st" in y_label
        else:
            assert "X" in x_label
            assert "Y" in y_label
    elif not labels:
        assert "1st" in x_label
        assert "2nd" in y_label
    else:
        assert "X" in x_label
        assert "Y" in y_label


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_axis_order(close_figures):
    rs = np.random.RandomState(9876553)
    xx = rs.normal(10, 1, (100,))
    xy = rs.normal(1, 0.01, (100,))
    fig = qqplot_2samples(xx, xy, "x", "y")
    ax = fig.get_axes()[0]
    y_range = np.diff(ax.get_ylim())[0]
    x_range = np.diff(ax.get_xlim())[0]
    assert y_range < x_range

    xx_long = rs.normal(10, 1, (1000,))
    fig = qqplot_2samples(xx_long, xy, "x", "y")
    ax = fig.get_axes()[0]
    y_range = np.diff(ax.get_ylim())[0]
    x_range = np.diff(ax.get_xlim())[0]
    assert y_range < x_range

    xy_long = rs.normal(1, 0.01, (1000,))
    fig = qqplot_2samples(xx, xy_long, "x", "y")
    ax = fig.get_axes()[0]
    y_range = np.diff(ax.get_ylim())[0]
    x_range = np.diff(ax.get_xlim())[0]
    assert x_range < y_range


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_qqplot_2samples_labels():
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        pass
    rs = np.random.RandomState(973772)
    data1 = rs.normal(0, 1, 100)
    data2 = rs.normal(0, 1, 100)
    fig = qqplot_2samples(data1, data2, xlabel="Sample 1", ylabel="Sample 2")
    ax = fig.get_axes()[0]
    assert ax.get_xlabel() == "Sample 1"
    assert ax.get_ylabel() == "Sample 2"
    plt.close(ax.figure)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_qqplot_2samples_kwargs(close_figures):
    rs = np.random.RandomState(97377)
    data1 = rs.normal(0, 1, 100)
    data2 = rs.normal(0, 1, 100)
    fig_with_kwarg = qqplot_2samples(data1, data2, color="cyan")
    ax = fig_with_kwarg.get_axes()[0]
    scatter = ax.get_children()[0]
    assert scatter.get_color() == "cyan"
    fig_without_kwarg = qqplot_2samples(data1, data2)
    ax_default = fig_without_kwarg.get_axes()[0]
    scatter_default = ax_default.get_children()[0]
    assert scatter_default.get_color() != "cyan"
