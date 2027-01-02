from pathlib import Path
from types import SimpleNamespace
import warnings

import numpy as np
from numpy.testing import (
    assert_allclose,
    assert_array_equal,
    assert_array_less,
    assert_equal,
)
from pandas import DataFrame, Series, read_csv
import pytest
from scipy import stats

import statsmodels.api as sm
from statsmodels.graphics.regressionplots import (
    PartRegressPlotResult,
    abline_plot,
    add_ellipse,
    add_lowess,
    added_variable_resids,
    ceres_resids,
    influence_plot,
    partial_resids,
    plot_added_variable,
    plot_ccpr,
    plot_ccpr_grid,
    plot_ceres_residuals,
    plot_fit,
    plot_leverage_resid2,
    plot_partial_residuals,
    plot_partregress,
    plot_partregress_grid,
    plot_regress_exog,
)
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    SpecificationWarning,
)

try:
    from matplotlib.colors import to_rgba
    import matplotlib.pyplot as plt
except ImportError:
    pass

RESULTS_DIR = Path(__file__).parent / "results"


class TestPlot:

    @classmethod
    def setup_class(cls):
        nsample = 100
        sig = 0.5
        x1 = np.linspace(0, 20, nsample)
        rs = np.random.RandomState(98474361)
        x2 = 5 + 3 * rs.randn(nsample)
        x = np.c_[x1, x2, np.sin(0.5 * x1), (x2 - 5) ** 2, np.ones(nsample)]
        beta = [0.5, 0.5, 1, -0.04, 5.0]
        y_true = np.dot(x, beta)
        y = y_true + sig * rs.normal(size=nsample)
        exog0 = sm.add_constant(np.c_[x1, x2], prepend=False)

        cls.res = sm.OLS(y, exog0).fit()
        cls.res_true = sm.OLS(y, x).fit()

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_plot_fit(self, close_figures):
        res = self.res

        fig = plot_fit(res, 0, y_true=None)

        x0 = res.model.exog[:, 0]
        yf = res.fittedvalues
        y = res.model.endog

        px1, px2 = fig.axes[0].get_lines()[0].get_data()
        np.testing.assert_equal(x0, px1)
        np.testing.assert_equal(y, px2)

        px1, px2 = fig.axes[0].get_lines()[1].get_data()
        np.testing.assert_equal(x0, px1)
        np.testing.assert_equal(yf, px2)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_plot_oth(self, close_figures):
        # just test that they run
        res = self.res
        plot_fit(res, 0, y_true=None)
        plot_partregress_grid(res, exog_idx=[0, 1])
        # GH 5873
        plot_partregress_grid(self.res_true, grid=(2, 3))
        plot_regress_exog(res, exog_idx=0)
        plot_ccpr(res, exog_idx=0)
        plot_ccpr_grid(res, exog_idx=[0])
        fig = plot_ccpr_grid(res, exog_idx=[0, 1])
        for ax in fig.axes:
            add_lowess(ax)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_plot_influence(self, close_figures):
        infl = self.res.get_influence()
        fig = influence_plot(self.res)
        assert_equal(isinstance(fig, plt.Figure), True)
        # test that we have the correct criterion for sizes #3103
        try:
            sizes = fig.axes[0].get_children()[0]._sizes
            ex = sm.add_constant(infl.cooks_distance[0])
            ssr = sm.OLS(sizes, ex).fit().ssr
            assert_array_less(ssr, 1e-12)
        except AttributeError:
            import warnings

            warnings.warn(
                "test not compatible with matplotlib version",
                RuntimeWarning,
                stacklevel=2,
            )

        fig = influence_plot(self.res, criterion="DFFITS")
        assert_equal(isinstance(fig, plt.Figure), True)
        try:
            sizes = fig.axes[0].get_children()[0]._sizes
            ex = sm.add_constant(np.abs(infl.dffits[0]))
            ssr = sm.OLS(sizes, ex).fit().ssr
            assert_array_less(ssr, 1e-12)
        except AttributeError:
            pass

        with pytest.raises(ValueError):
            influence_plot(self.res, criterion="unknown")

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_plot_leverage_resid2(self, close_figures):
        fig = plot_leverage_resid2(self.res)
        assert_equal(isinstance(fig, plt.Figure), True)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_plot_influence_kwargs_deprecated(self, close_figures):
        # The additional keyword arguments are ignored: the plot is the same
        expected = influence_plot(self.res).axes[0].collections[0].get_offsets()
        with pytest.warns(FutureWarning, match="after statsmodels 0.18") as record:
            fig = influence_plot(self.res, color="r")
        assert record[0].filename == __file__
        offsets = fig.axes[0].collections[0].get_offsets()
        assert_allclose(offsets, expected, rtol=1e-12)
        with pytest.warns(FutureWarning, match="after statsmodels 0.18"):
            self.res.get_influence().plot_influence(color="r")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            influence_plot(self.res, alpha=0.1)


class TestPlotPandas(TestPlot):
    def setup_method(self):
        nsample = 100
        sig = 0.5
        x1 = np.linspace(0, 20, nsample)
        rs = np.random.RandomState(98474362)
        x2 = 5 + 3 * rs.randn(nsample)
        X = np.c_[x1, x2, np.sin(0.5 * x1), (x2 - 5) ** 2, np.ones(nsample)]
        beta = [0.5, 0.5, 1, -0.04, 5.0]
        y_true = np.dot(X, beta)
        y = y_true + sig * rs.normal(size=nsample)
        exog0 = sm.add_constant(np.c_[x1, x2], prepend=False)
        exog0 = DataFrame(exog0, columns=["const", "var1", "var2"])
        y = Series(y, name="outcome")
        res = sm.OLS(y, exog0).fit()
        self.res = res
        data = DataFrame(exog0, columns=["const", "var1", "var2"])
        data["y"] = y
        self.data = data


class TestPlotFormula(TestPlotPandas):

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_one_column_exog_partial_regression(self, close_figures):
        # With a single regressor and no constant nothing is partialled out:
        # the panel is the response against the regressor, with the least
        # squares line through the origin
        from statsmodels.formula.api import ols

        res = ols("y~var1-1", data=self.data).fit()
        x = self.data["var1"].to_numpy()
        y = self.data["y"].to_numpy()
        slope = (x @ y) / (x @ x)
        fig = plot_regress_exog(res, "var1")
        ax = fig.axes[2]
        assert_allclose(ax.lines[0].get_xydata(), np.column_stack([x, y]))
        line = ax.lines[1].get_xydata()
        assert_allclose(line[:, 1], slope * line[:, 0], rtol=1e-8)

        # the same through plot_partregress
        result = plot_partregress(
            y, x, np.empty((len(x), 0)), obs_labels=False, result_object=True
        )
        ax = result.fig.axes[0]
        assert_allclose(ax.lines[0].get_xydata(), np.column_stack([x, y]))
        line = ax.lines[1].get_xydata()
        assert_allclose(line[:, 1], slope * line[:, 0], rtol=1e-8)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_one_column_exog(self, close_figures):
        from statsmodels.formula.api import ols

        res = ols("y~var1-1", data=self.data).fit()
        plot_regress_exog(res, "var1")
        res = ols("y~var1", data=self.data).fit()
        plot_regress_exog(res, "var1")


def _ols_resid(y, exog):
    # residuals of a least squares fit, computed without statsmodels
    beta = np.linalg.lstsq(exog, y, rcond=None)[0]
    return y - exog @ beta


def _ols_hat_diag(exog):
    # diagonal of the projection on the column space of exog, from the left
    # singular vectors; also right when the columns are collinear
    u, s, _ = np.linalg.svd(exog, full_matrices=False)
    u = u[:, s > 1e-10 * s[0]]
    return (u**2).sum(1)


def _ols_prediction_interval(exog, y, alpha=0.05):
    # pointwise prediction interval of the fitted values, from the textbook
    # formula  fitted +- t * sqrt(s2 * (1 + h))
    nobs, k_vars = exog.shape
    beta = np.linalg.lstsq(exog, y, rcond=None)[0]
    fitted = exog @ beta
    resid = y - fitted
    s2 = resid @ resid / (nobs - k_vars)
    se = np.sqrt(s2 * (1 + _ols_hat_diag(exog)))
    crit = stats.t.ppf(1 - alpha / 2, nobs - k_vars)
    return fitted - crit * se, fitted + crit * se


@pytest.fixture(scope="module")
def reg_data():
    # A constant and three regressors; observation 0 has high leverage and
    # observation 1 a large residual, so that both get an annotation in the
    # influence plots.
    rng = np.random.default_rng(20261207)
    nobs = 40
    x = rng.standard_normal((nobs, 3))
    x[0, 0] = 6.0
    y = 1.0 + x @ np.array([1.0, -0.5, 0.25]) + 0.5 * rng.standard_normal(nobs)
    y[1] += 4.0
    exog = sm.add_constant(x)
    names = ["const", "x1", "x2", "x3"]
    index = [f"obs{i}" for i in range(nobs)]
    exog_pd = DataFrame(exog, columns=names, index=index)
    endog_pd = Series(y, name="y", index=index)
    return SimpleNamespace(
        exog=exog,
        endog=y,
        res=sm.OLS(y, exog).fit(),
        res_pd=sm.OLS(endog_pd, exog_pd).fit(),
        index=index,
    )


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "flavor, exog_idx", [("np", 1), ("pd", 1), ("pd", "x1")], ids=["np", "pd", "name"]
)
@pytest.mark.parametrize("vlines", [True, False])
@pytest.mark.parametrize("with_true", [True, False])
def test_plot_fit_content(reg_data, close_figures, flavor, exog_idx, vlines, with_true):
    d = reg_data
    res = d.res_pd if flavor == "pd" else d.res
    y_true = d.exog @ np.array([1.0, 1.0, -0.5, 0.25]) if with_true else None
    fig = plot_fit(res, exog_idx, y_true=y_true, vlines=vlines)
    (ax,) = fig.axes

    # Everything is drawn in the order of the regressor
    order = np.argsort(d.exog[:, 1])
    x1 = d.exog[order, 1]
    fitted = d.exog @ np.linalg.lstsq(d.exog, d.endog, rcond=None)[0]
    expected = [d.endog[order]]
    if with_true:
        expected.append(y_true[order])
    expected.append(fitted[order])
    assert len(ax.lines) == len(expected)
    for line, yvals in zip(ax.lines, expected, strict=True):
        assert_allclose(line.get_xydata(), np.column_stack([x1, yvals]), rtol=1e-10)

    labels = ["y"] + (["True values"] if with_true else []) + ["fitted"]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == labels
    assert ax.get_title() == "Fitted values versus x1"
    assert ax.get_xlabel() == "x1"
    assert ax.get_ylabel() == "y"

    if vlines:
        lower, upper = _ols_prediction_interval(d.exog, d.endog)
        segments = np.array(ax.collections[0].get_segments())
        assert_allclose(segments[:, 0, 0], x1, rtol=1e-10)
        assert_allclose(segments[:, 1, 0], x1, rtol=1e-10)
        assert_allclose(segments[:, 0, 1], lower[order], rtol=1e-8)
        assert_allclose(segments[:, 1, 1], upper[order], rtol=1e-8)
    else:
        assert len(ax.collections) == 0


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("flavor, exog_idx", [("np", 1), ("pd", "x1")])
@pytest.mark.parametrize("use_fig", [False, True])
def test_plot_regress_exog_panels(reg_data, close_figures, flavor, exog_idx, use_fig):
    d = reg_data
    res = d.res_pd if flavor == "pd" else d.res
    fig_in = plt.figure() if use_fig else None
    fig = plot_regress_exog(res, exog_idx, fig=fig_in)
    if use_fig:
        assert fig is fig_in
    assert len(fig.axes) == 4
    assert fig._suptitle.get_text() == "Regression Plots for x1"

    x1 = d.exog[:, 1]
    resid = _ols_resid(d.endog, d.exog)
    beta = np.linalg.lstsq(d.exog, d.endog, rcond=None)[0]
    fitted = d.exog @ beta
    lower, upper = _ols_prediction_interval(d.exog, d.endog)

    # Panel 1: endog and fitted against the regressor, with prediction interval
    ax = fig.axes[0]
    assert ax.get_title() == "Y and Fitted vs. X"
    assert ax.get_xlabel() == "x1"
    assert ax.get_ylabel() == "y"
    assert_allclose(ax.lines[0].get_xydata(), np.column_stack([x1, d.endog]))
    assert_allclose(ax.lines[1].get_xydata(), np.column_stack([x1, fitted]))
    segments = np.array(ax.collections[0].get_segments())
    assert_allclose(segments[:, 0, 1], lower, rtol=1e-8)
    assert_allclose(segments[:, 1, 1], upper, rtol=1e-8)

    # Panel 2: residuals, with the zero line
    ax = fig.axes[1]
    assert ax.get_title() == "Residuals versus x1"
    assert ax.get_xlabel() == "x1"
    assert ax.get_ylabel() == "resid"
    # The residuals are O(1); atol only guards entries that are rounding noise
    assert_allclose(
        ax.lines[0].get_xydata(), np.column_stack([x1, resid]), rtol=1e-7, atol=1e-10
    )
    assert_array_equal(ax.lines[1].get_ydata(), [0, 0])

    # Panel 3: partial regression. The slope of the line is the coefficient of
    # the regressor in the full regression (Frisch-Waugh-Lovell theorem).
    ax = fig.axes[2]
    others = d.exog[:, [0, 2, 3]]
    xres = _ols_resid(x1, others)
    yres = _ols_resid(d.endog, others)
    assert ax.get_title() == "Partial regression plot"
    assert ax.get_xlabel() == "e(x1 | X)"
    assert ax.get_ylabel() == "e(y | X)"
    assert_allclose(
        ax.lines[0].get_xydata(), np.column_stack([xres, yres]), rtol=1e-7, atol=1e-10
    )
    line = ax.lines[1].get_xydata()
    assert_allclose(line[:, 1], beta[1] * line[:, 0], rtol=1e-7, atol=1e-10)

    # Panel 4: component plus residual
    ax = fig.axes[3]
    assert ax.get_title() == "CCPR Plot"
    assert_allclose(
        ax.lines[0].get_xydata(),
        np.column_stack([x1, beta[1] * x1 + resid]),
        rtol=1e-7,
        atol=1e-10,
    )


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "flavor, exog_idx", [("np", 2), ("pd", "x2"), ("pd", 2)], ids=["np", "name", "pd"]
)
def test_plot_ccpr_content(reg_data, close_figures, flavor, exog_idx):
    d = reg_data
    res = d.res_pd if flavor == "pd" else d.res
    fig = plot_ccpr(res, exog_idx)
    (ax,) = fig.axes
    beta = np.linalg.lstsq(d.exog, d.endog, rcond=None)[0]
    resid = _ols_resid(d.endog, d.exog)
    x2 = d.exog[:, 2]
    assert_allclose(
        ax.lines[0].get_xydata(),
        np.column_stack([x2, beta[2] * x2 + resid]),
        rtol=1e-7,
        atol=1e-10,
    )
    # The component is exactly linear in x2: a line through the origin
    line = ax.lines[1].get_xydata()
    assert_allclose(line[:, 1], beta[2] * line[:, 0], rtol=1e-7, atol=1e-10)
    assert ax.get_title() == "Component and component plus residual plot"
    assert ax.get_xlabel() == "x2"
    assert ax.get_ylabel() == "Residual + x2*beta_2"


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "exog_idx, grid, geometry, columns",
    [
        ([1, 2, 3], None, (2, 2), [1, 2, 3]),
        (["x1", "x2"], None, (2, 1), [1, 2]),
        ([1, 2, 3], (1, 3), (1, 3), [1, 2, 3]),
        # The constant has no variance and gets no panel
        (None, None, (2, 2), [1, 2, 3]),
    ],
    ids=["three", "two", "grid", "all"],
)
@pytest.mark.parametrize("flavor", ["np", "pd"])
def test_plot_ccpr_grid_content(
    reg_data, close_figures, flavor, exog_idx, grid, geometry, columns
):
    d = reg_data
    res = d.res_pd if flavor == "pd" else d.res
    fig = plot_ccpr_grid(res, exog_idx=exog_idx, grid=grid)
    assert fig._suptitle.get_text() == "Component-Component Plus Residual Plot"
    assert len(fig.axes) == len(columns)
    beta = np.linalg.lstsq(d.exog, d.endog, rcond=None)[0]
    resid = _ols_resid(d.endog, d.exog)
    for panel, (ax, col) in enumerate(zip(fig.axes, columns, strict=True)):
        assert ax.get_subplotspec().get_gridspec().get_geometry() == geometry
        # Panels fill the grid in order, with no gap where the constant was
        assert ax.get_subplotspec().num1 == panel
        xcol = d.exog[:, col]
        assert_allclose(
            ax.lines[0].get_xydata(),
            np.column_stack([xcol, beta[col] * xcol + resid]),
            rtol=1e-7,
            atol=1e-10,
        )
        assert ax.get_xlabel() == f"x{col}"
        assert ax.get_title() == ""


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_ccpr_grid_constant_last(reg_data, close_figures):
    # A constant in the last column: the panels are numbered without a gap
    d = reg_data
    exog = np.column_stack([d.exog[:, 1:], d.exog[:, 0]])
    res = sm.OLS(d.endog, exog).fit()
    fig = plot_ccpr_grid(res)
    assert len(fig.axes) == 3
    beta = np.linalg.lstsq(exog, d.endog, rcond=None)[0]
    resid = _ols_resid(d.endog, exog)
    for col, ax in enumerate(fig.axes):
        assert ax.get_subplotspec().num1 == col
        assert_allclose(
            ax.lines[0].get_xydata(),
            np.column_stack([exog[:, col], beta[col] * exog[:, col] + resid]),
            rtol=1e-7,
            atol=1e-10,
        )


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "exog_idx, grid, geometry",
    [([1, 2], None, (1, 2)), (["x1", "x2", "x3"], None, (2, 2)), ([1, 2, 3], (3, 2), (3, 2))],
    ids=["two", "names", "grid"],
)
def test_plot_partregress_grid_content(
    reg_data, close_figures, exog_idx, grid, geometry
):
    d = reg_data
    fig = plot_partregress_grid(d.res_pd, exog_idx=exog_idx, grid=grid)
    columns = [1, 2, 3][: len(exog_idx)]
    assert fig._suptitle.get_text() == "Partial Regression Plot"
    assert len(fig.axes) == len(columns)
    beta = np.linalg.lstsq(d.exog, d.endog, rcond=None)[0]
    for ax, col in zip(fig.axes, columns, strict=True):
        assert ax.get_subplotspec().get_gridspec().get_geometry() == geometry
        others = np.delete(d.exog, col, axis=1)
        xres = _ols_resid(d.exog[:, col], others)
        yres = _ols_resid(d.endog, others)
        assert_allclose(
            ax.lines[0].get_xydata(),
            np.column_stack([xres, yres]),
            rtol=1e-7,
            atol=1e-10,
        )
        assert ax.get_xlabel() == f"e(x{col} | X)"
        assert ax.get_ylabel() == "e(y | X)"
        assert ax.get_title() == ""
        line = ax.lines[1].get_xydata()
        assert_allclose(line[:, 1], beta[col] * line[:, 0], rtol=1e-7, atol=1e-10)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("model", ["wls", "gls", "glsar", "offset"])
def test_plot_partregress_grid_slopes(reg_data, close_figures, model):
    # The slopes are the coefficients of the model
    d = reg_data
    nobs = d.endog.shape[0]
    if model == "wls":
        res = sm.WLS(d.endog, d.exog, weights=np.linspace(0.1, 4, nobs)).fit()
    elif model == "gls":
        distance = np.abs(np.subtract.outer(np.arange(nobs), np.arange(nobs)))
        res = sm.GLS(d.endog, d.exog, sigma=0.8**distance).fit()
    elif model == "glsar":
        res = sm.GLSAR(d.endog, d.exog, rho=0.6).fit()
    else:
        res = sm.OLS(d.endog, d.exog, offset=d.exog[:, 1] ** 2).fit()
    ols_params = sm.OLS(d.endog, d.exog).fit().params
    assert np.all(np.abs(res.params / ols_params - 1) > 1e-3)
    fig = plot_partregress_grid(res)
    assert len(fig.axes) == d.exog.shape[1]
    for ax, param in zip(fig.axes, res.params, strict=True):
        x, y = ax.lines[0].get_xydata().T
        assert_allclose(x @ y / (x @ x), param, rtol=1e-8)
        line = ax.lines[1].get_xydata()
        assert_allclose(line[:, 1], param * line[:, 0], rtol=1e-8, atol=1e-10)


def _studentized(exog, y):
    # internally and externally studentized residuals and Cook's distance of
    # an OLS fit, from the textbook formulas
    nobs, k_vars = exog.shape
    resid = _ols_resid(y, exog)
    hat = _ols_hat_diag(exog)
    s2 = resid @ resid / (nobs - k_vars)
    s2_not_i = ((nobs - k_vars) * s2 - resid**2 / (1 - hat)) / (nobs - k_vars - 1)
    internal = resid / np.sqrt(s2 * (1 - hat))
    external = resid / np.sqrt(s2_not_i * (1 - hat))
    cooks = resid**2 * hat / (k_vars * s2 * (1 - hat) ** 2)
    return hat, internal, external, cooks


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("external", [True, False])
@pytest.mark.parametrize("criterion", ["cooks", "DFFITS"])
@pytest.mark.parametrize("via", ["function", "method"])
def test_influence_plot_content(reg_data, close_figures, external, criterion, via):
    d = reg_data
    size = 60
    kwargs = dict(external=external, criterion=criterion, size=size, alpha=0.01)
    if via == "function":
        fig = influence_plot(d.res, **kwargs)
    else:
        fig = d.res.get_influence().plot_influence(**kwargs)
    (ax,) = fig.axes
    hat, internal, ext, cooks = _studentized(d.exog, d.endog)
    resid = ext if external else internal
    # DFFITS is the externally studentized residual scaled by the leverage
    crit = cooks if criterion == "cooks" else np.abs(ext * np.sqrt(hat / (1 - hat)))
    expected_size = (crit - crit.min()) * (size**2 - 8**2) / np.ptp(crit) + 8**2

    (points,) = ax.collections
    assert_allclose(points.get_offsets(), np.column_stack([hat, resid]), rtol=1e-7)
    assert_allclose(points.get_sizes(), expected_size, rtol=1e-7)
    assert ax.get_xlabel() == "Leverage"
    assert ax.get_ylabel() == "Studentized Residuals"
    assert ax.get_title() == "Influence Plot"

    # Points with a large residual or a high leverage are labeled
    nobs, k_vars = d.exog.shape
    cutoff = stats.t.ppf(1 - 0.01 / 2, nobs - k_vars)
    large = np.flatnonzero((np.abs(resid) > cutoff) | (hat > 2 * k_vars / nobs))
    assert {0, 1} <= set(large)
    assert [t.get_text() for t in ax.texts] == [str(i) for i in large]
    for text, i in zip(ax.texts, large, strict=True):
        assert_allclose(text.xy, [hat[i], resid[i]], rtol=1e-7)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_influence_plot_row_labels(reg_data, close_figures):
    d = reg_data
    fig = influence_plot(d.res_pd, external=False)
    hat, internal, _, _ = _studentized(d.exog, d.endog)
    nobs, k_vars = d.exog.shape
    cutoff = stats.t.ppf(1 - 0.05 / 2, nobs - k_vars)
    large = np.flatnonzero((np.abs(internal) > cutoff) | (hat > 2 * k_vars / nobs))
    assert {0, 1} <= set(large)
    assert [t.get_text() for t in fig.axes[0].texts] == [d.index[i] for i in large]


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_influence_plot_unavailable_hat_matrix(close_figures):
    # The zero-inflated models have no generalized leverage. The influence
    # plot then shows the Pearson residuals against the leverage of the
    # design matrix, as in OLS.
    from statsmodels.discrete.count_model import ZeroInflatedPoisson

    rng = np.random.default_rng(97810)
    nobs = 400
    exog = sm.add_constant(rng.standard_normal((nobs, 2)))
    mean = np.exp(0.3 + 0.4 * exog[:, 1] - 0.3 * exog[:, 2])
    endog = rng.poisson(mean) * (rng.uniform(size=nobs) > 0.25)
    res = ZeroInflatedPoisson(endog, exog).fit(method="bfgs", maxiter=500, disp=0)
    infl = res.get_influence()
    with pytest.warns(UserWarning, match="hat matrix is not available"):
        assert infl.hat_matrix_diag is None
    with pytest.warns(SpecificationWarning, match="pearson residuals"):
        fig = infl.plot_influence(alpha=0.001)
    (ax,) = fig.axes
    # the design matrix of the model is the mean and the inflation exog
    full_exog = np.column_stack([exog, np.ones(nobs)])
    leverage = _ols_hat_diag(full_exog)
    assert_allclose(
        ax.collections[0].get_offsets(),
        np.column_stack([leverage, res.resid_pearson]),
        rtol=1e-6,
    )
    assert ax.get_ylabel() == "Residuals"
    assert ax.get_xlabel() == "Leverage"
    cutoff = stats.t.ppf(1 - 0.001 / 2, res.df_resid)
    high = 2 * (res.df_model + 1) / nobs
    large = np.flatnonzero((np.abs(res.resid_pearson) > cutoff) | (leverage > high))
    assert len(large) > 0
    assert [t.get_text() for t in ax.texts] == [str(i) for i in large]


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("plot", [influence_plot, plot_leverage_resid2])
@pytest.mark.parametrize("model", [sm.OLS, sm.WLS, sm.GLM])
def test_high_leverage_without_constant(close_figures, model, plot):
    # The labeled points have a leverage above 2 k / nobs for the k = 2
    # columns. Without a constant, OLS and WLS used k = 3.
    rng = np.random.default_rng(20261225)
    nobs = 40
    exog = rng.standard_normal((nobs, 2))
    endog = exog @ np.array([1.0, -0.5]) + rng.standard_normal(nobs)
    res = model(endog, exog).fit()
    hat = _ols_hat_diag(exog)
    # some points are between the two cutoffs
    assert np.any((hat > 2 * 2 / nobs) & (hat <= 2 * 3 / nobs))

    # alpha is small enough that no residual is large
    kwargs = {"alpha": 1e-10}
    if plot is influence_plot:
        kwargs["external"] = False
    fig = plot(res, **kwargs)

    large = np.flatnonzero(hat > 2 * 2 / nobs)
    assert [t.get_text() for t in fig.axes[0].texts] == [str(i) for i in large]


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("flavor", ["np", "pd"])
def test_plot_leverage_resid2_content(reg_data, close_figures, flavor):
    d = reg_data
    res = d.res_pd if flavor == "pd" else d.res
    fig = plot_leverage_resid2(res, alpha=0.01)
    (ax,) = fig.axes
    hat = _ols_hat_diag(d.exog)
    resid = _ols_resid(d.endog, d.exog)
    zres = (resid - resid.mean()) / resid.std()
    assert_allclose(
        ax.lines[0].get_xydata(), np.column_stack([zres**2, hat]), rtol=1e-7
    )
    assert ax.get_xlabel() == "Normalized residuals**2"
    assert ax.get_ylabel() == "Leverage"
    assert ax.get_title() == "Leverage vs. Normalized residuals squared"
    nobs, k_vars = d.exog.shape
    large = np.flatnonzero(
        (np.abs(zres) > stats.norm.ppf(1 - 0.01 / 2)) | (hat > 2 * k_vars / nobs)
    )
    assert {0, 1} <= set(large)
    labels = d.index if flavor == "pd" else range(nobs)
    assert [t.get_text() for t in ax.texts] == [str(labels[i]) for i in large]
    for text, i in zip(ax.texts, large, strict=True):
        assert_allclose(text.xy, [zres[i] ** 2, hat[i]], rtol=1e-7)


class TestABLine:

    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(12345)
        X = sm.add_constant(rs.normal(0, 20, size=30))
        y = np.dot(X, [25, 3.5]) + rs.normal(0, 30, size=30)
        mod = sm.OLS(y, X).fit()
        cls.X = X
        cls.y = y
        cls.mod = mod

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_abline_model(self, close_figures):
        fig = abline_plot(model_results=self.mod)
        ax = fig.axes[0]
        ax.scatter(self.X[:, 1], self.y)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_abline_model_ax(self, close_figures):
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.scatter(self.X[:, 1], self.y)
        abline_plot(model_results=self.mod, ax=ax)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_abline_ab(self, close_figures):
        mod = self.mod
        intercept, slope = mod.params
        abline_plot(intercept=intercept, slope=slope)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_abline_ab_ax(self, close_figures):
        mod = self.mod
        intercept, slope = mod.params
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.scatter(self.X[:, 1], self.y)
        abline_plot(intercept=intercept, slope=slope, ax=ax)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize(
        "horiz, vert",
        [
            (2.0, None),
            (0.0, None),
            ([1.0, 3.0], None),
            (None, -0.5),
            (None, [0.0, 0.25]),
            (2.0, [1.0, 3.0]),
        ],
    )
    def test_abline_horiz_vert(self, close_figures, horiz, vert):
        fig = abline_plot(intercept=0.0, slope=1.0, horiz=horiz, vert=vert)
        ax = fig.axes[0]
        horiz = [] if horiz is None else np.atleast_1d(horiz)
        vert = [] if vert is None else np.atleast_1d(vert)
        # the line with the given intercept and slope comes first, then the
        # horizontal lines and then the vertical lines
        lines = ax.lines[1:]
        assert len(lines) == len(horiz) + len(vert)
        for line, value in zip(lines[: len(horiz)], horiz, strict=True):
            assert_allclose(line.get_ydata(), [value, value])
            assert_allclose(line.get_xdata(), [0, 1])
        for line, value in zip(lines[len(horiz) :], vert, strict=True):
            assert_allclose(line.get_xdata(), [value, value])
            assert_allclose(line.get_ydata(), [0, 1])

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_abline_remove(self, close_figures):
        mod = self.mod
        intercept, slope = mod.params
        fig = plt.figure()
        ax = fig.add_subplot(111)
        ax.scatter(self.X[:, 1], self.y)
        abline_plot(intercept=intercept, slope=slope, ax=ax)
        abline_plot(intercept=intercept, slope=2 * slope, ax=ax)
        lines = ax.get_lines()
        lines.pop(0).remove()

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_abline_line_data(self, close_figures):
        # On a new axes the line spans the default limits, (0, 1)
        fig = abline_plot(intercept=1.5, slope=-2.0, color="g", linewidth=3)
        (ax,) = fig.axes
        (line,) = ax.lines
        assert_allclose(line.get_xydata(), [[0.0, 1.5], [1.0, -0.5]])
        assert line.get_color() == "g"
        assert line.get_linewidth() == 3

        # The limits of an existing axes are kept
        fig, ax = plt.subplots()
        ax.scatter(self.X[:, 1], self.y)
        ax.set_xlim(-2, 3)
        out = abline_plot(intercept=0.5, slope=2.0, ax=ax)
        assert out is fig
        assert ax.get_xlim() == (-2, 3)
        line = ax.lines[0]
        assert_allclose(line.get_xydata(), [[-2.0, -3.5], [3.0, 6.5]])

        # The line follows the limits when they change
        ax.set_xlim(-1, 4)
        assert_allclose(line.get_xydata(), [[-1.0, -1.5], [4.0, 8.5]])

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize("with_ax", [False, True])
    def test_abline_model_values(self, close_figures, with_ax):
        beta = np.linalg.lstsq(self.X, self.y, rcond=None)[0]
        xmin, xmax = self.X[:, 1].min(), self.X[:, 1].max()
        ax = None
        if with_ax:
            fig, ax = plt.subplots()
            ax.set_xlim(-30, 30)
            xmin, xmax = -30, 30
        fig = abline_plot(model_results=self.mod, ax=ax)
        (line,) = fig.axes[0].lines
        assert_allclose(
            line.get_xydata(),
            [[xmin, beta[0] + beta[1] * xmin], [xmax, beta[0] + beta[1] * xmax]],
            rtol=1e-7,
        )

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize("intercept, slope", [(None, None), (1.0, None), (None, 1.0)])
    def test_abline_missing_arguments(self, close_figures, intercept, slope):
        with pytest.raises(ValueError, match="specify slope and intercept"):
            abline_plot(intercept=intercept, slope=slope)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_abline_remove_disconnects(self, close_figures):
        fig, ax = plt.subplots()
        abline_plot(intercept=1.0, slope=2.0, ax=ax)
        abline_plot(intercept=-1.0, slope=0.5, ax=ax)
        first, second = ax.lines
        second.remove()
        assert list(ax.lines) == [first]
        # The removed line is no longer updated (it would fail to find itself
        # in the axes), the remaining one still is
        ax.set_xlim(-1, 4)
        assert_allclose(first.get_xydata(), [[-1.0, -1.0], [4.0, 9.0]])


class TestABLinePandas(TestABLine):
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(12345)
        X = sm.add_constant(rs.normal(0, 20, size=30))
        y = np.dot(X, [25, 3.5]) + rs.normal(0, 30, size=30)
        cls.X = X
        cls.y = y
        X = DataFrame(X, columns=["const", "someX"])
        y = Series(y, name="outcome")
        mod = sm.OLS(y, X).fit()
        cls.mod = mod


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_abline_remove_first_line(close_figures):
    # Matplotlib numbers the callbacks of an axes from 0, so the x limit
    # callback of the first line has the id 0. It must be disconnected when
    # the line is removed, or changing the limits fails to find the line.
    fig, ax = plt.subplots()
    abline_plot(intercept=1.0, slope=2.0, ax=ax)
    (line,) = ax.lines
    line.remove()
    assert len(ax.lines) == 0
    ax.set_xlim(-1, 4)
    ax.set_ylim(-5, 5)

    # a line added afterwards still follows the limits
    abline_plot(intercept=0.0, slope=1.0, ax=ax)
    ax.set_xlim(-2, 3)
    assert_allclose(ax.lines[0].get_xydata(), [[-2.0, -2.0], [3.0, 3.0]])


class TestAddedVariablePlot:

    @pytest.mark.parametrize("weights", ["freq_weights", "var_weights", "n_trials"])
    def test_added_variable_resids_glm_weights(self, weights):
        # The residuals of the focus variable are weighted least squares
        # residuals with the weights of the last IRLS step, which include
        # the weights of the observations
        rs = np.random.RandomState(8120)
        n = 120
        exog = sm.add_constant(rs.normal(size=(n, 2)))
        prior = rs.randint(1, 6, size=n).astype(float)
        if weights == "n_trials":
            mu = 1 / (1 + np.exp(-(0.3 + 0.5 * exog[:, 1] - 0.4 * exog[:, 2])))
            successes = rs.binomial(prior.astype(int), mu)
            endog = np.column_stack([successes, prior - successes])
            family = sm.families.Binomial()
            kwds = {}
        else:
            lin_pred = 0.5 + 0.4 * exog[:, 1] - 0.3 * exog[:, 2]
            endog = rs.poisson(np.exp(lin_pred)).astype(float)
            family = sm.families.Poisson()
            kwds = {weights: prior}
        results = sm.GLM(endog, exog, family=family, **kwds).fit()
        _, focus_resid = added_variable_resids(results, 1)

        # IRLS for the canonical link, with the prior weights of the observations
        y = results.model.endog
        beta = results.params.copy()
        for _ in range(50):
            eta = exog @ beta
            if weights == "n_trials":
                mu = 1 / (1 + np.exp(-eta))
                var = mu * (1 - mu)
            else:
                mu = np.exp(eta)
                var = mu
            work = prior * var
            z = eta + (y - mu) / var
            xwx = exog.T @ (work[:, None] * exog)
            beta = np.linalg.solve(xwx, exog.T @ (work * z))
        others = exog[:, [0, 2]]
        root = np.sqrt(work)
        coef = np.linalg.lstsq(others * root[:, None], exog[:, 1] * root, rcond=None)[0]
        assert_allclose(focus_resid, exog[:, 1] - others @ coef, rtol=1e-6, atol=1e-8)

    def test_added_variable_resids_gee_weights(self):
        # A GEE has no observation weights: the weights are those of the
        # family at the fitted means, which are mu for Poisson with log link
        rs = np.random.RandomState(8121)
        n = 120
        exog = sm.add_constant(rs.normal(size=(n, 2)))
        groups = np.repeat(np.arange(30), 4)
        endog = rs.poisson(np.exp(0.5 + 0.4 * exog[:, 1] - 0.3 * exog[:, 2]))
        family = sm.families.Poisson()
        results = sm.GEE(endog, exog, groups, family=family).fit()
        _, focus_resid = added_variable_resids(results, 1)

        mu = np.exp(exog @ results.params)
        others = exog[:, [0, 2]]
        root = np.sqrt(mu)
        coef = np.linalg.lstsq(others * root[:, None], exog[:, 1] * root, rcond=None)[0]
        assert_allclose(focus_resid, exog[:, 1] - others @ coef, rtol=1e-6, atol=1e-8)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_added_variable_ols(self, close_figures):
        rs = np.random.RandomState(3446)
        n = 100
        p = 3
        exog = rs.normal(size=(n, p))
        lin_pred = 4 + exog[:, 0] + 0.2 * exog[:, 1] ** 2
        endog = lin_pred + rs.normal(size=n)

        model = sm.OLS(endog, exog)
        results = model.fit()
        fig = plot_added_variable(results, 0)
        ax = fig.get_axes()[0]
        ax.set_title("Added variable plot (OLS)")
        close_figures()

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_added_variable_poisson(self, close_figures):

        rs = np.random.RandomState(3446)

        n = 100
        p = 3
        exog = rs.normal(size=(n, p))
        lin_pred = 4 + exog[:, 0] + 0.2 * exog[:, 1] ** 2
        expval = np.exp(lin_pred)
        endog = rs.poisson(expval)

        model = sm.GLM(endog, exog, family=sm.families.Poisson())
        results = model.fit()

        for focus_col in 0, 1, 2:
            for use_glm_weights in False, True:
                for resid_type in "resid_deviance", "resid_response":
                    weight_str = ["Unweighted", "Weighted"][use_glm_weights]

                    # Run directly and called as a results method.
                    for j in 0, 1:

                        if j == 0:
                            fig = plot_added_variable(
                                results,
                                focus_col,
                                use_glm_weights=use_glm_weights,
                                resid_type=resid_type,
                            )
                            ti = "Added variable plot"
                        else:
                            fig = results.plot_added_variable(
                                focus_col,
                                use_glm_weights=use_glm_weights,
                                resid_type=resid_type,
                            )
                            ti = "Added variable plot (called as method)"
                        ax = fig.get_axes()[0]

                        add_lowess(ax)
                        ax.set_position([0.1, 0.1, 0.8, 0.7])
                        effect_str = [
                            "Linear effect, slope=1",
                            "Quadratic effect",
                            "No effect",
                        ][focus_col]
                        ti += "\nPoisson regression\n"
                        ti += effect_str + "\n"
                        ti += weight_str + "\n"
                        ti += f"Using '{resid_type}' residuals"
                        ax.set_title(ti)
                        close_figures()


def _poisson_data(seed=4410):
    # A constant and two regressors; the effect of the second one is quadratic
    rng = np.random.default_rng(seed)
    nobs = 150
    x = rng.standard_normal((nobs, 2))
    exog = sm.add_constant(x)
    mean = np.exp(0.5 + 0.4 * x[:, 0] - 0.3 * x[:, 1] + 0.2 * x[:, 1] ** 2)
    return rng.poisson(mean).astype(float), exog


def _poisson_irls(endog, exog, weights=None, n_iter=60):
    # Poisson regression with a log link by iteratively reweighted least
    # squares, converged to machine precision
    weights = np.ones(len(endog)) if weights is None else weights
    beta = np.zeros(exog.shape[1])
    beta[0] = np.log(np.average(endog, weights=weights))
    for _ in range(n_iter):
        eta = exog @ beta
        mu = np.exp(eta)
        work = weights * mu
        z = eta + (endog - mu) / mu
        beta = np.linalg.solve(exog.T @ (work[:, None] * exog), exog.T @ (work * z))
    return beta


def _poisson_deviance_resid(endog, mu):
    ratio = np.where(endog > 0, endog * np.log(np.where(endog > 0, endog, 1) / mu), 0)
    return np.sign(endog - mu) * np.sqrt(2 * (ratio - (endog - mu)))


def _wls_resid(y, exog, weights):
    # residuals of a weighted least squares fit
    root = np.sqrt(weights)
    beta = np.linalg.lstsq(exog * root[:, None], y * root, rcond=None)[0]
    return y - exog @ beta


def _r_model(case):
    # Models and data of results/generate_results_regressionplots.R
    dta = read_csv(RESULTS_DIR / "regressionplots_data.csv")
    exog = sm.add_constant(dta[["x1", "x2", "x3"]].to_numpy())
    fam, links = sm.families, sm.families.links
    weights = dta["weights"].to_numpy()
    if case == "gaussian":
        return sm.OLS(dta["gaussian"].to_numpy(), exog)
    if case == "gamma":
        endog = dta["gamma"].to_numpy()
        return sm.GLM(endog, exog, fam.Gamma(links.Log()), var_weights=weights)
    if case == "binomial":
        endog = np.column_stack([dta["success"], dta["trials"] - dta["success"]])
        return sm.GLM(endog, exog, fam.Binomial(links.Probit()))
    endog = dta["poisson"].to_numpy()
    if case == "gee":
        cov_struct = sm.cov_struct.Exchangeable()
        return sm.GEE(endog, exog, dta["group"], family=fam.Poisson(), cov_struct=cov_struct)
    kwds = {} if case == "poisson" else {case.split("_", 1)[1]: weights}
    return sm.GLM(endog, exog, fam.Poisson(), **kwds)


@pytest.mark.parametrize(
    "case",
    ["poisson", "poisson_freq_weights", "poisson_var_weights", "gamma", "binomial"],
)
def test_added_variable_resids_r(case):
    # residuals.glm and lsfit with the IRLS weights of glm, the same as
    # car::avPlot (types Wang and Weisberg) for the model without weights
    r_case = "poisson_freq" if case.endswith("weights") else case
    expected = read_csv(RESULTS_DIR / "added_variable_r.csv").filter(like=f"{r_case}.")
    expected.columns = [name.split(".")[1] for name in expected]
    tight = {"tol": 1e-14, "maxiter": 200}
    model = _r_model(case)
    res = model.fit(**tight)
    # The residuals of R include the square root of the prior weights, those of
    # GLM do so for var_weights and trials, but not for freq_weights
    scale = np.sqrt(model.freq_weights)
    for resid_type, name in (("resid_pearson", "pearson"), (None, "deviance")):
        resid, focus = added_variable_resids(
            res, "x1", resid_type=resid_type, fit_kwargs=tight
        )
        # atol for the residuals of the binomial model that are close to 0
        assert_allclose(resid * scale, expected[name], rtol=1e-6, atol=1e-8)
        assert_allclose(focus, expected["focus_weighted"], rtol=1e-6)
    _, focus = added_variable_resids(res, "x1", use_glm_weights=False)
    assert_allclose(focus, expected["focus"], rtol=1e-10)


@pytest.mark.parametrize("use_glm_weights", [True, False])
@pytest.mark.parametrize("focus", [1, "x2"])
def test_added_variable_resids_poisson(focus, use_glm_weights):
    endog, exog = _poisson_data()
    res = sm.GLM(endog, exog, family=sm.families.Poisson()).fit()
    # The default residuals of the response are the deviance residuals of
    # the model without the focus variable
    endog_resid, focus_resid = added_variable_resids(
        res, focus, use_glm_weights=use_glm_weights
    )
    col = 1 if focus == 1 else 2
    others = np.delete(exog, col, axis=1)
    mu_reduced = np.exp(others @ _poisson_irls(endog, others))
    assert_allclose(
        endog_resid,
        _poisson_deviance_resid(endog, mu_reduced),
        rtol=1e-6,
        atol=1e-8,
    )
    # The focus variable is residualized with the weights of the IRLS, the
    # means of the full model, or without weights
    mu_full = np.exp(exog @ _poisson_irls(endog, exog))
    weights = mu_full if use_glm_weights else np.ones(len(endog))
    assert_allclose(
        focus_resid, _wls_resid(exog[:, col], others, weights), rtol=1e-6, atol=1e-8
    )

    response_resid, _ = added_variable_resids(res, focus, resid_type="resid_response")
    assert_allclose(response_resid, endog - mu_reduced, rtol=1e-6, atol=1e-8)


def test_added_variable_resids_ols_default():
    endog, exog = _added_variable_data()
    res = sm.OLS(endog, exog).fit()
    endog_resid, _ = added_variable_resids(res, 2, fit_kwargs={"cov_type": "HC0"})
    assert_allclose(
        endog_resid, _ols_resid(endog, exog[:, [0, 1]]), rtol=1e-8, atol=1e-10
    )


def test_added_variable_resids_errors():
    endog, exog = _poisson_data()
    res = sm.GLM(endog, exog, family=sm.families.Poisson()).fit()
    with pytest.raises(ValueError, match="'resid_bogus' residual type not available"):
        added_variable_resids(res, 1, resid_type="resid_bogus")
    # One iteration cannot converge; fit_kwargs are passed to fit
    with pytest.warns(ConvergenceWarning, match="IRLS did not converge"):
        with pytest.raises(ValueError, match="did not converge"):
            added_variable_resids(res, 1, fit_kwargs={"maxiter": 1})
    rlm = sm.RLM(endog, exog).fit()
    with pytest.raises(ValueError, match="model type RLM not supported"):
        added_variable_resids(rlm, 1)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("focus", [1, "x1"])
@pytest.mark.parametrize("model", ["ols", "glm"])
def test_plot_added_variable_content(close_figures, model, focus):
    if model == "ols":
        endog, exog = _added_variable_data()
        res = sm.OLS(endog, exog).fit()
        expected = (
            _ols_resid(exog[:, 1], exog[:, [0, 2]]),
            _ols_resid(endog, exog[:, [0, 2]]),
        )
    else:
        endog, exog = _poisson_data()
        res = sm.GLM(endog, exog, family=sm.families.Poisson()).fit()
        others = np.delete(exog, 1, axis=1)
        mu_full = np.exp(exog @ _poisson_irls(endog, exog))
        mu_reduced = np.exp(others @ _poisson_irls(endog, others))
        expected = (
            _wls_resid(exog[:, 1], others, mu_full),
            _poisson_deviance_resid(endog, mu_reduced),
        )
    fig = plot_added_variable(res, focus)
    (ax,) = fig.axes
    assert_allclose(
        ax.lines[0].get_xydata(), np.column_stack(expected), rtol=1e-6, atol=1e-8
    )
    assert ax.get_title() == "Added variable plot"
    assert ax.get_xlabel() == "x1"
    assert ax.get_ylabel() == "y residuals"


class TestPartialResidualPlot:

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_partial_residual_poisson(self, close_figures):

        rs = np.random.RandomState(3446)

        n = 100
        p = 3
        exog = rs.normal(size=(n, p))
        exog[:, 0] = 1
        lin_pred = 4 + exog[:, 1] + 0.2 * exog[:, 2] ** 2
        expval = np.exp(lin_pred)
        endog = rs.poisson(expval)

        model = sm.GLM(endog, exog, family=sm.families.Poisson())
        results = model.fit()

        for focus_col in 1, 2:
            for j in 0, 1:
                if j == 0:
                    fig = plot_partial_residuals(results, focus_col)
                else:
                    fig = results.plot_partial_residuals(focus_col)
                ax = fig.get_axes()[0]
                add_lowess(ax)
                ax.set_position([0.1, 0.1, 0.8, 0.77])
                effect_str = [
                    "Intercept",
                    "Linear effect, slope=1",
                    "Quadratic effect",
                ][focus_col]
                ti = "Partial residual plot"
                if j == 1:
                    ti += " (called as method)"
                ax.set_title(ti + "\nPoisson regression\n" + effect_str)


def _partial_resid_results(model):
    endog, exog = _poisson_data()
    if model == "ols":
        rng = np.random.default_rng(5518)
        endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(len(endog))
        return sm.OLS(endog, exog).fit(), endog, exog
    if model == "wls":
        rng = np.random.default_rng(5519)
        endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(len(endog))
        weights = rng.uniform(0.5, 2.0, len(endog))
        return sm.WLS(endog, exog, weights=weights).fit(), endog, exog
    family = sm.families.Poisson()
    if model == "glm":
        return sm.GLM(endog, exog, family=family).fit(), endog, exog
    groups = np.repeat(np.arange(30), 5)
    return sm.GEE(endog, exog, groups=groups, family=family).fit(), endog, exog


@pytest.mark.parametrize("focus", [2, np.int64(2), "x2"], ids=["int", "int64", "name"])
@pytest.mark.parametrize("model", ["ols", "wls", "glm", "gee"])
def test_partial_resids_values(model, focus):
    res, endog, exog = _partial_resid_results(model)
    params = np.asarray(res.params)
    fitted = exog @ params
    if model in ("ols", "wls"):
        # the residuals of the response, without weights, plus the component
        resid = endog - fitted
    else:
        # the working residuals of the log link: (y - mu) * d eta / d mu
        mu = np.exp(fitted)
        resid = (endog - mu) / mu
    expected = resid + params[2] * exog[:, 2]
    assert_allclose(partial_resids(res, focus), expected, rtol=1e-8, atol=1e-10)


def test_partial_resids_ols_closed_form():
    res, endog, exog = _partial_resid_results("ols")
    beta = np.linalg.lstsq(exog, endog, rcond=None)[0]
    expected = endog - exog @ beta + beta[1] * exog[:, 1]
    assert_allclose(partial_resids(res, 1), expected, rtol=1e-8, atol=1e-10)


def test_partial_resids_not_implemented():
    endog, exog = _poisson_data()
    rlm = sm.RLM(endog, exog).fit()
    with pytest.raises(ValueError, match="not implemented"):
        partial_resids(rlm, 1)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("focus", [2, "x2"])
@pytest.mark.parametrize("model", ["ols", "glm"])
def test_plot_partial_residuals_content(close_figures, model, focus):
    res, endog, exog = _partial_resid_results(model)
    params = np.asarray(res.params)
    resid = endog - exog @ params
    if model == "glm":
        mu = np.exp(exog @ params)
        resid = (endog - mu) / mu
    fig = plot_partial_residuals(res, focus)
    (ax,) = fig.axes
    assert_allclose(
        ax.lines[0].get_xydata(),
        np.column_stack([exog[:, 2], resid + params[2] * exog[:, 2]]),
        rtol=1e-8,
        atol=1e-10,
    )
    assert ax.get_title() == "Partial residuals plot"
    assert ax.get_xlabel() == "x2"
    assert ax.get_ylabel() == "Component plus residual"


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_partial_residuals_default_column_labels(close_figures):
    # A DataFrame made from an array has the integers 0, 1, 2 as column names
    res, endog, exog = _partial_resid_results("ols")
    res_pd = sm.OLS(endog, DataFrame(exog)).fit()
    fig = plot_partial_residuals(res_pd, 2)
    (ax,) = fig.axes
    beta = np.linalg.lstsq(exog, endog, rcond=None)[0]
    resid = endog - exog @ beta
    assert_allclose(
        ax.lines[0].get_xydata(),
        np.column_stack([exog[:, 2], resid + beta[2] * exog[:, 2]]),
        rtol=1e-8,
        atol=1e-10,
    )
    assert ax.get_xlabel() == "2"


class TestCERESPlot:

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_ceres_poisson(self, close_figures):

        rs = np.random.RandomState(3446)

        n = 100
        p = 3
        exog = rs.normal(size=(n, p))
        exog[:, 0] = 1
        lin_pred = 4 + exog[:, 1] + 0.2 * exog[:, 2] ** 2
        expval = np.exp(lin_pred)
        endog = rs.poisson(expval)

        model = sm.GLM(endog, exog, family=sm.families.Poisson())
        results = model.fit()

        for focus_col in 1, 2:
            for j in 0, 1:
                if j == 0:
                    fig = plot_ceres_residuals(results, focus_col)
                else:
                    fig = results.plot_ceres_residuals(focus_col)
                ax = fig.get_axes()[0]
                add_lowess(ax)
                ax.set_position([0.1, 0.1, 0.8, 0.77])
                effect_str = [
                    "Intercept",
                    "Linear effect, slope=1",
                    "Quadratic effect",
                ][focus_col]
                ti = "CERES plot"
                if j == 1:
                    ti += " (called as method)"
                ax.set_title(ti + "\nPoisson regression\n" + effect_str)


def _ceres_smoothed(exog, focus_col, frac):
    # conditional means of the other (centered) regressors given the focus
    # regressor: the lowess smooth of each left singular vector
    others = np.delete(exog, focus_col, axis=1)
    others = others - others.mean(0)
    u, s, _ = np.linalg.svd(others, full_matrices=False)
    u = u[:, s > 1e-6]
    focus = exog[:, focus_col]
    return np.column_stack(
        [
            sm.nonparametric.lowess(u[:, j], focus, frac=frac, return_sorted=False)
            for j in range(u.shape[1])
        ]
    )


def _ceres_ols_expected(endog, exog, focus_col, cond_means):
    # the response minus its fit on the other regressors and the conditional
    # means, plus the part of the fit due to the conditional means
    others = np.delete(exog, focus_col, axis=1)
    design = np.column_stack([others, cond_means])
    beta = np.linalg.lstsq(design, endog, rcond=None)[0]
    return endog - design @ beta + cond_means @ beta[others.shape[1] :]


def _ceres_poisson_expected(endog, exog, focus_col, cond_means):
    others = np.delete(exog, focus_col, axis=1)
    design = np.column_stack([others, cond_means])
    beta = _poisson_irls(endog, design)
    mu = np.exp(design @ beta)
    return (endog - mu) / mu + cond_means @ beta[others.shape[1] :]


def _ceres_case(model):
    endog, exog = _poisson_data()
    if model == "ols":
        rng = np.random.default_rng(5520)
        endog = exog @ [1.0, 0.5, -0.5] + 0.3 * exog[:, 2] ** 2
        endog = endog + rng.standard_normal(len(endog))
        return sm.OLS(endog, exog).fit(), endog, exog, _ceres_ols_expected
    res = sm.GLM(endog, exog, family=sm.families.Poisson()).fit()
    return res, endog, exog, _ceres_poisson_expected


@pytest.mark.parametrize("focus", [2, "x2"])
@pytest.mark.parametrize("model", ["ols", "glm"])
@pytest.mark.parametrize("cond", ["given", "estimated"])
def test_ceres_resids_values(model, cond, focus):
    res, endog, exog, expected_func = _ceres_case(model)
    if cond == "given":
        # the focus regressor and its square span the conditional means
        cond_means = np.column_stack([exog[:, 2], exog[:, 2] ** 2])
        resid = ceres_resids(res, focus, cond_means=cond_means)
    else:
        cond_means = _ceres_smoothed(exog, 2, 0.5)
        resid = ceres_resids(res, focus, frac=0.5)
    assert_allclose(
        resid, expected_func(endog, exog, 2, cond_means), rtol=1e-6, atol=1e-8
    )


@pytest.mark.parametrize("case", ["gaussian", "poisson", "gamma", "binomial", "gee"])
def test_ceres_resids_given_r(case):
    # lm, glm and gee::gee with the conditional means as additional regressors
    expected = read_csv(RESULTS_DIR / "ceres_r.csv")[f"{case}_given"]
    res = _r_model(case).fit()
    x1 = res.model.exog[:, 1]
    resid = ceres_resids(res, "x1", cond_means=np.column_stack([x1, x1**2]))
    # ceres_resids refits the model with the default convergence tolerance
    assert_allclose(resid, expected, rtol=2e-5)


@pytest.mark.parametrize("case", ["gaussian", "poisson", "gamma", "binomial"])
@pytest.mark.parametrize("frac, name", [(0.66, "066"), (0.4, "040")])
def test_ceres_resids_lowess_r(case, frac, name):
    # The conditional means are from svd and lowess of R
    expected = read_csv(RESULTS_DIR / "ceres_r.csv")[f"{case}_{name}"]
    resid = ceres_resids(_r_model(case).fit(), "x1", frac=frac)
    assert_allclose(resid, expected, rtol=2e-5)


@pytest.mark.parametrize("case", ["gaussian", "poisson"])
def test_ceres_resids_car(case):
    # car::ceresPlot smooths the other variables with loess, keeps the focus
    # variable in the model and centers its partial residuals. This is the case
    # with the focus variable and the smooths as conditional means, up to a
    # constant.
    dta = read_csv(RESULTS_DIR / "ceres_r.csv")
    res = _r_model(case).fit()
    cond_means = np.column_stack([res.model.exog[:, 1], dta["loess_x2"], dta["loess_x3"]])
    resid = ceres_resids(res, "x1", cond_means=cond_means)
    expected = dta[f"car_{case}"]
    assert_allclose(resid - resid.mean(), expected - expected.mean(), rtol=1e-8)


@pytest.mark.parametrize("model", ["ols", "glm"])
def test_ceres_resids_no_conditional_means(model):
    # An empty n by 0 array means that the focus variable is independent of
    # the other variables: the residuals of the model without it, plus nothing
    res, endog, exog, expected_func = _ceres_case(model)
    cond_means = np.empty((len(endog), 0))
    resid = ceres_resids(res, 1, cond_means=cond_means)
    assert_allclose(
        resid, expected_func(endog, exog, 1, cond_means), rtol=1e-6, atol=1e-8
    )


def test_ceres_resids_constant_only():
    # With just a constant besides the focus variable there is nothing to
    # smooth: the residuals are those of the model with only a constant
    rng = np.random.default_rng(2290)
    x = rng.standard_normal(60)
    endog = 1 + x + rng.standard_normal(60)
    res = sm.OLS(endog, sm.add_constant(x)).fit()
    assert_allclose(ceres_resids(res, "x1"), endog - endog.mean(), atol=1e-10)


def test_ceres_resids_unsupported_model():
    endog, exog = _poisson_data()
    rlm = sm.RLM(endog, exog).fit()
    with pytest.raises(ValueError, match="not available for RLM"):
        ceres_resids(rlm, 1)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("focus", [2, "x2"])
@pytest.mark.parametrize("via", ["function", "method"])
def test_plot_ceres_residuals_content(close_figures, focus, via):
    endog, exog = _poisson_data()
    res = sm.GLM(endog, exog, family=sm.families.Poisson()).fit()
    cond_means = np.column_stack([exog[:, 2], exog[:, 2] ** 2])
    if via == "function":
        fig = plot_ceres_residuals(res, focus, cond_means=cond_means)
    else:
        fig = res.plot_ceres_residuals(focus, cond_means=cond_means)
    (ax,) = fig.axes
    expected = _ceres_poisson_expected(endog, exog, 2, cond_means)
    assert_allclose(
        ax.lines[0].get_xydata(),
        np.column_stack([exog[:, 2], expected]),
        rtol=1e-6,
        atol=1e-8,
    )
    assert ax.get_title() == "CERES residuals plot"
    assert ax.get_xlabel() == "x2"
    assert ax.get_ylabel() == "Component plus residual"


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_partregress_formula_env(close_figures):
    # test that user function in formulas work, see #7672

    @np.vectorize
    def lg(x):
        return np.log10(x) if x > 0 else 0

    rs = np.random.RandomState(98474363)
    df = DataFrame(
        dict(
            a=rs.random(size=10),
            b=rs.random(size=10),
            c=rs.random(size=10),
        )
    )
    sm.graphics.plot_partregress(
        "a", "lg(b)", ["c"], obs_labels=False, data=df, eval_env=1,
        result_object=False,
    )

    sm.graphics.plot_partregress(
        "a", "lg(b)", ["c"], obs_labels=False, data=df, result_object=False
    )


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "exog_idx, grid",
    [([1], None), ([1, 2], (2, 1)), ([1, 2, 3], (3, 1))],
    ids=["one-regressor", "grid-2x1", "grid-3x1"],
)
def test_plot_partregress_grid_one_column(close_figures, exog_idx, grid):
    # A single column of panels: one regressor, or a grid of one column
    rng = np.random.default_rng(31415)
    exog = sm.add_constant(rng.standard_normal((30, 3)))
    endog = exog @ [1.0, 0.5, -0.5, 0.25] + rng.standard_normal(30)
    res = sm.OLS(endog, exog).fit()
    fig = plot_partregress_grid(res, exog_idx=exog_idx, grid=grid)
    assert len(fig.axes) == len(exog_idx)
    for ax, col in zip(fig.axes, exog_idx, strict=True):
        assert ax.get_subplotspec().get_gridspec().ncols == 1
        others = np.delete(exog, col, axis=1)
        beta_x = np.linalg.lstsq(others, exog[:, col], rcond=None)[0]
        beta_y = np.linalg.lstsq(others, endog, rcond=None)[0]
        # The residuals are O(1); atol only guards entries that are rounding noise
        assert_allclose(
            ax.lines[0].get_xydata(),
            np.column_stack([exog[:, col] - others @ beta_x, endog - others @ beta_y]),
            rtol=1e-7,
            atol=1e-10,
        )


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_partregress_result_object(close_figures):
    rs = np.random.RandomState(98474364)
    x1 = rs.standard_normal(50)
    x2 = rs.standard_normal(50)
    y = 1 + x1 + rs.standard_normal(50)

    # ret_coords=False still returns a bare figure by default, and warns
    # because that is the path whose shape will change.
    with pytest.warns(FutureWarning, match="result_object"):
        res = plot_partregress(y, x1, x2[:, None])
    assert not isinstance(res, PartRegressPlotResult)

    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=FutureWarning)
        res = plot_partregress(y, x1, x2[:, None], result_object=True)
    assert isinstance(res, PartRegressPlotResult)
    # The residuals are computed to draw the plot, so they are reported even
    # though ret_coords was not set.
    assert res.coords is not None
    assert len(res.coords) == 2

    # ret_coords=True is a drop-in: same length and contents as the legacy
    # (fig, coords) tuple, so it returns the NamedTuple without warning.
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=FutureWarning)
        res = plot_partregress(y, x1, x2[:, None], ret_coords=True)
    assert isinstance(res, PartRegressPlotResult)
    assert res.coords is not None
    assert len(res.coords) == 2

    # The NamedTuple is used whenever it unpacks identically, so
    # result_object=False cannot opt out of it here.
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=FutureWarning)
        res = plot_partregress(
            y, x1, x2[:, None], ret_coords=True, result_object=False
        )
    assert isinstance(res, PartRegressPlotResult)
    assert len(res) == 2
    # ...and it still unpacks like the legacy (fig, coords) tuple
    fig, coords = res
    assert fig is res.fig
    assert coords is res.coords


def _partregress_frame():
    rng = np.random.default_rng(54321)
    nobs = 30
    df = DataFrame(
        rng.standard_normal((nobs, 3)),
        columns=["x1", "x2", "x3"],
        index=[f"r{i}" for i in range(nobs)],
    )
    df["y"] = 1 + df.x1 - 0.5 * df.x2 + 0.25 * df.x3 + 0.5 * rng.standard_normal(nobs)
    df["const"] = 1.0
    return df


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "case", ["arrays", "pandas", "formula_list", "formula_str"]
)
def test_plot_partregress_content(close_figures, case):
    df = _partregress_frame()
    cols = ["const", "x2", "x3"]
    y, x1, others = df.y.to_numpy(), df.x1.to_numpy(), df[cols].to_numpy()
    args, kwargs, xname = {
        "arrays": ((y, x1, others), {}, "x"),
        "pandas": ((df.y, df.x1, df[cols]), {}, "x1"),
        "formula_list": (("y", "x1", ["x2", "x3"]), {"data": df}, None),
        "formula_str": (("y", "x1", "x2 + x3"), {"data": df}, None),
    }[case]
    res = plot_partregress(*args, obs_labels=False, result_object=True, **kwargs)
    (ax,) = res.fig.axes

    # Residuals of the regressor and of the response on the other regressors
    xres = _ols_resid(x1, others)
    yres = _ols_resid(y, others)
    assert_allclose(np.asarray(res.coords[0]), xres, rtol=1e-7, atol=1e-10)
    assert_allclose(np.asarray(res.coords[1]), yres, rtol=1e-7, atol=1e-10)
    assert_allclose(
        ax.lines[0].get_xydata(), np.column_stack([xres, yres]), rtol=1e-7, atol=1e-10
    )
    # The slope of the line is the coefficient of x1 in the full regression
    full = np.column_stack([x1, others])
    beta = np.linalg.lstsq(full, y, rcond=None)[0]
    line = ax.lines[1].get_xydata()
    assert_allclose(line[:, 1], beta[0] * line[:, 0], rtol=1e-7, atol=1e-10)
    assert ax.get_title() == "Partial Regression Plot"
    if xname is not None:
        # the names that a formula gives depend on the formula engine
        assert ax.get_xlabel() == f"e({xname} | X)"
        assert ax.get_ylabel() == "e(y | X)"
    assert len(ax.texts) == 0


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize(
    "case",
    ["data_index", "exog_i_index", "others_index", "range", "explicit"],
)
def test_plot_partregress_obs_labels(close_figures, case):
    df = _partregress_frame()
    cols = ["const", "x2", "x3"]
    y, x1, others = df.y.to_numpy(), df.x1.to_numpy(), df[cols].to_numpy()
    labels = list(df.index)
    kwargs = {}
    if case == "data_index":
        # the labels are the index of data
        args, kwargs = ("y", "x1", ["x2", "x3"]), {"data": df}
    elif case == "exog_i_index":
        # the labels are the index of exog_i
        args = (df.y, df.x1, df[cols])
    elif case == "others_index":
        # the labels are the index of the regressors
        args = (y, x1, df[cols])
    elif case == "range":
        args, labels = (y, x1, others), list(range(len(y)))
    else:
        labels = [f"point {i}" for i in range(len(y))]
        args, kwargs = (y, x1, others), {"obs_labels": labels}
    res = plot_partregress(*args, result_object=True, **kwargs)
    (ax,) = res.fig.axes
    xres = _ols_resid(x1, others)
    yres = _ols_resid(y, others)
    assert [t.get_text() for t in ax.texts] == [str(label) for label in labels]
    for text, x, y_ in zip(ax.texts, xres, yres, strict=True):
        assert_allclose(text.xy, [x, y_], rtol=1e-7, atol=1e-10)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_partregress_plot_options(close_figures):
    df = _partregress_frame()
    cols = ["const", "x2", "x3"]
    res = plot_partregress(
        df.y,
        df.x1,
        df[cols],
        title_kwargs={"fontsize": 21},
        label_kwargs={"color": "red"},
        result_object=True,
        color="green",
    )
    (ax,) = res.fig.axes
    assert ax.title.get_fontsize() == 21
    assert ax.lines[0].get_color() == "green"
    assert all(t.get_color() == "red" for t in ax.texts)
    assert len(ax.texts) == len(df)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_partregress_obs_labels_length(close_figures):
    df = _partregress_frame()
    with pytest.raises(ValueError, match="obs_labels does not match length"):
        plot_partregress(
            df.y,
            df.x1,
            df[["const", "x2"]],
            obs_labels=["a", "b"],
            result_object=True,
        )


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("empty", ["array", "frame"])
def test_plot_partregress_no_other_regressors(close_figures, empty):
    # Without other regressors nothing is partialled out: no residuals exist
    # and the line is the least squares line through the origin
    df = _partregress_frame()
    others = np.empty((len(df), 0)) if empty == "array" else df[[]]
    res = plot_partregress(
        df.y, df.x1, others, obs_labels=False, result_object=True
    )
    (ax,) = res.fig.axes
    assert res.coords is None
    x1, y = df.x1.to_numpy(), df.y.to_numpy()
    line = ax.lines[-1].get_xydata()
    assert_allclose(line[:, 1], (x1 @ y) / (x1 @ x1) * line[:, 0], rtol=1e-7)
    assert ax.get_xlabel() == "e(x | X)"
    assert ax.get_ylabel() == "e(y | X)"


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("others", [["x2", "x3"], "x2 + x3"], ids=["list", "str"])
@pytest.mark.parametrize(
    "missing",
    [{"y": 3}, {"y": 3, "x1": 5, "x3": 7}, {"y": 3, "x1": 3, "x3": 3}],
    ids=["endog", "different-rows", "same-row"],
)
def test_plot_partregress_formula_missing(close_figures, others, missing):
    # Formulas use only the rows without missing values in any variable, so
    # the points and the slope are those of the complete-case regression
    df = _partregress_frame()
    for col, row in missing.items():
        df.iloc[row, df.columns.get_loc(col)] = np.nan
    complete = df.dropna()
    cols = ["const", "x2", "x3"]
    res = plot_partregress(
        "y", "x1", others, data=df, obs_labels=False, result_object=True
    )
    (ax,) = res.fig.axes
    xres = _ols_resid(complete.x1.to_numpy(), complete[cols].to_numpy())
    yres = _ols_resid(complete.y.to_numpy(), complete[cols].to_numpy())
    # The residuals are O(1); atol only guards entries that are rounding noise
    assert_allclose(
        ax.lines[0].get_xydata(), np.column_stack([xres, yres]), rtol=1e-7, atol=1e-10
    )
    full = complete[["x1"] + cols].to_numpy()
    beta = np.linalg.lstsq(full, complete.y.to_numpy(), rcond=None)[0]
    line = ax.lines[1].get_xydata()
    assert_allclose(line[:, 1], beta[0] * line[:, 0], rtol=1e-7)
    # The observation labels are the index of the rows used
    res = plot_partregress("y", "x1", others, data=df, result_object=True)
    texts = res.fig.axes[0].texts
    assert [t.get_text() for t in texts] == list(complete.index)
    for text, x, y in zip(texts, xres, yres, strict=True):
        assert_allclose(text.xy, [x, y], rtol=1e-7, atol=1e-10)


@pytest.mark.matplotlib
def test_add_ellipse_and_lowess(close_figures):
    from statsmodels.graphics.regressionplots import add_ellipse, add_lowess

    fig, ax = plt.subplots()
    rs = np.random.RandomState(12345)
    x = rs.normal(size=100)
    y = x + rs.normal(size=100)

    # Test add_ellipse
    fig_out = add_ellipse(x, y, ax=ax)
    assert_equal(isinstance(fig_out, plt.Figure), True)
    assert len(ax.patches) > 0

    # Test add_lowess with new signature (exog, endog passed explicitly)
    fig_out2 = add_lowess(ax, exog=x, endog=y)
    assert_equal(isinstance(fig_out2, plt.Figure), True)


def _ellipse_data():
    rng = np.random.default_rng(8841)
    x = rng.standard_normal(200)
    y = 0.8 * x + 0.5 * rng.standard_normal(200) + 1.0
    return 2.0 * x - 3.0, y


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("alpha", [0.5, 0.95])
def test_add_ellipse_geometry(close_figures, alpha):
    x, y = _ellipse_data()
    fig, ax = plt.subplots()
    assert add_ellipse(x, y, ax=ax, alpha=alpha) is fig
    (ellipse,) = ax.patches
    assert_allclose(ellipse.get_center(), [x.mean(), y.mean()], rtol=1e-12)

    # The boundary is the set of points whose squared Mahalanobis distance
    # from the mean is the chi-square(2) quantile
    t = np.linspace(0, 2 * np.pi, 25)
    angle = np.radians(ellipse.get_angle())
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    unit = np.column_stack(
        [ellipse.get_width() / 2 * np.cos(t), ellipse.get_height() / 2 * np.sin(t)]
    )
    centered = unit @ rotation.T
    cov_inv = np.linalg.inv(np.cov(x, y))
    dist2 = np.einsum("ij,jk,ik->i", centered, cov_inv, centered)
    assert_allclose(dist2, stats.chi2.ppf(alpha, 2), rtol=1e-8)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_add_ellipse_style(close_figures):
    x, y = _ellipse_data()
    fig, ax = plt.subplots()
    add_ellipse(x, y, ax=ax)
    (ellipse,) = ax.patches
    assert ellipse.get_edgecolor() == to_rgba("blue")
    assert ellipse.get_facecolor() == to_rgba("none")
    assert ellipse.get_linewidth() == 1.5

    # Keyword arguments override the defaults and are added to them
    add_ellipse(x, y, ax=ax, edgecolor="red", linestyle="--")
    ellipse = ax.patches[1]
    assert ellipse.get_edgecolor() == to_rgba("red")
    assert ellipse.get_linestyle() == "--"
    assert ellipse.get_facecolor() == to_rgba("none")
    assert ellipse.get_linewidth() == 1.5


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_add_ellipse_new_figure(close_figures):
    x, y = _ellipse_data()
    fig = add_ellipse(x, y)
    (ax,) = fig.axes
    assert len(ax.patches) == 1


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_add_ellipse_size_mismatch(close_figures):
    x, y = _ellipse_data()
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="same size"):
        add_ellipse(x, y[:-1], ax=ax)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_add_lowess_values(close_figures):
    x = np.linspace(0, 10, 40)
    # A local linear fit reproduces points that are exactly on a line
    fig, ax = plt.subplots()
    ax.plot(x, 2 * x + 1, "o")
    assert add_lowess(ax, frac=0.5) is fig
    assert len(ax.lines) == 2
    smooth = ax.lines[1]
    assert to_rgba(smooth.get_color()) == to_rgba("r")
    assert smooth.get_linewidth() == 1.5
    assert_allclose(smooth.get_xydata(), np.column_stack([x, 2 * x + 1]), rtol=1e-8)

    # The smoothed line is that of the line at lines_idx (or of exog and endog),
    # and the lowess arguments are passed on
    rng = np.random.default_rng(1112)
    y0 = x + rng.standard_normal(40)
    y1 = np.sin(x) + 0.3 * rng.standard_normal(40)
    expected = sm.nonparametric.lowess(y1, x, frac=0.3, it=1)
    fig, ax = plt.subplots()
    ax.plot(x, y0, "o")
    ax.plot(x, y1, "o")
    add_lowess(ax, lines_idx=1, frac=0.3, it=1)
    assert_allclose(ax.lines[2].get_xydata(), expected, rtol=1e-10)
    add_lowess(ax, frac=0.3, exog=x, endog=y1, it=1)
    assert_allclose(ax.lines[3].get_xydata(), expected, rtol=1e-10)


def _added_variable_data():
    rng = np.random.default_rng(20261126)
    exog = sm.add_constant(rng.standard_normal((50, 2)))
    endog = exog @ np.array([1.0, 0.5, -0.5]) + rng.standard_normal(50)
    return endog, exog


@pytest.mark.parametrize(
    "focus_exog",
    [1, np.int64(1), np.int32(1), np.array(1), "x1"],
    ids=["int", "int64", "int32", "0d-array", "name"],
)
def test_added_variable_resids_int_like_focus(focus_exog):
    # A NumPy integer is a column position, as a Python int is
    endog, exog = _added_variable_data()
    res = sm.OLS(endog, exog).fit()
    endog_resid, focus_resid = added_variable_resids(res, focus_exog)
    # Closed form: the residuals of endog and of column 1 on the other columns
    others = exog[:, [0, 2]]
    beta_endog = np.linalg.lstsq(others, endog, rcond=None)[0]
    beta_focus = np.linalg.lstsq(others, exog[:, 1], rcond=None)[0]
    # The residuals are O(1); atol guards elements that are close to zero
    assert_allclose(endog_resid, endog - others @ beta_endog, rtol=1e-8, atol=1e-10)
    assert_allclose(
        focus_resid, exog[:, 1] - others @ beta_focus, rtol=1e-8, atol=1e-10
    )


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("kind", ["list", "series", "array"])
def test_plot_fit_y_true_array_like(close_figures, kind):
    # y_true is documented as array_like; a list used to fail on indexing
    rs = np.random.RandomState(98474365)
    x = rs.uniform(0, 10, size=20)
    exog = sm.add_constant(x)
    endog = 1.0 + 2.0 * x + rs.standard_normal(20)
    true_vals = 1.0 + 2.0 * x
    res = sm.OLS(endog, exog).fit()
    if kind == "list":
        y_true = true_vals.tolist()
    elif kind == "series":
        y_true = Series(true_vals, index=[f"obs{i}" for i in range(20)])
    else:
        y_true = true_vals

    fig = plot_fit(res, 1, y_true=y_true)
    ax = fig.axes[0]
    true_line = [ln for ln in ax.lines if ln.get_label() == "True values"]
    assert len(true_line) == 1
    # The true values are drawn in the order of the sorted regressor
    order = np.argsort(x)
    assert_allclose(true_line[0].get_xdata(), x[order], rtol=1e-12)
    assert_allclose(true_line[0].get_ydata(), true_vals[order], rtol=1e-12)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_fit_y_true_wrong_length(close_figures):
    rs = np.random.RandomState(98474366)
    x = rs.uniform(0, 10, size=20)
    res = sm.OLS(1.0 + x + rs.standard_normal(20), sm.add_constant(x)).fit()
    with pytest.raises(ValueError, match="y_true"):
        plot_fit(res, 1, y_true=np.ones(19))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_partregress_exog_others_nested_list(close_figures):
    # A list that is not a list of column names is array_like data
    rs = np.random.RandomState(98474367)
    nobs = 40
    others = rs.standard_normal((nobs, 2))
    x = others @ np.array([0.5, -0.25]) + rs.standard_normal(nobs)
    y = 1.0 + x + others.sum(1) + rs.standard_normal(nobs)

    with pytest.warns(FutureWarning, match="result_object"):
        fig_arr = plot_partregress(y, x, others, obs_labels=False)
    with pytest.warns(FutureWarning, match="result_object"):
        fig_list = plot_partregress(y, x, others.tolist(), obs_labels=False)

    # Frisch-Waugh-Lovell: residuals of y and x on the other regressors
    proj = others @ np.linalg.lstsq(others, np.column_stack([y, x]), rcond=None)[0]
    y_resid = y - proj[:, 0]
    x_resid = x - proj[:, 1]
    for fig in (fig_arr, fig_list):
        xy = fig.axes[0].lines[0].get_xydata()
        assert_allclose(xy[:, 0], x_resid, rtol=1e-8, atol=1e-10)
        assert_allclose(xy[:, 1], y_resid, rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("focus_exog", [True, np.True_], ids=["True", "np.True_"])
def test_added_variable_resids_bool_focus(focus_exog):
    # A bool is not a column position: True selected column 1
    endog, exog = _added_variable_data()
    res = sm.OLS(endog, exog).fit()
    with pytest.raises(ValueError, match="not in list"):
        added_variable_resids(res, focus_exog)


@pytest.fixture(params=["ols", "poisson"])
def pandas_results(request):
    # The same model fitted to a DataFrame with named columns and a string
    # index, and to the arrays
    rng = np.random.default_rng(6180)
    n = 60
    x = rng.standard_normal((n, 2))
    exog = sm.add_constant(x)
    index = [f"obs{i}" for i in range(n)]
    exog_pd = DataFrame(exog, columns=["const", "x1", "x2"], index=index)
    if request.param == "ols":
        endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(n)
        model, kwds = sm.OLS, {}
    else:
        endog = rng.poisson(np.exp(0.3 + 0.3 * x[:, 0] - 0.2 * x[:, 1])).astype(float)
        model, kwds = sm.GLM, {"family": sm.families.Poisson()}
    res_pd = model(Series(endog, index=index, name="y"), exog_pd, **kwds).fit()
    res_np = model(endog, exog, **kwds).fit()
    return res_pd, res_np


@pytest.mark.parametrize("focus_exog", ["x2", 2], ids=["name", "position"])
def test_residuals_pandas_results(pandas_results, focus_exog):
    # The residuals are the same when the model was fitted to pandas objects
    from statsmodels.graphics.regressionplots import partial_resids

    res_pd, res_np = pandas_results
    for resid_pd, resid_np in zip(
        added_variable_resids(res_pd, focus_exog),
        added_variable_resids(res_np, focus_exog),
        strict=True,
    ):
        assert isinstance(resid_pd, np.ndarray)
        assert_allclose(resid_pd, resid_np, rtol=1e-6, atol=1e-8)
    partial_pd = partial_resids(res_pd, focus_exog)
    assert isinstance(partial_pd, np.ndarray)
    assert_allclose(partial_pd, partial_resids(res_np, focus_exog), rtol=1e-6)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plots_pandas_results(pandas_results, close_figures):
    res_pd, res_np = pandas_results
    fig_pd = plot_added_variable(res_pd, "x2")
    fig_np = plot_added_variable(res_np, "x2")
    assert_allclose(
        fig_pd.axes[0].lines[0].get_xydata(),
        fig_np.axes[0].lines[0].get_xydata(),
        rtol=1e-6,
        atol=1e-8,
    )
    fig_pd = plot_partial_residuals(res_pd, "x2")
    fig_np = plot_partial_residuals(res_np, "x2")
    assert_allclose(
        fig_pd.axes[0].lines[0].get_xydata(),
        fig_np.axes[0].lines[0].get_xydata(),
        rtol=1e-6,
    )


@pytest.mark.matplotlib
def test_influence_plot_labels_inside(close_figures):
    # the label of a point close to the right edge was cut off
    rng = np.random.default_rng(0)
    exog = np.column_stack([np.ones(40), rng.standard_normal(40)])
    exog[3, 1] = 8
    index = [f"a long label {i}" for i in range(40)]
    endog = Series(exog.sum(1) + rng.standard_normal(40), index=index)
    exog = DataFrame(exog, index=index, columns=["const", "x"])
    fig = influence_plot(sm.OLS(endog, exog).fit())
    fig.canvas.draw()
    ax = fig.axes[0]
    labels = {text.get_text(): text for text in ax.texts}
    assert index[3] in labels
    for text in labels.values():
        extent = text.get_window_extent()
        assert extent.x0 >= 0
        assert extent.x1 <= fig.bbox.x1
    # the label ends at the point instead of starting there
    assert labels[index[3]].get_ha() == "right"


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_fit_y_true_columns_deprecated(reg_data, close_figures):
    d = reg_data
    mean = d.exog @ np.array([1.0, 1.0, -0.5, 0.25])
    curves = np.column_stack([mean, -mean])
    with pytest.warns(FutureWarning, match="2-d y_true with several columns"):
        fig = plot_fit(d.res, 1, y_true=curves, vlines=False)
    order = np.argsort(d.exog[:, 1])
    x1 = d.exog[order, 1]
    # the observations, one line for each column and the fitted values
    lines = fig.axes[0].lines
    assert len(lines) == 4
    for line, yvals in zip(lines[1:3], [mean, -mean], strict=True):
        assert_allclose(line.get_xydata(), np.column_stack([x1, yvals[order]]))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("name", ["horiz", "vert"])
def test_abline_empty_str_deprecated(close_figures, name):
    expected = len(abline_plot(intercept=0.0, slope=1.0).axes[0].lines)
    with pytest.warns(FutureWarning, match=f"An empty string as {name} is"):
        fig = abline_plot(intercept=0.0, slope=1.0, **{name: ""})
    assert len(fig.axes[0].lines) == expected
    with pytest.raises(ValueError, match="could not convert string"):
        abline_plot(intercept=0.0, slope=1.0, **{name: "1 2"})
