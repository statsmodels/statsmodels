import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_less, assert_equal
from pandas import DataFrame, Series
import pytest

import statsmodels.api as sm
from statsmodels.graphics.regressionplots import (
    PartRegressPlotResult,
    abline_plot,
    add_lowess,
    added_variable_resids,
    influence_plot,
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

try:
    import matplotlib.pyplot as plt
except ImportError:
    pass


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
    def test_one_column_exog(self, close_figures):
        from statsmodels.formula.api import ols

        res = ols("y~var1-1", data=self.data).fit()
        plot_regress_exog(res, "var1")
        res = ols("y~var1", data=self.data).fit()
        plot_regress_exog(res, "var1")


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


@pytest.mark.parametrize("focus_exog", [True, np.True_], ids=["True", "np.True_"])
def test_added_variable_resids_bool_focus(focus_exog):
    # A bool is not a column position: True selected column 1
    endog, exog = _added_variable_data()
    res = sm.OLS(endog, exog).fit()
    with pytest.raises(ValueError, match="not in list"):
        added_variable_resids(res, focus_exog)
