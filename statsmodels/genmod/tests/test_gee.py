"""
Test functions for GEE

External comparisons are to R and Stata.  The statsmodels GEE
implementation should generally agree with the R GEE implementation
for the independence and exchangeable correlation structures.  For
other correlation structures, the details of the correlation
estimation differ among implementations and the results will not agree
exactly.
"""
from statsmodels.compat import lrange
from statsmodels.compat.python import PYTHON_IMPL_WASM

import itertools
from pathlib import Path
import re
import warnings

import numpy as np
from numpy.testing import (
    assert_,
    assert_allclose,
    assert_almost_equal,
    assert_array_less,
    assert_equal,
)
import pandas as pd
import pytest
from scipy import stats
from scipy.stats.distributions import norm

from statsmodels import tools
import statsmodels.discrete.discrete_model as discrete
from statsmodels.genmod import cov_struct, families
import statsmodels.genmod.generalized_estimating_equations as gee
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.iolib.summary import Summary
import statsmodels.regression.linear_model as lm
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    DomainWarning,
    IterationLimitWarning,
    ModelWarning,
    SingularMatrixWarning,
    SpecificationWarning,
    ValueWarning,
)


def load_data(fname, icept=True):
    """
    Load a data set from the results directory.  The data set should
    be a CSV file with the following format:

    Column 0: Group indicator
    Column 1: endog variable
    Columns 2-end: exog variables

    If `icept` is True, an intercept is prepended to the exog
    variables.
    """

    cur_dir = Path(__file__).resolve().parent
    Z = pd.read_csv(Path(cur_dir).joinpath("results", fname), header=None).values

    group = Z[:, 0]
    endog = Z[:, 1]
    exog = Z[:, 2:]

    if icept:
        exog = np.concatenate((np.ones((exog.shape[0], 1)), exog), axis=1)

    return endog, exog, group


def check_wrapper(results):
    # check wrapper
    assert_(isinstance(results.params, pd.Series))
    assert_(isinstance(results.fittedvalues, pd.Series))
    assert_(isinstance(results.resid, pd.Series))
    assert_(isinstance(results.centered_resid, pd.Series))

    assert_(isinstance(results._results.params, np.ndarray))
    assert_(isinstance(results._results.fittedvalues, np.ndarray))
    assert_(isinstance(results._results.resid, np.ndarray))
    assert_(isinstance(results._results.centered_resid, np.ndarray))


class _WideDesignSolverFails(cov_struct.Independence):
    # A user-defined dependence structure whose solver fails for designs with
    # more than two columns. CovStruct.covariance_matrix_solve returns None
    # when its solver fails.
    def covariance_matrix_solve(self, expval, index, stdev, rhs):
        if rhs[0].ndim == 2 and rhs[0].shape[1] > 2:
            return None
        return super().covariance_matrix_solve(expval, index, stdev, rhs)


def _solver_fails_data():
    rng = np.random.default_rng(6432)
    n = 200
    exog = rng.normal(size=(n, 3))
    group = np.repeat(np.arange(n // 4), 4)
    endog = exog[:, 0] + rng.normal(size=n)
    return endog, exog, group


class TestGEE:

    def test_margins_gaussian(self):
        # Check marginal effects for a Gaussian GEE fit.  Marginal
        # effects and ordinary effects should be equal.

        n = 40
        rs = np.random.RandomState(34234)
        exog = rs.normal(size=(n, 3))
        exog[:, 0] = 1

        groups = np.kron(np.arange(n / 4), np.r_[1, 1, 1, 1])
        endog = exog[:, 1] + rs.normal(size=n)

        model = gee.GEE(endog, exog, groups)
        result = model.fit(start_params=[-4.88085602e-04, 1.18501903, 4.78820100e-02])

        marg = result.get_margeff()

        assert_allclose(marg.margeff, result.params[1:])
        assert_allclose(marg.margeff_se, result.bse[1:])

        # smoke test
        marg.summary()

        # summary_frame: its columns must reproduce the marginal-effects
        # arrays exactly, in the documented column order
        frame = marg.summary_frame()
        assert_allclose(frame.iloc[:, 0].values, marg.margeff)
        assert_allclose(frame.iloc[:, 1].values, marg.margeff_se)
        assert_allclose(frame.iloc[:, 2].values, marg.tvalues)
        assert_allclose(frame.iloc[:, 3].values, marg.pvalues)
        assert_allclose(frame.iloc[:, 4:6].values, marg.conf_int())
        # only non-constant exog columns are included
        assert list(frame.index) == ["x1", "x2"]

    def test_summary_after_remove_data(self):
        # summary() must still work after remove_data() has been called
        n = 40
        rs = np.random.RandomState(34234)
        exog = rs.normal(size=(n, 3))
        exog[:, 0] = 1

        groups = np.kron(np.arange(n / 4), np.r_[1, 1, 1, 1])
        endog = exog[:, 1] + rs.normal(size=n)

        model = gee.GEE(endog, exog, groups)
        res = model.fit(start_params=[-4.88085602e-04, 1.18501903, 4.78820100e-02])

        smry = res.summary()
        assert isinstance(smry, Summary)
        res.remove_data()
        assert "resid_response" not in res._results._cache
        smry2 = res.summary()
        assert isinstance(smry2, Summary)
        # The skew and kurtosis of the residuals are kept
        assert smry2.tables[2].as_text() == smry.tables[2].as_text()
        assert "Skew" in smry2.tables[2].as_text()

    def test_margins_gaussian_lists_tuples(self):
        # Check marginal effects for a Gaussian GEE fit using lists and
        # tuples. Marginal effects and ordinary effects should be equal.

        n = 40
        rs = np.random.RandomState(34234)
        exog_arr = rs.normal(size=(n, 3))
        exog_arr[:, 0] = 1

        groups_arr = np.kron(np.arange(n / 4), np.r_[1, 1, 1, 1])
        endog_arr = exog_arr[:, 1] + rs.normal(size=n)

        # check that GEE accepts lists
        exog_list = [list(row) for row in exog_arr]
        groups_list = list(groups_arr)
        endog_list = list(endog_arr)

        model = gee.GEE(endog_list, exog_list, groups_list)
        result = model.fit(start_params=[-4.88085602e-04, 1.18501903, 4.78820100e-02])

        marg = result.get_margeff()

        assert_allclose(marg.margeff, result.params[1:])
        assert_allclose(marg.margeff_se, result.bse[1:])

        # check that GEE accepts tuples
        exog_tuple = tuple(tuple(row) for row in exog_arr)
        groups_tuple = tuple(groups_arr)
        endog_tuple = tuple(endog_arr)

        model = gee.GEE(endog_tuple, exog_tuple, groups_tuple)
        result = model.fit(start_params=[-4.88085602e-04, 1.18501903, 4.78820100e-02])

        marg = result.get_margeff()

        assert_allclose(marg.margeff, result.params[1:])
        assert_allclose(marg.margeff_se, result.bse[1:])

    def test_margins_logistic(self):
        # Check marginal effects for a binomial GEE fit.  Comparison
        # comes from Stata.

        endog = np.r_[0, 0, 0, 0, 1, 1, 1, 1]
        exog = np.ones((8, 2))
        exog[:, 1] = np.r_[1, 2, 1, 1, 2, 1, 2, 2]

        groups = np.arange(8)

        model = gee.GEE(endog, exog, groups, family=families.Binomial())
        result = model.fit(cov_type="naive", start_params=[-3.29583687, 2.19722458])

        marg = result.get_margeff()

        assert_allclose(marg.margeff, np.r_[0.4119796])
        assert_allclose(marg.margeff_se, np.r_[0.1379962], rtol=1e-6)

    def test_margins_multinomial(self):
        # Check marginal effects for a 2-class multinomial GEE fit,
        # which should be equivalent to logistic regression.  Comparison
        # comes from Stata.

        endog = np.r_[0, 0, 0, 0, 1, 1, 1, 1]
        exog = np.ones((8, 2))
        exog[:, 1] = np.r_[1, 2, 1, 1, 2, 1, 2, 2]

        groups = np.arange(8)

        model = gee.NominalGEE(endog, exog, groups)
        result = model.fit(cov_type="naive", start_params=[3.295837, -2.197225])

        marg = result.get_margeff()

        assert_allclose(marg.margeff, np.r_[-0.41197961], rtol=1e-5)
        assert_allclose(marg.margeff_se, np.r_[0.1379962], rtol=1e-6)

    @pytest.mark.parametrize("k_exog", [2, 3])
    def test_margins_multinomial_three_categories(self, k_exog):
        # The marginal effects of a response with three categories have one
        # column per category. With two covariates they were wrong, with
        # three they raised a ValueError. The derivative with respect to the
        # expanded design is not available.
        rng = np.random.default_rng(3297)
        n = 120
        exog = np.column_stack((np.ones(n), rng.standard_normal((n, k_exog - 1))))
        endog = rng.integers(0, 3, size=n)
        groups = np.repeat(np.arange(n // 3), 3)

        model = gee.NominalGEE(endog, exog, groups)
        result = model.fit()
        assert result.get_margeff().margeff.shape == (k_exog - 1, 3)
        msg = "only available for a binary response"
        with pytest.raises(NotImplementedError, match=msg):
            model.mean_deriv_exog(model.exog, result.params.values)

    def test_margins_ordinal_three_categories(self):
        # The marginal effects of a response with three categories have one
        # column per category, the derivatives of the probabilities
        # F(a_{j-1} + x'b) - F(a_j + x'b) of the categories averaged over the
        # observations. They had rows for the threshold indicators and
        # averaged the derivatives of P(y > c_j) over the thresholds, with a
        # FutureWarning. The second regressor is a count, treated as
        # continuous by default.
        rng = np.random.default_rng(3297)
        n = 120
        exog = np.column_stack((rng.standard_normal(n), rng.integers(0, 5, size=n)))
        latent = exog @ [1.0, -0.5] + rng.logistic(size=n)
        endog = np.digitize(latent, [-1.5, -0.2])
        groups = np.repeat(np.arange(n // 3), 3)
        result = gee.OrdinalGEE(endog, exog, groups).fit()
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            marg = result.get_margeff()
        assert marg.margeff.shape == (2, 3)

        params = np.asarray(result.params)
        prob = 1 / (1 + np.exp(-(params[:2] + (exog @ params[2:])[:, None])))
        dens = np.column_stack((np.zeros(n), prob * (1 - prob), np.zeros(n)))
        dprob = (dens[:, :-1] - dens[:, 1:]).mean(0)
        assert_allclose(marg.margeff, params[2:, None] * dprob, rtol=1e-10)

    @pytest.mark.parametrize(
        "kwargs",
        [{}, {"at": "mean"}, {"method": "eydx"}, {"atexog": {1: 0.5}}],
    )
    def test_margins_ordinal_binary(self, kwargs):
        # For a binary response, OrdinalGEE models P(y > c) = expit(a + x'b)
        # like a binomial GEE with a constant, and the marginal effects
        # agree, without a warning
        rng = np.random.default_rng(3297)
        n = 120
        exog = rng.standard_normal((n, 2))
        latent = exog @ [1.0, -0.5] + rng.logistic(size=n)
        endog = 1.0 * (latent > 0.5)
        groups = np.repeat(np.arange(n // 3), 3)
        res_ord = gee.OrdinalGEE(endog, exog, groups).fit(ctol=1e-10)
        res_bin = gee.GEE(
            endog, tools.add_constant(exog), groups, family=families.Binomial()
        ).fit(ctol=1e-10)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            marg = res_ord.get_margeff(**kwargs)
        marg_bin = res_bin.get_margeff(**kwargs)
        # rtol: both fits are solved to ctol=1e-10
        assert_allclose(marg.margeff, marg_bin.margeff, rtol=1e-8)
        assert_allclose(marg.margeff_se, marg_bin.margeff_se, rtol=1e-8)

    @pytest.mark.smoke
    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_nominal_plot(self, close_figures):
        endog = np.r_[0, 0, 0, 0, 1, 1, 1, 1]
        exog = np.ones((8, 2))
        exog[:, 1] = np.r_[1, 2, 1, 1, 2, 1, 2, 2]

        groups = np.arange(8)

        model = gee.NominalGEE(endog, exog, groups)
        result = model.fit(cov_type="naive", start_params=[3.295837, -2.197225])

        import matplotlib.pyplot as plt

        fig = result.plot_distribution()
        assert_equal(isinstance(fig, plt.Figure), True)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_nominal_plot_means(self, close_figures):
        # Variables that are not given are held at their means, here the
        # constant at 1 and x2 at the mean of x2
        import matplotlib.pyplot as plt

        rng = np.random.default_rng(5283)
        n = 300
        exog = pd.DataFrame(
            {
                "const": np.ones(n),
                "x1": rng.standard_normal(n) + 1.0,
                "x2": rng.uniform(0, 2, size=n),
            }
        )
        endog = rng.integers(0, 3, size=n)
        groups = np.repeat(np.arange(n // 3), 3)
        result = gee.NominalGEE(endog, exog, groups).fit()

        fig, ax = plt.subplots()
        result.plot_distribution(ax=ax, exog_values=[{}, {"x1": 0.5}])
        coef = np.asarray(result.params).reshape(2, 3)
        means = exog.mean(axis=0).to_numpy()
        for line, x1 in zip(ax.lines, [means[1], 0.5], strict=True):
            eta = coef @ np.r_[1.0, x1, means[2]]
            prob = np.exp(eta) / (1 + np.exp(eta).sum())
            expected = np.r_[prob, 1 - prob.sum()]
            assert_allclose(line.get_xydata()[:, 0], [0, 1, 2])
            assert_allclose(line.get_xydata()[:, 1], expected, rtol=1e-10)

    def test_margins_poisson(self):
        # Check marginal effects for a Poisson GEE fit.

        endog = np.r_[10, 15, 12, 13, 20, 18, 26, 29]
        exog = np.ones((8, 2))
        exog[:, 1] = np.r_[0, 0, 0, 0, 1, 1, 1, 1]

        groups = np.arange(8)

        model = gee.GEE(endog, exog, groups, family=families.Poisson())
        result = model.fit(cov_type="naive", start_params=[2.52572864, 0.62057649])

        marg = result.get_margeff()

        assert_allclose(marg.margeff, np.r_[11.0928], rtol=1e-6)
        assert_allclose(marg.margeff_se, np.r_[3.269015], rtol=1e-6)

    @pytest.mark.parametrize(
        "method, dummy, count",
        [
            ("dydx", False, False),
            ("eyex", False, False),
            ("dyex", False, False),
            ("eydx", False, False),
            ("dydx", True, False),
            ("dydx", False, True),
            ("eydx", True, True),
        ],
    )
    def test_margins_poisson_closed_form(self, method, dummy, count):
        # Average marginal effects of a Poisson GEE with log link, against
        # their closed forms in the estimated parameters. Columns: constant,
        # two continuous variables, a dummy and a count variable.
        rng = np.random.default_rng(4158)
        n = 200
        exog = np.column_stack(
            [
                np.ones(n),
                rng.uniform(0.5, 2, size=(n, 2)),
                rng.integers(0, 2, size=n),
                rng.integers(0, 5, size=n),
            ]
        )
        endog = rng.poisson(np.exp(exog @ [-0.3, 0.4, -0.3, 0.5, 0.1]))
        groups = np.repeat(np.arange(n // 4), 4)
        model = gee.GEE(
            endog,
            exog,
            groups,
            family=families.Poisson(),
            cov_struct=cov_struct.Exchangeable(),
        )
        result = model.fit()
        b = result.params
        mu = np.exp(exog @ b)

        expected = {
            "dydx": b * mu.mean(),
            "eyex": b * exog.mean(0),
            "dyex": b * (mu[:, None] * exog).mean(0),
            "eydx": b.copy(),
        }[method]
        if dummy:
            # difference of the means with the dummy at 1 and at 0, or of
            # their logarithms
            if method == "dydx":
                mu0 = np.exp(exog @ b - b[3] * exog[:, 3])
                expected[3] = (mu0 * (np.exp(b[3]) - 1)).mean()
            else:
                expected[3] = b[3]
        if count:
            # half the difference of the means at count + 1 and count - 1
            if method == "dydx":
                expected[4] = (mu * np.sinh(b[4])).mean()
            else:
                expected[4] = b[4]

        marg = result.get_margeff(method=method, dummy=dummy, count=count)
        assert_allclose(marg.margeff, expected[1:], rtol=1e-10)

    @pytest.mark.parametrize("dtype", [int, str])
    def test_multinomial_input_type(self, dtype):
        """
        Check the 2-class multinomial (nominal) GEE fit against
        logistic regression.
        """

        endog = np.r_[0, 0, 0, 0, 1, 1, 1, 1]
        exog = np.ones((8, 2))
        exog[:, 1] = np.r_[1, 2, 1, 1, 2, 1, 2, 2]

        groups = np.arange(8)

        model = gee.NominalGEE(endog, exog, groups)
        results = model.fit(cov_type="naive", start_params=[3.295837, -2.197225])

        # Ensure the correct type is used
        groups = groups.astype(dtype)
        # Check that groups can be strings
        logit_model = gee.GEE(endog, exog, groups, family=families.Binomial())
        logit_results = logit_model.fit(cov_type="naive")

        assert_allclose(results.params, -logit_results.params, rtol=1e-5)
        assert_allclose(results.bse, logit_results.bse, rtol=1e-5)

    def test_weighted(self):

        # Simple check where the answer can be computed by hand.
        exog = np.ones(20)
        weights = np.ones(20)
        weights[0:10] = 2
        endog = np.zeros(20)
        endog[0:10] += 1
        groups = np.kron(np.arange(10), np.r_[1, 1])
        model = gee.GEE(endog, exog, groups, weights=weights)
        result = model.fit()
        assert_allclose(result.params, np.r_[2 / 3.0])

        # Comparison against stata using groups with different sizes.
        weights = np.ones(20)
        weights[10:] = 2
        endog = np.r_[1, 2, 3, 2, 3, 4, 3, 4, 5, 4, 5, 6, 5, 6, 7, 6, 7, 8, 7, 8]
        exog1 = np.r_[1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 3, 3, 3, 3]
        groups = np.r_[1, 1, 2, 2, 2, 2, 4, 4, 5, 5, 6, 6, 6, 6, 8, 8, 9, 9, 10, 10]
        exog = np.column_stack((np.ones(20), exog1))

        # Comparison using independence model
        model = gee.GEE(
            endog, exog, groups, weights=weights, cov_struct=cov_struct.Independence()
        )
        g = np.mean([2, 4, 2, 2, 4, 2, 2, 2])
        fac = 20 / float(20 - g)
        result = model.fit(ddof_scale=0, scaling_factor=fac)

        assert_allclose(result.params, np.r_[1.247573, 1.436893], atol=1e-6)
        assert_allclose(result.scale, 1.808576)

        # Stata multiples robust SE by sqrt(N / (N - g)), where N is
        # the total sample size and g is the average group size.
        assert_allclose(result.bse, np.r_[0.895366, 0.3425498], atol=1e-5)

        # Comparison using exchangeable model
        # Smoke test for now
        model = gee.GEE(
            endog, exog, groups, weights=weights, cov_struct=cov_struct.Exchangeable()
        )
        model.fit(ddof_scale=0)

    def test_binomial_trials(self):
        # GEE does not use the numbers of trials of a binomial endog with two
        # columns, which fit the proportions as if each had one trial.
        # The proportions with the numbers of trials as weights give the
        # binomial GLM.
        from statsmodels.genmod.generalized_linear_model import GLM

        rng = np.random.default_rng(1520)
        n = 120
        exog = np.column_stack((np.ones(n), rng.normal(size=n)))
        groups = np.repeat(np.arange(30), 4)
        trials = rng.integers(1, 10, size=n)
        success = rng.binomial(trials, 1 / (1 + np.exp(-exog @ [0.2, 0.5])))
        endog = np.column_stack((success, trials - success)).astype(float)
        fam = families.Binomial()

        with pytest.raises(ValueError, match="numbers of trials"):
            gee.GEE(endog, exog, groups, family=fam)

        result = gee.GEE(
            success / trials, exog, groups, family=fam, weights=trials
        ).fit()
        result_glm = GLM(endog, exog, family=fam).fit()
        # GEE stops when the norm of the score is below ctol=1e-6
        assert_allclose(result.params, result_glm.params, rtol=1e-6)

        # with one trial per row, the two columns are the binary endog
        endog1 = np.column_stack((success > 0, success == 0)).astype(float)
        result1 = gee.GEE(endog1, exog, groups, family=fam).fit()
        result2 = gee.GEE(endog1[:, 0], exog, groups, family=fam).fit()
        assert_allclose(result1.params, result2.params, rtol=1e-12)
        assert_allclose(result1.bse, result2.bse, rtol=1e-12)

    # This is in the release announcement for version 0.6.
    def test_poisson_epil(self):

        cur_dir = Path(__file__).resolve().parent
        fname = Path(cur_dir).joinpath("results", "epil.csv")
        data = pd.read_csv(fname)

        fam = families.Poisson()
        ind = cov_struct.Independence()
        mod1 = gee.GEE.from_formula(
            "y ~ age + trt + base", data["subject"], data, cov_struct=ind, family=fam
        )
        rslt1 = mod1.fit(cov_type="naive")

        # Coefficients should agree with GLM
        from statsmodels.genmod.generalized_linear_model import GLM

        mod2 = GLM.from_formula("y ~ age + trt + base", data, family=families.Poisson())
        rslt2 = mod2.fit()

        # do not use wrapper, asserts_xxx do not work
        rslt1 = rslt1._results
        rslt2 = rslt2._results

        assert_allclose(rslt1.params, rslt2.params, rtol=1e-6, atol=1e-6)
        assert_allclose(rslt1.bse, rslt2.bse, rtol=1e-6, atol=1e-6)

    def test_missing(self):
        # Test missing data handling for calling from the api.  Missing
        # data handling does not currently work for formulas.

        rs = np.random.RandomState(34234)
        endog = rs.normal(size=100)
        exog = rs.normal(size=(100, 3))
        exog[:, 0] = 1
        groups = np.kron(lrange(20), np.ones(5))

        endog[0] = np.nan
        endog[5:7] = np.nan
        exog[10:12, 1] = np.nan

        mod1 = gee.GEE(endog, exog, groups, missing="drop")
        rslt1 = mod1.fit()

        assert_almost_equal(len(mod1.endog), 95)
        assert_almost_equal(np.asarray(mod1.exog.shape), np.r_[95, 3])

        ii = np.isfinite(endog) & np.isfinite(exog).all(1)

        mod2 = gee.GEE(endog[ii], exog[ii, :], groups[ii], missing="none")
        rslt2 = mod2.fit()

        assert_almost_equal(rslt1.params, rslt2.params)
        assert_almost_equal(rslt1.bse, rslt2.bse)

    @pytest.mark.thread_unsafe(reason="changes the global formula engine")
    @pytest.mark.parametrize("engine", ["patsy", "formulaic"])
    @pytest.mark.parametrize(
        "extra", ["weights", "weights_series", "dep_data_names", "dep_data_formula"]
    )
    def test_missing_formula_weights_dep_data(self, extra, engine, monkeypatch):
        # from_formula drops the rows with a missing value in a variable of
        # the formula; weights and dep_data lose the same rows
        from statsmodels.formula import options as formula_options

        pytest.importorskip(engine)
        monkeypatch.setattr(formula_options, "formula_engine", engine)
        rng = np.random.default_rng(5132)
        n = 200
        df = pd.DataFrame(
            {
                "y": rng.normal(size=n),
                "x1": rng.normal(size=n),
                "x2": rng.normal(size=n),
                "g": np.repeat(np.arange(n // 4), 4),
                "sub": np.repeat(np.arange(n // 2), 2),
            }
        )
        df.loc[[3, 50], "x1"] = np.nan
        df.loc[17, "y"] = np.nan
        ix = df.dropna().index.to_numpy()
        assert len(ix) == n - 3
        weights = rng.uniform(0.5, 2, size=n)

        # each model gets its own dependence structure
        if extra.startswith("weights"):
            kwargs = {"cov_struct": cov_struct.Exchangeable()}
            kwargs_complete = {
                "cov_struct": cov_struct.Exchangeable(),
                "weights": weights[ix],
            }
            if extra == "weights":
                kwargs["weights"] = weights
            else:
                kwargs["weights"] = pd.Series(weights, index=df.index)
        else:
            dep_data = ["sub"] if extra == "dep_data_names" else "0 + sub"
            kwargs = {"cov_struct": cov_struct.Nested(), "dep_data": dep_data}
            kwargs_complete = {"cov_struct": cov_struct.Nested(), "dep_data": dep_data}

        formula = "y ~ x1 + x2"
        result = gee.GEE.from_formula(formula, "g", df, **kwargs).fit()
        df_complete = df.loc[ix]
        model_complete = gee.GEE.from_formula(formula, "g", df_complete, **kwargs_complete)
        result_complete = model_complete.fit()
        assert_equal(result.model.nobs, n - 3)
        assert_allclose(result.params, result_complete.params, rtol=1e-10)
        assert_allclose(result.bse, result_complete.bse, rtol=1e-10)
        assert_allclose(
            result.model.cov_struct.dep_params,
            result_complete.model.cov_struct.dep_params,
            rtol=1e-10,
        )

    def test_missing_formula(self):
        # Test missing data handling for formulas.

        rs = np.random.RandomState(34234)
        endog = rs.normal(size=100)
        exog1 = rs.normal(size=100)
        exog2 = rs.normal(size=100)
        exog3 = rs.normal(size=100)
        groups = np.kron(lrange(20), np.ones(5))

        endog[0] = np.nan
        endog[5:7] = np.nan
        exog2[10:12] = np.nan

        data0 = pd.DataFrame(
            {
                "endog": endog,
                "exog1": exog1,
                "exog2": exog2,
                "exog3": exog3,
                "groups": groups,
            }
        )

        for k in 0, 1:
            data = data0.copy()
            kwargs = {}
            if k == 1:
                data["offset"] = 0
                data["time"] = 0
                kwargs["offset"] = "offset"
                kwargs["time"] = "time"

            mod1 = gee.GEE.from_formula(
                "endog ~ exog1 + exog2 + exog3",
                groups="groups",
                data=data,
                missing="drop",
                **kwargs,
            )
            rslt1 = mod1.fit()

            assert_almost_equal(len(mod1.endog), 95)
            assert_almost_equal(np.asarray(mod1.exog.shape), np.r_[95, 4])

            data = data.dropna()

            kwargs = {}
            if k == 1:
                kwargs["offset"] = data["offset"]
                kwargs["time"] = data["time"]

            mod2 = gee.GEE.from_formula(
                "endog ~ exog1 + exog2 + exog3",
                groups=data["groups"],
                data=data,
                missing="none",
                **kwargs,
            )
            rslt2 = mod2.fit()

            assert_almost_equal(rslt1.params.values, rslt2.params.values)
            assert_almost_equal(rslt1.bse.values, rslt2.bse.values)

    def test_missing_formula_exposure(self):
        # An exposure given as a column name loses the rows that from_formula
        # drops for missing values, and is the logarithm of an offset.
        rng = np.random.default_rng(5512)
        n = 100
        data = pd.DataFrame(
            {
                "x": rng.normal(size=n),
                "g": np.repeat(np.arange(20), 5),
                "expo": rng.uniform(1, 3, size=n),
            }
        )
        data["y"] = rng.poisson(data["expo"] * np.exp(0.2 + 0.3 * data["x"]))
        data["y"] = data["y"].astype(float)
        data.loc[[3, 17, 50], "x"] = np.nan

        fam = families.Poisson()
        mod1 = gee.GEE.from_formula(
            "y ~ x", "g", data, family=fam, exposure="expo", missing="drop"
        )
        rslt1 = mod1.fit()

        data = data.dropna()
        exog = np.column_stack((np.ones(len(data)), data["x"]))
        mod2 = gee.GEE(
            data["y"].to_numpy(),
            exog,
            data["g"].to_numpy(),
            family=fam,
            offset=np.log(data["expo"].to_numpy()),
        )
        rslt2 = mod2.fit()

        assert_equal(mod1.nobs, 97)
        assert_allclose(rslt1.params.to_numpy(), rslt2.params, rtol=1e-10)
        assert_allclose(rslt1.bse.to_numpy(), rslt2.bse, rtol=1e-10)

    @pytest.mark.parametrize("k1", [False, True])
    @pytest.mark.parametrize("k2", [False, True])
    def test_invalid_args(self, k1, k2):

        for j in range(3):

            p = [20, 20, 20]
            p[j] = 18

            endog = np.zeros(p[0])
            exog = np.zeros((p[1], 2))

            kwargs = {}
            kwargs["groups"] = np.zeros(p[2])
            if k1:
                kwargs["exposure"] = np.ones(18)
            if k2:
                kwargs["time"] = np.zeros(18)
            with pytest.raises(ValueError):
                gee.GEE(endog, exog, **kwargs)

    @pytest.mark.parametrize("name", ["endog", "time", "offset", "exposure"])
    def test_invalid_args_size(self, name):
        # Each argument needs one value per observation. GLM already rejects
        # a one-dimensional offset or exposure of the wrong length, GEE also
        # rejects two columns of the right length.
        n = 20
        kwargs = {
            "endog": np.ones(n),
            "exog": np.ones((n, 1)),
            "groups": np.repeat(np.arange(10), 2),
        }
        if name == "time":
            kwargs["time"] = np.zeros(n - 2)
        else:
            kwargs[name] = np.ones((n, 2))
        if name == "exposure":
            kwargs["family"] = families.Poisson()
        if name == "endog":
            match = "Leading dimension of 'exog'"
        else:
            match = f"'{name}' and 'endog' should have the same"
        with pytest.raises(ValueError, match=match):
            gee.GEE(**kwargs)

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"family": families.Poisson}, "`family` must be a genmod family"),
            ({"cov_struct": cov_struct.Exchangeable}, "`cov_struct` must be a genmod"),
            ({"constraint": (np.ones((1, 3)),)}, "`constraint` must be a 2-tuple"),
            ({"constraint": (np.ones((1, 2)), np.zeros(1))}, "same number of columns"),
            ({"constraint": (np.eye(3), np.zeros((3, 3)))}, "must be a vector"),
            ({"constraint": (np.eye(3), np.zeros(2))}, "must equal the length"),
        ],
    )
    def test_invalid_model_args(self, kwargs, match):
        rng = np.random.default_rng(3291)
        endog = rng.poisson(2, size=20).astype(float)
        exog = np.column_stack((np.ones(20), rng.normal(size=(20, 2))))
        groups = np.repeat(np.arange(5), 4)
        with warnings.catch_warnings():
            # a family class instead of an instance has a property as link,
            # which the link check before the type check warns about
            warnings.simplefilter("ignore", DomainWarning)
            with pytest.raises(ValueError, match=match):
                gee.GEE(endog, exog, groups, **kwargs)

    def test_unsafe_link_warns(self):
        # A link that does not respect the domain of the family warns. With
        # independence working dependence, the estimates are those of GLM.
        from statsmodels.genmod.generalized_linear_model import GLM

        rng = np.random.default_rng(8721)
        n = 100
        exog = np.column_stack((np.ones(n), rng.uniform(1, 2, size=n)))
        endog = rng.poisson(exog @ [2.0, 1.0]).astype(float)
        groups = np.repeat(np.arange(25), 4)
        family = families.Poisson(link=families.links.Identity())

        msg = "The Identity link function does not respect the domain of the Poisson"
        with pytest.warns(DomainWarning, match=msg) as record:
            model = gee.GEE(endog, exog, groups, family=family)
        # GEE warns once, at the line of the caller; GLM.__init__ does not warn
        # again
        record = [w for w in record if issubclass(w.category, DomainWarning)]
        assert len(record) == 1
        assert Path(record[0].filename) == Path(__file__)
        # nor does the GLM that gives the starting values
        with warnings.catch_warnings():
            warnings.simplefilter("error", DomainWarning)
            result = model.fit()
        with pytest.warns(DomainWarning, match=msg):
            result_glm = GLM(endog, exog, family=family).fit()
        # GEE stops when the norm of the score is below ctol=1e-6
        assert_allclose(result.params, result_glm.params, rtol=1e-5)

    def test_endog_outside_support_warns_once(self):
        # Costs with some zeros are outside of the support of the Gamma
        # family. GLM.__init__ warns when the GEE is created, and the GLM that
        # gives the starting values in fit does not warn again. With
        # independence working dependence, the estimates are those of GLM.
        from statsmodels.genmod.generalized_linear_model import GLM

        rng = np.random.default_rng(2741)
        n = 200
        exog = np.column_stack((np.ones(n), rng.standard_normal(n)))
        endog = rng.gamma(2.0, np.exp(exog @ [1.0, 0.3]) / 2.0)
        endog[::10] = 0.0
        groups = np.repeat(np.arange(50), 4)
        family = families.Gamma(link=families.links.Log())

        msg = "endog has 20 values outside of the support of the Gamma family"
        with pytest.warns(DomainWarning, match=msg) as record:
            model = gee.GEE(endog, exog, groups, family=family)
        record = [w for w in record if issubclass(w.category, DomainWarning)]
        assert len(record) == 1
        with warnings.catch_warnings():
            warnings.simplefilter("error", DomainWarning)
            result = model.fit()
        with pytest.warns(DomainWarning, match=msg):
            result_glm = GLM(endog, exog, family=family).fit()
        # GEE stops when the norm of the score is below ctol=1e-6
        assert_allclose(result.params, result_glm.params, rtol=1e-5)

    def test_default_time(self):
        # Check that the time defaults work correctly.

        endog, exog, group = load_data("gee_logistic_1.csv")

        # Time values for the autoregressive model
        T = np.zeros(len(endog))
        idx = set(group)
        for ii in idx:
            jj = np.flatnonzero(group == ii)
            T[jj] = lrange(len(jj))

        family = families.Binomial()
        va = cov_struct.Autoregressive(grid=False)

        md1 = gee.GEE(endog, exog, group, family=family, cov_struct=va)
        mdf1 = md1.fit()

        md2 = gee.GEE(endog, exog, group, time=T, family=family, cov_struct=va)
        mdf2 = md2.fit()

        assert_almost_equal(mdf1.params, mdf2.params, decimal=6)
        assert_almost_equal(mdf1.standard_errors(), mdf2.standard_errors(), decimal=6)

    @pytest.mark.parametrize("kind", ["list", "Series", "DataFrame"])
    def test_time_weights_array_like(self, kind):
        # time and weights are array_like, the results are those of ndarrays
        rng = np.random.default_rng(7310)
        n = 120
        groups = np.repeat(np.arange(30), 4)
        time = np.tile([0, 1, 3, 4], 30)
        exog = np.column_stack((np.ones(n), rng.normal(size=n)))
        endog = exog @ [1.0, 0.5] + rng.normal(size=n)
        endog += 0.8 * np.repeat(rng.normal(size=30), 4)
        weights = rng.uniform(1, 2, size=n)

        def convert(x):
            if kind == "list":
                return list(x)
            elif kind == "DataFrame" and x.dtype.kind == "i":
                return pd.DataFrame({"t": x})
            return pd.Series(x)

        # the autoregressive and unstructured structures use time but not
        # weights, unstructured needs integer times
        unstr_time = np.tile(np.arange(4), 30)
        for make_cs, kwargs in [
            (lambda: cov_struct.Autoregressive(grid=False), {"time": time}),
            (cov_struct.Unstructured, {"time": unstr_time}),
            (cov_struct.Exchangeable, {"weights": weights}),
        ]:
            kwargs_kind = {key: convert(val) for key, val in kwargs.items()}
            model = gee.GEE(endog, exog, groups, cov_struct=make_cs(), **kwargs)
            expected = model.fit()
            model = gee.GEE(endog, exog, groups, cov_struct=make_cs(), **kwargs_kind)
            result = model.fit()
            assert_allclose(result.params, expected.params, rtol=1e-12)
            assert_allclose(result.bse, expected.bse, rtol=1e-12)
            assert_allclose(
                result.cov_struct.dep_params,
                expected.cov_struct.dep_params,
                rtol=1e-12,
            )

    def test_time_two_columns(self):
        # time can have one row per observation and several columns, such as
        # coordinates. The default distance of the autoregressive structure
        # is the sum of the absolute differences of the columns. Both columns
        # increase within each group, so it is the absolute difference of
        # their sums, and the fit equals the one with the sums as time.
        rng = np.random.default_rng(5318)
        n_groups, size = 50, 5
        groups = np.repeat(np.arange(n_groups), size)
        time = np.column_stack(
            (np.tile(np.arange(size), n_groups), np.tile([0, 2, 3, 5, 8], n_groups))
        )
        exog = np.column_stack((np.ones(n_groups * size), rng.normal(size=groups.size)))
        dist = time.sum(1)[:size]
        corr = 0.8 ** np.abs(dist[:, None] - dist[None, :])
        errors = rng.normal(size=(n_groups, size)) @ np.linalg.cholesky(corr).T
        endog = exog @ [1.0, 0.5] + errors.ravel()

        results = []
        for t in [time, time.sum(1)]:
            model = gee.GEE(
                endog,
                exog,
                groups,
                time=t,
                cov_struct=cov_struct.Autoregressive(grid=False),
            )
            results.append(model.fit())
        result, expected = results
        assert_equal(result.model.time, time)
        assert_allclose(result.params, expected.params, rtol=1e-10)
        assert_allclose(result.bse, expected.bse, rtol=1e-10)
        assert_allclose(
            result.cov_struct.dep_params, expected.cov_struct.dep_params, rtol=1e-10
        )

    @pytest.mark.parametrize("name", ["offset", "exposure"])
    @pytest.mark.parametrize("kind", ["ndarray", "DataFrame"])
    def test_offset_exposure_one_column(self, name, kind):
        # An offset or exposure with one column is used as the 1d array
        rng = np.random.default_rng(2876)
        n = 120
        groups = np.repeat(np.arange(30), 4)
        exog = np.column_stack((np.ones(n), rng.normal(size=n)))
        values = rng.uniform(0.5, 2.0, size=n)
        endog = rng.poisson(values * np.exp(exog @ [0.2, 0.3])).astype(float)
        if name == "offset":
            values = np.log(values)
        column = values[:, None] if kind == "ndarray" else pd.DataFrame({"v": values})

        results = []
        for value in [values, column]:
            model = gee.GEE(
                endog,
                exog,
                groups,
                family=families.Poisson(),
                cov_struct=cov_struct.Exchangeable(),
                **{name: value},
            )
            results.append(model.fit())
        expected, result = results
        assert_equal(getattr(model, name).ndim, 1)
        assert_allclose(result.params, expected.params, rtol=1e-12)
        assert_allclose(result.bse, expected.bse, rtol=1e-12)
        assert_allclose(result.fittedvalues, expected.fittedvalues, rtol=1e-12)

    def test_logistic(self):
        # R code for comparing results:

        # library(gee)
        # Z = read.csv("results/gee_logistic_1.csv", header=FALSE)
        # Y = Z[,2]
        # Id = Z[,1]
        # X1 = Z[,3]
        # X2 = Z[,4]
        # X3 = Z[,5]

        # mi = gee(Y ~ X1 + X2 + X3, id=Id, family=binomial,
        #         corstr="independence")
        # smi = summary(mi)
        # u = coefficients(smi)
        # cfi = paste(u[,1], collapse=",")
        # sei = paste(u[,4], collapse=",")

        # me = gee(Y ~ X1 + X2 + X3, id=Id, family=binomial,
        #         corstr="exchangeable")
        # sme = summary(me)
        # u = coefficients(sme)
        # cfe = paste(u[,1], collapse=",")
        # see = paste(u[,4], collapse=",")

        # ma = gee(Y ~ X1 + X2 + X3, id=Id, family=binomial,
        #         corstr="AR-M")
        # sma = summary(ma)
        # u = coefficients(sma)
        # cfa = paste(u[,1], collapse=",")
        # sea = paste(u[,4], collapse=",")

        # sprintf("cf = [[%s],[%s],[%s]]", cfi, cfe, cfa)
        # sprintf("se = [[%s],[%s],[%s]]", sei, see, sea)

        endog, exog, group = load_data("gee_logistic_1.csv")

        # Time values for the autoregressive model
        T = np.zeros(len(endog))
        idx = set(group)
        for ii in idx:
            jj = np.flatnonzero(group == ii)
            T[jj] = lrange(len(jj))

        family = families.Binomial()
        ve = cov_struct.Exchangeable()
        vi = cov_struct.Independence()
        # R gee averages the residual products as grid=True
        va = cov_struct.Autoregressive(grid=True)

        # From R gee
        cf = [
            [0.0167272965285882, 1.13038654425893, -1.86896345082962, 1.09397608331333],
            [0.0178982283915449, 1.13118798191788, -1.86133518416017, 1.08944256230299],
            [0.0109621937947958, 1.13226505028438, -1.88278757333046, 1.09954623769449],
        ]
        se = [
            [
                0.127291720283049,
                0.166725808326067,
                0.192430061340865,
                0.173141068839597,
            ],
            [
                0.127045031730155,
                0.165470678232842,
                0.192052750030501,
                0.173174779369249,
            ],
            [
                0.127240302296444,
                0.170554083928117,
                0.191045527104503,
                0.169776150974586,
            ],
        ]

        for j, v in enumerate((vi, ve, va)):
            md = gee.GEE(endog, exog, group, T, family, v)
            mdf = md.fit()
            assert_almost_equal(mdf.params, cf[j], decimal=6)
            assert_almost_equal(mdf.standard_errors(), se[j], decimal=6)

        # Test with formulas
        D = np.concatenate((endog[:, None], group[:, None], exog[:, 1:]), axis=1)
        D = pd.DataFrame(D)
        D.columns = [
            "Y",
            "Id",
        ] + [f"X{k + 1:d}" for k in range(exog.shape[1] - 1)]
        for j, v in enumerate((vi, ve)):
            md = gee.GEE.from_formula(
                "Y ~ X1 + X2 + X3", "Id", D, family=family, cov_struct=v
            )
            mdf = md.fit()
            assert_almost_equal(mdf.params, cf[j], decimal=6)
            assert_almost_equal(mdf.standard_errors(), se[j], decimal=6)

    def test_autoregressive(self):

        dep_params_true = [0, 0.589208623896, 0.559823804948]

        params_true = [
            [1.08043787, 1.12709319, 0.90133927],
            [0.9613677, 1.05826987, 0.90832055],
            [1.05370439, 0.96084864, 0.93923374],
        ]

        rs = np.random.RandomState(342837482)

        num_group = 100
        ar_param = 0.5
        k = 3

        ga = families.Gaussian()

        for gsize in 1, 2, 3:

            ix = np.arange(gsize)[:, None] - np.arange(gsize)[None, :]
            ix = np.abs(ix)
            cmat = ar_param**ix
            cmat_r = np.linalg.cholesky(cmat)

            endog = []
            exog = []
            groups = []
            for i in range(num_group):
                x = rs.normal(size=(gsize, k))
                exog.append(x)
                expval = x.sum(1)
                errors = np.dot(cmat_r, rs.normal(size=gsize))
                endog.append(expval + errors)
                groups.append(i * np.ones(gsize))

            endog = np.concatenate(endog)
            groups = np.concatenate(groups)
            exog = np.concatenate(exog, axis=0)

            ar = cov_struct.Autoregressive(grid=False)
            md = gee.GEE(endog, exog, groups, family=ga, cov_struct=ar)
            mdf = md.fit()
            assert_almost_equal(ar.dep_params, dep_params_true[gsize - 1])
            assert_almost_equal(mdf.params, params_true[gsize - 1])

    def test_post_estimation(self):

        family = families.Gaussian()
        endog, exog, group = load_data("gee_linear_1.csv")

        ve = cov_struct.Exchangeable()

        md = gee.GEE(endog, exog, group, None, family, ve)
        mdf = md.fit()

        assert_almost_equal(np.dot(exog, mdf.params), mdf.fittedvalues)
        assert_almost_equal(endog - np.dot(exog, mdf.params), mdf.resid)

    def test_scoretest(self):
        # Regression tests

        rs = np.random.RandomState(6432)
        n = 200  # Must be divisible by 4
        exog = rs.normal(size=(n, 4))
        endog = exog[:, 0] + exog[:, 1] + exog[:, 2]
        endog += 3 * rs.normal(size=n)
        group = np.kron(np.arange(n / 4), np.ones(4))

        # Test under the null.
        L = np.array([[1.0, -1, 0, 0]])
        R = np.array(
            [
                0.0,
            ]
        )
        family = families.Gaussian()
        va = cov_struct.Independence()
        mod1 = gee.GEE(
            endog, exog, group, family=family, cov_struct=va, constraint=(L, R)
        )
        res1 = mod1.fit()
        assert_almost_equal(res1.score_test()["statistic"], 1.08126334)
        assert_almost_equal(res1.score_test()["p-value"], 0.2984151086)

        # Test under the alternative.
        L = np.array([[1.0, -1, 0, 0]])
        R = np.array(
            [
                1.0,
            ]
        )
        family = families.Gaussian()
        va = cov_struct.Independence()
        mod2 = gee.GEE(
            endog, exog, group, family=family, cov_struct=va, constraint=(L, R)
        )
        res2 = mod2.fit()
        assert_almost_equal(res2.score_test()["statistic"], 3.491110965)
        assert_almost_equal(res2.score_test()["p-value"], 0.0616991659)

        # Compare to Wald tests
        exog = rs.normal(size=(n, 2))
        L = np.array([[1, -1]])
        R = np.array([0.0])
        f = np.r_[1, -1]
        for i in range(10):
            endog = exog[:, 0] + (0.5 + i / 10.0) * exog[:, 1] + rs.normal(size=n)
            family = families.Gaussian()
            va = cov_struct.Independence()
            mod0 = gee.GEE(endog, exog, group, family=family, cov_struct=va)
            rslt0 = mod0.fit()
            family = families.Gaussian()
            va = cov_struct.Independence()
            mod1 = gee.GEE(
                endog, exog, group, family=family, cov_struct=va, constraint=(L, R)
            )
            res1 = mod1.fit()
            se = np.sqrt(np.dot(f, np.dot(rslt0.cov_params(), f)))
            wald_z = np.dot(f, rslt0.params) / se
            wald_p = 2 * norm.cdf(-np.abs(wald_z))
            score_p = res1.score_test()["p-value"]
            assert_array_less(np.abs(wald_p - score_p), 0.02)

    @pytest.mark.parametrize(
        "cov_struct", [cov_struct.Independence, cov_struct.Exchangeable]
    )
    def test_compare_score_test(self, cov_struct):

        rs = np.random.RandomState(6432)
        n = 200  # Must be divisible by 4
        exog = rs.normal(size=(n, 4))
        group = np.kron(np.arange(n / 4), np.ones(4))

        exog_sub = exog[:, [0, 3]]
        endog = exog_sub.sum(1) + 3 * rs.normal(size=n)

        L = np.asarray([[0, 1, 0, 0], [0, 0, 1, 0]])
        R = np.zeros(2)
        mod_lr = gee.GEE(endog, exog, group, constraint=(L, R), cov_struct=cov_struct())
        mod_lr.fit()

        mod_sub = gee.GEE(endog, exog_sub, group, cov_struct=cov_struct())
        res_sub = mod_sub.fit()

        for call_fit in [False, True]:
            mod = gee.GEE(endog, exog, group, cov_struct=cov_struct())
            if call_fit:
                # Should work with or without fitting the parent model
                mod.fit()
            score_results = mod.compare_score_test(res_sub)
            assert_almost_equal(
                score_results["statistic"], mod_lr.score_test_results["statistic"]
            )
            assert_almost_equal(
                score_results["p-value"], mod_lr.score_test_results["p-value"]
            )
            assert_almost_equal(score_results["df"], mod_lr.score_test_results["df"])

    def test_compare_score_test_warnings(self):

        rs = np.random.RandomState(6432)
        n = 200  # Must be divisible by 4
        exog = rs.normal(size=(n, 4))
        group = np.kron(np.arange(n / 4), np.ones(4))
        exog_sub = exog[:, [0, 3]]
        endog = exog_sub.sum(1) + 3 * rs.normal(size=n)

        # Mismatched cov_struct
        mod_sub = gee.GEE(endog, exog_sub, group, cov_struct=cov_struct.Exchangeable())
        res_sub = mod_sub.fit()
        mod = gee.GEE(endog, exog, group, cov_struct=cov_struct.Independence())
        with pytest.warns(UserWarning, match="Model and submodel have"):
            mod.compare_score_test(res_sub)  # smoketest

        # Mismatched family
        mod_sub = gee.GEE(endog, exog_sub, group, family=families.Gaussian())
        res_sub = mod_sub.fit()
        # endog has negative values, which are outside of the Poisson support
        with pytest.warns(DomainWarning, match="support of the Poisson"):
            mod = gee.GEE(endog, exog, group, family=families.Poisson())
        with pytest.warns(SpecificationWarning, match="Model and submodel have"):
            mod.compare_score_test(res_sub)  # smoketest

        # Mismatched size
        with pytest.raises(ValueError):
            mod_sub = gee.GEE(endog, exog_sub, group)
            res_sub = mod_sub.fit()
            mod = gee.GEE(endog[0:100], exog[:100, :], group[0:100])
            mod.compare_score_test(res_sub)  # smoketest

        # Mismatched weights
        w = rs.uniform(size=n)
        mod_sub = gee.GEE(endog, exog_sub, group, weights=w)
        res_sub = mod_sub.fit()
        mod = gee.GEE(endog, exog, group)
        with pytest.warns(SpecificationWarning, match="Model and submodel should"):
            mod.compare_score_test(res_sub)  # smoketest

        # Parent and submodel are the same dimension
        mod_sub = gee.GEE(endog, exog, group)
        res_sub = mod_sub.fit()
        mod = gee.GEE(endog, exog, group)
        with pytest.warns(SpecificationWarning, match="Model and submodel have"):
            mod.compare_score_test(res_sub)  # smoketest

    def test_compare_score_test_solver_fails(self):
        # The submodel has two columns, so its fit succeeds; the score test
        # solves for the three columns of the model, and that solver fails.
        endog, exog, group = _solver_fails_data()
        cs_sub = _WideDesignSolverFails()
        res_sub = gee.GEE(endog, exog[:, :2], group, cov_struct=cs_sub).fit()
        mod = gee.GEE(endog, exog, group, cov_struct=_WideDesignSolverFails())
        msg = "Singular matrix encountered in GEE score test"
        with pytest.warns(ConvergenceWarning, match=msg):
            assert mod.compare_score_test(res_sub) is None

    def test_solver_fails(self):
        # The solver fails for the three columns of the design, in the first
        # update of the parameters and again for their covariance. fit warns
        # about both and returns None.
        endog, exog, group = _solver_fails_data()
        mod = gee.GEE(endog, exog, group, cov_struct=_WideDesignSolverFails())
        msg = "Estimated covariance structure for GEE estimates is singular"
        with pytest.warns(ConvergenceWarning, match=msg):
            with pytest.warns(ConvergenceWarning, match="Singular matrix encountered"):
                assert mod.fit() is None

    def test_constraint_solver_fails(self):
        # The constrained model is fit with the two columns of the reduced
        # design; expanding the estimates to the three columns of the full
        # design solves again, and that solver fails.
        endog, exog, group = _solver_fails_data()
        constraint = (np.array([[0.0, 1.0, 1.0]]), np.zeros(1))
        mod = gee.GEE(
            endog,
            exog,
            group,
            cov_struct=_WideDesignSolverFails(),
            constraint=constraint,
        )
        with pytest.warns(ConvergenceWarning, match="Unable to estimate constrained"):
            with pytest.warns(ConvergenceWarning, match="Singular matrix") as record:
                assert mod.fit() is None
        # fit stops at the first failure
        assert sum("Singular matrix" in str(w.message) for w in record) == 1

    def test_constraint_covtype(self):
        # Test constraints with different cov types
        rs = np.random.RandomState(6432)
        n = 200
        exog = rs.normal(size=(n, 4))
        endog = exog[:, 0] + exog[:, 1] + exog[:, 2]
        endog += 3 * rs.normal(size=n)
        group = np.kron(np.arange(n / 4), np.ones(4))
        L = np.array([[1.0, -1, 0, 0]])
        R = np.array(
            [
                0.0,
            ]
        )
        family = families.Gaussian()
        va = cov_struct.Independence()
        for cov_type in "robust", "naive", "bias_reduced":
            model = gee.GEE(
                endog, exog, group, family=family, cov_struct=va, constraint=(L, R)
            )
            result = model.fit(cov_type=cov_type)
            result.standard_errors(cov_type=cov_type)
            assert_allclose(result.cov_robust.shape, np.r_[4, 4])
            assert_allclose(result.cov_naive.shape, np.r_[4, 4])
            if cov_type == "bias_reduced":
                assert_allclose(result.cov_robust_bc.shape, np.r_[4, 4])

    def test_constraint_start_params(self):
        # The starting values of a constrained GEE are those of all
        # coefficients, for example the estimates without the constraint,
        # and are projected onto L b = R. They raised "shapes not aligned".
        rng = np.random.default_rng(5208)
        n = 200
        exog = np.column_stack((np.ones(n), rng.standard_normal((n, 3))))
        endog = rng.poisson(np.exp(exog @ [0.3, 0.5, 0.4, 0.0]))
        groups = np.repeat(np.arange(50), 4)
        lhs, rhs = np.array([[0.0, 1.0, -1.0, 0.0]]), np.array([0.1])

        def model(constraint=(lhs, rhs)):
            return gee.GEE(
                endog,
                exog,
                groups,
                family=families.Poisson(),
                cov_struct=cov_struct.Exchangeable(),
                constraint=constraint,
            )

        res_u = model(constraint=None).fit()
        start = np.asarray(res_u.params)
        # without iterations, fit returns the start projected onto L b = R
        proj = start - lhs[0] * (lhs[0] @ start - rhs[0]) / (lhs[0] @ lhs[0])
        res0 = model().fit(start_params=start, maxiter=0)
        assert_allclose(res0.params, proj, rtol=1e-12)
        # a start in the coordinates of the reduced design, which the fit
        # uses, still works
        mod = model()
        start_reduced = mod.constraint.lhs0.T @ start
        res0 = mod.fit(start_params=start_reduced, maxiter=0)
        assert_allclose(res0.params, proj, rtol=1e-12)

        res = model().fit(ctol=1e-10)
        assert_allclose(res.params[1] - res.params[2], 0.1, rtol=1e-10)
        for start in [res_u.params, res.params, list(np.zeros(4))]:
            res1 = model().fit(start_params=start, ctol=1e-10)
            # rtol: the fits solve the same equations to ctol=1e-10
            assert_allclose(res1.params, res.params, rtol=1e-7)
            assert_allclose(res1.bse, res.bse, rtol=1e-6)

        # integer starting values are converted to float, also without a
        # constraint; they raised a UFuncTypeError
        res_u = model(constraint=None).fit(ctol=1e-10)
        res1 = model(constraint=None).fit(start_params=[0, 0, 0, 0], ctol=1e-10)
        # rtol: the fits solve the same equations to ctol=1e-10
        assert_allclose(res1.params, res_u.params, rtol=1e-7)

    def test_linear(self):
        # library(gee)

        # Z = read.csv("results/gee_linear_1.csv", header=FALSE)
        # Y = Z[,2]
        # Id = Z[,1]
        # X1 = Z[,3]
        # X2 = Z[,4]
        # X3 = Z[,5]
        # mi = gee(Y ~ X1 + X2 + X3, id=Id, family=gaussian,
        #         corstr="independence", tol=1e-8, maxit=100)
        # smi = summary(mi)
        # u = coefficients(smi)

        # cfi = paste(u[,1], collapse=",")
        # sei = paste(u[,4], collapse=",")

        # me = gee(Y ~ X1 + X2 + X3, id=Id, family=gaussian,
        #         corstr="exchangeable", tol=1e-8, maxit=100)
        # sme = summary(me)
        # u = coefficients(sme)

        # cfe = paste(u[,1], collapse=",")
        # see = paste(u[,4], collapse=",")

        # sprintf("cf = [[%s],[%s]]", cfi, cfe)
        # sprintf("se = [[%s],[%s]]", sei, see)

        family = families.Gaussian()

        endog, exog, group = load_data("gee_linear_1.csv")

        vi = cov_struct.Independence()
        ve = cov_struct.Exchangeable()

        # From R gee
        cf = [
            [-0.01850226507491, 0.81436304278962, -1.56167635393184, 0.794239361055003],
            [
                -0.0182920577154767,
                0.814898414022467,
                -1.56194040106201,
                0.793499517527478,
            ],
        ]
        se = [
            [
                0.0440733554189401,
                0.0479993639119261,
                0.0496045952071308,
                0.0479467597161284,
            ],
            [
                0.0440369906460754,
                0.0480069787567662,
                0.049519758758187,
                0.0479760443027526,
            ],
        ]

        for j, v in enumerate((vi, ve)):
            md = gee.GEE(endog, exog, group, None, family, v)
            mdf = md.fit()
            assert_almost_equal(mdf.params, cf[j], decimal=10)
            assert_almost_equal(mdf.standard_errors(), se[j], decimal=10)

        # Test with formulas
        D = np.concatenate((endog[:, None], group[:, None], exog[:, 1:]), axis=1)
        D = pd.DataFrame(D)
        D.columns = [
            "Y",
            "Id",
        ] + [f"X{k + 1:d}" for k in range(exog.shape[1] - 1)]
        for j, v in enumerate((vi, ve)):
            md = gee.GEE.from_formula(
                "Y ~ X1 + X2 + X3", "Id", D, family=family, cov_struct=v
            )
            mdf = md.fit()
            assert_almost_equal(mdf.params, cf[j], decimal=10)
            assert_almost_equal(mdf.standard_errors(), se[j], decimal=10)

    def test_linear_constrained(self):

        family = families.Gaussian()

        rs = np.random.RandomState(34234)
        exog = rs.normal(size=(300, 4))
        exog[:, 0] = 1
        endog = np.dot(exog, np.r_[1, 1, 0, 0.2]) + rs.normal(size=300)
        group = np.kron(np.arange(100), np.r_[1, 1, 1])

        vi = cov_struct.Independence()
        ve = cov_struct.Exchangeable()

        L = np.r_[[[0, 0, 0, 1]]]
        R = np.r_[0,]

        for _, v in enumerate((vi, ve)):
            md = gee.GEE(endog, exog, group, None, family, v, constraint=(L, R))
            mdf = md.fit()
            assert_almost_equal(mdf.params[3], 0, decimal=10)

    @pytest.mark.parametrize(
        "options",
        [{}, {"cov_type": "naive"}, {"cov_type": "bias_reduced"}, {"scale": "X2"}],
    )
    def test_constraint_refit(self, options):
        # A model with a constraint can be fit again, with the same or other
        # options, and gives the results of a new model. The first fit
        # restores the full design for its results, which the second fit
        # used as the design reduced by the constraint.
        rng = np.random.default_rng(4410)
        n = 120
        groups = np.repeat(np.arange(30), 4)
        exog = np.column_stack((np.ones(n), rng.normal(size=(n, 2))))
        endog = rng.poisson(np.exp(exog @ [0.2, 0.4, 0.4])).astype(float)
        constraint = (np.array([[0.0, 1.0, -1.0]]), np.zeros(1))

        def make_model():
            return gee.GEE(
                endog, exog, groups, family=families.Poisson(), constraint=constraint
            )

        model = make_model()
        first = model.fit()
        second = model.fit(**options)
        expected = make_model().fit(**options)
        assert_allclose(second.params, expected.params, rtol=1e-12)
        assert_allclose(second.bse, expected.bse, rtol=1e-12)
        score, score_expected = second.score_test(), expected.score_test()
        assert_allclose(score["statistic"], score_expected["statistic"], rtol=1e-10)
        # the results of the first fit still have the full design
        expected = make_model().fit()
        assert_allclose(first.params, expected.params, rtol=1e-12)
        assert_allclose(first.fittedvalues, expected.fittedvalues, rtol=1e-12)

    @pytest.mark.parametrize("offset_type", ["ndarray", "Series", "formula"])
    def test_constraint_offset(self, offset_type):
        # The constraint b1 = 0.5 is fit as a model with 0.5 * x1 added to
        # the offset. The offset of the user and the fitted values must not
        # include it, and the estimates are those of the model on the
        # reduced design.
        rng = np.random.default_rng(3907)
        n = 120
        x1, x2 = rng.normal(size=(2, n))
        offset = rng.uniform(-0.3, 0.3, size=n)
        groups = np.repeat(np.arange(30), 4)
        endog = rng.poisson(np.exp(0.2 + 0.5 * x1 - 0.3 * x2 + offset))
        data = pd.DataFrame({"y": endog, "x1": x1, "x2": x2, "g": groups})
        data["off"] = offset
        exog = np.column_stack((np.ones(n), x1, x2))
        constraint = (np.array([[0.0, 1.0, 0.0]]), np.array([0.5]))
        fam = families.Poisson()
        cs = cov_struct.Exchangeable()

        if offset_type == "formula":
            model = gee.GEE.from_formula(
                "y ~ x1 + x2",
                "g",
                data,
                offset="off",
                family=fam,
                cov_struct=cs,
                constraint=constraint,
            )
            user_offset = data["off"]
        else:
            if offset_type == "Series":
                user_offset = data["off"]
            else:
                user_offset = offset.copy()
            model = gee.GEE(
                endog,
                exog,
                groups,
                family=fam,
                cov_struct=cs,
                offset=user_offset,
                constraint=constraint,
            )
        result = model.fit()
        params = np.asarray(result.params)

        assert_allclose(np.asarray(user_offset), offset, rtol=1e-15)
        assert_allclose(
            np.asarray(result.fittedvalues),
            np.exp(exog @ params + offset),
            rtol=1e-12,
        )

        model_red = gee.GEE(
            endog,
            exog[:, [0, 2]],
            groups,
            family=fam,
            cov_struct=cov_struct.Exchangeable(),
            offset=offset + 0.5 * x1,
        )
        result_red = model_red.fit()
        # both fits stop when the norm of the score is below ctol=1e-6
        assert_allclose(params[[0, 2]], result_red.params, rtol=1e-6)
        assert_allclose(params[1], 0.5, rtol=1e-12)
        assert_allclose(np.asarray(result.bse)[[0, 2]], result_red.bse, rtol=1e-5)
        assert_allclose(
            np.asarray(result.fittedvalues), result_red.fittedvalues, rtol=1e-6
        )

    def test_nested_linear(self):

        family = families.Gaussian()

        endog, exog, group = load_data("gee_nested_linear_1.csv")

        group_n = []
        for _ in range(endog.shape[0] // 10):
            group_n.extend(
                [
                    0,
                ]
                * 5
            )
            group_n.extend(
                [
                    1,
                ]
                * 5
            )
        group_n = np.array(group_n)[:, None]

        dp = cov_struct.Independence()
        md = gee.GEE(endog, exog, group, None, family, dp)
        mdf1 = md.fit()

        # From statsmodels.GEE (not an independent test)
        cf = np.r_[-0.1671073, 1.00467426, -2.01723004, 0.97297106]
        se = np.r_[0.08629606, 0.04058653, 0.04067038, 0.03777989]
        assert_almost_equal(mdf1.params, cf, decimal=6)
        assert_almost_equal(mdf1.standard_errors(), se, decimal=6)

        ne = cov_struct.Nested()
        md = gee.GEE(endog, exog, group, None, family, ne, dep_data=group_n)
        mdf2 = md.fit(start_params=mdf1.params)

        # From statsmodels.GEE (not an independent test)
        cf = np.r_[-0.16655319, 1.02183688, -2.00858719, 1.00101969]
        se = np.r_[0.08632616, 0.02913582, 0.03114428, 0.02893991]
        assert_almost_equal(mdf2.params, cf, decimal=6)
        assert_almost_equal(mdf2.standard_errors(), se, decimal=6)

        smry = mdf2.cov_struct.summary()
        assert_allclose(
            smry.Variance, np.r_[1.043878, 0.611656, 1.421205], atol=1e-5, rtol=1e-5
        )

    def test_nested_pandas(self):

        rs = np.random.RandomState(4234)
        n = 10000

        # Outer groups
        groups = np.kron(np.arange(n // 100), np.ones(100)).astype(int)

        # Inner groups
        groups1 = np.kron(np.arange(n // 50), np.ones(50)).astype(int)
        groups2 = np.kron(np.arange(n // 10), np.ones(10)).astype(int)

        # Group effects
        groups_e = rs.normal(size=n // 100)
        groups1_e = 2 * rs.normal(size=n // 50)
        groups2_e = 3 * rs.normal(size=n // 10)

        y = groups_e[groups] + groups1_e[groups1] + groups2_e[groups2]
        y += 0.5 * rs.normal(size=n)

        df = pd.DataFrame(
            {"y": y, "TheGroups": groups, "groups1": groups1, "groups2": groups2}
        )

        model = gee.GEE.from_formula(
            "y ~ 1",
            groups="TheGroups",
            dep_data="0 + groups1 + groups2",
            cov_struct=cov_struct.Nested(),
            data=df,
        )
        result = model.fit()

        # The true variances are 1, 4, 9, 0.25
        smry = result.cov_struct.summary()
        assert_allclose(
            smry.Variance,
            np.r_[1.437299, 4.421543, 8.905295, 0.258480],
            atol=1e-5,
            rtol=1e-5,
        )

    def test_nested_dep_data_names(self):
        # dep_data given as a sequence of column names is the same as the
        # formula that selects these columns
        rng = np.random.default_rng(4234)
        n = 1000
        groups = np.repeat(np.arange(n // 100), 100)
        groups1 = np.repeat(np.arange(n // 50), 50)
        groups2 = np.repeat(np.arange(n // 10), 10)
        y = rng.normal(size=n // 100)[groups] + 2 * rng.normal(size=n // 50)[groups1]
        y += 3 * rng.normal(size=n // 10)[groups2] + 0.5 * rng.normal(size=n)
        df = pd.DataFrame(
            {"y": y, "TheGroups": groups, "groups1": groups1, "groups2": groups2}
        )

        smry = []
        for dep_data in [
            "0 + groups1 + groups2",
            ["groups1", "groups2"],
            np.array(["groups1", "groups2"]),
        ]:
            model = gee.GEE.from_formula(
                "y ~ 1",
                groups="TheGroups",
                dep_data=dep_data,
                cov_struct=cov_struct.Nested(),
                data=df,
            )
            smry.append(model.fit().cov_struct.summary())

        names = ["TheGroups", "groups1", "groups2", "Residual"]
        for table in smry:
            assert table.index.tolist() == names
            assert_allclose(table.Variance, smry[0].Variance, rtol=1e-10)

    def test_ordinal(self):

        family = families.Binomial()

        endog, exog, groups = load_data("gee_ordinal_1.csv", icept=False)

        va = cov_struct.GlobalOddsRatio("ordinal")

        mod = gee.OrdinalGEE(endog, exog, groups, None, family, va)
        rslt = mod.fit()

        # Regression test, updated when the odds ratio tables started to
        # pool the pairs of subjects in both orders
        cf = np.r_[
            1.09235725,
            0.02143157,
            -0.39884493,
            -0.01863927,
            0.02975621,
            1.18097451,
            0.01853159,
            -1.10239688,
        ]
        assert_almost_equal(rslt.params, cf, decimal=5)

        # Regression test
        se = np.r_[
            0.10877866,
            0.10325312,
            0.11170143,
            0.05489142,
            0.05994674,
            0.09165318,
            0.05951126,
            0.08539427,
        ]
        assert_almost_equal(rslt.bse, se, decimal=5)

        # Check that we get the correct results type
        assert_equal(type(rslt), gee.OrdinalGEEResultsWrapper)
        assert_equal(type(rslt._results), gee.OrdinalGEEResults)

    @pytest.mark.smoke
    def test_ordinal_formula(self):

        rs = np.random.RandomState(434)
        n = 40
        y = rs.randint(0, 3, n)
        groups = np.arange(n)
        x1 = rs.normal(size=n)
        x2 = rs.normal(size=n)

        df = pd.DataFrame({"y": y, "groups": groups, "x1": x1, "x2": x2})

        model = gee.OrdinalGEE.from_formula("y ~ 0 + x1 + x2", groups, data=df)
        model.fit()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = gee.NominalGEE.from_formula("y ~ 0 + x1 + x2", groups, data=df)
            model.fit()

    @pytest.mark.smoke
    def test_ordinal_independence(self):

        rs = np.random.RandomState(434)
        n = 40
        y = rs.randint(0, 3, n)
        groups = np.kron(np.arange(n / 2), np.r_[1, 1])
        x = rs.normal(size=(n, 1))

        odi = cov_struct.OrdinalIndependence()
        model1 = gee.OrdinalGEE(y, x, groups, cov_struct=odi)
        model1.fit()

    @staticmethod
    def _three_category_data():
        # A response with three ordered categories from a latent logistic
        # regression on two covariates, in groups of four
        rng = np.random.default_rng(0)
        n = 200
        x = rng.standard_normal((n, 2))
        latent = x @ np.r_[0.5, -0.5] + rng.logistic(size=n)
        y = np.digitize(latent, [-0.5, 0.8]).astype(np.float64)
        groups = np.repeat(np.arange(n // 4), 4)
        return y, x, groups, rng

    def test_multicategory_constraint(self):
        # With OrdinalIndependence, OrdinalGEE is the cumulative logit model,
        # so that the constraint b1 + b2 = 0 gives the fit of OrderedModel on
        # x1 - x2, with thresholds equal to minus the intercepts
        from statsmodels.discrete.discrete_model import Logit
        from statsmodels.miscmodels.ordinal_model import OrderedModel

        y, x, groups, _ = self._three_category_data()
        lhs = np.array([[0.0, 0.0, 1.0, 1.0]])
        model = gee.OrdinalGEE(y, x, groups, constraint=(lhs, np.zeros(1)))
        assert model.constraint is not None
        rslt = model.fit(ctol=1e-10)

        omod = OrderedModel(y, x[:, 0] - x[:, 1], distr="logit")
        ores = omod.fit(method="bfgs", disp=False, gtol=1e-9, maxiter=1000)
        thresholds = omod.transform_threshold_params(ores.params)[1:-1]
        expected = np.r_[-thresholds, ores.params[0], -ores.params[0]]
        assert_allclose(rslt.params, expected, rtol=1e-6)
        assert rslt.score_test()["df"] == 1

        # With two categories, NominalGEE models P(y = 0) by a logit, so that
        # the constraint b1 = b2 gives the logit of 1 - y on 1 and x1 + x2
        yb = (y > 0).astype(np.float64)
        exog = np.column_stack((np.ones(len(y)), x))
        lhs = np.array([[0.0, 1.0, -1.0]])
        model = gee.NominalGEE(yb, exog, groups, constraint=(lhs, np.zeros(1)))
        assert model.constraint is not None
        rslt = model.fit(ctol=1e-10)
        logit = Logit(1 - yb, np.column_stack((np.ones(len(y)), x.sum(1))))
        lres = logit.fit(method="newton", tol=1e-12, disp=False)
        expected = np.r_[lres.params, lres.params[1]]
        assert_allclose(rslt.params, expected, rtol=1e-7)

    def test_ordinal_fit_fails(self):
        # The constrained model is fit with the two columns of the reduced
        # design. Expanding the estimates to the three columns of the full
        # design solves again, that solver fails and GEE.fit returns None.
        # OrdinalGEE.fit then returns None with a warning, as NominalGEE.fit
        # does. It raised an AttributeError.
        y, x, groups, _ = self._three_category_data()
        constraint = (np.array([[0.0, 0.0, 1.0]]), np.zeros(1))
        model = gee.OrdinalGEE(
            y,
            x[:, :1],
            groups,
            cov_struct=_WideDesignSolverFails(),
            constraint=constraint,
        )
        with pytest.warns(ConvergenceWarning) as record:
            assert model.fit() is None
        messages = [str(w.message) for w in record]
        assert "Unable to estimate constrained GEE parameters." in messages
        assert messages[-1] == "GEE updates did not converge"
        assert record[-1].category is ConvergenceWarning

    @pytest.mark.parametrize("model_class", [gee.OrdinalGEE, gee.NominalGEE])
    def test_multicategory_weights(self, model_class):
        # Integer weights give the fit of the data with each observation
        # repeated as often as its weight, in the same group
        y, x, groups, rng = self._three_category_data()
        if model_class is gee.NominalGEE:
            x = np.column_stack((np.ones(len(y)), x))
        weights = rng.integers(1, 4, size=len(y)).astype(np.intp)
        model = model_class(y, x, groups, weights=weights.astype(np.float64))
        rslt = model.fit(ctol=1e-10)
        ix = np.repeat(np.arange(len(y)), weights)
        rslt_rep = model_class(y[ix], x[ix], groups[ix]).fit(ctol=1e-10)
        assert_allclose(rslt.params, rslt_rep.params, rtol=1e-8)
        assert_allclose(rslt.bse, rslt_rep.bse, rtol=1e-8)

    @pytest.mark.parametrize("model_class", [gee.OrdinalGEE, gee.NominalGEE])
    def test_multicategory_update_dep(self, model_class):
        # Exchangeable starts at zero correlation, so that with
        # update_dep=False the fit is the independence fit
        y, x, groups, _ = self._three_category_data()
        if model_class is gee.NominalGEE:
            x = np.column_stack((np.ones(len(y)), x))
        model = model_class(
            y, x, groups, cov_struct=cov_struct.Exchangeable(), update_dep=False
        )
        assert model.update_dep is False
        rslt = model.fit(ctol=1e-10)
        model_ind = model_class(y, x, groups, cov_struct=cov_struct.Independence())
        rslt_ind = model_ind.fit(ctol=1e-10)
        assert_allclose(rslt.params, rslt_ind.params, rtol=1e-10)

    @pytest.mark.parametrize("model_class", [gee.OrdinalGEE, gee.NominalGEE])
    @pytest.mark.parametrize(
        "kwargs, error, msg",
        [
            ({"update_dep": np.array([True, False])}, TypeError, "update_dep must"),
            ({"weights": np.full((200, 2), 2.0)}, ValueError, "weights is required"),
            ({"dep_data": np.ones((200, 2, 2))}, ValueError, "dep_data must"),
        ],
    )
    def test_multicategory_invalid_args(self, model_class, kwargs, error, msg):
        y, x, groups, _ = self._three_category_data()
        with pytest.raises(error, match=msg):
            model_class(y, x, groups, **kwargs)

    def test_multicategory_dep_data(self):
        # dep_data has one row per observation and is repeated for the rows
        # of the binary indicators, as groups and time are. The ordinal fit
        # is the binomial GEE of the indicators.
        y, x, groups, _ = self._three_category_data()
        subgroups = np.repeat(np.arange(len(y) // 2), 2)
        model = gee.OrdinalGEE(
            y, x, groups, cov_struct=cov_struct.Nested(), dep_data=subgroups
        )
        rslt = model.fit()
        model_bin = gee.GEE(
            model.endog,
            model.exog,
            model.groups,
            family=families.Binomial(),
            cov_struct=cov_struct.Nested(),
            dep_data=np.repeat(subgroups, 2),
        )
        rslt_bin = model_bin.fit()
        assert_allclose(rslt.params, rslt_bin.params, rtol=1e-8)
        assert_allclose(rslt.bse, rslt_bin.bse, rtol=1e-8)

        exog = np.column_stack((np.ones(len(y)), x))
        model = gee.NominalGEE(
            y, exog, groups, cov_struct=cov_struct.Nested(), dep_data=subgroups
        )
        assert_equal(np.squeeze(model.dep_data), np.repeat(subgroups, 2))
        model.fit()

    @pytest.mark.parametrize("extra_args", ["none", "time_weights", "dep_data"])
    @pytest.mark.parametrize("model_class", [gee.OrdinalGEE, gee.NominalGEE])
    def test_multicategory_formula_missing(self, model_class, extra_args):
        # from_formula drops the rows with a missing value in a variable of
        # the model, including the groups and the offset, as GEE does. Arrays
        # given for time and weights, and the dep_data columns, lose the same
        # rows.
        y, x, groups, rng = self._three_category_data()
        df = pd.DataFrame(
            {
                "y": y,
                "x1": x[:, 0],
                "x2": x[:, 1],
                "g": groups.astype(np.float64),
                "off": rng.uniform(-0.3, 0.3, size=len(y)),
                "sub": np.repeat(np.arange(len(y) // 2), 2),
                "other": rng.standard_normal(len(y)),
            }
        )
        df.loc[[3, 50], "x1"] = np.nan
        df.loc[17, "x2"] = np.nan
        df.loc[90, "g"] = np.nan
        df.loc[120, "off"] = np.nan
        # Not a variable of the model, so the row is kept
        df.loc[7, "other"] = np.nan
        df_complete = df[["y", "x1", "x2", "g", "off", "sub"]].dropna()
        assert len(df_complete) == len(df) - 5
        ix = df_complete.index.to_numpy()

        kwargs = {}
        kwargs_complete = {}
        if extra_args == "time_weights":
            time = np.tile(np.arange(4.0), len(y) // 4)[:, None]
            weights = rng.uniform(0.5, 2, size=len(y))
            kwargs = {"time": time, "weights": weights}
            kwargs_complete = {"time": time[ix], "weights": weights[ix]}
        elif extra_args == "dep_data":
            kwargs = {"cov_struct": cov_struct.Nested(), "dep_data": ["sub"]}
            kwargs_complete = {"cov_struct": cov_struct.Nested(), "dep_data": ["sub"]}

        if model_class is gee.OrdinalGEE:
            formula = "y ~ 0 + x1 + x2"
        else:
            formula = "y ~ x1 + x2"
        model = model_class.from_formula(formula, "g", data=df, offset="off", **kwargs)
        rslt = model.fit()
        model_complete = model_class.from_formula(
            formula, "g", data=df_complete, offset="off", **kwargs_complete
        )
        rslt_complete = model_complete.fit()
        assert_allclose(rslt.params, rslt_complete.params, rtol=1e-10)
        assert_allclose(rslt.bse, rslt_complete.bse, rtol=1e-10)

    @pytest.mark.smoke
    def test_nominal_independence(self):

        rs = np.random.RandomState(434)
        n = 40
        y = rs.randint(0, 3, n)
        groups = np.kron(np.arange(n / 2), np.r_[1, 1])
        x = rs.normal(size=(n, 1))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nmi = cov_struct.NominalIndependence()
            model1 = gee.NominalGEE(y, x, groups, cov_struct=nmi)
            model1.fit()

    def test_nominal_mean_deriv(self):
        # The derivative of P(y = c_j) = exp(x'b_j) / (1 + sum_k exp(x'b_k))
        # with respect to b_k is p_j (1{j = k} - p_k) x
        endog, exog, groups = load_data("gee_nominal_1.csv", icept=False)
        model = gee.NominalGEE(endog, exog, groups)
        ncut = model.ncut
        assert ncut == 2
        params = np.r_[0.4, 0.5, -0.9, -0.5]
        lin_pred = model.exog @ params
        deriv = model.mean_deriv(model.exog, lin_pred)

        coef = params.reshape(ncut, -1)
        eta = exog @ coef.T
        prob = np.exp(eta) / (1 + np.exp(eta).sum(1))[:, None]
        expected = np.empty((exog.shape[0], ncut, ncut * exog.shape[1]))
        for j in range(ncut):
            for k in range(ncut):
                fac = prob[:, j] * ((j == k) - prob[:, k])
                cols = slice(k * exog.shape[1], (k + 1) * exog.shape[1])
                expected[:, j, cols] = fac[:, None] * exog
        expected = expected.reshape(-1, ncut * exog.shape[1])
        assert_allclose(deriv, expected, rtol=1e-12)

    def test_nominal_independence_mnlogit(self):
        # With NominalIndependence, the working covariance of the indicators
        # of an observation is their multinomial covariance, so that the
        # estimating equations are the score equations of the multinomial
        # logit. The parameters of category c_j are those of MNLogit with
        # the largest category as the base, here recoded to 0 since MNLogit
        # uses the first category as the base. The naive covariance is the
        # inverse information and the robust covariance is the cluster
        # covariance without small-sample correction.
        from statsmodels.discrete.discrete_model import MNLogit

        endog, exog, groups = load_data("gee_nominal_1.csv", icept=False)
        mod = gee.NominalGEE(endog, exog, groups)
        assert isinstance(mod.cov_struct, cov_struct.NominalIndependence)
        rslt = mod.fit(ctol=1e-10)

        cats = np.unique(endog)
        y_mnl = np.where(endog == cats[-1], 0, np.searchsorted(cats, endog) + 1)
        mnl = MNLogit(y_mnl, exog).fit(method="newton", tol=1e-12, disp=False)
        mnl_cl = MNLogit(y_mnl, exog).fit(
            method="newton",
            tol=1e-12,
            disp=False,
            cov_type="cluster",
            cov_kwds={"groups": groups.astype(np.intp), "use_correction": False},
        )
        assert_allclose(rslt.params, mnl.params.T.ravel(), rtol=1e-7)
        assert_allclose(rslt.standard_errors("naive"), mnl.bse.T.ravel(), rtol=1e-6)
        assert_allclose(rslt.bse, mnl_cl.bse.T.ravel(), rtol=1e-6)

    @pytest.mark.smoke
    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_ordinal_plot(self, close_figures):
        import matplotlib.pyplot as plt

        family = families.Binomial()

        endog, exog, groups = load_data("gee_ordinal_1.csv", icept=False)

        va = cov_struct.GlobalOddsRatio("ordinal")

        mod = gee.OrdinalGEE(endog, exog, groups, None, family, va)
        rslt = mod.fit()

        fig = rslt.plot_distribution()
        assert_equal(isinstance(fig, plt.Figure), True)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_ordinal_plot_formula_transform(self, close_figures):
        # The covariate I(x ** 2) is not an intercept of a threshold. The
        # drawn probabilities are differences of the cumulative logit
        # probabilities, with the covariates not given at their means.
        import matplotlib.pyplot as plt
        from scipy.special import expit

        rng = np.random.default_rng(8274)
        n = 300
        x = rng.standard_normal(n) + 1.0
        latent = 0.8 * x - 0.3 * x**2 + rng.logistic(size=n)
        df = pd.DataFrame(
            {
                "y": np.digitize(latent, [-1.0, 0.0]),
                "x": x,
                "groups": np.repeat(np.arange(n // 3), 3),
            }
        )
        model = gee.OrdinalGEE.from_formula("y ~ 0 + x + I(x ** 2)", "groups", data=df)
        rslt = model.fit()

        fig, ax = plt.subplots()
        rslt.plot_distribution(ax=ax, exog_values=[{}, {"x": 0.5}])
        params = np.asarray(rslt.params)
        for line, x_value in zip(ax.lines, [x.mean(), 0.5], strict=True):
            cumprob = expit(
                params[:2] + params[2] * x_value + params[3] * (x**2).mean()
            )
            expected = -np.diff(np.r_[1, cumprob, 0])
            assert_allclose(line.get_xydata()[:, 0], [0, 1, 2])
            assert_allclose(line.get_xydata()[:, 1], expected, rtol=1e-10)

    def test_nominal(self):

        endog, exog, groups = load_data("gee_nominal_1.csv", icept=False)

        # Test with independence correlation
        va = cov_struct.Independence()
        mod1 = gee.NominalGEE(endog, exog, groups, cov_struct=va)
        rslt1 = mod1.fit()

        # The solution of the independence estimating equations and its
        # sandwich standard errors, computed with numerical derivatives of
        # the multinomial probabilities and scipy.optimize.root
        cf1 = np.r_[0.44944752, 0.45569985, -0.92007064, -0.46766728]
        se1 = np.r_[0.09801821, 0.07718842, 0.13229421, 0.08544553]
        assert_allclose(rslt1.params, cf1, rtol=1e-5)
        assert_allclose(rslt1.standard_errors(), se1, rtol=1e-5)

        # Test with global odds ratio dependence, deprecated for nominal data
        with pytest.warns(FutureWarning, match=r'GlobalOddsRatio\("nominal"\)'):
            va = cov_struct.GlobalOddsRatio("nominal")
        mod2 = gee.NominalGEE(endog, exog, groups, cov_struct=va)
        rslt2 = mod2.fit(start_params=rslt1.params)

        # Regression test, updated when the odds ratio tables started to
        # pool the pairs of subjects in both orders
        cf2 = np.r_[0.45374133, 0.42435128, -0.91991444, -0.49941044]
        se2 = np.r_[0.09652659, 0.0739616, 0.13238531, 0.08985783]
        assert_allclose(rslt2.params, cf2, rtol=1e-5)
        assert_allclose(rslt2.standard_errors(), se2, rtol=1e-5)

        # Make sure we get the correct results type
        assert_equal(type(rslt1), gee.NominalGEEResultsWrapper)
        assert_equal(type(rslt1._results), gee.NominalGEEResults)

    @staticmethod
    def _categorical_data(ncat):
        # an ordinal response with ncat levels from a latent logistic model
        rng = np.random.default_rng(1)
        n = 240
        exog = rng.standard_normal((n, 2))
        offset = rng.uniform(-0.5, 0.5, n)
        latent = exog @ [1.0, -0.5] + offset + rng.logistic(size=n)
        cuts = {3: [-0.5, 0.8], 4: [-1.0, 0.0, 1.2]}[ncat]
        endog = np.digitize(latent, cuts)
        groups = np.repeat(np.arange(n // 4), 4)
        return endog, exog, groups, offset

    @pytest.mark.parametrize("use_offset", [False, True])
    def test_ordinal_independence_ordered_model(self, use_offset):
        # With OrdinalIndependence the estimating equations are the score
        # equations of the cumulative logit model. OrdinalGEE models
        # P(y > c_j) = expit(a_j + x'b), that is P(y <= c_j) = expit(-a_j - x'b),
        # so the thresholds of OrderedModel are -a_j and its slopes are b.
        from statsmodels.miscmodels.ordinal_model import OrderedModel

        endog, exog, groups, offset = self._categorical_data(4)
        if not use_offset:
            offset = None
        mod = gee.OrdinalGEE(
            endog,
            exog,
            groups,
            offset=offset,
            cov_struct=cov_struct.OrdinalIndependence(),
        )
        res = mod.fit()
        if use_offset:
            assert_allclose(mod.offset_orig, offset)
            assert_allclose(mod.offset, np.repeat(offset, 3))
        else:
            assert mod.offset_orig is None
        omod = OrderedModel(endog, exog, distr="logit", offset=offset)
        ores = omod.fit(method="bfgs", gtol=1e-8, maxiter=1000, disp=0)
        thresholds = omod.transform_threshold_params(ores.params)[1:-1]
        # rtol: the two fits agree to the tolerance of BFGS
        assert_allclose(res.params[:3], -thresholds, rtol=1e-6)
        assert_allclose(res.params[3:], ores.params[:2], rtol=1e-6)
        assert_equal(
            list(res.params.index), ["I(y>0.0)", "I(y>1.0)", "I(y>2.0)", "x1", "x2"]
        )

    @pytest.mark.parametrize(
        "levels, names",
        [
            ([0.0, 1.0, 2.0], ["0.0", "1.0"]),
            # distinct with one decimal, so unchanged
            ([0.5, 1.25, 3.0], ["0.5", "1.2"]),
            ([1.0, 1.04, 1.08], ["1.00", "1.04"]),
            ([1.0, 1.001, 2.0], ["1.000", "1.001"]),
        ],
    )
    @pytest.mark.parametrize("model_class", [gee.OrdinalGEE, gee.NominalGEE])
    def test_multicategory_level_names(self, model_class, levels, names):
        # The values of the response in the parameter names have one decimal,
        # or as many as are needed to tell them apart. With one decimal, 1.0
        # and 1.04 gave the same name.
        endog, exog, groups, _ = self._categorical_data(3)
        endog = np.asarray(levels)[endog]
        exog = pd.DataFrame(exog, columns=["a", "b"])
        res = model_class(endog, exog, groups).fit()
        if model_class is gee.OrdinalGEE:
            expected = [f"I(y>{name})" for name in names] + ["a", "b"]
        else:
            expected = [f"{v}[{name}]" for name in names for v in ["a", "b"]]
        assert_equal(list(res.params.index), expected)

    def test_ordinal_family_not_binomial(self):
        endog, exog, groups, _ = self._categorical_data(3)
        with pytest.raises(ValueError, match="must use a Binomial family"):
            gee.OrdinalGEE(endog, exog, groups, family=families.Poisson())

    @pytest.mark.parametrize("model_class", [gee.OrdinalGEE, gee.NominalGEE])
    def test_multicategory_time_expanded(self, model_class):
        # each observation becomes one row per cut point, with its time
        endog, exog, groups, _ = self._categorical_data(3)
        time = np.tile(np.arange(4.0), len(endog) // 4)[:, None]
        mod = model_class(endog, exog, groups, time=time)
        assert_allclose(mod.time_orig, time)
        assert_allclose(mod.time, np.repeat(time, 2, axis=0))
        mod = model_class(endog, exog, groups)
        assert mod.time_orig is None

    @pytest.mark.parametrize("model_class", [gee.OrdinalGEE, gee.NominalGEE])
    def test_multicategory_time_1d(self, model_class):
        # A 1d time, also a column named in from_formula, has one value per
        # observation like a 2d time with one column. It raised an IndexError.
        endog, exog, groups, _ = self._categorical_data(3)
        time = np.tile(np.arange(4.0), len(endog) // 4)
        expected = np.repeat(time, 2)[:, None]
        res_2d = model_class(endog, exog, groups, time=time[:, None]).fit()
        mod = model_class(endog, exog, groups, time=time)
        assert_allclose(mod.time, expected)
        assert_allclose(mod.fit().params, res_2d.params, rtol=1e-12)

        df = pd.DataFrame(
            {"y": endog, "x1": exog[:, 0], "x2": exog[:, 1], "g": groups, "t": time}
        )
        mod = model_class.from_formula("y ~ 0 + x1 + x2", "g", data=df, time="t")
        assert_allclose(mod.time, expected)

    def test_nominal_offset_intercept_shift(self):
        # A constant offset c added to the linear predictor of every
        # category is the same as adding c to the intercept of every
        # category.
        endog, exog, groups, _ = self._categorical_data(3)
        exog = tools.add_constant(exog)
        res0 = gee.NominalGEE(endog, exog, groups).fit(ctol=1e-10, maxiter=200)
        offset = np.full(len(endog), 0.7)
        mod = gee.NominalGEE(endog, exog, groups, offset=offset)
        assert_allclose(mod.offset_orig, offset)
        res1 = mod.fit(ctol=1e-10, maxiter=200)
        shift = np.zeros(6)
        shift[[0, 3]] = 0.7
        # rtol: both fits are solved to ctol=1e-10
        assert_allclose(res1.params, res0.params - shift, rtol=1e-7)
        assert_allclose(res1.bse, res0.bse, rtol=1e-7)

    @pytest.mark.parametrize("kind", ["ndarray", "DataFrame", "formula"])
    @pytest.mark.parametrize("model_class", [gee.OrdinalGEE, gee.NominalGEE])
    def test_multicategory_offset_one_column(self, model_class, kind):
        # An offset with one column, such as df[["off"]], gives the fit with
        # the 1d offset. It raised "setting an array element with a sequence".
        endog, exog, groups, offset = self._categorical_data(3)
        data = pd.DataFrame(
            {"y": endog, "x1": exog[:, 0], "x2": exog[:, 1], "g": groups, "off": offset}
        )
        if kind == "formula":
            # a missing value, dropped from the offset as from the other data
            data.loc[5, "x1"] = np.nan
            formula = "y ~ x1 + x2"
            if model_class is gee.OrdinalGEE:
                formula = "y ~ 0 + x1 + x2"
            mod1 =model_class.from_formula(formula, "g", data, offset="off")
            mod2 = model_class.from_formula(formula, "g", data, offset=data[["off"]])
        else:
            if model_class is gee.NominalGEE:
                exog = tools.add_constant(exog)
            mod1 = model_class(endog, exog, groups, offset=offset)
            offset2 = offset[:, None] if kind == "ndarray" else data[["off"]]
            mod2 = model_class(endog, exog, groups, offset=offset2)
        assert mod2.offset_orig.ndim == 1
        assert_allclose(mod2.offset_orig, mod1.offset_orig, rtol=1e-15)
        assert_allclose(mod2.offset, mod1.offset, rtol=1e-15)
        res1, res2 = mod1.fit(), mod2.fit()
        assert_allclose(res2.params, res1.params, rtol=1e-12)
        assert_allclose(res2.bse, res1.bse, rtol=1e-12)

    def test_nominal_family_argument(self):
        # passing the default multinomial family explicitly gives the same fit
        endog, exog, groups, _ = self._categorical_data(3)
        exog = tools.add_constant(exog)
        res0 = gee.NominalGEE(endog, exog, groups).fit()
        family = res0.model.family
        res1 = gee.NominalGEE(endog, exog, groups, family=family).fit()
        assert res1.model.family is family
        assert_allclose(res1.params, res0.params, rtol=1e-12)
        assert_allclose(res1.bse, res0.bse, rtol=1e-12)

    def test_nominal_mean_deriv_exog_binary(self):
        # For two categories the derivative of P(y = 0) = expit(x'b) with
        # respect to x is p (1 - p) b. The offset is ignored, with a warning.
        from statsmodels.tools.sm_exceptions import ValueWarning

        endog, exog, groups, _ = self._categorical_data(3)
        endog = 1 * (endog > 0)
        exog = tools.add_constant(exog)
        mod = gee.NominalGEE(endog, exog, groups)
        params = np.asarray(mod.fit().params)
        prob = 1 / (1 + np.exp(-exog @ params))
        expected = np.outer(prob * (1 - prob), params)
        assert_allclose(mod.mean_deriv_exog(exog, params), expected, rtol=1e-10)
        with pytest.warns(ValueWarning, match="Offset/exposure ignored"):
            deriv = mod.mean_deriv_exog(exog, params, np.ones(len(endog)))
        assert_allclose(deriv, expected, rtol=1e-10)

    @pytest.mark.parametrize("ncat", [2, 3])
    def test_nominal_resid_working(self, ncat):
        # The working residuals r of an observation solve J r = y - p, where
        # y and p are the indicators and the probabilities of the categories
        # except the largest and J = diag(p) - p p' is the derivative of p
        # with respect to the linear predictors. For two categories they are
        # the working residuals (y - p) g'(p) of the logit link g. They
        # raised a TypeError.
        endog, exog, groups, _ = self._categorical_data(3)
        if ncat == 2:
            endog = 1 * (endog > 0)
        exog = tools.add_constant(exog)
        res = gee.NominalGEE(endog, exog, groups).fit()
        ncut = ncat - 1

        coef = np.asarray(res.params).reshape(ncut, -1)
        expval = np.exp(exog @ coef.T)
        prob = expval / (1 + expval.sum(1))[:, None]
        resp = (endog[:, None] == np.arange(ncut)) - prob
        jac = prob[:, :, None] * (np.eye(ncut) - prob[:, None, :])
        resid_working = np.asarray(res.resid_working)
        assert resid_working.shape == (len(endog) * ncut,)
        # Compare J r with y - p, none of which is zero. Some r are zero.
        jac_resid = np.einsum("ijk,ik->ij", jac, resid_working.reshape(-1, ncut))
        assert_allclose(jac_resid, resp, rtol=1e-10)
        if ncat == 2:
            logit_deriv = families.links.Logit().deriv(prob.ravel())
            assert_allclose(resid_working, resp.ravel() * logit_deriv, rtol=1e-10)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_ordinal_plot_distribution_values(self, close_figures):
        import matplotlib.pyplot as plt

        endog, exog, groups, _ = self._categorical_data(4)
        exog = pd.DataFrame(exog, columns=["a", "b"])
        res = gee.OrdinalGEE(endog, exog, groups).fit()
        fig, ax = plt.subplots()
        exog_values = [{}, {"a": 1.0}, {"a": -0.5, "b": 2.0}]
        assert res.plot_distribution(ax=ax, exog_values=exog_values) is fig

        # P(y = v_k) from P(y > c_j) = expit(a_j + x'b), variables not
        # given are held at their means
        icept, slopes = res.params.values[:3], res.params.values[3:]
        assert_equal(len(ax.lines), 3)
        for line, values in zip(ax.lines, exog_values, strict=True):
            x = exog.mean(axis=0)
            for name, value in values.items():
                x[name] = value
            prob_gt = 1 / (1 + np.exp(-(icept + x.values @ slopes)))
            xy = line.get_xydata()
            assert_allclose(xy[:, 0], [0, 1, 2, 3])
            assert_allclose(xy[:, 1], -np.diff(np.r_[1, prob_gt, 0]), rtol=1e-10)
        assert_equal(ax.get_ylim(), (0, 1))
        assert ax.get_xlabel() == "Response value"

        with pytest.raises(ValueError, match="c is not a variable"):
            res.plot_distribution(ax=ax, exog_values=[{"c": 1.0}])

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_nominal_plot_distribution_values(self, close_figures):
        import matplotlib.pyplot as plt

        endog, exog, groups, _ = self._categorical_data(3)
        exog = pd.DataFrame(tools.add_constant(exog), columns=["const", "a", "b"])
        res = gee.NominalGEE(endog, exog, groups).fit()
        fig, ax = plt.subplots()
        exog_values = [
            {"const": 1.0, "a": 0.0, "b": 0.0},
            {"const": 1.0, "a": 1.0, "b": -0.5},
        ]
        assert res.plot_distribution(ax=ax, exog_values=exog_values) is fig

        # baseline-category logit, the largest value is the baseline
        params = res.params.values.reshape(2, 3)
        assert_equal(len(ax.lines), 2)
        for line, values in zip(ax.lines, exog_values, strict=True):
            x = np.array([values["const"], values["a"], values["b"]])
            expval = np.exp(params @ x)
            prob = np.r_[expval, 1] / (1 + expval.sum())
            xy = line.get_xydata()
            assert_allclose(xy[:, 0], [0, 1, 2])
            assert_allclose(xy[:, 1], prob, rtol=1e-10)
        assert_allclose(ax.get_xticks(), [0, 1, 2])

        with pytest.raises(ValueError, match="c is not a variable"):
            res.plot_distribution(ax=ax, exog_values=[{"c": 1.0}])

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_nominal_plot_distribution_categorical(self, close_figures):
        # The dummy variables of a categorical term have names with brackets
        rng = np.random.default_rng(8127)
        n = 600
        data = pd.DataFrame({"g": rng.choice(list("abc"), n), "x": rng.normal(size=n)})
        data["s"] = np.where(rng.uniform(size=n) < 0.4, "m", "f")
        data["y"] = rng.integers(0, 3, n)
        groups = np.repeat(np.arange(n // 4), 4)
        res = gee.NominalGEE.from_formula("y ~ C(g) + C(s) + x", groups, data).fit()
        coef = res.params.to_numpy().reshape(2, 5)

        def prob(g_b, g_c, s_m):
            # baseline-category logit, x at its mean
            expval = np.exp(coef @ [1.0, g_b, g_c, s_m, data["x"].mean()])
            return np.r_[expval, 1] / (1 + expval.sum())

        s_mean = (data["s"] == "m").mean()
        exog_values = [
            {"C(g)[T.b]": 1, "C(g)[T.c]": 0},
            {"C(g)[T.b]": 0, "C(g)[T.c]": 1, "C(s)[T.m]": 1},
        ]
        fig = res.plot_distribution(exog_values=exog_values)
        lines = fig.axes[0].lines
        assert_allclose(lines[0].get_ydata(), prob(1, 0, s_mean), rtol=1e-10)
        assert_allclose(lines[1].get_ydata(), prob(0, 1, 1), rtol=1e-10)

        # A name cut at the bracket is deprecated if it is that of one column
        exog_values = [{"C(g)[T.b]": 0, "C(g)[T.c]": 0, "C(s)": 1}]
        with pytest.warns(FutureWarning, match=r"Use C\(s\)\[T\.m\] instead"):
            fig = res.plot_distribution(exog_values=exog_values)
        assert_allclose(fig.axes[0].lines[0].get_ydata(), prob(0, 0, 1), rtol=1e-10)

        # and ambiguous if it is that of several columns
        with pytest.raises(ValueError, match=r"columns: C\(g\)\[T\.b\], C\(g\)\[T\.c\]"):
            res.plot_distribution(exog_values=[{"C(g)": 1}])

    @staticmethod
    def _plot_distribution_data(ncat):
        # covariates whose means are not 0, and a skewed offset, whose mean is
        # neither 0 nor its median
        rng = np.random.default_rng(3916)
        n = 600
        exog = rng.standard_normal((n, 2)) + [0.3, -0.2]
        exog = pd.DataFrame(exog, columns=["a", "b"])
        offset = rng.exponential(0.8, n)
        latent = exog.to_numpy() @ [1.0, -0.5] + offset + rng.logistic(size=n)
        cuts = np.quantile(latent, np.arange(1, ncat) / ncat)
        endog = np.digitize(latent, cuts)
        groups = np.repeat(np.arange(n // 4), 4)
        return endog, exog, groups, offset

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize(
        "link, cdf, ncat, use_offset",
        [
            (families.links.Logit, stats.logistic.cdf, 4, True),
            (families.links.Probit, stats.norm.cdf, 4, False),
            (families.links.Probit, stats.norm.cdf, 2, True),
            (families.links.Cauchy, stats.cauchy.cdf, 4, True),
        ],
    )
    def test_ordinal_plot_distribution_link_offset(
        self, link, cdf, ncat, use_offset, close_figures
    ):
        # The probabilities are those of the link of the family, with the
        # offset of the model at its mean
        endog, exog, groups, offset = self._plot_distribution_data(ncat)
        if not use_offset:
            offset = None
        family = families.Binomial(link())
        res = gee.OrdinalGEE(endog, exog, groups, family=family, offset=offset).fit()
        fig = res.plot_distribution(exog_values=[{}, {"a": 1.0}])

        icept, slopes = res.params.values[: ncat - 1], res.params.values[ncat - 1 :]
        off_mean = offset.mean() if use_offset else 0.0
        a_mean, b_mean = exog.mean(axis=0)
        rows = [[a_mean, b_mean], [1.0, b_mean]]
        for line, x in zip(fig.axes[0].lines, rows, strict=True):
            prob_gt = cdf(icept + np.dot(x, slopes) + off_mean)
            assert_allclose(line.get_ydata(), -np.diff(np.r_[1, prob_gt, 0]))

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize("ncat", [2, 4])
    def test_nominal_plot_distribution_offset(self, ncat, close_figures):
        # The offset of the model, at its mean, is added to the linear
        # predictors of all categories except the largest, the baseline
        endog, exog, groups, offset = self._plot_distribution_data(ncat)
        exog = tools.add_constant(exog)
        res = gee.NominalGEE(endog, exog, groups, offset=offset).fit()
        fig = res.plot_distribution(exog_values=[{}, {"a": 1.0}])

        coef = res.params.values.reshape(ncat - 1, 3)
        _, a_mean, b_mean = exog.mean(axis=0)
        rows = [[1.0, a_mean, b_mean], [1.0, 1.0, b_mean]]
        for line, x in zip(fig.axes[0].lines, rows, strict=True):
            expval = np.exp(coef @ x + offset.mean())
            assert_allclose(line.get_ydata(), np.r_[expval, 1] / (1 + expval.sum()))

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_ordinal_plot_distribution_negative(self, close_figures):
        # The constraint a_0 - a_1 = -0.5 on the intercepts of the thresholds
        # makes P(y = 1) = P(y > 0) - P(y > 1) negative
        endog, exog, groups, _ = self._plot_distribution_data(3)
        constraint = (np.array([[1.0, -1.0, 0.0, 0.0]]), np.array([-0.5]))
        res = gee.OrdinalGEE(endog, exog, groups, constraint=constraint).fit()
        with pytest.warns(ValueWarning, match="probabilities are negative"):
            fig = res.plot_distribution()
        assert fig.axes[0].lines[0].get_ydata()[1] < 0

    @staticmethod
    def _plot_distribution_lines(model_class, data):
        # data has the columns y, a, b, off and groups
        model = model_class(
            data["y"],
            data[["a", "b"]],
            data["groups"],
            offset=data["off"],
            missing="drop",
        )
        fig = model.fit().plot_distribution(exog_values=[{}, {"a": 1.0}])
        return np.array([line.get_ydata() for line in fig.axes[0].lines])

    @staticmethod
    def _plot_distribution_frame():
        # small non-negative integers, which all dtypes hold exactly
        rng = np.random.default_rng(7351)
        n = 400
        data = pd.DataFrame(
            {
                "a": rng.integers(0, 2, n),
                "b": rng.integers(0, 2, n),
                "off": rng.integers(0, 2, n),
            },
            dtype=np.float64,
        )
        latent = data["a"] - 0.5 * data["b"] + data["off"] + rng.logistic(size=n)
        data["y"] = np.digitize(latent, [0.0, 1.5])
        data["groups"] = np.repeat(np.arange(n // 4), 4)
        return data

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize("model_class", [gee.OrdinalGEE, gee.NominalGEE])
    def test_plot_distribution_missing(self, model_class, close_figures):
        # The means are those of the observations used in the fit, without
        # those dropped for a missing covariate or offset
        data = self._plot_distribution_frame()
        data.loc[::7, "a"] = np.nan
        data.loc[3::11, "off"] = np.nan
        result = self._plot_distribution_lines(model_class, data)
        expected = self._plot_distribution_lines(model_class, data.dropna())
        assert_allclose(result, expected)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize("dtype", [bool, np.int8, np.uint8, np.intp, np.float32])
    def test_plot_distribution_dtypes(self, dtype, close_figures):
        # The results are those of float64 data. OrdinalGEE and NominalGEE
        # share the code that computes the means.
        data = self._plot_distribution_frame()
        expected = self._plot_distribution_lines(gee.OrdinalGEE, data)
        data = data.astype({"a": dtype, "b": dtype, "off": dtype})
        result = self._plot_distribution_lines(gee.OrdinalGEE, data)
        # rtol: the means are computed in double precision for every dtype
        assert_allclose(result, expected, rtol=1e-12)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_plot_distribution_nullable(self, nullable_dtype, close_figures):
        data = self._plot_distribution_frame()
        data.loc[::7, "a"] = np.nan
        data.loc[3::11, "off"] = np.nan
        expected = self._plot_distribution_lines(gee.OrdinalGEE, data)
        data = data.astype(dict.fromkeys(["a", "b", "off"], nullable_dtype))
        result = self._plot_distribution_lines(gee.OrdinalGEE, data)
        assert_allclose(result, expected)

    def test_poisson(self):
        # library(gee)
        # Z = read.csv("results/gee_poisson_1.csv", header=FALSE)
        # Y = Z[,2]
        # Id = Z[,1]
        # X1 = Z[,3]
        # X2 = Z[,4]
        # X3 = Z[,5]
        # X4 = Z[,6]
        # X5 = Z[,7]

        # mi = gee(Y ~ X1 + X2 + X3 + X4 + X5, id=Id, family=poisson,
        #        corstr="independence", scale.fix=TRUE)
        # smi = summary(mi)
        # u = coefficients(smi)
        # cfi = paste(u[,1], collapse=",")
        # sei = paste(u[,4], collapse=",")

        # me = gee(Y ~ X1 + X2 + X3 + X4 + X5, id=Id, family=poisson,
        #        corstr="exchangeable", scale.fix=TRUE)
        # sme = summary(me)

        # u = coefficients(sme)
        # cfe = paste(u[,1], collapse=",")
        # see = paste(u[,4], collapse=",")

        # sprintf("cf = [[%s],[%s]]", cfi, cfe)
        # sprintf("se = [[%s],[%s]]", sei, see)

        family = families.Poisson()

        endog, exog, group_n = load_data("gee_poisson_1.csv")

        vi = cov_struct.Independence()
        ve = cov_struct.Exchangeable()

        # From R gee
        cf = [
            [
                -0.0364450410793481,
                -0.0543209391301178,
                0.0156642711741052,
                0.57628591338724,
                -0.00465659951186211,
                -0.477093153099256,
            ],
            [
                -0.0315615554826533,
                -0.0562589480840004,
                0.0178419412298561,
                0.571512795340481,
                -0.00363255566297332,
                -0.475971696727736,
            ],
        ]
        se = [
            [
                0.0611309237214186,
                0.0390680524493108,
                0.0334234174505518,
                0.0366860768962715,
                0.0304758505008105,
                0.0316348058881079,
            ],
            [
                0.0610840153582275,
                0.0376887268649102,
                0.0325168379415177,
                0.0369786751362213,
                0.0296141014225009,
                0.0306115470200955,
            ],
        ]

        for j, v in enumerate((vi, ve)):
            md = gee.GEE(endog, exog, group_n, None, family, v)
            mdf = md.fit()
            assert_almost_equal(mdf.params, cf[j], decimal=5)
            assert_almost_equal(mdf.standard_errors(), se[j], decimal=6)

        # Test with formulas
        D = np.concatenate((endog[:, None], group_n[:, None], exog[:, 1:]), axis=1)
        D = pd.DataFrame(D)
        D.columns = [
            "Y",
            "Id",
        ] + [f"X{k + 1:d}" for k in range(exog.shape[1] - 1)]
        for j, v in enumerate((vi, ve)):
            md = gee.GEE.from_formula(
                "Y ~ X1 + X2 + X3 + X4 + X5", "Id", D, family=family, cov_struct=v
            )
            mdf = md.fit()
            assert_almost_equal(mdf.params, cf[j], decimal=5)
            assert_almost_equal(mdf.standard_errors(), se[j], decimal=6)
            # print(mdf.params)

    def test_groups(self):
        # Test various group structures (nonconsecutive, different
        # group sizes, not ordered, string labels)

        rs = np.random.RandomState(234)
        n = 40
        x = rs.normal(size=(n, 2))
        y = rs.normal(size=n)

        # groups with unequal group sizes
        groups = np.kron(np.arange(n / 4), np.ones(4))
        groups[8:12] = 3
        groups[34:36] = 9

        model1 = gee.GEE(y, x, groups=groups)
        result1 = model1.fit()

        # Unordered groups
        ix = rs.permutation(n)
        y1 = y[ix]
        x1 = x[ix, :]
        groups1 = groups[ix]

        model2 = gee.GEE(y1, x1, groups=groups1)
        result2 = model2.fit()

        assert_allclose(result1.params, result2.params)
        assert_allclose(result1.tvalues, result2.tvalues)

        # group labels are strings
        mp = {}
        import string

        for j, g in enumerate(set(groups)):
            mp[g] = string.ascii_letters[j : j + 4]
        groups2 = [mp[g] for g in groups]

        model3 = gee.GEE(y, x, groups=groups2)
        result3 = model3.fit()

        assert_allclose(result1.params, result3.params)
        assert_allclose(result1.tvalues, result3.tvalues)

    def test_compare_OLS(self):
        # Gaussian GEE with independence correlation should agree
        # exactly with OLS for parameter estimates and standard errors
        # derived from the naive covariance estimate.

        vs = cov_struct.Independence()
        family = families.Gaussian()

        rs = np.random.RandomState(34234)
        Y = rs.normal(size=100)
        X1 = rs.normal(size=100)
        X2 = rs.normal(size=100)
        X3 = rs.normal(size=100)
        groups = np.kron(lrange(20), np.ones(5))

        D = pd.DataFrame({"Y": Y, "X1": X1, "X2": X2, "X3": X3})

        md = gee.GEE.from_formula(
            "Y ~ X1 + X2 + X3", groups, D, family=family, cov_struct=vs
        )
        mdf = md.fit()

        ols = lm.OLS.from_formula("Y ~ X1 + X2 + X3", data=D).fit()

        # do not use wrapper, asserts_xxx do not work
        ols = ols._results

        assert_almost_equal(ols.params, mdf.params, decimal=10)

        se = mdf.standard_errors(cov_type="naive")
        assert_almost_equal(ols.bse, se, decimal=10)

        naive_tvalues = mdf.params / np.sqrt(np.diag(mdf.cov_naive))
        assert_almost_equal(naive_tvalues, ols.tvalues, decimal=10)

    def test_formulas(self):
        # Check formulas, especially passing groups and time as either
        # variable names or arrays.

        n = 100
        rs = np.random.RandomState(34234)
        Y = rs.normal(size=n)
        X1 = rs.normal(size=n)
        mat = np.concatenate((np.ones((n, 1)), X1[:, None]), axis=1)
        Time = rs.uniform(size=n)
        groups = np.kron(lrange(20), np.ones(5))

        data = pd.DataFrame({"Y": Y, "X1": X1, "Time": Time, "groups": groups})

        va = cov_struct.Autoregressive(grid=False)
        family = families.Gaussian()

        mod1 = gee.GEE(Y, mat, groups, time=Time, family=family, cov_struct=va)
        rslt1 = mod1.fit()

        mod2 = gee.GEE.from_formula(
            "Y ~ X1", groups, data, time=Time, family=family, cov_struct=va
        )
        rslt2 = mod2.fit()

        mod3 = gee.GEE.from_formula(
            "Y ~ X1", groups, data, time="Time", family=family, cov_struct=va
        )
        rslt3 = mod3.fit()

        mod4 = gee.GEE.from_formula(
            "Y ~ X1", "groups", data, time=Time, family=family, cov_struct=va
        )
        rslt4 = mod4.fit()

        mod5 = gee.GEE.from_formula(
            "Y ~ X1", "groups", data, time="Time", family=family, cov_struct=va
        )
        rslt5 = mod5.fit()

        assert_almost_equal(rslt1.params, rslt2.params, decimal=8)
        assert_almost_equal(rslt1.params, rslt3.params, decimal=8)
        assert_almost_equal(rslt1.params, rslt4.params, decimal=8)
        assert_almost_equal(rslt1.params, rslt5.params, decimal=8)

        check_wrapper(rslt2)

    @pytest.mark.thread_unsafe(reason="changes the global formula engine")
    @pytest.mark.parametrize("engine", ["patsy", "formulaic"])
    @pytest.mark.parametrize(
        "case", ["missing", "names", "dep_data_formula", "ordinal", "nominal"]
    )
    def test_formula_subset(self, case, engine, monkeypatch):
        # With subset, the columns named by groups, time, offset, exposure
        # and dep_data come from the same rows as the variables of the
        # formula: the model is the model of data.loc[subset]
        from statsmodels.formula import options as formula_options

        pytest.importorskip(engine)
        monkeypatch.setattr(formula_options, "formula_engine", engine)
        rng = np.random.default_rng(9316)
        n = 200
        df = pd.DataFrame(
            {
                "y": rng.poisson(2, size=n).astype(float),
                "y3": rng.integers(0, 3, size=n).astype(float),
                "x1": rng.normal(size=n),
                "g": np.repeat(np.arange(n // 4), 4),
                "t": np.tile(np.arange(4.0), n // 4),
                "off": rng.uniform(-0.3, 0.3, size=n),
                "expo": rng.uniform(1, 2, size=n),
                "sub": np.repeat(np.arange(n // 2), 2),
            },
            index=1000 + np.arange(n),
        )
        subset = np.arange(n) < 150
        nobs = 150
        model_class = gee.GEE
        formula = "y ~ x1"
        kwargs = {"family": families.Poisson()}
        if case == "missing":
            # the rows with a missing value are dropped after the subset
            df.loc[[1003, 1050, 1190], "x1"] = np.nan
            nobs = 148
        elif case in ("names", "dep_data_formula"):
            # index labels select the rows
            subset = df.index[20:180]
            nobs = 160
            dep_data = ["sub"] if case == "names" else "0 + sub"
            kwargs.update(time="t", offset="off", exposure="expo", dep_data=dep_data)
        else:
            model_class = gee.OrdinalGEE if case == "ordinal" else gee.NominalGEE
            formula = "y3 ~ 0 + x1" if case == "ordinal" else "y3 ~ x1"
            kwargs = {}

        def make_model(data, **extra):
            kw = dict(kwargs, **extra)
            if "dep_data" in kw:
                # each model gets its own dependence structure
                kw["cov_struct"] = cov_struct.Nested()
            return model_class.from_formula(formula, "g", data, **kw)

        model = make_model(df, subset=subset)
        result = model.fit()
        df_subset = df.loc[subset]
        result_subset = make_model(df_subset).fit()
        assert_equal(len(np.unique(model.groups)), len(np.unique(df_subset["g"])))
        if model_class is gee.GEE:
            assert_equal(model.nobs, nobs)
        assert_allclose(result.params, result_subset.params, rtol=1e-10)
        assert_allclose(result.bse, result_subset.bse, rtol=1e-10)

    def test_formula_environment(self):
        """
        Test that GEE uses the right environment for formulas."""

        n = 100
        rng = np.random.default_rng(34234)
        X1 = rng.normal(size=n)
        Y = X1 + rng.normal(size=n)
        Time = rng.uniform(size=n)
        groups = np.kron(lrange(20), np.ones(5))

        data = pd.DataFrame({"Y": Y, "X1": X1, "Time": Time, "groups": groups})

        va = cov_struct.Autoregressive(grid=False)
        family = families.Gaussian()

        def times_two(x):
            return 2 * x

        mat = np.concatenate((np.ones((n, 1)), times_two(X1[:, None])), axis=1)
        result_direct = gee.GEE(
            Y, mat, groups, time=Time, family=family, cov_struct=va
        ).fit()
        assert result_direct is not None

        result_formula = gee.GEE.from_formula(
            "Y ~ times_two(X1)",
            groups,
            data,
            time=Time,
            family=family,
            cov_struct=va,
        ).fit()
        assert result_formula is not None

        assert_almost_equal(
            result_direct.params,
            result_formula.params,
            decimal=8,
        )

    def test_compare_logit(self):

        vs = cov_struct.Independence()
        family = families.Binomial()

        rs = np.random.RandomState(34234)
        Y = 1 * (rs.normal(size=100) < 0)
        X1 = rs.normal(size=100)
        X2 = rs.normal(size=100)
        X3 = rs.normal(size=100)
        groups = rs.randint(0, 4, size=100)

        D = pd.DataFrame({"Y": Y, "X1": X1, "X2": X2, "X3": X3})

        mod1 = gee.GEE.from_formula(
            "Y ~ X1 + X2 + X3", groups, D, family=family, cov_struct=vs
        )
        rslt1 = mod1.fit()

        mod2 = discrete.Logit.from_formula("Y ~ X1 + X2 + X3", data=D)
        rslt2 = mod2.fit(disp=False)

        assert_almost_equal(rslt1.params.values, rslt2.params.values, decimal=10)

    def test_compare_poisson(self):

        vs = cov_struct.Independence()
        family = families.Poisson()

        rs = np.random.RandomState(34234)
        Y = np.ceil(-np.log(rs.uniform(size=100)))
        X1 = rs.normal(size=100)
        X2 = rs.normal(size=100)
        X3 = rs.normal(size=100)
        groups = rs.randint(0, 4, size=100)

        D = pd.DataFrame({"Y": Y, "X1": X1, "X2": X2, "X3": X3})

        mod1 = gee.GEE.from_formula(
            "Y ~ X1 + X2 + X3", groups, D, family=family, cov_struct=vs
        )
        rslt1 = mod1.fit()

        mod2 = discrete.Poisson.from_formula("Y ~ X1 + X2 + X3", data=D)
        rslt2 = mod2.fit(disp=False)

        assert_almost_equal(rslt1.params.values, rslt2.params.values, decimal=10)

    def test_predict(self):

        n = 50
        rs = np.random.RandomState(4324)
        X1 = rs.normal(size=n)
        X2 = rs.normal(size=n)
        groups = np.kron(np.arange(n / 2), np.r_[1, 1])
        offset = rs.uniform(1, 2, size=n)
        Y = rs.normal(0.1 * (X1 + X2) + offset, size=n)
        data = pd.DataFrame(
            {"Y": Y, "X1": X1, "X2": X2, "groups": groups, "offset": offset}
        )

        fml = "Y ~ X1 + X2"
        model = gee.GEE.from_formula(
            fml, groups, data, family=families.Gaussian(), offset="offset"
        )
        result = model.fit(start_params=[0, 0.1, 0.1])
        assert_equal(result.converged, True)

        pred1 = result.predict()
        pred2 = result.predict(offset=data.offset)
        pred3 = result.predict(exog=data[["X1", "X2"]], offset=data.offset)
        pred4 = result.predict(exog=data[["X1", "X2"]], offset=0 * data.offset)
        pred5 = result.predict(offset=0 * data.offset)

        assert_allclose(pred1, pred2)
        assert_allclose(pred1, pred3)
        assert_allclose(pred1, pred4 + data.offset)
        assert_allclose(pred1, pred5 + data.offset)

        x1_new = rs.normal(size=10)
        x2_new = rs.normal(size=10)
        new_exog = pd.DataFrame({"X1": x1_new, "X2": x2_new})
        pred6 = result.predict(exog=new_exog)
        params = np.asarray(result.params)
        pred6_correct = params[0] + params[1] * x1_new + params[2] * x2_new
        assert_allclose(pred6, pred6_correct)

    def test_stationary_grid(self):

        endog = np.r_[4, 2, 3, 1, 4, 5, 6, 7, 8, 3, 2, 4.0]
        exog = np.r_[2, 3, 1, 4, 3, 2, 5, 4, 5, 6, 3, 2]
        group = np.r_[0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
        exog = tools.add_constant(exog)

        cs = cov_struct.Stationary(max_lag=2, grid=True)
        model = gee.GEE(endog, exog, group, cov_struct=cs)
        result = model.fit()
        se = result.bse * np.sqrt(12 / 9.0)  # Stata adjustment

        assert_allclose(
            cs.covariance_matrix(np.r_[1, 1, 1], 0)[0].sum(), 6.4633538285149452
        )

        # Obtained from Stata using:
        # xtgee y x, i(g) vce(robust) corr(Stationary2)
        assert_allclose(
            result.params, np.r_[4.463968, -0.0386674], rtol=1e-5, atol=1e-5
        )
        assert_allclose(se, np.r_[0.5217202, 0.2800333], rtol=1e-5, atol=1e-5)

    def test_stationary_nogrid(self):

        # First test special case where the data follow a grid but we
        # fit using nogrid
        endog = np.r_[4, 2, 3, 1, 4, 5, 6, 7, 8, 3, 2, 4.0]
        exog = np.r_[2, 3, 1, 4, 3, 2, 5, 4, 5, 6, 3, 2]
        time = np.r_[0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2]
        group = np.r_[0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]

        exog = tools.add_constant(exog)

        model = gee.GEE(
            endog, exog, group, cov_struct=cov_struct.Stationary(max_lag=2, grid=False)
        )
        result = model.fit()
        se = result.bse * np.sqrt(12 / 9.0)  # Stata adjustment

        # Obtained from Stata using:
        # xtgee y x, i(g) vce(robust) corr(Stationary2)
        assert_allclose(
            result.params, np.r_[4.463968, -0.0386674], rtol=1e-5, atol=1e-5
        )
        assert_allclose(se, np.r_[0.5217202, 0.2800333], rtol=1e-5, atol=1e-5)

        # Smoke test for no grid  # TODO: pytest.mark.smoke>
        time = np.r_[0, 1, 3, 0, 2, 3, 0, 2, 3, 0, 1, 2][:, None]
        model = gee.GEE(
            endog,
            exog,
            group,
            time=time,
            cov_struct=cov_struct.Stationary(max_lag=4, grid=False),
        )
        model.fit()

    def test_predict_exposure(self):

        n = 50
        rs = np.random.RandomState(34234)
        X1 = rs.normal(size=n)
        X2 = rs.normal(size=n)
        groups = np.kron(np.arange(25), np.r_[1, 1])
        offset = rs.uniform(1, 2, size=n)
        exposure = rs.uniform(1, 2, size=n)
        Y = rs.poisson(0.1 * (X1 + X2) + offset + np.log(exposure), size=n)
        data = pd.DataFrame(
            {
                "Y": Y,
                "X1": X1,
                "X2": X2,
                "groups": groups,
                "offset": offset,
                "exposure": exposure,
            }
        )

        fml = "Y ~ X1 + X2"
        model = gee.GEE.from_formula(
            fml,
            groups,
            data,
            family=families.Poisson(),
            offset="offset",
            exposure="exposure",
        )
        result = model.fit()
        assert_equal(result.converged, True)

        pred1 = result.predict()
        pred2 = result.predict(offset=data["offset"])
        pred3 = result.predict(exposure=data["exposure"])
        pred4 = result.predict(offset=data["offset"], exposure=data["exposure"])
        pred5 = result.predict(
            exog=data[-10:],
            offset=data["offset"][-10:],
            exposure=data["exposure"][-10:],
        )
        # without patsy
        pred6 = result.predict(
            exog=result.model.exog[-10:],
            offset=data["offset"][-10:],
            exposure=data["exposure"][-10:],
            transform=False,
        )
        assert_allclose(pred1, pred2)
        assert_allclose(pred1, pred3)
        assert_allclose(pred1, pred4)
        assert_allclose(pred1[-10:], pred5)
        assert_allclose(pred1[-10:], pred6)

    def test_predict_exposure_lists(self):

        n = 50
        rs = np.random.RandomState(34234)
        exog = [[1, rs.normal(), rs.normal()] for _ in range(n)]
        groups = list(np.kron(np.arange(25), np.r_[1, 1]))
        offset = list(rs.uniform(1, 2, size=n))
        exposure = list(rs.uniform(1, 2, size=n))
        endog = [
            rs.poisson(0.1 * (exog_i[1] + exog_i[2]) + offset_i + np.log(exposure_i))
            for exog_i, offset_i, exposure_i in zip(exog, offset, exposure, strict=True)
        ]

        model = gee.GEE(
            endog,
            exog,
            groups=groups,
            family=families.Poisson(),
            offset=offset,
            exposure=exposure,
        )
        result = model.fit()

        pred1 = result.predict()
        pred2 = result.predict(exog=exog, offset=offset, exposure=exposure)

        assert_allclose(pred1, pred2)

    def test_offset_formula(self):
        # Test various ways of passing offset and exposure to `from_formula`.

        n = 50
        rs = np.random.RandomState(34234)
        X1 = rs.normal(size=n)
        X2 = rs.normal(size=n)
        groups = np.kron(np.arange(25), np.r_[1, 1])
        offset = rs.uniform(1, 2, size=n)
        exposure = np.exp(offset)
        Y = rs.poisson(0.1 * (X1 + X2) + 2 * offset, size=n)
        data = pd.DataFrame(
            {
                "Y": Y,
                "X1": X1,
                "X2": X2,
                "groups": groups,
                "offset": offset,
                "exposure": exposure,
            }
        )

        fml = "Y ~ X1 + X2"
        model1 = gee.GEE.from_formula(
            fml, groups, data, family=families.Poisson(), offset="offset"
        )
        result1 = model1.fit()
        assert_equal(result1.converged, True)

        model2 = gee.GEE.from_formula(
            fml, groups, data, family=families.Poisson(), offset=offset
        )
        result2 = model2.fit(start_params=result1.params)
        assert_allclose(result1.params, result2.params)
        assert_equal(result2.converged, True)

        model3 = gee.GEE.from_formula(
            fml, groups, data, family=families.Poisson(), exposure=exposure
        )
        result3 = model3.fit(start_params=result1.params)
        assert_allclose(result1.params, result3.params)
        assert_equal(result3.converged, True)

        model4 = gee.GEE.from_formula(
            fml, groups, data, family=families.Poisson(), exposure="exposure"
        )
        result4 = model4.fit(start_params=result1.params)
        assert_allclose(result1.params, result4.params)
        assert_equal(result4.converged, True)

        model5 = gee.GEE.from_formula(
            fml,
            groups,
            data,
            family=families.Poisson(),
            exposure="exposure",
            offset="offset",
        )
        result5 = model5.fit()
        assert_equal(result5.converged, True)

        model6 = gee.GEE.from_formula(
            fml, groups, data, family=families.Poisson(), offset=2 * offset
        )
        result6 = model6.fit(start_params=result5.params)
        assert_allclose(result5.params, result6.params)
        assert_equal(result6.converged, True)

    @pytest.mark.parametrize("use_offset", [False, True])
    def test_mean_deriv_exog(self, use_offset):
        # Element (i, j) is the derivative of the mean of observation i with
        # respect to exog[i, j], compared with central differences of predict
        rng = np.random.default_rng(1203)
        n = 30
        exog = np.column_stack((np.ones(n), rng.normal(size=(n, 2))))
        offset = rng.uniform(-0.5, 0.5, size=n)
        groups = np.repeat(np.arange(10), 3)
        endog = rng.poisson(np.exp(exog @ [0.5, 0.3, -0.2] + offset))
        model = gee.GEE(endog, exog, groups, family=families.Poisson())
        params = np.array([0.4, 0.25, -0.3])
        oe = offset if use_offset else None

        deriv = model.mean_deriv_exog(exog, params, oe)

        h = 1e-6
        numderiv = np.empty((n, 3))
        for j in range(3):
            xp, xm = exog.copy(), exog.copy()
            xp[:, j] += h
            xm[:, j] -= h
            off = offset if use_offset else 0.0
            numderiv[:, j] = (
                model.predict(params, xp, offset=off)
                - model.predict(params, xm, offset=off)
            ) / (2 * h)
        # central differences of exp have a relative error of about 1e-10
        assert_allclose(deriv, numderiv, rtol=1e-7)

    def test_sensitivity(self):

        va = cov_struct.Exchangeable()
        family = families.Gaussian()

        rs = np.random.RandomState(34234)
        n = 100
        Y = rs.normal(size=n)
        X1 = rs.normal(size=n)
        X2 = rs.normal(size=n)
        groups = np.kron(np.arange(50), np.r_[1, 1])

        D = pd.DataFrame({"Y": Y, "X1": X1, "X2": X2})

        mod = gee.GEE.from_formula(
            "Y ~ X1 + X2", groups, D, family=family, cov_struct=va
        )
        rslt = mod.fit()
        ps = rslt.params_sensitivity(0, 0.5, 2)
        assert_almost_equal(len(ps), 2)
        assert_almost_equal([x.cov_struct.dep_params for x in ps], [0.0, 0.5])

        # Regression test
        assert_almost_equal(
            [np.asarray(x.params)[0] for x in ps],
            [0.1696214707458818, 0.17836097387799127],
        )

    def test_equivalence(self):
        """
        The Equivalence covariance structure can represent an
        exchangeable covariance structure.  Here we check that the
        results are identical using the two approaches.
        """

        rs = np.random.RandomState(3424)
        endog = rs.normal(size=20)
        exog = rs.normal(size=(20, 2))
        exog[:, 0] = 1
        groups = np.kron(np.arange(5), np.ones(4))
        groups[12:] = 3  # Create unequal size groups

        # Set up an Equivalence covariance structure to mimic an
        # Exchangeable covariance structure.
        pairs = {}
        start = [0, 4, 8, 12]
        for k in range(4):
            pairs[k] = {}

            # Diagonal values (variance parameters)
            if k < 3:
                pairs[k][0] = (
                    start[k] + np.r_[0, 1, 2, 3],
                    start[k] + np.r_[0, 1, 2, 3],
                )
            else:
                pairs[k][0] = (
                    start[k] + np.r_[0, 1, 2, 3, 4, 5, 6, 7],
                    start[k] + np.r_[0, 1, 2, 3, 4, 5, 6, 7],
                )

            # Off-diagonal pairs (covariance parameters)
            if k < 3:
                a, b = np.tril_indices(4, -1)
                pairs[k][1] = (start[k] + a, start[k] + b)
            else:
                a, b = np.tril_indices(8, -1)
                pairs[k][1] = (start[k] + a, start[k] + b)

        ex = cov_struct.Exchangeable()
        model1 = gee.GEE(endog, exog, groups, cov_struct=ex)
        result1 = model1.fit()

        for return_cov in False, True:

            ec = cov_struct.Equivalence(pairs, return_cov=return_cov)
            model2 = gee.GEE(endog, exog, groups, cov_struct=ec)
            result2 = model2.fit()

            # Use large atol/rtol for the correlation case since there
            # are some small differences in the results due to degree
            # of freedom differences.
            if return_cov is True:
                atol, rtol = 1e-6, 1e-6
            else:
                atol, rtol = 1e-3, 1e-3
            assert_allclose(result1.params, result2.params, atol=atol, rtol=rtol)
            assert_allclose(result1.bse, result2.bse, atol=atol, rtol=rtol)
            assert_allclose(result1.scale, result2.scale, atol=atol, rtol=rtol)

    def test_equivalence_from_pairs(self):

        rs = np.random.RandomState(3424)
        endog = rs.normal(size=50)
        exog = rs.normal(size=(50, 2))
        exog[:, 0] = 1
        groups = np.kron(np.arange(5), np.ones(10))
        groups[30:] = 3  # Create unequal size groups

        # Set up labels.
        labels = np.kron(np.arange(5), np.ones(10)).astype(np.int32)
        labels = labels[rs.permutation(len(labels))]

        eq = cov_struct.Equivalence(labels=labels, return_cov=True)
        model1 = gee.GEE(endog, exog, groups, cov_struct=eq)

        # Call this directly instead of letting init do it to get the
        # result before reindexing.
        rs = np.random.RandomState(4234)
        eq._pairs_from_labels(rng=rs)

        # Make sure the size is correct to hold every element.
        for g in model1.group_labels:
            p = eq.pairs[g]
            vl = [len(x[0]) for x in p.values()]
            m = sum(groups == g)
            assert_allclose(sum(vl), m * (m + 1) / 2)

        # Check for duplicates.
        ixs = set()
        for g in model1.group_labels:
            for v in eq.pairs[g].values():
                for a, b in zip(v[0], v[1], strict=True):
                    ky = (a, b)
                    assert ky not in ixs
                    ixs.add(ky)

        # Smoke test  # TODO: pytest.mark.smoke?
        eq = cov_struct.Equivalence(labels=labels, return_cov=True)
        model1 = gee.GEE(endog, exog, groups, cov_struct=eq)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model1.fit(maxiter=2)


class CheckConsistency:

    start_params = None

    @pytest.mark.thread_unsafe("GEE.dit is not thread safe")
    def test_cov_type(self):
        # fit is not thread safe
        mod = self.mod
        res_robust = mod.fit(start_params=self.start_params)
        res_naive = mod.fit(start_params=self.start_params, cov_type="naive")
        res_robust_bc = mod.fit(start_params=self.start_params, cov_type="bias_reduced")
        res_robust_kc = mod.fit(
            start_params=self.start_params, cov_type="kauermann_carroll"
        )

        # call summary to make sure it does not change cov_type
        res_naive.summary()
        res_robust_bc.summary()
        res_robust_kc.summary()

        # check cov_type
        assert_equal(res_robust.cov_type, "robust")
        assert_equal(res_naive.cov_type, "naive")
        assert_equal(res_robust_bc.cov_type, "bias_reduced")
        assert_equal(res_robust_kc.cov_type, "kauermann_carroll")

        # check bse and cov_params
        # we are comparing different runs of the optimization
        # bse in ordinal and multinomial have an atol around 5e-10 for two
        # consecutive calls to fit.
        rtol = 1e-8
        for res, cov_type, cov in [
            (res_robust, "robust", res_robust.cov_robust),
            (res_naive, "naive", res_robust.cov_naive),
            (res_robust_bc, "bias_reduced", res_robust_bc.cov_robust_bc),
            (res_robust_kc, "kauermann_carroll", res_robust_kc.cov_robust_kc),
        ]:
            bse = np.sqrt(np.diag(cov))
            assert_allclose(res.bse, bse, rtol=rtol)
            if cov_type not in ("bias_reduced", "kauermann_carroll"):
                # cov_type=naive shortcuts calculation of bias reduced
                # covariance for efficiency
                bse = res_naive.standard_errors(cov_type=cov_type)
                assert_allclose(res.bse, bse, rtol=rtol)
            assert_allclose(res.cov_params(), cov, rtol=rtol, atol=1e-10)
            assert_allclose(res.cov_params_default, cov, rtol=rtol, atol=1e-10)

        # assert that we do not have a copy
        for res, name in (
            (res_robust, "cov_robust"),
            (res_naive, "cov_naive"),
            (res_robust_bc, "cov_robust_bc"),
            (res_robust_kc, "cov_robust_kc"),
        ):
            assert res._results.cov_params_default is getattr(res._results, name)

        # check exception for misspelled cov_type
        with pytest.raises(ValueError):
            mod.fit(cov_type="robust_bc")


class TestGEEPoissonCovType(CheckConsistency):

    @classmethod
    def setup_class(cls):

        endog, exog, group_n = load_data("gee_poisson_1.csv")

        family = families.Poisson()
        vi = cov_struct.Independence()

        cls.mod = gee.GEE(endog, exog, group_n, None, family, vi)

        cls.start_params = np.array(
            [-0.03644504, -0.05432094, 0.01566427, 0.57628591, -0.0046566, -0.47709315]
        )

    def test_wrapper(self):

        endog, exog, group_n = load_data("gee_poisson_1.csv", icept=False)
        endog = pd.Series(endog)
        exog = pd.DataFrame(exog)
        group_n = pd.Series(group_n)

        family = families.Poisson()
        vi = cov_struct.Independence()

        mod = gee.GEE(endog, exog, group_n, None, family, vi)
        rslt2 = mod.fit()

        check_wrapper(rslt2)


class TestGEEPoissonFormulaCovType(CheckConsistency):

    @classmethod
    def setup_class(cls):

        endog, exog, group_n = load_data("gee_poisson_1.csv")

        family = families.Poisson()
        vi = cov_struct.Independence()
        # Test with formulas
        D = np.concatenate((endog[:, None], group_n[:, None], exog[:, 1:]), axis=1)
        D = pd.DataFrame(D)
        D.columns = [
            "Y",
            "Id",
        ] + [f"X{k + 1:d}" for k in range(exog.shape[1] - 1)]

        cls.mod = gee.GEE.from_formula(
            "Y ~ X1 + X2 + X3 + X4 + X5", "Id", D, family=family, cov_struct=vi
        )

        cls.start_params = np.array(
            [-0.03644504, -0.05432094, 0.01566427, 0.57628591, -0.0046566, -0.47709315]
        )


@pytest.mark.slow
class TestGEEOrdinalCovType(CheckConsistency):

    @classmethod
    def setup_class(cls):

        family = families.Binomial()

        endog, exog, groups = load_data("gee_ordinal_1.csv", icept=False)

        va = cov_struct.GlobalOddsRatio("ordinal")

        cls.mod = gee.OrdinalGEE(endog, exog, groups, None, family, va)
        cls.start_params = np.array(
            [
                1.09250002,
                0.0217443,
                -0.39851092,
                -0.01812116,
                0.03023969,
                1.18258516,
                0.01803453,
                -1.10203381,
            ]
        )

    def test_wrapper(self):

        endog, exog, groups = load_data("gee_ordinal_1.csv", icept=False)

        endog = pd.Series(endog, name="yendog")
        exog = pd.DataFrame(exog)
        groups = pd.Series(groups, name="the_group")

        family = families.Binomial()
        va = cov_struct.GlobalOddsRatio("ordinal")
        mod = gee.OrdinalGEE(endog, exog, groups, None, family, va)
        rslt2 = mod.fit()

        check_wrapper(rslt2)


class TestGEEMultinomialCovType(CheckConsistency):

    @classmethod
    def setup_class(cls):

        endog, exog, groups = load_data("gee_nominal_1.csv", icept=False)

        # Test with independence correlation
        va = cov_struct.Independence()
        cls.mod = gee.NominalGEE(endog, exog, groups, cov_struct=va)
        cls.start_params = np.array([0.44944752, 0.45569985, -0.92007064, -0.46766728])

    def test_wrapper(self):

        endog, exog, groups = load_data("gee_nominal_1.csv", icept=False)
        endog = pd.Series(endog, name="yendog")
        exog = pd.DataFrame(exog)
        groups = pd.Series(groups, name="the_group")

        va = cov_struct.Independence()
        mod = gee.NominalGEE(endog, exog, groups, cov_struct=va)
        rslt2 = mod.fit()

        check_wrapper(rslt2)


def _ddof_scale_data():
    rng = np.random.default_rng(2290)
    n = 120
    exog = np.column_stack((np.ones(n), rng.normal(size=(n, 2))))
    endog = exog @ [1.0, 0.5, 0.0] + rng.normal(size=n)
    groups = np.repeat(np.arange(n // 4), 4)
    return endog, exog, groups


@pytest.mark.parametrize("method", ["fit", "fit_regularized"])
@pytest.mark.parametrize("ddof_scale, ddof", [(None, 3), (0, 0), (2, 2)])
def test_ddof_scale(method, ddof_scale, ddof):
    # The scale is the sum of squared Pearson residuals divided by
    # nobs - ddof_scale, where None is the rank of exog
    endog, exog, groups = _ddof_scale_data()
    model = gee.GEE(endog, exog, groups)
    if method == "fit":
        result = model.fit(ddof_scale=ddof_scale)
    else:
        result = model.fit_regularized(0.01, ddof_scale=ddof_scale)
    resid = endog - exog @ result.params
    assert_allclose(result.scale, resid @ resid / (len(endog) - ddof), rtol=1e-10)


@pytest.mark.parametrize("method", ["fit", "fit_regularized"])
def test_ddof_scale_negative(method):
    endog, exog, groups = _ddof_scale_data()
    model = gee.GEE(endog, exog, groups)
    fit = getattr(model, method)
    args = () if method == "fit" else (0.01,)
    with pytest.raises(ValueError, match="ddof_scale must be a non-negative"):
        fit(*args, ddof_scale=-1)


def test_regularized_not_converged():
    # Convergence is only checked after 20 iterations, so maxiter=5 stops
    # early. The estimates are the last iterate with small values set to 0
    # (ztol=0.1 sets the third coefficient, about 0.05, to 0).
    endog, exog, groups = _ddof_scale_data()
    model = gee.GEE(endog, exog, groups)
    with pytest.warns(ConvergenceWarning, match="fit_regularized did not converge"):
        result = model.fit_regularized(0.01, maxiter=5, ztol=0.1)
    history = result.fit_history["params"]
    assert_equal(len(history), 5)
    last = history[-1].copy()
    last[np.abs(last) < 0.1] = 0
    assert_allclose(result.params, last, rtol=1e-10)


@pytest.mark.parametrize("use_pandas", [False, True])
def test_regularized_constraint_raises(use_pandas):
    # fit_regularized worked on the design reduced by the constraint and
    # returned its k - q coefficients (with pandas, the wrapper raised a
    # ValueError on the length)
    endog, exog, groups = _ddof_scale_data()
    if use_pandas:
        exog = pd.DataFrame(exog, columns=[f"x{i}" for i in range(exog.shape[1])])
    lhs = np.zeros((1, exog.shape[1]))
    lhs[0, 1:3] = [1.0, -1.0]
    model = gee.GEE(endog, exog, groups, constraint=(lhs, np.zeros(1)))
    with pytest.raises(NotImplementedError, match="does not support a model with"):
        model.fit_regularized(0.01)
    # fit is not affected
    params = np.asarray(model.fit().params)
    assert_allclose(params[1], params[2], rtol=1e-12)


def test_regularized_poisson():

    rs = np.random.RandomState(8735)

    ng, gs, p = 1000, 5, 5

    x = rs.normal(size=(ng * gs, p))
    r = 0.5
    x[:, 2] = r * x[:, 1] + np.sqrt(1 - r**2) * x[:, 2]
    lpr = 0.7 * (x[:, 1] - x[:, 3])
    mean = np.exp(lpr)
    y = rs.poisson(mean)

    groups = np.kron(np.arange(ng), np.ones(gs))

    model = gee.GEE(y, x, groups=groups, family=families.Poisson())
    result = model.fit_regularized(0.0000001)

    assert_allclose(result.params, 0.7 * np.r_[0, 1, 0, -1, 0], rtol=0.01, atol=0.12)


@pytest.mark.parametrize("scale", [None, "X2", 2.0])
@pytest.mark.parametrize("family", [families.Gaussian(), families.Poisson()])
def test_regularized_bse_no_penalty(family, scale):
    # With a negligible penalty the estimates and the robust standard errors
    # are those of fit, for every scale
    rng = np.random.default_rng(20261229)
    groups = np.repeat(np.arange(60), 4)
    x = rng.normal(size=(240, 2))
    effect = np.repeat(rng.normal(size=60), 4)
    if isinstance(family, families.Gaussian):
        y = x @ [1, 0.8] + 2 * effect + 3 * rng.normal(size=240)
    else:
        y = rng.poisson(np.exp(x @ [0.3, 0.2] + 0.5 * effect))
    model = gee.GEE(
        y, x, groups=groups, family=family, cov_struct=cov_struct.Exchangeable()
    )
    options = {"ztol": 0, "ctol": 1e-11, "update_assoc": 1}
    res = model.fit_regularized(1e-14, scale=scale, **options)
    expected = model.fit(scale=scale, ctol=1e-11)
    assert_allclose(res.params, expected.params, rtol=1e-6)
    assert_allclose(res.bse, expected.bse, rtol=1e-6)


@pytest.mark.parametrize("factor", [0.01, 100])
def test_regularized_bse_units(factor):
    # In other units of y, with the penalty in the same units, the estimates
    # and standard errors are multiplied by the factor
    rng = np.random.default_rng(20261230)
    groups = np.repeat(np.arange(60), 4)
    x = rng.normal(size=(240, 3))
    y = x @ [1, 0.8, 0] + rng.normal(size=240)
    options = {"ztol": 0, "maxiter": 200}
    res = gee.GEE(y, x, groups=groups).fit_regularized(
        0.1, ctol=1e-10, eps=1e-6, **options
    )
    scaled = gee.GEE(factor * y, x, groups=groups).fit_regularized(
        factor * 0.1, ctol=factor * 1e-10, eps=factor * 1e-6, **options
    )
    assert_allclose(scaled.params, factor * res.params, rtol=1e-6)
    assert_allclose(scaled.bse, factor * res.bse, rtol=1e-6)


def test_regularized_gaussian():

    # Example 1 from Wang et al.

    rs = np.random.RandomState(8735)

    ng, gs, p = 200, 4, 200

    groups = np.kron(np.arange(ng), np.ones(gs))

    x = np.zeros((ng * gs, p))
    x[:, 0] = 1 * (rs.uniform(size=ng * gs) < 0.5)
    x[:, 1] = rs.normal(size=ng * gs)
    r = 0.5
    for j in range(2, p):
        eps = rs.normal(size=ng * gs)
        x[:, j] = r * x[:, j - 1] + np.sqrt(1 - r**2) * eps
    lpr = np.dot(x[:, 0:4], np.r_[2, 3, 1.5, 2])
    s = 0.4
    e = np.sqrt(s) * np.kron(rs.normal(size=ng), np.ones(gs))
    e += np.sqrt(1 - s) * rs.normal(size=ng * gs)

    y = lpr + e

    model = gee.GEE(y, x, cov_struct=cov_struct.Exchangeable(), groups=groups)
    result = model.fit_regularized(0.01, maxiter=100)

    ex = np.zeros(200)
    ex[0:4] = np.r_[2, 3, 1.5, 2]
    assert_allclose(result.params, ex, rtol=0.01, atol=0.2)

    assert_allclose(model.cov_struct.dep_params, np.r_[s], rtol=0.01, atol=0.05)


@pytest.mark.smoke
@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plots(close_figures):
    import matplotlib.pyplot as plt

    rs = np.random.RandomState(378)
    exog = rs.normal(size=100)
    endog = rs.normal(size=(100, 2))
    groups = np.kron(np.arange(50), np.r_[1, 1])

    model = gee.GEE(exog, endog, groups)
    result = model.fit()
    fig = result.plot_added_variable(1)
    assert_equal(isinstance(fig, plt.Figure), True)
    fig = result.plot_partial_residuals(1)
    assert_equal(isinstance(fig, plt.Figure), True)
    fig = result.plot_ceres_residuals(1)
    assert_equal(isinstance(fig, plt.Figure), True)
    fig = result.plot_isotropic_dependence()
    assert_equal(isinstance(fig, plt.Figure), True)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("order", ["group", "wave"])
def test_plot_isotropic_dependence_values(close_figures, order):
    import matplotlib.pyplot as plt

    # Groups of three at times 0, 1, 2: the bins of the time differences
    # 0, 1 and 2 hold the mean products of residuals at lags 0, 1 and 2,
    # divided by the mean at lag 0.  The rows are sorted by group, or by
    # wave (time) and then by group; the default time is the position of a
    # row in its group either way.
    rng = np.random.default_rng(3)
    n_groups = 30
    groups = np.repeat(np.arange(n_groups), 3)
    exog = tools.add_constant(rng.standard_normal(3 * n_groups))
    endog = exog @ [1.0, 0.5] + np.repeat(rng.standard_normal(n_groups), 3)
    endog += rng.standard_normal(3 * n_groups)
    rows = np.arange(3 * n_groups)
    if order == "wave":
        rows = rows.reshape(n_groups, 3).T.ravel()
    res = gee.GEE(endog[rows], exog[rows], groups[rows]).fit()
    resid = np.empty(3 * n_groups)
    resid[rows] = res.resid
    resid = resid.reshape(n_groups, 3)
    lag0 = np.mean(resid**2)
    lag1 = np.mean(np.r_[resid[:, 0] * resid[:, 1], resid[:, 1] * resid[:, 2]])
    lag2 = np.mean(resid[:, 0] * resid[:, 2])

    fig, ax = plt.subplots()
    xpoints = np.array([0, 0.5, 1.5, 3])
    assert res.plot_isotropic_dependence(ax=ax, xpoints=xpoints, min_n=1) is fig
    xy = ax.lines[0].get_xydata()
    assert_allclose(xy[:, 0], [0, 1, 2])
    assert_allclose(xy[:, 1], [1, lag1 / lag0, lag2 / lag0], rtol=1e-10)
    assert ax.get_xlabel() == "Time difference"
    assert ax.get_ylabel() == "Product of scaled residuals"

    # the 30 pairs at lag 2 are fewer than min_n
    fig, ax = plt.subplots()
    res.plot_isotropic_dependence(ax=ax, xpoints=xpoints, min_n=40)
    assert_allclose(ax.lines[0].get_xydata()[:, 1], [1, lag1 / lag0], rtol=1e-10)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_residuals_values(close_figures):
    import matplotlib.pyplot as plt

    # Under independence the GEE is a Poisson GLM. Reference values from
    # the GLM fits and least squares in numpy.
    from statsmodels.genmod.generalized_linear_model import GLM

    rng = np.random.default_rng(11)
    n = 120
    exog = tools.add_constant(rng.standard_normal((n, 2)))
    endog = rng.poisson(np.exp(exog @ [0.5, 0.3, -0.2]))
    groups = np.repeat(np.arange(n // 4), 4)
    res = gee.GEE(endog, exog, groups, family=families.Poisson()).fit(ctol=1e-10)
    mu = res.fittedvalues
    x1 = exog[:, 1]
    reduced = exog[:, [0, 2]]
    res_red = GLM(endog, reduced, family=families.Poisson()).fit(tol=1e-12)

    # added variable: x1 residualized by weighted least squares with the
    # weights mu of the IRLS fit, against the deviance residuals of the
    # fit without x1
    fig, ax = plt.subplots()
    out = res.plot_added_variable(1, ax=ax, fit_kwargs={"ctol": 1e-10})
    assert out is fig
    sw = np.sqrt(mu)
    coef = np.linalg.lstsq(reduced * sw[:, None], x1 * sw, rcond=None)[0]
    xy = ax.lines[0].get_xydata()
    assert_allclose(xy[:, 0], x1 - reduced @ coef, rtol=1e-8)
    # rtol: the refit stops at ctol
    assert_allclose(xy[:, 1], res_red.resid_deviance, rtol=1e-6)
    assert ax.get_xlabel() == "x1"

    # partial residuals: working residuals plus b1 * x1
    fig, ax = plt.subplots()
    assert res.plot_partial_residuals(1, ax=ax) is fig
    xy = ax.lines[0].get_xydata()
    assert_allclose(xy[:, 0], x1)
    assert_allclose(xy[:, 1], (endog - mu) / mu + res.params[1] * x1, rtol=1e-10)

    # CERES residuals with no conditional means: the working residuals of
    # the fit without x1
    fig, ax = plt.subplots()
    out = res.plot_ceres_residuals(1, cond_means=np.empty((n, 0)), ax=ax)
    assert out is fig
    xy = ax.lines[0].get_xydata()
    assert_allclose(xy[:, 0], x1)
    mu_red = res_red.fittedvalues
    # rtol: the refit stops at the default ctol
    assert_allclose(xy[:, 1], (endog - mu_red) / mu_red, rtol=1e-5)


def test_missing():
    # gh-1877
    data = [
        ["id", "al", "status", "fake", "grps"],
        ["4A", "A", 1, 1, 0],
        ["5A", "A", 1, 2.0, 1],
        ["6A", "A", 1, 3, 2],
        ["7A", "A", 1, 2.0, 3],
        ["8A", "A", 1, 1, 4],
        ["9A", "A", 1, 2.0, 5],
        ["11A", "A", 1, 1, 6],
        ["12A", "A", 1, 2.0, 7],
        ["13A", "A", 1, 1, 8],
        ["14A", "A", 1, 1, 9],
        ["15A", "A", 1, 1, 10],
        ["16A", "A", 1, 2.0, 11],
        ["17A", "A", 1, 3.0, 12],
        ["18A", "A", 1, 3.0, 13],
        ["19A", "A", 1, 2.0, 14],
        ["20A", "A", 1, 2.0, 15],
        ["2C", "C", 0, 3.0, 0],
        ["3C", "C", 0, 1, 1],
        ["4C", "C", 0, 1, 2],
        ["5C", "C", 0, 2.0, 3],
        ["6C", "C", 0, 1, 4],
        ["9C", "C", 0, 1, 5],
        ["10C", "C", 0, 3, 6],
        ["12C", "C", 0, 3, 7],
        ["14C", "C", 0, 2.5, 8],
        ["15C", "C", 0, 1, 9],
        ["17C", "C", 0, 1, 10],
        ["22C", "C", 0, 1, 11],
        ["23C", "C", 0, 1, 12],
        ["24C", "C", 0, 1, 13],
        ["32C", "C", 0, 2.0, 14],
        ["35C", "C", 0, 1, 15],
    ]

    df = pd.DataFrame(data[1:], columns=data[0])
    df.loc[df.fake == 1, "fake"] = np.nan
    mod = gee.GEE.from_formula(
        "status ~ fake",
        data=df,
        groups="grps",
        cov_struct=cov_struct.Independence(),
        family=families.Binomial(),
    )

    df = df.dropna().copy()
    df["constant"] = 1

    mod2 = gee.GEE(
        df.status,
        df[["constant", "fake"]],
        groups=df.grps,
        cov_struct=cov_struct.Independence(),
        family=families.Binomial(),
    )

    assert_equal(mod.endog, mod2.endog)
    assert_equal(mod.exog, mod2.exog)
    assert_equal(mod.groups, mod2.groups)

    res = mod.fit()
    res2 = mod2.fit()

    assert_almost_equal(res.params.values, res2.params.values)


def test_df_resid_rank_deficient():
    # GH1928, the degrees of freedom are based on the rank of exog. GLM gives
    # the reference degrees of freedom; the scale is checked against GEE's own
    # residuals, since GLM's fit of a singular design differs on Pyodide.
    from statsmodels.genmod.generalized_linear_model import GLM

    rs = np.random.RandomState(4)
    nobs = 40
    x1 = rs.normal(size=nobs)
    endog = rs.normal(size=nobs)
    groups = np.repeat(np.arange(8), 5)

    # the third column is a multiple of the second, so the rank is 2
    exog = np.column_stack((np.ones(nobs), x1, 2 * x1))
    with pytest.warns(SingularMatrixWarning, match="rank-deficient"):
        res = gee.GEE(endog, exog, groups=groups).fit()
    with pytest.warns(SingularMatrixWarning, match="rank-deficient"):
        res_glm = GLM(endog, exog).fit()
    assert_equal(res.df_model, res_glm.df_model)
    assert_equal(res.df_resid, res_glm.df_resid)
    resid = endog - res.fittedvalues
    assert_allclose(res.scale, np.sum(resid**2) / res.df_resid, rtol=1e-10)

    # more columns than observations, exog has rank 22 and the scale
    # estimate divides by df_resid
    exog = rs.normal(size=(nobs, 22))
    exog[:, 0] = 1
    exog = np.column_stack((exog, exog[:, 1:]))
    with pytest.warns(SingularMatrixWarning, match="rank-deficient"):
        res = gee.GEE(endog, exog, groups=groups).fit()
    assert_equal(res.df_resid, nobs - 22)
    resid = endog - res.fittedvalues
    assert_allclose(res.scale, np.sum(resid**2) / res.df_resid, rtol=1e-10)


def test_df_resid_rank_unfitted():
    # The degrees of freedom are set from the rank of exog when the model is
    # created. They do not depend on the fit of a singular design, which is
    # not the same on all platforms.
    rng = np.random.default_rng(4)
    nobs = 40
    x1 = rng.normal(size=nobs)
    endog = rng.normal(size=nobs)
    groups = np.repeat(np.arange(8), 5)

    # constant and two regressors
    exog_full = np.column_stack((np.ones(nobs), x1, rng.normal(size=nobs)))
    # the third column is a multiple of the second
    exog_dup = np.column_stack((np.ones(nobs), x1, 2 * x1))
    # more columns than observations, the rank is 22
    exog_wide = rng.normal(size=(nobs, 22))
    exog_wide[:, 0] = 1
    exog_wide = np.column_stack((exog_wide, exog_wide[:, 1:]))
    assert exog_wide.shape[1] > nobs

    for exog, rank in [(exog_full, 3), (exog_dup, 2), (exog_wide, 22)]:
        assert np.linalg.matrix_rank(exog) == rank
        mod = gee.GEE(endog, exog, groups=groups)
        assert mod.nobs == nobs
        assert mod.df_model == rank - 1
        assert mod.df_resid == nobs - rank


def simple_qic_data(fam):

    y = np.r_[0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0]
    x1 = np.r_[0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0]
    x2 = np.r_[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    g = np.r_[0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4]
    x1 = x1[:, None]
    x2 = x2[:, None]

    return y, x1, x2, g


# Test quasi-likelihood by numerical integration in two settings
# where there is a closed form expression.
@pytest.mark.parametrize("family", [families.Gaussian, families.Poisson])
def test_ql_known(family):

    fam = family()

    y, x1, x2, g = simple_qic_data(family)

    model1 = gee.GEE(y, x1, family=fam, groups=g)
    result1 = model1.fit(ddof_scale=0)
    mean1 = result1.fittedvalues

    model2 = gee.GEE(y, x2, family=fam, groups=g)
    result2 = model2.fit(ddof_scale=0)
    mean2 = result2.fittedvalues

    if family is families.Gaussian:
        ql1 = -len(y) / 2.0
        ql2 = -len(y) / 2.0
    elif family is families.Poisson:
        c = np.zeros_like(y)
        ii = y > 0
        c[ii] = y[ii] * np.log(y[ii]) - y[ii]
        ql1 = np.sum(y * np.log(mean1) - mean1 - c)
        ql2 = np.sum(y * np.log(mean2) - mean2 - c)
    else:
        raise ValueError("Unknown family")

    qle1 = model1.qic(result1.params, result1.scale, result1.cov_params())
    qle2 = model2.qic(result2.params, result2.scale, result2.cov_params())

    assert_allclose(ql1, qle1[0], rtol=1e-4)
    assert_allclose(ql2, qle2[0], rtol=1e-4)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qler1 = result1.qic()
        qler2 = result2.qic()
    assert_allclose(qler1, qle1[1:], rtol=1e-5)
    assert_allclose(qler2, qle2[1:], rtol=1e-5)


# Compare differences of QL values computed by numerical integration.
#  Use difference here so that constants that are inconvenient to compute
#  cancel out.
@pytest.mark.parametrize(
    "family", [families.Gaussian, families.Binomial, families.Poisson]
)
def test_ql_diff(family):

    fam = family()

    y, x1, x2, g = simple_qic_data(family)

    model1 = gee.GEE(y, x1, family=fam, groups=g)
    result1 = model1.fit(ddof_scale=0)
    mean1 = result1.fittedvalues

    model2 = gee.GEE(y, x2, family=fam, groups=g)
    result2 = model2.fit(ddof_scale=0)
    mean2 = result2.fittedvalues

    if family is families.Gaussian:
        qldiff = 0
    elif family is families.Binomial:
        qldiff = np.sum(y * np.log(mean1 / (1 - mean1)) + np.log(1 - mean1))
        qldiff -= np.sum(y * np.log(mean2 / (1 - mean2)) + np.log(1 - mean2))
    elif family is families.Poisson:
        qldiff = np.sum(y * np.log(mean1) - mean1) - np.sum(y * np.log(mean2) - mean2)
    else:
        raise ValueError("unknown family")

    qle1, _, _ = model1.qic(result1.params, result1.scale, result1.cov_params())
    qle2, _, _ = model2.qic(result2.params, result2.scale, result2.cov_params())

    assert_allclose(qle1 - qle2, qldiff, rtol=1e-5, atol=1e-5)


def test_qic_warnings():
    fam = families.Gaussian()
    y, x1, _, g = simple_qic_data(fam)
    model = gee.GEE(y, x1, family=fam, groups=g)
    result = model.fit()
    with pytest.warns(UserWarning, match="QIC values obtained using"):
        result.qic()


def _multgee_model(kind, data, **kwargs):
    if kind == "ordinal":
        return gee.OrdinalGEE(
            data["y"], data[["x"]], data["id"], time=data["time"], **kwargs
        )
    exog = tools.add_constant(data[["x"]])
    return gee.NominalGEE(data["y"], exog, data["id"], time=data["time"], **kwargs)


@pytest.mark.parametrize(
    "kind, offset, ql, cic",
    [
        ("ordinal", False, -509.582137637439, 4.14243300791141),
        ("nominal", False, -381.33053812849, 4.70472740348309),
        ("ordinal", True, -511.938766625322, 4.20040464864951),
        ("nominal", True, -382.848099807125, 4.72118005047135),
    ],
)
def test_qic_categorical_multgee(kind, offset, ql, cic):
    # R 4.6.2, multgee 1.9.0, with f <- ordLORgee(y ~ x, ...) or nomLORgee,
    # LORstr = "independence", with offset(off) for the offset: cic is
    # sum(solve(f$naive.variance) * f$robust.variance) and ql the sum of the
    # logs of fitted(f) of the observed categories. The indicators of one
    # observation were treated as independent. multgee models P(y <= c) of an
    # ordinal response, so the offset of OrdinalGEE has the opposite sign.
    path = Path(__file__).parent / "results" / f"gee_{kind}_multgee.csv"
    data = pd.read_csv(path)
    sign = -1 if kind == "ordinal" else 1
    kwargs = {"offset": sign * data["off"]} if offset else {}
    model = _multgee_model(kind, data, **kwargs)
    res = model.fit(ctol=1e-12)

    assert_allclose(res.cic(scale=1), cic, rtol=1e-8)
    expected = [ql, -2 * ql + 2 * cic, -2 * ql + 2 * len(res.params)]
    assert_allclose(model.qic(res.params, 1, res.cov_robust), expected, rtol=1e-8)
    assert_allclose(res.qic(scale=1), expected[1:], rtol=1e-8)
    assert_allclose(res.qic(scale=2)[1], -ql + 2 * len(res.params), rtol=1e-8)


@pytest.mark.parametrize("kind", ["ordinal", "nominal"])
def test_qic_categorical_weights(kind):
    # integer weights give the criteria of the repeated observations
    path = Path(__file__).parent / "results" / f"gee_{kind}_multgee.csv"
    data = pd.read_csv(path)
    weights = 1 + np.arange(len(data)) % 3
    repeated = data.loc[data.index.repeat(weights)]
    res = _multgee_model(kind, data, weights=weights).fit(ctol=1e-12)
    res_rep = _multgee_model(kind, repeated).fit(ctol=1e-12)
    assert_allclose(res.cic(scale=1), res_rep.cic(scale=1), rtol=1e-8)
    assert_allclose(res.qic(scale=1), res_rep.qic(scale=1), rtol=1e-8)


@pytest.mark.parametrize("kind", ["ordinal", "nominal"])
def test_qic_categorical_constraint(kind):
    # a coefficient that is fixed at zero by a constraint
    path = Path(__file__).parent / "results" / f"gee_{kind}_multgee.csv"
    data = pd.read_csv(path)
    data["x2"] = np.cos(np.arange(len(data)))
    if kind == "ordinal":
        res = gee.OrdinalGEE(data["y"], data[["x"]], data["id"]).fit(ctol=1e-12)
        model = gee.OrdinalGEE(
            data["y"],
            data[["x", "x2"]],
            data["id"],
            constraint=(np.array([[0, 0, 0, 0, 1]]), np.zeros(1)),
        )
    else:
        exog = tools.add_constant(data[["x"]])
        res = gee.NominalGEE(data["y"], exog, data["id"]).fit(ctol=1e-12)
        model = gee.NominalGEE(
            data["y"],
            tools.add_constant(data[["x", "x2"]]),
            data["id"],
            constraint=(np.eye(6)[[2, 5]], np.zeros(2)),
        )
    res_constrained = model.fit(ctol=1e-12)
    assert_allclose(res_constrained.cic(scale=1), res.cic(scale=1), rtol=1e-8)
    assert_allclose(res_constrained.qic(scale=1), res.qic(scale=1), rtol=1e-8)


# R 4.6.2, geepack 1.3.13, on the data of simple_qic_data:
#   m <- geeglm(y ~ x, family=family, id=g, corstr="independence")
#   sum(diag(solve(m$geese$vbeta.naiv) %*% m$geese$vbeta)) * m$geese$gamma
# is the penalty of the QIC at scale 1 (QIC() reports it as CIC at the
# estimated scale gamma): 0.24 (gaussian), 4/3 (binomial), 0.4 (poisson).
@pytest.mark.parametrize(
    "family, trace",
    [(families.Gaussian, 0.24), (families.Binomial, 4 / 3), (families.Poisson, 0.4)],
)
def test_qic_penalty(family, trace):
    y, x1, x2, g = simple_qic_data(family)
    exog = np.column_stack((x2, x1))
    model = gee.GEE(
        y, exog, family=family(), groups=g, cov_struct=cov_struct.Independence()
    )
    result = model.fit()
    ql, qic, _ = model.qic(result.params, 1.0, result.cov_params())
    assert_allclose((qic + 2 * ql) / 2, trace, rtol=1e-6)


# the traces above are geepack's CIC at scale 1
@pytest.mark.parametrize(
    "family, trace",
    [(families.Gaussian, 0.24), (families.Binomial, 4 / 3), (families.Poisson, 0.4)],
)
def test_cic_geepack(family, trace):
    y, x1, x2, g = simple_qic_data(family)
    exog = np.column_stack((x2, x1))
    model = gee.GEE(
        y, exog, family=family(), groups=g, cov_struct=cov_struct.Independence()
    )
    result = model.fit()
    assert_allclose(result.cic(scale=1.0), trace, rtol=1e-6)


@pytest.mark.parametrize("cov_type", ["robust", "naive"])
def test_cic(cov_type):
    # tr(Omega V_R) with the sandwich of an exchangeable Poisson fit by hand
    rng = np.random.default_rng(3489)
    n, m = 40, 4
    groups = np.repeat(np.arange(n), m)
    exog = np.column_stack((np.ones(n * m), rng.normal(size=n * m)))
    u = np.repeat(rng.normal(scale=0.5, size=n), m)
    endog = rng.poisson(np.exp(0.3 + 0.4 * exog[:, 1] + u)).astype(float)
    model = gee.GEE(
        endog,
        exog,
        groups,
        family=families.Poisson(),
        cov_struct=cov_struct.Exchangeable(),
    )
    res = model.fit(cov_type=cov_type)
    mu = np.exp(exog @ res.params)
    rho = model.cov_struct.dep_params
    bmat = np.zeros((2, 2))
    cmat = np.zeros((2, 2))
    for i in range(n):
        ii = groups == i
        dmat = mu[ii, None] * exog[ii]
        sd = np.sqrt(mu[ii])
        vinv = np.linalg.inv(np.outer(sd, sd) * ((1 - rho) * np.eye(m) + rho))
        bmat += dmat.T @ vinv @ dmat
        score = dmat.T @ vinv @ (endog[ii] - mu[ii])
        cmat += np.outer(score, score)
    bmati = np.linalg.inv(bmat)
    cov_robust = bmati @ cmat @ bmati
    scale = 1.7
    omega = exog.T @ (mu[:, None] * exog) / scale
    assert_allclose(res.cic(scale=scale), np.trace(omega @ cov_robust), rtol=1e-8)

    with pytest.warns(ModelWarning, match="CIC values obtained using"):
        cic = res.cic()
    assert_allclose(cic, scale * res.cic(scale=scale) / res.scale, rtol=1e-10)


def test_cic_default_scale():
    # the default is the estimated scale, which is not 1 here
    rng = np.random.default_rng(3489)
    groups = np.repeat(np.arange(40), 4)
    exog = np.column_stack((np.ones(160), rng.normal(size=160)))
    endog = exog.sum(1) + rng.normal(scale=2, size=160)
    res = gee.GEE(endog, exog, groups, cov_struct=cov_struct.Exchangeable()).fit()
    assert abs(res.scale - 1) > 0.5
    with pytest.warns(ModelWarning, match="CIC values obtained using"):
        cic = res.cic()
    assert_allclose(cic, res.cic(scale=res.scale), rtol=1e-12)


@pytest.mark.parametrize("reg", [False, True])
def test_quasipoisson(reg):

    rs = np.random.RandomState(343)

    n = 1000
    x = rs.normal(size=(n, 3))
    g = rs.gamma(1, 1, size=n)
    y = rs.poisson(g)
    grp = np.kron(np.arange(100), np.ones(n // 100))

    model1 = gee.GEE(
        y,
        x,
        family=families.Poisson(),
        groups=grp,
    )
    model2 = gee.GEE(
        y,
        x,
        family=families.Poisson(),
        groups=grp,
    )

    if reg:
        result1 = model1.fit_regularized(pen_wt=0.1)
        result2 = model2.fit_regularized(pen_wt=0.1, scale="X2")
    else:
        result1 = model1.fit(cov_type="naive")
        result2 = model2.fit(scale="X2", cov_type="naive")

    # The parameter estimates are the same regardless of how
    # the scale parameter is handled
    assert_allclose(result1.params, result2.params)

    if not reg:
        # The robust covariance does not depend on the scale parameter,
        # but the naive covariance does.
        assert_allclose(
            result2.cov_naive / result1.cov_naive,
            result2.scale * np.ones_like(result2.cov_naive),
        )


def test_grid_ar():

    rs = np.random.RandomState(243)

    r = 0.5
    m = 10
    ng = 100
    ii = np.arange(m)
    cov = r ** np.abs(np.subtract.outer(ii, ii))
    covr = np.linalg.cholesky(cov)

    e = [np.dot(covr, rs.normal(size=m)) for k in range(ng)]
    e = 2 * np.concatenate(e)

    grps = [[k] * m for k in range(ng)]
    grps = np.concatenate(grps)

    x = rs.normal(size=(ng * m, 3))
    y = np.dot(x, np.r_[1, -1, 0]) + e

    model1 = gee.GEE(
        y, x, groups=grps, cov_struct=cov_struct.Autoregressive(grid=False)
    )
    result1 = model1.fit()

    model2 = gee.GEE(y, x, groups=grps, cov_struct=cov_struct.Autoregressive(grid=True))
    result2 = model2.fit()

    model3 = gee.GEE(
        y, x, groups=grps, cov_struct=cov_struct.Stationary(max_lag=1, grid=False)
    )
    result3 = model3.fit()

    assert_allclose(
        result1.cov_struct.dep_params, result2.cov_struct.dep_params, rtol=0.05
    )
    assert_allclose(
        result1.cov_struct.dep_params, result3.cov_struct.dep_params[1], rtol=0.05
    )


def test_unstructured_complete():

    rs = np.random.RandomState(43)
    ngrp = 400
    cov = np.asarray([[1, 0.7, 0.2], [0.7, 1, 0.5], [0.2, 0.5, 1]])
    covr = np.linalg.cholesky(cov)
    e = rs.normal(size=(ngrp, 3))
    e = np.dot(e, covr.T)
    xmat = rs.normal(size=(3 * ngrp, 3))
    par = np.r_[1, -2, 0.1]
    ey = np.dot(xmat, par)
    y = ey + e.ravel()
    g = np.kron(np.arange(ngrp), np.ones(3))
    t = np.kron(np.ones(ngrp), np.r_[0, 1, 2]).astype(int)

    m = gee.GEE(y, xmat, time=t, cov_struct=cov_struct.Unstructured(), groups=g)
    r = m.fit()

    assert_allclose(r.params, par, 0.05, 0.5)
    assert_allclose(m.cov_struct.dep_params, cov, 0.05, 0.5)


def test_unstructured_incomplete():

    rs = np.random.RandomState(43)
    ngrp = 400
    cov = np.asarray([[1, 0.7, 0.2], [0.7, 1, 0.5], [0.2, 0.5, 1]])
    covr = np.linalg.cholesky(cov)
    e = rs.normal(size=(ngrp, 3))
    e = np.dot(e, covr.T)
    xmat = rs.normal(size=(3 * ngrp, 3))
    par = np.r_[1, -2, 0.1]
    ey = np.dot(xmat, par)

    yl, xl, tl, gl = [], [], [], []
    for i in range(ngrp):

        # Omit one observation from each group of 3
        ix = [0, 1, 2]
        ix.pop(i % 3)
        ix = np.asarray(ix)
        tl.append(ix)

        yl.append(ey[3 * i + ix] + e[i, ix])
        x = xmat[3 * i + ix, :]
        xl.append(x)
        gl.append(i * np.ones(2))

    y = np.concatenate(yl)
    x = np.concatenate(xl, axis=0)
    t = np.concatenate(tl)
    t = np.asarray(t, dtype=int)
    g = np.concatenate(gl)

    m = gee.GEE(y, x, time=t[:, None], cov_struct=cov_struct.Unstructured(), groups=g)
    r = m.fit()

    assert_allclose(r.params, par, 0.05, 0.5)
    assert_allclose(m.cov_struct.dep_params, cov, 0.05, 0.5)


def _fixed_corr_data(family):
    # Groups with 1 to 4 of the time positions 0, ..., 3
    rng = np.random.default_rng(8312)
    ngrp = 60
    tl = [
        np.sort(rng.choice(4, size=rng.integers(1, 5), replace=False))
        for _ in range(ngrp)
    ]
    t = np.concatenate(tl)
    g = np.repeat(np.arange(ngrp), [len(ix) for ix in tl])
    x = np.column_stack((np.ones(len(t)), rng.normal(size=len(t))))
    if isinstance(family, families.Poisson):
        y = rng.poisson(np.exp(x @ [0.2, 0.3])).astype(float)
    else:
        y = x @ [1, 0.5] + rng.normal(size=len(t))
    corr = np.array(
        [
            [1, 0.5, 0.25, 0.1],
            [0.5, 1, 0.4, 0.2],
            [0.25, 0.4, 1, 0.3],
            [0.1, 0.2, 0.3, 1],
        ]
    )
    return y, x, g, t, corr


@pytest.mark.parametrize("family", [families.Gaussian(), families.Poisson()])
def test_fixed_matches_unstructured_no_update(family):
    y, x, g, t, corr = _fixed_corr_data(family)

    m1 = gee.GEE(y, x, g, time=t, family=family, cov_struct=cov_struct.Fixed(corr))
    r1 = m1.fit()

    m2 = gee.GEE(
        y,
        x,
        g,
        time=t,
        family=family,
        cov_struct=cov_struct.Unstructured(),
        update_dep=False,
    )
    m2.cov_struct.dep_params = corr
    r2 = m2.fit()

    assert_allclose(r1.params, r2.params, rtol=1e-10)
    assert_allclose(r1.bse, r2.bse, rtol=1e-10)
    assert_allclose(r1.scale, r2.scale, rtol=1e-10)
    assert_equal(m1.cov_struct.dep_params, corr)
    assert "Fixed correlation structure" in m1.cov_struct.summary()
    r1.summary()


def test_fixed_gaussian_gls():
    # Gaussian GEE with a fixed correlation is GLS with a sandwich covariance
    y, x, g, t, corr = _fixed_corr_data(families.Gaussian())
    r = gee.GEE(y, x, g, time=t, cov_struct=cov_struct.Fixed(corr)).fit()

    blocks = []
    for i in np.unique(g):
        s = g == i
        blocks.append((x[s], y[s], np.linalg.inv(corr[np.ix_(t[s], t[s])])))
    bread = sum(xi.T @ ri @ xi for xi, _, ri in blocks)
    params = np.linalg.solve(bread, sum(xi.T @ ri @ yi for xi, yi, ri in blocks))
    meat = 0
    for xi, yi, ri in blocks:
        u = xi.T @ ri @ (yi - xi @ params)
        meat = meat + np.outer(u, u)
    bread_inv = np.linalg.inv(bread)

    assert_allclose(r.params, params, rtol=1e-10)
    assert_allclose(r.cov_params(), bread_inv @ meat @ bread_inv, rtol=1e-8)


def test_fixed_poisson_estimating_equations():
    # The fitted params solve the GEE estimating equations
    y, x, g, t, corr = _fixed_corr_data(families.Poisson())
    r = gee.GEE(
        y, x, g, time=t, family=families.Poisson(), cov_struct=cov_struct.Fixed(corr)
    ).fit(ctol=1e-12)

    scores = []
    for i in np.unique(g):
        s = g == i
        mu = np.exp(x[s] @ r.params)
        vmat = corr[np.ix_(t[s], t[s])] * np.sqrt(np.outer(mu, mu))
        scores.append((x[s] * mu[:, None]).T @ np.linalg.solve(vmat, y[s] - mu))

    # the sum is 0 relative to the size of its terms
    size = np.abs(scores).sum(0)
    assert_allclose(np.sum(scores, 0) / size, 0, atol=1e-10)


@pytest.mark.parametrize(
    "dtype", [bool, np.int8, np.uint8, np.intp, np.float32, np.float64]
)
def test_fixed_corr_dtypes(dtype):
    # the identity is the only valid correlation matrix of integers
    y, x, g, t, _ = _fixed_corr_data(families.Gaussian())
    corr = np.eye(4)
    r1 = gee.GEE(y, x, g, time=t, cov_struct=cov_struct.Fixed(corr.astype(dtype))).fit()
    r2 = gee.GEE(y, x, g, time=t, cov_struct=cov_struct.Fixed(corr)).fit()
    assert_allclose(r1.params, r2.params, rtol=1e-12)
    assert_allclose(r1.bse, r2.bse, rtol=1e-12)


def test_fixed_corr_float32():
    # correlations that float32 holds exactly
    y, x, g, t, _ = _fixed_corr_data(families.Gaussian())
    corr = 0.5 ** np.abs(np.subtract.outer(np.arange(4), np.arange(4)))
    r1 = gee.GEE(
        y, x, g, time=t, cov_struct=cov_struct.Fixed(corr.astype(np.float32))
    ).fit()
    r2 = gee.GEE(y, x, g, time=t, cov_struct=cov_struct.Fixed(corr)).fit()
    assert_allclose(r1.params, r2.params, rtol=1e-12)
    assert_allclose(r1.bse, r2.bse, rtol=1e-12)


@pytest.mark.parametrize(
    "corr, msg",
    [
        (np.ones((2, 3)), "square"),
        ([[1, 0.5], [0.4, 1]], "symmetric"),
        ([[2, 0.5], [0.5, 1]], "diagonal"),
        ([[1, 1.5], [1.5, 1]], "positive definite"),
        # singular, with a computed smallest eigenvalue slightly above 0
        ([[1, 1, 0.6], [1, 1, 0.6], [0.6, 0.6, 1]], "positive definite"),
    ],
)
def test_fixed_invalid_corr(corr, msg):
    with pytest.raises(ValueError, match=msg):
        cov_struct.Fixed(corr)


def test_fixed_time_out_of_range():
    y, x, g, t, corr = _fixed_corr_data(families.Gaussian())
    with pytest.raises(ValueError, match="time has a value"):
        gee.GEE(y, x, g, time=t, cov_struct=cov_struct.Fixed(corr[:3, :3]))
    with pytest.raises(ValueError, match="time has a value"):
        gee.GEE(y, x, g, time=t - 1, cov_struct=cov_struct.Fixed(corr))


def test_ar_covsolve():

    rs = np.random.RandomState(123)

    c = cov_struct.Autoregressive(grid=True)
    c.dep_params = 0.4

    for d in 1, 2, 4:
        for q in 1, 4:

            ii = np.arange(d)
            mat = 0.4 ** np.abs(np.subtract.outer(ii, ii))
            sd = rs.uniform(size=d)

            if q == 1:
                z = rs.normal(size=d)
            else:
                z = rs.normal(size=(d, q))

            sm = np.diag(sd)
            z1 = np.linalg.solve(sm, np.linalg.solve(mat, np.linalg.solve(sm, z)))
            z2 = c.covariance_matrix_solve(
                np.zeros_like(sd), np.zeros_like(sd), sd, [z]
            )

            assert_allclose(z1, z2[0], rtol=1e-5, atol=1e-5)


def test_ex_covsolve():

    rs = np.random.RandomState(123)

    c = cov_struct.Exchangeable()
    c.dep_params = 0.4

    for d in 1, 2, 4:
        for q in 1, 4:

            mat = 0.4 * np.ones((d, d)) + 0.6 * np.eye(d)
            sd = rs.uniform(size=d)

            if q == 1:
                z = rs.normal(size=d)
            else:
                z = rs.normal(size=(d, q))

            sm = np.diag(sd)
            z1 = np.linalg.solve(sm, np.linalg.solve(mat, np.linalg.solve(sm, z)))
            z2 = c.covariance_matrix_solve(
                np.zeros_like(sd), np.arange(d, dtype=int), sd, [z]
            )

            assert_allclose(z1, z2[0], rtol=1e-5, atol=1e-5)


def test_gee_results_resid_split():
    rs = np.random.RandomState(872341)
    n_groups, n_per_group = 15, 6
    n = n_groups * n_per_group
    groups = np.repeat(np.arange(n_groups), n_per_group)
    exog = np.column_stack([np.ones(n), rs.standard_normal(n)])
    endog = exog @ [0.5, 1.0] + rs.standard_normal(n)

    mod = gee.GEE(endog, exog, groups=groups,
                  cov_struct=cov_struct.Independence())
    res = mod.fit()

    split = res.resid_split
    assert len(split) == n_groups
    for v, part in zip(mod.group_labels, split, strict=True):
        assert_allclose(part, res.resid[mod.group_indices[v]])

    centered_split = res.resid_centered_split
    assert len(centered_split) == n_groups
    for v, part in zip(mod.group_labels, centered_split, strict=True):
        assert_allclose(part, res.centered_resid[mod.group_indices[v]])
        assert_allclose(part.mean(), 0, atol=1e-10)


@pytest.mark.parametrize("cov_type", ["robust_bc", "sandwich"])
def test_standard_errors_invalid_cov_type(cov_type):
    endog, exog, groups = _small_cluster_data()
    res = gee.GEE(endog, exog, groups).fit()
    with pytest.raises(ValueError, match="`covariance_type` must be one of"):
        res.standard_errors(cov_type)
    with pytest.raises(ValueError, match="`covariance_type` must be one of"):
        res.conf_int(cov_type=cov_type)


@pytest.mark.parametrize("cov_type", ["bias_reduced", "kauermann_carroll"])
def test_standard_errors_not_available(cov_type):
    # the small-sample covariances are only computed by a fit that asks
    # for them
    endog, exog, groups = _small_cluster_data()
    res = gee.GEE(endog, exog, groups).fit()
    with pytest.raises(ValueError, match=f"`{cov_type}` covariance not available"):
        res.standard_errors(cov_type)
    with pytest.raises(ValueError, match=f"`{cov_type}` covariance not available"):
        res.conf_int(cov_type=cov_type)


def test_score_test_requires_constraint():
    endog, exog, groups = _small_cluster_data()
    res = gee.GEE(endog, exog, groups).fit()
    with pytest.raises(ValueError, match="model was fit with constraints"):
        res.score_test()


def test_compare_score_test_submodel_span():
    # The submodel only has to span a subspace of the columns of the
    # parent model. x1 + x2 as a single column is the constraint b1 = b2,
    # and the score test is the one of the constrained fit.
    endog, exog, groups = _small_cluster_data()
    lhs = np.array([[0.0, 1.0, -1.0]])
    res_con = gee.GEE(endog, exog, groups, constraint=(lhs, np.zeros(1))).fit()
    exog_sub = np.column_stack((exog[:, 0], exog[:, 1] + exog[:, 2]))
    res_sub = gee.GEE(endog, exog_sub, groups).fit()
    score = gee.GEE(endog, exog, groups).compare_score_test(res_sub)
    expected = res_con.score_test()
    assert_allclose(score["statistic"], expected["statistic"], rtol=1e-6)
    assert_allclose(score["p-value"], expected["p-value"], rtol=1e-6)
    assert_equal(score["df"], 1)

    # a column outside of the span of the parent model
    rng = np.random.default_rng(7)
    exog_other = np.column_stack((exog[:, 0], rng.standard_normal(len(endog))))
    res_other = gee.GEE(endog, exog_other, groups).fit()
    with pytest.raises(ValueError, match="not a submodel"):
        gee.GEE(endog, exog, groups).compare_score_test(res_other)


@pytest.mark.parametrize("family", [families.Gaussian, families.Poisson])
def test_results_qic_fixed_scale(family):
    # The quasi-likelihood in closed form, Q = int_y^mu (y - t) / (s V(t)) dt,
    # and the penalty trace(Omega V_R), with Omega = sum D' V^-1 D the
    # information under independence at the scale s.
    y, x1, x2, g = simple_qic_data(family)
    if family is families.Poisson:
        y = 3 * y + np.r_[0, 1, 2, 0, 1, 2, 0, 1, 1, 0, 2, 0, 1, 1, 0]
    exog = np.column_stack((x2, x1))
    model = gee.GEE(
        y, exog, groups=g, family=family(), cov_struct=cov_struct.Exchangeable()
    )
    res = model.fit()
    scale = 1.5
    mu = res.fittedvalues
    if family is families.Gaussian:
        ql = -np.sum((y - mu) ** 2) / (2 * scale)
        omega = exog.T @ exog / scale
        rtol = 1e-8
    else:
        ylogy = np.zeros_like(mu)
        ylogy[y > 0] = y[y > 0] * np.log(y[y > 0])
        ql = np.sum(y * np.log(mu) - ylogy - mu + y) / scale
        omega = exog.T @ (mu[:, None] * exog) / scale
        # the integral is evaluated with the trapezoidal rule
        rtol = 1e-5
    with warnings.catch_warnings():
        # no warning about the scale when it is given
        warnings.simplefilter("error")
        qic, qicu = res.qic(scale=scale)
    assert_allclose(qic, -2 * ql + 2 * np.trace(omega @ res.cov_params()), rtol=rtol)
    assert_allclose(qicu, -2 * ql + 2 * exog.shape[1], rtol=rtol)
    if family is families.Poisson:
        # n_step is the number of points of the trapezoidal rule, which is
        # exact for the Gaussian family
        qic_coarse, _ = res.qic(scale=scale, n_step=3)
        assert abs(qic_coarse - qic) > 1e3 * rtol * abs(qic)


@pytest.mark.parametrize("family", [families.Gaussian, families.Poisson])
def test_qic_params(family):
    # GEE.qic evaluates the quasi-likelihood and the penalty at params, not
    # at the means of the fit; closed forms as in test_results_qic_fixed_scale
    y, x1, x2, g = simple_qic_data(family)
    offset = np.linspace(-0.2, 0.2, len(y))
    if family is families.Poisson:
        y = 3 * y + np.r_[0, 1, 2, 0, 1, 2, 0, 1, 1, 0, 2, 0, 1, 1, 0]
    exog = np.column_stack((x2, x1))
    model = gee.GEE(
        y,
        exog,
        groups=g,
        family=family(),
        cov_struct=cov_struct.Exchangeable(),
        offset=offset,
    )
    res = model.fit()
    params = res.params + np.array([0.3, -0.2])
    scale = 1.5
    lin_pred = exog @ params + offset
    if family is families.Gaussian:
        mu = lin_pred
        ql = -np.sum((y - mu) ** 2) / (2 * scale)
        omega = exog.T @ exog / scale
        rtol = 1e-8
    else:
        mu = np.exp(lin_pred)
        ylogy = np.zeros_like(mu)
        ylogy[y > 0] = y[y > 0] * np.log(y[y > 0])
        ql = np.sum(y * np.log(mu) - ylogy - mu + y) / scale
        omega = exog.T @ (mu[:, None] * exog) / scale
        # the integral is evaluated with the trapezoidal rule
        rtol = 1e-5
    cov_params = np.array([[0.2, -0.05], [-0.05, 0.1]])
    result = model.qic(params, scale, cov_params)
    expected_qic = -2 * ql + 2 * np.trace(omega @ cov_params)
    assert_allclose(result, [ql, expected_qic, -2 * ql + 4], rtol=rtol)


@pytest.mark.parametrize("rhs", [0.0, 0.5])
def test_qic_constraint(rhs):
    # A constraint b1 = rhs gives the model without x1 and with rhs * x1 in
    # the offset. QL, QIC and QICu are those of that model, at the same
    # parameters, with the parameters and covariance of the full model.
    rng = np.random.default_rng(6253)
    n = 120
    groups = np.repeat(np.arange(30), 4)
    x1, x2 = rng.normal(size=(2, n))
    exog = np.column_stack((np.ones(n), x1, x2))
    endog = rng.poisson(np.exp(0.2 + 0.5 * x1 - 0.3 * x2)).astype(float)
    constraint = (np.array([[0.0, 1.0, 0.0]]), np.array([rhs]))
    model = gee.GEE(
        endog,
        exog,
        groups,
        family=families.Poisson(),
        cov_struct=cov_struct.Exchangeable(),
        constraint=constraint,
    )
    res = model.fit()
    model_red = gee.GEE(
        endog,
        exog[:, [0, 2]],
        groups,
        family=families.Poisson(),
        cov_struct=cov_struct.Exchangeable(),
        offset=rhs * x1,
    )
    res_red = model_red.fit()

    # at the parameters of the reduced model, embedded in the full model
    params = np.array([res_red.params[0], rhs, res_red.params[1]])
    cov_params = np.zeros((3, 3))
    cov_params[np.ix_([0, 2], [0, 2])] = res_red.cov_params()
    result = model.qic(params, 1.0, cov_params)
    expected = model_red.qic(res_red.params, 1.0, res_red.cov_params())
    assert_allclose(result, expected, rtol=1e-10)

    # both fits stop when the norm of the score is below ctol=1e-6
    assert_allclose(res.qic(scale=1.0), res_red.qic(scale=1.0), rtol=1e-6)


def test_summary_names_title():
    endog, exog, groups = _small_cluster_data()
    res = gee.GEE(endog, exog, groups).fit()
    smry = res.summary(yname="resp", xname=["c", "a", "b"], title="My GEE", alpha=0.1)
    assert smry.tables[0].title == "My GEE"
    assert "resp" in smry.tables[0].as_text()

    params_table = smry.tables[1]
    header = [cell.data for cell in params_table[0]]
    assert_equal(header[-2:], ["[0.05", "0.95]"])
    rows = [[cell.data for cell in row] for row in params_table[1:]]
    assert_equal([row[0] for row in rows], ["c", "a", "b"])
    values = np.array([[float(v) for v in row[1:]] for row in rows])
    # atol: the table rounds to 3 or 4 decimals
    assert_allclose(values[:, 0], res.params, atol=5e-5)
    assert_allclose(values[:, 1], res.bse, atol=5e-4)
    assert_allclose(values[:, 4:], res.conf_int(alpha=0.1), atol=5e-4)


@pytest.mark.parametrize("use_exposure", [False, True])
@pytest.mark.parametrize("use_offset", [False, True])
def test_summary_offset_exposure(use_offset, use_exposure):
    # GH 2002
    endog, exog, groups = _small_cluster_data()
    nobs = len(endog)
    offset = pd.Series(np.linspace(0, 0.1, nobs), name="log_area")
    exposure = pd.Series(np.linspace(1, 2, nobs), name="n_years")
    kwds = {}
    if use_offset:
        kwds["offset"] = offset
    if use_exposure:
        kwds["exposure"] = exposure
    family = families.Poisson()
    res = gee.GEE(np.abs(endog), exog, groups, family=family, **kwds).fit()

    smry = res.summary()
    cells = [[str(cell.data).strip() for cell in row] for row in smry.tables[0]]
    header = {row[0]: row[1] for row in cells}
    assert header.get("Offset:") == ("log_area" if use_offset else None)
    assert header.get("Exposure:") == ("n_years" if use_exposure else None)
    # the header has no other new rows
    assert len(cells) == 8 + use_offset + use_exposure

    # arrays have no name
    kwds = {key: np.asarray(value) for key, value in kwds.items()}
    res = gee.GEE(np.abs(endog), exog, groups, family=family, **kwds).fit()
    text = res.summary().tables[0].as_text()
    assert bool(re.search(r"Offset:\s+offset\s", text)) == use_offset
    assert bool(re.search(r"Exposure:\s+exposure\s", text)) == use_exposure


def test_summary_constraint_no_offset():
    # The constraint is applied with an internal offset, which is not one of
    # the user and is not shown
    endog, exog, groups = _small_cluster_data()
    constraint = (np.array([[0.0, 1.0, 0.0]]), np.array([0.5]))
    res = gee.GEE(endog, exog, groups, constraint=constraint).fit()
    assert res.model._offset_exposure is not None
    assert "Offset:" not in res.summary().as_text()


def test_stationary_covsolve():

    rs = np.random.RandomState(123)

    c = cov_struct.Stationary(grid=True)
    c.time = np.arange(10, dtype=int)

    for d in 1, 2, 4:
        for q in 1, 4:

            c.dep_params = 2.0 ** (-np.arange(d))
            c.max_lag = d - 1
            mat, _ = c.covariance_matrix(np.zeros(d), np.arange(d, dtype=int))
            sd = rs.uniform(size=d)

            if q == 1:
                z = rs.normal(size=d)
            else:
                z = rs.normal(size=(d, q))

            sm = np.diag(sd)
            z1 = np.linalg.solve(sm, np.linalg.solve(mat, np.linalg.solve(sm, z)))
            z2 = c.covariance_matrix_solve(
                np.zeros_like(sd), np.arange(d, dtype=int), sd, [z]
            )

            assert_allclose(z1, z2[0], rtol=1e-5, atol=1e-5)


def test_autoregressive_covariance_matrix_and_summary():
    rs = np.random.RandomState(20260821)
    c = cov_struct.Autoregressive(grid=False)
    d = 5
    index = np.arange(d, dtype=int)
    # One cluster with the default time, the positions 0, ..., d - 1
    gee.GEE(np.zeros(d), np.ones((d, 1)), np.zeros(d), cov_struct=c)
    c.dep_params = 0.6

    cmat, is_cor = c.covariance_matrix(np.zeros(d), 0)
    assert is_cor is True
    expected = 0.6 ** np.abs(np.subtract.outer(index, index))
    assert_allclose(cmat, expected)

    # covariance_matrix agrees with the already-tested fast tridiagonal
    # solve: applying the explicit matrix inverse must give the same
    # answer as covariance_matrix_solve for the same (dep_params, stdev)
    sd = rs.uniform(0.5, 2, d)
    z = rs.normal(size=d)
    scaled_cov = np.diag(sd) @ cmat @ np.diag(sd)
    z1 = np.linalg.solve(scaled_cov, z)
    z2 = c.covariance_matrix_solve(np.zeros(d), 0, sd, [z])
    assert_allclose(z1, z2[0], rtol=1e-8)

    # dep_params == 0 special-cases to the identity
    c0 = cov_struct.Autoregressive(grid=False)
    c0.dep_params = 0
    cmat0, _ = c0.covariance_matrix(np.zeros(d), index)
    assert_allclose(cmat0, np.eye(d))

    assert c.summary() == "Autoregressive(1) dependence parameter: 0.600\n"


def test_independence_covariance_matrix_and_summary():
    # Independence.covariance_matrix must reproduce the identity matrix
    # regardless of the requested dimension, and summary() must describe
    # the (fixed, parameter-free) independence assumption.
    c = cov_struct.Independence()
    for d in 1, 3, 5:
        cmat, is_cor = c.covariance_matrix(np.zeros(d), 0)
        assert is_cor is True
        assert_allclose(cmat, np.eye(d))

    assert (
        c.summary() == "Observations within a cluster are modeled as being independent."
    )


def test_exchangeable_covariance_matrix_and_summary():
    # Exchangeable.covariance_matrix with dependence parameter rho must
    # reproduce the closed-form (1 - rho) * I + rho * J structure, and
    # summary() must report the fitted rho.
    c = cov_struct.Exchangeable()
    c.dep_params = 0.4
    d = 4

    cmat, is_cor = c.covariance_matrix(np.zeros(d), 0)
    assert is_cor is True
    expected = (1 - 0.4) * np.eye(d) + 0.4 * np.ones((d, d))
    assert_allclose(cmat, expected)

    assert c.summary() == (
        "The correlation between two observations in the same cluster is 0.400"
    )


def test_unstructured_summary():
    # summary() must return (not merely print) a description that
    # contains the actual fitted correlation values.
    c = cov_struct.Unstructured()
    c.dep_params = np.array([[1.0, 0.25], [0.25, 1.0]])

    smry = c.summary()
    assert isinstance(smry, str)
    assert "Estimated covariance structure" in smry
    assert "0.25" in smry


def test_stationary_summary():
    # summary() must return a DataFrame whose Lag/Cov columns reproduce
    # the fitted per-lag dependence parameters exactly.
    c = cov_struct.Stationary(max_lag=3, grid=True)
    c.dep_params = np.array([1.0, 0.5, 0.25, 0.1])

    smry = c.summary()
    assert isinstance(smry, pd.DataFrame)
    assert_allclose(smry["Lag"].values, [0, 1, 2, 3])
    assert_allclose(smry["Cov"].values, c.dep_params)


def test_global_odds_ratio_summary():
    # summary() must report the fitted global odds ratio value.
    c = cov_struct.GlobalOddsRatio("ordinal")
    c.dep_params = 2.5
    assert c.summary() == "Global odds ratio: 2.500\n"


@pytest.mark.parametrize("rho", [0.25, 0.3, 0.625, 0.8, 0.9, 0.99])
@pytest.mark.parametrize("spacing", [0.5, 1, 2.5])
def test_autoregressive_bracketing(rho, spacing):
    # Symmetric pairs keep the fitted intercept at zero. Each pair contributes
    # a constant times (rho**spacing - a**spacing)**2, minimized at a=rho.
    ratio = rho**spacing
    endog = np.array([1.0, ratio, -1.0, -ratio])
    ar = cov_struct.Autoregressive(grid=False)
    model = gee.GEE(
        endog,
        np.ones((4, 1)),
        groups=np.repeat([0, 1], 2),
        time=np.tile([0, spacing], 2),
        cov_struct=ar,
        family=families.Gaussian(),
    )
    result = model.fit(scale=1.0)
    assert_allclose(result.params, [0], atol=1e-12)
    assert_allclose(ar.dep_params, rho, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("rho", [0, -0.2])
def test_autoregressive_zero_boundary(rho):
    # Fit the mean under independence, then test the public covariance update.
    # For a non-positive target ratio the constrained minimum is at zero.
    ar = cov_struct.Autoregressive(grid=False)
    model = gee.GEE(
        [1.0, rho, -1.0, -rho],
        np.ones((4, 1)),
        groups=np.repeat([0, 1], 2),
        cov_struct=ar,
        update_dep=False,
    )
    result = model.fit(scale=1.0)
    ar.update(result.params)
    assert ar.dep_params == 0
    assert isinstance(ar.dep_params, float)


@pytest.mark.parametrize("ratio", [1.0, 1.5])
def test_autoregressive_no_right_bracket(ratio):
    # A minimum at one, or above it, still has no interior right bracket. This
    # pins the current behavior, which raises instead of using the boundary.
    ar = cov_struct.Autoregressive(grid=False)
    model = gee.GEE(
        [1.0, ratio, -1.0, -ratio],
        np.ones((4, 1)),
        groups=np.repeat([0, 1], 2),
        cov_struct=ar,
    )
    with pytest.raises(ValueError, match="unable to find right bracket"):
        model.fit(scale=1.0)


@pytest.mark.parametrize(
    "time, dist_func",
    [
        ([0, 1, 1, 2], None),
        # two columns, identical rows
        ([[0, 0], [1, 2], [1, 2], [2, 3]], None),
        # distinct times that dist_func does not tell apart
        ([0, 1, 1.25, 2], lambda x, y: np.abs(np.floor(x) - np.floor(y)).sum()),
    ],
    ids=["1d", "2d", "dist_func"],
)
def test_autoregressive_tied_times(time, dist_func):
    # Observations at distance 0 have a working correlation of 1, so that
    # the working correlation matrix is singular and there is no estimate.
    # Only the second of the three groups has a tie.
    rng = np.random.default_rng(92713)
    time = np.asarray(time, dtype=float)
    distinct = time.copy()
    distinct[:] = np.arange(4).reshape((4,) + (1,) * (time.ndim - 1))
    time = np.concatenate((distinct, time, distinct))
    groups = np.repeat(["a", "b", "c"], 4)
    exog = np.column_stack((np.ones(12), rng.standard_normal(12)))
    endog = exog @ [1.0, 0.5] + rng.standard_normal(12)

    ar = cov_struct.Autoregressive(grid=False, dist_func=dist_func)
    model = gee.GEE(endog, exog, groups, time=time, cov_struct=ar)
    cmat = 0.5 ** ar._dist[1]
    assert np.linalg.matrix_rank(cmat) == 3
    match = r"distinct times within each group.* 1 group\(s\), for example group b,"
    with pytest.raises(ValueError, match=match):
        model.fit()

    # dep_params is not estimated, so that ties do not matter: with the
    # initial value of 0 the fit is least squares
    ar = cov_struct.Autoregressive(grid=False, dist_func=dist_func)
    model = gee.GEE(
        endog, exog, groups, time=time, cov_struct=ar, update_dep=False
    )
    result = model.fit()
    assert_allclose(
        result.params, np.linalg.lstsq(exog, endog, rcond=None)[0], rtol=1e-10
    )


def test_autoregressive_equal_objective():
    # With a perfect fit all residuals are zero, so the objective is flat and
    # there is no interior minimum.
    ar = cov_struct.Autoregressive(grid=False)
    model = gee.GEE(
        [1.0, 2.0, 3.0, 5.0],
        np.eye(4),
        groups=np.repeat([0, 1], 2),
        cov_struct=ar,
        update_dep=False,
    )
    result = model.fit(scale=1.0, start_params=[1.0, 2.0, 3.0, 5.0])
    ar.update(result.params)
    assert ar.dep_params == 0.0


def _small_cluster_data():
    rng = np.random.default_rng(5243)
    n_groups, m = 12, 4
    groups = np.repeat(np.arange(n_groups), m)
    exog = np.column_stack((np.ones(n_groups * m), rng.standard_normal((48, 2))))
    endog = exog @ [1.0, 0.5, -0.3] + np.repeat(rng.standard_normal(n_groups), m)
    endog += rng.standard_normal(n_groups * m)
    return endog, exog, groups


@pytest.mark.parametrize("use_t", [False, True])
def test_use_t(use_t):
    # GH 8610
    endog, exog, groups = _small_cluster_data()

    def fit(**kwds):
        cs = cov_struct.Exchangeable()
        return gee.GEE(endog, exog, groups, cov_struct=cs).fit(**kwds)

    res = fit(use_t=use_t)

    assert res.use_t is use_t
    assert_equal(res.df_resid_inference, 12 - 3)
    assert_allclose(res.bse, fit().bse, rtol=1e-12)

    if use_t:
        dist = stats.t(res.df_resid_inference)
    else:
        dist = stats.norm
    assert_allclose(res.pvalues, 2 * dist.sf(np.abs(res.tvalues)), rtol=1e-10)
    q = dist.ppf(0.975)
    ci = np.column_stack((res.params - q * res.bse, res.params + q * res.bse))
    assert_allclose(res.conf_int(), ci, rtol=1e-10)
    assert_allclose(res.t_test(np.eye(3)).pvalue, res.pvalues, rtol=1e-10)
    assert ("P>|t|" in str(res.summary())) is use_t


def test_use_t_df_constraint():
    # GH 8610
    endog, exog, groups = _small_cluster_data()
    constraint = (np.array([[0.0, 1.0, 1.0]]), np.zeros(1))
    res = gee.GEE(endog, exog, groups, constraint=constraint).fit(use_t=True)
    assert_equal(res.df_resid_inference, 12 - 2)


@pytest.mark.parametrize("n_groups", [2, 3])
def test_use_t_too_few_groups(n_groups):
    # GH 8610, df_resid_inference would be <= 0
    endog, exog, groups = _small_cluster_data()
    keep = groups < n_groups
    mod = gee.GEE(endog[keep], exog[keep], groups[keep])
    with pytest.raises(ValueError, match="more groups"):
        mod.fit(use_t=True)
    mod.fit()

    keep = groups < 4
    res = gee.GEE(endog[keep], exog[keep], groups[keep]).fit(use_t=True)
    assert_equal(res.df_resid_inference, 1)


@pytest.mark.parametrize("model_class", [gee.OrdinalGEE, gee.NominalGEE])
def test_use_t_multicategory(model_class):
    # GH 8610
    endog, exog, groups = _small_cluster_data()
    endog = np.digitize(endog, [0.5, 1.5])
    if model_class is gee.OrdinalGEE:
        exog = exog[:, 1:]
    res = model_class(endog, exog, groups).fit(use_t=True)

    assert res.use_t
    assert_equal(res.df_resid_inference, 12 - len(res.params))
    pvalues = 2 * stats.t.sf(np.abs(res.tvalues), res.df_resid_inference)
    assert_allclose(res.pvalues, pvalues, rtol=1e-10)


def test_kauermann_carroll_constraint():
    # GH 1183, the KC covariance must be projected onto the constraint
    endog, exog, groups = _small_cluster_data()
    lhs = np.array([[0.0, 1.0, 1.0]])
    mod = gee.GEE(endog, exog, groups, constraint=(lhs, np.zeros(1)))
    res = mod.fit(cov_type="kauermann_carroll", use_t=True)

    assert_allclose(res.params @ lhs.T, 0, atol=1e-10)
    cov = res.cov_robust_kc
    assert_equal(cov.shape, (3, 3))
    assert_allclose(lhs @ cov @ lhs.T, 0, atol=1e-12)
    assert_allclose(res.bse, np.sqrt(np.diag(cov)), rtol=1e-12)


def _small_sample_ref():
    path = Path(__file__).parent / "results"
    data = pd.read_csv(path / "gee_small_sample.csv")
    ref = pd.read_csv(path / "gee_small_sample_geesmv.csv")
    return data, ref


_FAMILIES = {
    "gaussian": ("y_gauss", families.Gaussian),
    "poisson": ("y_pois", families.Poisson),
    "binomial": ("y_bin", families.Binomial),
}


@pytest.mark.parametrize("row", range(4))
def test_small_sample_cov_geesmv(row):
    # GH 1183, reference values from R geesmv, see gee_small_sample.R
    data, ref = _small_sample_ref()
    ref = ref.iloc[row]
    yname, family = _FAMILIES[ref["family"]]
    cov_type = {"kc": "kauermann_carroll", "md": "bias_reduced"}[ref["method"]]
    exog = tools.add_constant(data[["x1", "x2"]].to_numpy())
    mod = gee.GEE(data[yname], exog, data["id"], family=family())
    res = mod.fit(cov_type=cov_type)
    var = ref[["var0", "var1", "var2"]].to_numpy(float)
    assert_allclose(np.diag(res.cov_params()), var, rtol=1e-7)
    assert_allclose(res.standard_errors(cov_type), np.sqrt(var), rtol=1e-7)


@pytest.mark.parametrize(
    "fam, cs",
    [
        ("poisson", cov_struct.Independence),
        ("binomial", cov_struct.Independence),
        ("gaussian", cov_struct.Exchangeable),
    ],
)
def test_kauermann_carroll_root(fam, cs):
    # GH 1183, I - H is not symmetric here, compare to the principal root
    from scipy.linalg import sqrtm

    data, _ = _small_sample_ref()
    yname, family = _FAMILIES[fam]
    exog = tools.add_constant(data[["x1", "x2"]].to_numpy())
    mod = gee.GEE(data[yname], exog, data["id"], family=family(), cov_struct=cs())
    res = mod.fit(cov_type="kauermann_carroll")

    dmats, vmats, resids = [], [], []
    for i in range(mod.num_group):
        mu, lpr = mod.cached_means[i]
        sd = np.sqrt(mod.family.variance(mu))
        cmat, _ = mod.cov_struct.covariance_matrix(mu, i)
        dmats.append(mod.mean_deriv(mod.exog_li[i], lpr))
        vmats.append(np.outer(sd, sd) * cmat)
        resids.append(mod.endog_li[i] - mu)
    bread = np.linalg.inv(
        sum(d.T @ np.linalg.solve(v, d) for d, v in zip(dmats, vmats, strict=True))
    )
    meat = 0
    for d, v, r in zip(dmats, vmats, resids, strict=True):
        hmat = d @ bread @ d.T @ np.linalg.inv(v)
        root = np.real(sqrtm(np.linalg.inv(np.eye(len(r)) - hmat)))
        u = d.T @ np.linalg.solve(v, root @ r)
        meat = meat + np.outer(u, u)
    assert_allclose(res.cov_robust_kc, bread @ meat @ bread, rtol=1e-8)


@pytest.mark.parametrize("model_class", [gee.GEE, gee.OrdinalGEE, gee.NominalGEE])
@pytest.mark.parametrize(
    "cov_type", ["Robust", "NAIVE", "Bias_Reduced", "Kauermann_Carroll"]
)
def test_cov_type_case_insensitive(model_class, cov_type):
    endog, exog, groups = _small_cluster_data()
    if model_class is not gee.GEE:
        endog = np.digitize(endog, [0.5, 1.5])
    if model_class is gee.OrdinalGEE:
        exog = exog[:, 1:]
    mod = model_class(endog, exog, groups)
    res = mod.fit(cov_type=cov_type)
    res_lower = mod.fit(cov_type=cov_type.lower())
    assert_equal(res.cov_type, cov_type.lower())
    assert_allclose(res.bse, res_lower.bse, rtol=1e-12)


def test_gee_results_regularized_deprecated():
    # regularized is not used, the results are the same without it
    endog, exog, groups = _small_cluster_data()
    mod = gee.GEE(endog, exog, groups)
    res = mod.fit()
    args = (mod, res.params, res.normalized_cov_params, res.scale)
    kwargs = {"attr_kwds": {"cov_robust": res.cov_robust}}
    with pytest.warns(FutureWarning, match="regularized is not used"):
        res_reg = gee.GEEResults(*args, regularized=True, **kwargs)
    res_new = gee.GEEResults(*args, **kwargs)
    assert_allclose(res_reg.bse, res.bse, rtol=1e-12)
    assert_allclose(res_new.bse, res.bse, rtol=1e-12)

    # fit_regularized does not pass it
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        mod.fit_regularized(0.01)


def test_cov_type_case_weights_naive():
    endog, exog, groups = _small_cluster_data()
    mod = gee.GEE(endog, exog, groups, weights=np.ones(len(endog)))
    with pytest.raises(ValueError, match="may not be naive"):
        mod.fit(cov_type="Naive")


@pytest.mark.parametrize("cov_type", ["bias_reduced", "kauermann_carroll"])
def test_constraint_small_sample_cov_fails(cov_type, monkeypatch):
    # The expansion fails only for the small-sample covariance. That call is
    # found by its argument (the matrix returned by _bc_covmat), not by its
    # position among the calls of fit.
    endog, exog, groups = _small_cluster_data()
    constraint = (np.array([[0.0, 1.0, 1.0]]), np.zeros(1))
    mod = gee.GEE(endog, exog, groups, constraint=constraint)
    handle = mod._handle_constraint
    bc_covmat = mod._bc_covmat
    small_sample_covs = []

    def record_small_sample_cov(*args, **kwargs):
        cov = bc_covmat(*args, **kwargs)
        small_sample_covs.append(cov)
        return cov

    def fail_small_sample_cov(mean_params, bcov):
        if any(bcov is cov for cov in small_sample_covs):
            return None, None
        return handle(mean_params, bcov)

    monkeypatch.setattr(mod, "_bc_covmat", record_small_sample_cov)
    monkeypatch.setattr(mod, "_handle_constraint", fail_small_sample_cov)
    with pytest.warns(ConvergenceWarning, match="constrained GEE"):
        assert mod.fit(cov_type=cov_type) is None
    # the failing call was reached
    assert len(small_sample_covs) == 1


@pytest.mark.parametrize("cov_type", ["bias_reduced", "kauermann_carroll"])
@pytest.mark.parametrize("family", [families.Gaussian, families.Poisson])
def test_small_sample_cov_leverage_one(family, cov_type):
    # a single observation with its own dummy has leverage 1; the labels are
    # strings, so that the message cannot show the position of the group
    rng = np.random.default_rng(1)
    labels = np.array([f"site_{c}" for c in "abcdefghijk"])
    groups = np.concatenate((np.repeat(labels[:10], 4), labels[10:]))
    n = len(groups)
    exog = np.column_stack((np.ones(n), rng.standard_normal(n), groups == "site_k"))
    endog = rng.poisson(2, n).astype(float)
    mod = gee.GEE(endog, exog, groups, family=family())
    match = f'Group site_k has leverage 1.*cov_type="{cov_type}"'
    with pytest.raises(ValueError, match=match):
        mod.fit(cov_type=cov_type)
    mod.fit()


def _full_leverage(res, exog, groups):
    # Largest eigenvalue of the full leverage matrix D_i B^{-1} D_i' V_i^{-1}
    # of each group, for a Gaussian family and an exchangeable correlation
    # (D_i = X_i, V_i = R_i up to a scale that cancels), in plain numpy.
    rho = res.cov_struct.dep_params
    blocks = {}
    for g in np.unique(groups):
        m = np.sum(groups == g)
        blocks[g] = (1 - rho) * np.eye(m) + rho * np.ones((m, m))
    bmat = sum(
        exog[groups == g].T @ np.linalg.solve(r, exog[groups == g])
        for g, r in blocks.items()
    )
    lev = []
    for g, r in blocks.items():
        x = exog[groups == g]
        hmat = x @ np.linalg.solve(bmat, x.T) @ np.linalg.inv(r)
        lev.append(np.linalg.eigvals(hmat).real.max())
    return np.array(lev)


@pytest.mark.parametrize("cov_type", ["bias_reduced", "kauermann_carroll"])
@pytest.mark.parametrize(
    "jitter, raises",
    [(0.0, True), (1e-5, True), (1e-4, False)],
    ids=["exact", "within_1e-8", "outside_1e-8"],
)
def test_small_sample_cov_leverage_exchangeable(jitter, raises, cov_type):
    # The leverages are the eigenvalues of the full leverage matrix of each
    # group. A single observation with a dummy that is 1 there and `jitter`
    # times noise elsewhere has a leverage 1 - O(jitter**2), and leverages
    # within 1e-8 of 1 count as 1.
    rng = np.random.default_rng(1)
    groups = np.r_[np.repeat(np.arange(10), 4), 10]
    n = len(groups)
    dummy = (groups == 10) + jitter * rng.standard_normal(n) * (groups != 10)
    exog = np.column_stack((np.ones(n), rng.standard_normal(n), dummy))
    endog = rng.standard_normal(n)
    mod = gee.GEE(endog, exog, groups, cov_struct=cov_struct.Exchangeable())
    lev = _full_leverage(mod.fit(), exog, groups)
    assert lev[:10].max() < 0.5
    assert bool(1 - lev[10] < 1e-8) is raises
    if raises:
        with pytest.raises(ValueError, match="Group 10 has leverage 1"):
            mod.fit(cov_type=cov_type)
    else:
        assert np.all(np.isfinite(mod.fit(cov_type=cov_type).bse))


@pytest.mark.parametrize("cov_type", ["bias_reduced", "kauermann_carroll"])
def test_small_sample_cov_naive_not_finite(cov_type):
    # An observation with y = 0 and its own dummy in a Poisson model drives
    # the estimate of the dummy to -inf and the covariance to NaN.
    rng = np.random.default_rng(3)
    groups = np.repeat(np.arange(11), 4)
    n = len(groups)
    dummy = np.zeros(n)
    dummy[-1] = 1.0
    exog = np.column_stack((np.ones(n), rng.standard_normal(n), dummy))
    endog = rng.poisson(2, n) + 1.0
    endog[-1] = 0.0
    mod = gee.GEE(
        endog,
        exog,
        groups,
        family=families.Poisson(),
        cov_struct=cov_struct.Exchangeable(),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        assert not np.isfinite(mod.fit().cov_naive).all()
        match = f'not finite.*cov_type="{cov_type}"'
        with pytest.raises(ValueError, match=match):
            mod.fit(cov_type=cov_type)


def _margeff_model(model_class, use_t=False):
    endog, exog, groups = _small_cluster_data()
    if model_class is gee.OrdinalGEE:
        # two categories, with one column of marginal effects
        endog = np.digitize(endog, [1.0])
        mod = gee.OrdinalGEE(endog, exog[:, 1:], groups)
    else:
        mod = gee.GEE(1.0 * (endog > 1), exog, groups, family=families.Binomial())
    return mod.fit(use_t=use_t)


@pytest.mark.parametrize("model_class", [gee.GEE, gee.OrdinalGEE])
def test_margeff_summary(model_class):
    marg = _margeff_model(model_class).get_margeff()
    smry = str(marg.summary(alpha=0.1))
    assert "[0.05" in smry
    assert "0.95]" in smry


@pytest.mark.parametrize("use_t", [False, True])
@pytest.mark.parametrize("model_class", [gee.GEE, gee.OrdinalGEE])
def test_margeff_use_t(model_class, use_t):
    res = _margeff_model(model_class, use_t=use_t)
    marg = res.get_margeff()

    dist = stats.t(res.df_resid_inference) if use_t else stats.norm
    assert_allclose(marg.pvalues, 2 * dist.sf(np.abs(marg.tvalues)), rtol=1e-12)
    q = dist.ppf(0.975)
    ci = marg.conf_int()
    assert_allclose(ci[:, 0], marg.margeff - q * marg.margeff_se, rtol=1e-12)
    assert_allclose(ci[:, 1], marg.margeff + q * marg.margeff_se, rtol=1e-12)
    assert ("P>|t|" in str(marg.summary())) is use_t
    assert ("t" in marg.summary_frame().columns) is use_t


@pytest.fixture(scope="module")
def margeff_independence():
    # regressors: constant, two continuous, a dummy and a count variable.
    # Under independence with the naive covariance a binomial (Poisson)
    # GEE is the Logit (Poisson) maximum likelihood fit.
    rng = np.random.default_rng(4158)
    n = 300
    exog = np.column_stack(
        [
            rng.uniform(0.5, 2, size=(n, 2)),
            rng.integers(0, 2, size=n),
            rng.integers(0, 5, size=n),
        ]
    )
    exog = tools.add_constant(exog.astype(float))
    linpred = exog @ [-0.3, 0.4, -0.3, 0.5, 0.1]
    y_bin = (rng.uniform(size=n) < 1 / (1 + np.exp(-linpred))).astype(float)
    y_count = rng.poisson(np.exp(linpred)).astype(float)
    groups = np.repeat(np.arange(n // 5), 5)
    out = {}
    for name, endog, family, disc in [
        ("binomial", y_bin, families.Binomial, discrete.Logit),
        ("poisson", y_count, families.Poisson, discrete.Poisson),
    ]:
        res = gee.GEE(endog, exog, groups, family=family()).fit(
            cov_type="naive", ctol=1e-12
        )
        out[name] = (res, disc(endog, exog).fit(disp=0, tol=1e-12))
    return out


# the elasticities with respect to x are zero at x = 0
@pytest.mark.parametrize(
    "at, method",
    [
        (at, method)
        for at in ["overall", "mean", "median", "zero"]
        for method in ["dydx", "eyex", "dyex", "eydx"]
        if not (at == "zero" and method in ("eyex", "dyex"))
    ],
)
def test_margeff_discrete(margeff_independence, at, method):
    res, res_disc = margeff_independence["binomial"]
    marg = res.get_margeff(at=at, method=method)
    marg_disc = res_disc.get_margeff(at=at, method=method)
    # rtol: both fits are solved to 1e-12
    assert_allclose(marg.margeff, marg_disc.margeff, rtol=1e-8)
    assert_allclose(marg.margeff_se, marg_disc.margeff_se, rtol=1e-8)
    assert marg.margeff_options == {"method": method, "at": at}


def test_margeff_numerical_derivative(margeff_independence):
    # the average derivative of the fitted mean with respect to each
    # regressor, by central differences at the estimated parameters
    res, _ = margeff_independence["poisson"]
    exog = res.model.exog
    mu = res.predict(exog)
    h = 1e-6
    for method in ["dydx", "eydx"]:
        marg = res.get_margeff(method=method)
        expected = []
        for k in range(1, exog.shape[1]):
            up, down = exog.copy(), exog.copy()
            up[:, k] += h
            down[:, k] -= h
            deriv = (res.predict(up) - res.predict(down)) / (2 * h)
            if method == "eydx":
                deriv = deriv / mu
            expected.append(deriv.mean())
        # rtol: central differences
        assert_allclose(marg.margeff, expected, rtol=1e-6)


def _fit_margeff_offset(margeff_independence, name):
    mod = margeff_independence["binomial" if name == "binomial" else "poisson"][0].model
    family = families.Gaussian() if name == "gaussian" else mod.family
    offset = np.linspace(-0.2, 1.5, len(mod.endog))
    return gee.GEE(
        mod.endog, mod.exog, mod.groups, family=family, offset=offset
    ).fit()


@pytest.mark.parametrize(
    "name, method",
    [("binomial", method) for method in ["dydx", "dyex", "eydx", "eyex"]]
    + [("poisson", "dydx"), ("poisson", "dyex")]
    + [("gaussian", "eydx"), ("gaussian", "eyex")],
)
def test_margeff_offset(margeff_independence, name, method):
    # GH-2164, the offset was ignored
    res = _fit_margeff_offset(margeff_independence, name)
    with pytest.raises(NotImplementedError, match="Margins with offset"):
        res.get_margeff(method=method)


@pytest.mark.parametrize("at", ["overall", "mean", "all"])
@pytest.mark.parametrize(
    "name, method",
    [
        ("gaussian", "dydx"),
        ("gaussian", "dyex"),
        ("poisson", "eydx"),
        ("poisson", "eyex"),
    ],
)
def test_margeff_offset_no_effect(margeff_independence, name, method, at):
    # the offset cancels: the effects are b, or b * x for the "ex" methods
    res = _fit_margeff_offset(margeff_independence, name)
    marg = res.get_margeff(at=at, method=method)
    x = res.model.exog[:, 1:]
    scale = x if method.endswith("ex") else np.ones_like(x)
    if at != "all":
        scale = scale.mean(0)
        assert_allclose(marg.margeff_se, res.bse[1:] * scale, rtol=1e-6)
    assert_allclose(marg.margeff, res.params[1:] * scale, rtol=1e-10)


@pytest.mark.parametrize("name, method", [("gaussian", "dydx"), ("poisson", "eydx")])
def test_margeff_offset_no_effect_discrete(margeff_independence, name, method):
    # also for the discrete changes, whose standard errors are not available
    res = _fit_margeff_offset(margeff_independence, name)
    marg = res.get_margeff(at="all", method=method, dummy=True, count=True)
    expected = np.tile(res.params[1:], (len(res.model.endog), 1))
    assert_allclose(marg.margeff, expected, rtol=1e-10)


@pytest.mark.parametrize("name", ["offset", "exposure"])
def test_null_offset_no_warning(name):
    # the null model was created with the GEE arguments, for example groups,
    # and GLM warned about unknown kwargs
    rng = np.random.default_rng(12345)
    nobs = 120
    exog = np.column_stack((np.ones(nobs), rng.normal(size=nobs)))
    groups = np.repeat(np.arange(30), 4)
    offset = rng.uniform(0, 1, size=nobs)
    endog = rng.poisson(np.exp(0.2 + 0.3 * exog[:, 1] + offset))
    kwds = {name: offset if name == "offset" else np.exp(offset)}
    family = families.Poisson()

    res = gee.GEE(endog, exog, groups, family=family, **kwds).fit()
    res_glm = GLM(endog, exog, family=family, **kwds).fit()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res.summary2()
        assert_allclose(res.null, res_glm.null, rtol=1e-10)
        assert_allclose(res.llnull, res_glm.llnull, rtol=1e-10)
        assert_allclose(res.null_deviance, res_glm.null_deviance, rtol=1e-10)


def test_margeff_offset_zero(margeff_independence):
    res = margeff_independence["binomial"][0]
    mod = res.model
    res_zero = gee.GEE(
        mod.endog, mod.exog, mod.groups, family=mod.family, offset=np.zeros(300)
    ).fit(cov_type="naive", ctol=1e-12)
    assert_allclose(
        res_zero.get_margeff().margeff, res.get_margeff().margeff, rtol=1e-10
    )


@pytest.mark.parametrize("dummy, count", [(True, False), (False, True), (True, True)])
def test_margeff_dummy_count(margeff_independence, dummy, count):
    # discrete changes: the dummy from 0 to 1, and half the change of the
    # count from x - 1 to x + 1
    res, res_disc = margeff_independence["poisson"]
    marg = res.get_margeff(dummy=dummy, count=count)
    marg_disc = res_disc.get_margeff(dummy=dummy, count=count)
    # rtol: both fits are solved to 1e-12
    assert_allclose(marg.margeff, marg_disc.margeff, rtol=1e-8)
    assert_allclose(marg.margeff_se, marg_disc.margeff_se, rtol=1e-8)

    exog = res.model.exog
    params = np.asarray(res.params)
    if dummy:
        hi, lo = exog.copy(), exog.copy()
        hi[:, 3], lo[:, 3] = 1, 0
        change = np.exp(hi @ params) - np.exp(lo @ params)
        assert_allclose(marg.margeff[2], change.mean(), rtol=1e-10)
    if count:
        hi, lo = exog.copy(), exog.copy()
        hi[:, 4] += 1
        lo[:, 4] -= 1
        change = (np.exp(hi @ params) - np.exp(lo @ params)) / 2
        assert_allclose(marg.margeff[3], change.mean(), rtol=1e-10)


def _binary_multicategory_model(margeff_independence, model_class, **kwargs):
    # OrdinalGEE models P(y = 1) and NominalGEE models P(y = 0) of a binary
    # response with the logit link, like binomial GEEs of y and of 1 - y with
    # a constant
    res_bin, _ = margeff_independence["binomial"]
    endog = res_bin.model.endog
    exog = res_bin.model.exog
    groups = res_bin.model.groups
    if model_class is gee.OrdinalGEE:
        mod = gee.OrdinalGEE(endog, exog[:, 1:], groups, **kwargs)
        endog_bin = endog
    else:
        mod = gee.NominalGEE(endog, exog, groups, **kwargs)
        endog_bin = 1 - endog
    mod_bin = gee.GEE(endog_bin, exog, groups, family=families.Binomial(), **kwargs)
    return mod, mod_bin


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dummy": True},
        {"count": True},
        {"dummy": True, "count": True, "method": "eydx"},
        {"dummy": True, "count": True, "at": "mean"},
    ],
)
@pytest.mark.parametrize("model_class", [gee.OrdinalGEE, gee.NominalGEE])
def test_margeff_dummy_count_binary_multicategory(
    margeff_independence, model_class, kwargs
):
    # The discrete changes of the dummy and count regressors and their
    # standard errors equal those of the binomial GEE. They raised
    # NotImplementedError because the model had an offset of zeros.
    mod, mod_bin = _binary_multicategory_model(margeff_independence, model_class)
    res = mod.fit(ctol=1e-12)
    res_bin = mod_bin.fit(ctol=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        marg = res.get_margeff(**kwargs)
    marg_bin = res_bin.get_margeff(**kwargs)
    # rtol: both fits are solved to ctol=1e-12
    assert_allclose(marg.margeff, marg_bin.margeff, rtol=1e-8)
    assert_allclose(marg.margeff_se, marg_bin.margeff_se, rtol=1e-8)
    # no offset was given, so the model has none
    assert mod.offset is None

    if kwargs == {"dummy": True}:
        # the average change of expit(x'b) when the dummy goes from 0 to 1
        exog = res.model.exog
        params = np.asarray(res.params)
        hi, lo = exog.copy(), exog.copy()
        hi[:, 3], lo[:, 3] = 1, 0
        change = 1 / (1 + np.exp(-hi @ params)) - 1 / (1 + np.exp(-lo @ params))
        assert_allclose(marg.margeff[2], change.mean(), rtol=1e-10)


@pytest.mark.parametrize("model_class", [gee.OrdinalGEE, gee.NominalGEE])
def test_margeff_dummy_count_multicategory_offset(margeff_independence, model_class):
    # with an offset of the user the marginal effects are not available, as
    # for a binomial GEE with an offset
    res_bin, _ = margeff_independence["binomial"]
    offset = np.linspace(-0.2, 0.2, len(res_bin.model.endog))
    mod, mod_bin = _binary_multicategory_model(
        margeff_independence, model_class, offset=offset
    )
    assert_allclose(mod.offset, offset, rtol=1e-12)
    for res in [mod.fit(), mod_bin.fit()]:
        for kwargs in [{}, {"dummy": True}, {"count": True}]:
            with pytest.raises(NotImplementedError, match="Margins with offset"):
                res.get_margeff(**kwargs)


def _nominal_margeff_data(n_per_group=1):
    # A response with three categories. Regressors: constant, two
    # continuous, a dummy and a count variable.
    rng = np.random.default_rng(11929)
    n = 400
    exog = np.column_stack(
        [
            rng.uniform(0.5, 2, size=(n, 2)),
            rng.integers(0, 2, size=n),
            rng.integers(0, 5, size=n),
        ]
    )
    exog = tools.add_constant(exog.astype(float))
    coefs = np.array([[0.3, -0.5, 0.8, 0.6, -0.2], [-0.4, 0.7, -0.3, -0.5, 0.2]])
    linpred = np.column_stack([exog @ coefs.T, np.zeros(n)])
    prob = np.exp(linpred) / np.exp(linpred).sum(1, keepdims=True)
    endog = (rng.uniform(size=(n, 1)) > prob.cumsum(1)).sum(1).astype(float)
    groups = np.repeat(np.arange(n // n_per_group), n_per_group)
    return endog, exog, groups


@pytest.fixture(scope="module")
def nominal_mnlogit():
    # With one observation per group and NominalIndependence, NominalGEE is
    # the MNLogit fit and its robust covariance is the cluster covariance of
    # MNLogit without the small sample correction, see #11708. The
    # reference category of NominalGEE is the largest, that of MNLogit the
    # smallest: y + 1 mod 3 makes the largest category the smallest.
    endog, exog, groups = _nominal_margeff_data()
    res = gee.NominalGEE(endog, exog, groups).fit(ctol=1e-12)
    res_mnl = discrete.MNLogit((endog + 1) % 3, exog).fit(
        disp=0,
        tol=1e-12,
        cov_type="cluster",
        cov_kwds={"groups": groups, "use_correction": False},
    )
    return res, res_mnl


# the categories 0, 1, 2 of NominalGEE are the columns 1, 2, 0 of MNLogit
_MNLOGIT_ORDER = [1, 2, 0]


# the elasticities with respect to x are zero at x = 0
@pytest.mark.parametrize(
    "at, method",
    [
        (at, method)
        for at in ["overall", "mean", "median", "zero"]
        for method in ["dydx", "eyex", "dyex", "eydx"]
        if not (at == "zero" and method in ("eyex", "dyex"))
    ],
)
def test_margeff_nominal_mnlogit(nominal_mnlogit, at, method):
    res, res_mnl = nominal_mnlogit
    # the fits agree, so that the margins must agree
    assert_allclose(res.params, res_mnl.params.ravel("F"), rtol=1e-8)
    assert_allclose(res.cov_params(), res_mnl.cov_params(), rtol=1e-8)

    marg = res.get_margeff(at=at, method=method)
    marg_mnl = res_mnl.get_margeff(at=at, method=method)
    assert marg.margeff.shape == (4, 3)
    # rtol: both fits are solved to 1e-12
    assert_allclose(marg.margeff, marg_mnl.margeff[:, _MNLOGIT_ORDER], rtol=1e-7)
    assert_allclose(
        marg.margeff_se, marg_mnl.margeff_se[:, _MNLOGIT_ORDER], rtol=1e-7
    )
    # the covariance is stacked by category, as for MNLogit; rtol as above
    order = np.arange(12).reshape(3, 4)[_MNLOGIT_ORDER].ravel()
    assert_allclose(marg.margeff_cov, marg_mnl.margeff_cov[order][:, order], rtol=1e-7)
    # the probabilities sum to one, so the effects on them sum to zero
    if method == "dydx":
        # atol: the sum is zero up to rounding, the effects are about 0.1
        assert_allclose(marg.margeff.sum(1), 0, atol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dummy": True},
        {"count": True},
        {"dummy": True, "count": True, "method": "eydx"},
        {"dummy": True, "count": True, "at": "mean"},
    ],
)
def test_margeff_nominal_mnlogit_dummy_count(nominal_mnlogit, kwargs):
    res, res_mnl = nominal_mnlogit
    marg = res.get_margeff(**kwargs)
    marg_mnl = res_mnl.get_margeff(**kwargs)
    # rtol: both fits are solved to 1e-12
    assert_allclose(marg.margeff, marg_mnl.margeff[:, _MNLOGIT_ORDER], rtol=1e-7)
    assert_allclose(
        marg.margeff_se, marg_mnl.margeff_se[:, _MNLOGIT_ORDER], rtol=1e-7
    )

    # The discrete changes of the probabilities, at the estimated parameters:
    # the dummy from 0 to 1, and half the change of the count from x - 1 to
    # x + 1. For eydx the changes are of the log probabilities.
    exog = res.model.exog_orig
    if kwargs.get("at") == "mean":
        exog = exog.mean(0, keepdims=True)
    transform = np.log if kwargs.get("method") == "eydx" else (lambda p: p)

    def change(col, lo, hi):
        exog_lo, exog_hi = exog.copy(), exog.copy()
        exog_lo[:, col], exog_hi[:, col] = lo, hi
        prob_lo = transform(res.model.predict(res.params, exog_lo))
        prob_hi = transform(res.model.predict(res.params, exog_hi))
        return (prob_hi - prob_lo).mean(0)

    # the effects have no row for the constant, exog has it in column 0
    if kwargs.get("dummy"):
        assert_allclose(marg.margeff[2], change(3, 0, 1), rtol=1e-10)
    if kwargs.get("count"):
        count = exog[:, 4]
        expected = change(4, count - 1, count + 1) / 2
        assert_allclose(marg.margeff[3], expected, rtol=1e-10)


def _nominal_avg_effects(model, params, exog, h=1e-5):
    # the average derivative of the probabilities with respect to each
    # non-constant regressor, by central differences of predict
    effects = []
    for k in range(1, exog.shape[1]):
        up, down = exog.copy(), exog.copy()
        up[:, k] += h
        down[:, k] -= h
        deriv = (model.predict(params, up) - model.predict(params, down)) / (2 * h)
        effects.append(deriv.mean(0))
    return np.array(effects)


def test_margeff_nominal_clustered():
    # Clustered data and a working dependence, which do not reduce to
    # MNLogit. The effects are the average derivatives of the predicted
    # probabilities, and their covariance is J V J' with J the derivative of
    # the effects with respect to the parameters, both by numerical
    # differences.
    from statsmodels.tools.numdiff import approx_fprime

    endog, exog, groups = _nominal_margeff_data(n_per_group=4)
    # GlobalOddsRatio("nominal") is deprecated
    with pytest.warns(FutureWarning, match=r'GlobalOddsRatio\("nominal"\)'):
        gor = cov_struct.GlobalOddsRatio("nominal")
    model = gee.NominalGEE(endog, exog, groups, cov_struct=gor)
    res = model.fit()
    params = np.asarray(res.params)
    marg = res.get_margeff()

    expected = _nominal_avg_effects(model, params, exog)
    # rtol: central differences
    assert_allclose(marg.margeff, expected, rtol=1e-7)

    jac = approx_fprime(
        params, lambda p: _nominal_avg_effects(model, p, exog).ravel("F"), centered=True
    )
    cov = jac @ np.asarray(res.cov_params()) @ jac.T
    # rtol: nested numerical differences. atol: covariances close to zero
    # have an absolute error of about 1e-9 from the differences, the
    # largest element is about 2e-3.
    assert_allclose(marg.margeff_cov, cov, rtol=1e-4, atol=1e-5 * np.abs(cov).max())
    se = np.sqrt(np.diag(cov)).reshape(4, 3, order="F")
    assert_allclose(marg.margeff_se, se, rtol=1e-4)


def test_margeff_nominal_at_all():
    endog, exog, groups = _nominal_margeff_data(n_per_group=4)
    res = gee.NominalGEE(endog, exog, groups).fit()
    marg = res.get_margeff(at="all")
    assert marg.margeff.shape == (len(endog), 4, 3)
    # the effect at each observation, P_j (b_j - sum_l P_l b_l) with the
    # coefficients of the largest category zero
    prob = res.model.predict(res.params)
    coefs = np.vstack([np.reshape(np.asarray(res.params), (2, 5)), np.zeros(5)])
    expected = prob[:, None, :] * (coefs.T[None] - (prob @ coefs)[:, :, None])
    assert_allclose(marg.margeff, expected[:, 1:], rtol=1e-10)
    assert_allclose(res.get_margeff().margeff, marg.margeff.mean(0), rtol=1e-10)
    with pytest.raises(ValueError, match="Only margeff are available"):
        marg.summary_frame()


@pytest.mark.parametrize("use_t", [False, True])
def test_margeff_nominal_summary(use_t):
    endog, exog, groups = _nominal_margeff_data(n_per_group=4)
    data = pd.DataFrame(exog[:, 1:], columns=["x1", "x2", "d", "c"])
    data["y"] = endog
    data["g"] = groups
    res = gee.NominalGEE.from_formula("y ~ x1 + x2 + d + c", "g", data).fit(
        use_t=use_t
    )
    marg = res.get_margeff()

    frame = marg.summary_frame(alpha=0.1)
    assert list(frame.index.get_level_values("endog")) == list(
        np.repeat(["y=0.0", "y=1.0", "y=2.0"], 4)
    )
    assert list(frame.index.get_level_values("exog")) == ["x1", "x2", "d", "c"] * 3
    stat = "t" if use_t else "z"
    assert frame.columns[2] == stat
    assert frame.columns[3] == f"Pr(>|{stat}|)"
    # the columns of each category are those of its column of the results
    ci_frame = marg.conf_int(0.1)
    expected = np.column_stack(
        [
            a.ravel("F")
            for a in [
                marg.margeff,
                marg.margeff_se,
                marg.tvalues,
                marg.pvalues,
                ci_frame[:, 0],
                ci_frame[:, 1],
            ]
        ]
    )
    assert_allclose(frame.to_numpy(), expected, rtol=1e-12)

    dist = stats.t(res.df_resid_inference) if use_t else stats.norm
    assert_allclose(marg.pvalues, 2 * dist.sf(np.abs(marg.tvalues)), rtol=1e-12)
    ci = marg.conf_int()
    assert ci.shape == (4, 2, 3)
    q = dist.ppf(0.975)
    assert_allclose(ci[:, 0], marg.margeff - q * marg.margeff_se, rtol=1e-12)
    assert_allclose(ci[:, 1], marg.margeff + q * marg.margeff_se, rtol=1e-12)

    # One table per category: a header with the name of the category in its
    # first cell, then one row per variable. The effect is printed with 4
    # decimals and the other columns with 3, so each is compared with the
    # value rounded to half a unit of the last digit.
    table = marg.summary(alpha=0.1).tables[1].data
    names = ["x1", "x2", "d", "c"]
    ynames = ["y=0.0", "y=1.0", "y=2.0"]
    block = len(names) + 1
    assert len(table) == len(ynames) * block
    for eq, yname in enumerate(ynames):
        header, *rows = table[eq * block : (eq + 1) * block]
        assert [cell.strip() for cell in header] == [
            yname,
            "dy/dx",
            "std err",
            stat,
            f"P>|{stat}|",
            "[0.05",
            "0.95]",
        ]
        assert [row[0].strip() for row in rows] == names
        cells = np.asarray([row[1:] for row in rows], dtype=float)
        assert_allclose(cells[:, 0], marg.margeff[:, eq], rtol=0, atol=5e-5)
        assert_allclose(cells[:, 1], marg.margeff_se[:, eq], rtol=0, atol=5e-4)
        assert_allclose(cells[:, 2], marg.tvalues[:, eq], rtol=0, atol=5e-4)
        assert_allclose(cells[:, 3], marg.pvalues[:, eq], rtol=0, atol=5e-4)
        assert_allclose(cells[:, 4:], marg.conf_int(0.1)[:, :, eq], rtol=0, atol=5e-4)


def test_margeff_nominal_offset():
    # The effects would depend on the offset, which MNLogit does not have
    endog, exog, groups = _nominal_margeff_data(n_per_group=4)
    offset = np.linspace(-0.2, 0.2, len(endog))
    res = gee.NominalGEE(endog, exog, groups, offset=offset).fit()
    with pytest.raises(NotImplementedError, match="Margins with offset"):
        res.get_margeff()


@pytest.mark.parametrize("regularized", [False, True])
def test_nominal_offset_summary2(regularized):
    # summary2 raised a TypeError from the null model, which needs the link
    endog, exog, groups = _nominal_margeff_data(n_per_group=4)
    offset = pd.Series(np.linspace(-0.2, 0.2, len(endog)), name="off")
    model = gee.NominalGEE(endog, exog, groups, offset=offset)
    if regularized:
        res = model.fit_regularized(0.01)
    else:
        res = model.fit()
    smry = res.summary2()
    header = smry.tables[0].to_numpy().ravel().tolist()
    assert "Offset:" in header
    # as without an offset, there is no log-likelihood
    assert "LL-Null:" not in header
    assert_allclose(np.asarray(smry.tables[1]["Coef."], dtype=float), res.params)


def test_nominal_offset_null_not_implemented():
    endog, exog, groups = _nominal_margeff_data(n_per_group=4)
    offset = np.linspace(-0.2, 0.2, len(endog))
    res = gee.NominalGEE(endog, exog, groups, offset=offset).fit()
    for name in ["null", "llnull", "null_deviance"]:
        with pytest.raises(NotImplementedError, match="multinomial logit"):
            getattr(res, name)

    # without an offset, null does not need the link
    res = gee.NominalGEE(endog, exog, groups).fit()
    assert_allclose(res.null, res.model.endog.mean(), rtol=1e-12)


def test_margeff_at_all(margeff_independence):
    # the marginal effect at each observation, p (1 - p) b for the logit
    res, _ = margeff_independence["binomial"]
    marg = res.get_margeff(at="all")
    prob = np.asarray(res.fittedvalues)
    expected = (prob * (1 - prob))[:, None] * np.asarray(res.params)[1:]
    assert_allclose(marg.margeff, expected, rtol=1e-10)
    with pytest.raises(ValueError, match="Only margeff are available"):
        marg.summary_frame()


def test_margeff_constraint():
    # The marginal effects of a Poisson model are mean(mu) * b, with the
    # delta method gradient mean(mu x_j) b_k + mean(mu) [j == k].
    from statsmodels.tools.sm_exceptions import ValueWarning

    endog, exog, groups = _small_cluster_data()
    endog = np.round(np.exp(endog / 2))
    lhs = np.array([[0.0, 1.0, -1.0]])
    res = gee.GEE(
        endog, exog, groups, family=families.Poisson(), constraint=(lhs, np.zeros(1))
    ).fit()
    assert_allclose(res.params[1], res.params[2], rtol=1e-10)
    with pytest.warns(ValueWarning, match="marginal effects ignore constraints"):
        marg = res.get_margeff()
    mu = res.fittedvalues
    params = res.params
    assert_allclose(marg.margeff, mu.mean() * params[1:], rtol=1e-10)
    grad = np.outer(params[1:], (mu[:, None] * exog).mean(0))
    grad[:, 1:] += mu.mean() * np.eye(2)
    cov = grad @ res.cov_params() @ grad.T
    assert_allclose(marg.margeff_cov, cov, rtol=1e-8)
    assert_allclose(marg.margeff_se, np.sqrt(np.diag(cov)), rtol=1e-8)


_FG_MBN_FAMILIES = ["y_gauss", "y_pois", "y_bin"]
_FG_MBN_CORSTR = ["independence", "exchangeable"]
_MBN_CASES = list(
    itertools.product(["equal", "equal8"], _FG_MBN_FAMILIES, _FG_MBN_CORSTR)
)
# "hilev" has a cluster with a leverage of 0.985, above the bound b = 0.75
_FG_CASES = [
    *itertools.product(
        ["equal", "equal8", "unequal"], _FG_MBN_FAMILIES, _FG_MBN_CORSTR
    ),
    ("hilev", "y_gauss", "exchangeable"),
]


@pytest.fixture(scope="module")
def fg_mbn_ref():
    path = Path(__file__).parent / "results"
    ref = pd.read_csv(path / "gee_fg_mbn_ref.csv")
    sim = pd.read_csv(path / "gee_fg_mbn.csv")
    data = {
        "equal": sim[sim["id"] <= 12],
        "equal8": sim[sim["id"] <= 8],
        "hilev": sim[sim["id"] > 100],
        "unequal": pd.read_csv(path / "gee_small_sample.csv"),
    }
    return ref, data


def _fg_mbn_case(fg_mbn_ref, method, data_name, endog, corstr):
    ref, data = fg_mbn_ref
    row = ref[
        (ref["method"] == method)
        & (ref["data"] == data_name)
        & (ref["endog"] == endog)
        & (ref["corstr"] == corstr)
    ]
    assert len(row) == 1
    return data[data_name], row.iloc[0]


def _fg_mbn_fit(data, endog, corstr, cov_type):
    family = {
        "y_gauss": families.Gaussian,
        "y_pois": families.Poisson,
        "y_bin": families.Binomial,
    }[endog]
    cs = {
        "independence": cov_struct.Independence,
        "exchangeable": cov_struct.Exchangeable,
    }[corstr]
    exog = tools.add_constant(data[["x1", "x2"]].to_numpy())
    mod = gee.GEE(data[endog], exog, data["id"], family=family(), cov_struct=cs())
    return mod.fit(cov_type=cov_type, ctol=1e-12, maxiter=200)


@pytest.mark.parametrize(
    "data_name, endog, corstr", _FG_CASES, ids=["-".join(c) for c in _FG_CASES]
)
def test_fay_graubard_saws(fg_mbn_ref, data_name, endog, corstr):
    # reference values from R saws, see gee_fg_mbn.R
    data, ref = _fg_mbn_case(fg_mbn_ref, "fg_saws", data_name, endog, corstr)
    res = _fg_mbn_fit(data, endog, corstr, "fay_graubard")
    cov = ref[[f"v{i}" for i in range(9)]].to_numpy(float).reshape(3, 3)
    assert_equal(res.cov_type, "fay_graubard")
    assert_allclose(res.cov_params(), cov, rtol=1e-9, atol=1e-12)
    assert_allclose(res.standard_errors("fay_graubard"), np.sqrt(np.diag(cov)))
    assert res._results.cov_params_default is res._results.cov_robust_fg


def test_fay_graubard_weights():
    # direct computation with each group's weighted score and information
    endog, exog, groups = _small_cluster_data()
    weights = np.repeat(np.linspace(0.5, 2, 12), 4)
    mod = gee.GEE(endog, exog, groups, weights=weights)
    res = mod.fit(cov_type="fay_graubard")

    resid = endog - exog @ res.params
    omega = [
        exog[groups == g].T @ (weights[groups == g, None] * exog[groups == g])
        for g in range(12)
    ]
    omegai = np.linalg.inv(sum(omega))
    meat = meat_fg = 0
    for g in range(12):
        ix = groups == g
        score = exog[ix].T @ (weights[ix] * resid[ix])
        meat = meat + np.outer(score, score)
        score = score / np.sqrt(1 - np.minimum(0.75, np.diag(omega[g] @ omegai)))
        meat_fg = meat_fg + np.outer(score, score)
    # the same convention as the robust covariance
    assert_allclose(res.cov_robust, omegai @ meat @ omegai, rtol=1e-10)
    assert_allclose(res.cov_robust_fg, omegai @ meat_fg @ omegai, rtol=1e-10)


def test_fay_graubard_constraint():
    endog, exog, groups = _small_cluster_data()
    lhs = np.array([[0.0, 1.0, 1.0]])
    mod = gee.GEE(endog, exog, groups, constraint=(lhs, np.zeros(1)))
    res = mod.fit(cov_type="fay_graubard")
    assert_equal(res.cov_robust_fg.shape, (3, 3))
    assert_allclose(lhs @ res.cov_robust_fg @ lhs.T, 0, atol=1e-12)
    assert_allclose(res.bse, np.sqrt(np.diag(res.cov_robust_fg)), rtol=1e-12)


def test_fay_graubard_not_available():
    endog, exog, groups = _small_cluster_data()
    res = gee.GEE(endog, exog, groups).fit()
    with pytest.raises(ValueError, match="fay_graubard"):
        res.standard_errors("fay_graubard")


@pytest.mark.skipif(
    PYTHON_IMPL_WASM,
    reason="np.linalg.inv does not raise for a singular matrix on WASM",
)
@pytest.mark.parametrize("cov_type", ["fay_graubard", "morel_bokossa_neerchal"])
def test_fg_mbn_rank_deficient(cov_type):
    # a duplicated column: like the robust covariance, the covariance
    # uses the pseudoinverse of the information matrix
    endog, exog, groups = _small_cluster_data()
    exog = np.column_stack((exog, exog[:, 1]))
    with pytest.warns(SingularMatrixWarning, match="rank-deficient"):
        res = gee.GEE(endog, exog, groups).fit(cov_type=cov_type)

    # direct computation for the Gaussian family and independence
    n_groups, k_params = 12, exog.shape[1]
    resid = endog - exog @ res.params
    omega = [exog[groups == g].T @ exog[groups == g] for g in range(n_groups)]
    omegai = np.linalg.pinv(sum(omega))
    scores = [exog[groups == g].T @ resid[groups == g] for g in range(n_groups)]
    if cov_type == "fay_graubard":
        scores = [
            s / np.sqrt(1 - np.minimum(0.75, np.diag(o @ omegai)))
            for s, o in zip(scores, omega, strict=True)
        ]
        expected = omegai @ sum(np.outer(s, s) for s in scores) @ omegai
    else:
        # the scale of a Gaussian fit divides by the degrees of freedom of
        # the rank of exog, see test_df_resid_rank_deficient
        nobs = len(endog)
        df_resid = nobs - np.linalg.matrix_rank(exog)
        scale = np.sum(resid**2) / df_resid
        meat = sum(np.outer(s, s) for s in scores)
        c = (nobs - 1) / (nobs - k_params) * n_groups / (n_groups - 1)
        delta = k_params / (n_groups - k_params)
        xi = max(1.0, np.trace(omegai @ meat) / (k_params * scale))
        expected = c * omegai @ meat @ omegai + delta * xi * scale * omegai
    assert_allclose(res.cov_params(), expected, rtol=1e-8, atol=1e-12)
    assert np.isfinite(res.bse).all()
    assert_allclose(res.bse, np.sqrt(np.diag(expected)), rtol=1e-8)


def test_fay_graubard_bound():
    # x2 is nonzero only in group 0, so the share of group 0 is 1 for it and
    # the bound b = 0.75 applies
    endog, exog, groups = _small_cluster_data()
    exog = exog.copy()
    exog[groups != 0, 2] = 0
    res = gee.GEE(endog, exog, groups).fit(cov_type="fay_graubard")

    resid = endog - exog @ res.params
    omega = [exog[groups == g].T @ exog[groups == g] for g in range(12)]
    omegai = np.linalg.inv(sum(omega))
    share = np.diag(omega[0] @ omegai)
    assert share.max() > 0.75
    meat = 0
    for g in range(12):
        ix = groups == g
        score = exog[ix].T @ resid[ix]
        score = score / np.sqrt(1 - np.minimum(0.75, np.diag(omega[g] @ omegai)))
        meat = meat + np.outer(score, score)
    assert np.isfinite(res.cov_robust_fg).all()
    assert_allclose(res.cov_robust_fg, omegai @ meat @ omegai, rtol=1e-10)


@pytest.mark.parametrize(
    "data_name, endog, corstr", _MBN_CASES, ids=["-".join(c) for c in _MBN_CASES]
)
def test_morel_bokossa_neerchal_geesmv(fg_mbn_ref, data_name, endog, corstr):
    # reference variances from R geesmv, see gee_fg_mbn.R
    data, ref = _fg_mbn_case(fg_mbn_ref, "mbn_geesmv", data_name, endog, corstr)
    res = _fg_mbn_fit(data, endog, corstr, "morel_bokossa_neerchal")
    var = ref[["v0", "v1", "v2"]].to_numpy(float)
    assert_equal(res.cov_type, "morel_bokossa_neerchal")
    assert_allclose(np.diag(res.cov_params()), var, rtol=1e-9)
    assert_allclose(res.standard_errors("morel_bokossa_neerchal"), np.sqrt(var))
    assert res._results.cov_params_default is res._results.cov_robust_mbn


def test_morel_bokossa_neerchal_constraint():
    endog, exog, groups = _small_cluster_data()
    lhs = np.array([[0.0, 1.0, 1.0]])
    mod = gee.GEE(endog, exog, groups, constraint=(lhs, np.zeros(1)))
    res = mod.fit(cov_type="morel_bokossa_neerchal")
    assert_equal(res.cov_robust_mbn.shape, (3, 3))
    assert_allclose(lhs @ res.cov_robust_mbn @ lhs.T, 0, atol=1e-12)


def test_morel_bokossa_neerchal_one_group():
    # the constant c has the factor n_groups / (n_groups - 1)
    endog, exog, _ = _small_cluster_data()
    mod = gee.GEE(endog, exog, np.zeros(len(endog)))
    with pytest.raises(ValueError, match="requires more than one group"):
        mod.fit(cov_type="morel_bokossa_neerchal")


def test_morel_bokossa_neerchal_nobs_equals_params():
    # the constant c has the factor (nobs - 1) / (nobs - k_params); the start
    # parameters keep the fit itself free of warnings
    rng = np.random.default_rng(4182)
    exog = np.column_stack((np.ones(3), rng.standard_normal((3, 2))))
    endog = np.array([1.0, 3.0, 2.0])
    mod = gee.GEE(endog, exog, [0, 0, 1], family=families.Poisson())
    with pytest.raises(ValueError, match="more observations than parameters"):
        mod.fit(cov_type="morel_bokossa_neerchal", start_params=np.zeros(3))


def test_morel_bokossa_neerchal_not_available():
    endog, exog, groups = _small_cluster_data()
    res = gee.GEE(endog, exog, groups).fit()
    with pytest.raises(ValueError, match="morel_bokossa_neerchal"):
        res.standard_errors("morel_bokossa_neerchal")


@pytest.mark.parametrize(
    "scale",
    [2, np.int64(2), np.float32(2.0), np.array(2.0)],
    ids=["int", "int64", "float32", "0-d array"],
)
def test_gee_fixed_scale_numeric_types(scale):
    # Only a Python float was used as a fixed scale; any other number was
    # ignored and the scale estimated from the residuals
    rng = np.random.default_rng(20261126)
    exog = tools.add_constant(rng.standard_normal((200, 2)))
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(200)
    groups = np.repeat(np.arange(40), 5)
    expected = gee.GEE(endog, exog, groups).fit(scale=2.0)
    res = gee.GEE(endog, exog, groups).fit(scale=scale)
    assert res.scale == 2.0
    assert_allclose(res.params, expected.params, rtol=1e-12)
    assert_allclose(res.bse, expected.bse, rtol=1e-12)
    estimated = gee.GEE(endog, exog, groups).fit()
    assert abs(estimated.scale - 2.0) > 0.5


def _nominal_multgee_model(offset=False):
    # clustered data with a nominal response, see gee_nominal_multgee.R
    data = pd.read_csv(Path(__file__).parent / "results" / "gee_nominal_multgee.csv")
    exog = tools.add_constant(data[["x"]])
    kwargs = {"offset": data["off"]} if offset else {}
    return gee.NominalGEE(data["y"], exog, data["id"], time=data["time"], **kwargs)


@pytest.mark.parametrize("fit", ["time.exch", "time.exch_offset", "RC", "RC_offset"])
def test_nominal_predict_multgee(fit):
    # The fitted probabilities of multgee::nomLORgee at its coefficients,
    # with two working association structures, see gee_nominal_multgee.R.
    # Both use the largest category as the reference and the same order of
    # the coefficients.
    path = Path(__file__).parent / "results"
    coef = pd.read_csv(path / "gee_nominal_multgee_coef.csv", index_col="fit")
    probs = pd.read_csv(path / "gee_nominal_multgee_probs.csv")
    probs = probs.loc[probs["fit"] == fit, ["p1", "p2", "p3"]]
    model = _nominal_multgee_model(offset=fit.endswith("_offset"))
    # without exog, the offset of the model is used
    pred = model.predict(coef.loc[fit].to_numpy())
    # rtol: R writes 16 significant digits
    assert_allclose(pred[: len(probs)], probs, rtol=1e-12)


def test_nominal_predict():
    model = _nominal_multgee_model(offset=True)
    res = model.fit()
    exog = np.asarray(model.exog_orig)
    offset = np.asarray(model.offset_orig)
    probs = res.predict()
    assert probs.shape == (len(exog), len(model.endog_values))
    assert_allclose(probs.sum(1), 1, rtol=1e-12)
    # the expanded fitted values are the categories except the largest
    assert_allclose(res.fittedvalues, probs[:, :-1].ravel(), rtol=1e-12)
    assert_allclose(res.predict(exog, offset=offset), probs, rtol=1e-12)
    # a scalar offset is used for all observations
    assert_allclose(res.predict(offset=0.0), res.predict(exog), rtol=1e-12)

    # with exog, the offset of the model is not used
    lin_pred = res.predict(exog, which="linear")
    params = np.reshape(res.params, (model.ncut, -1))
    assert_allclose(lin_pred, exog @ params.T, rtol=1e-12)
    probs_exog = res.predict(exog)
    log_odds = np.log(probs_exog[:, :-1] / probs_exog[:, -1:])
    assert_allclose(lin_pred, log_odds, rtol=1e-10)
    assert_allclose(res.predict(which="linear"), lin_pred + offset[:, None], rtol=1e-12)

    # the index of a DataFrame is kept
    pred = res.predict(model.exog_orig.iloc[10:15])
    assert isinstance(pred, pd.DataFrame)
    pd.testing.assert_index_equal(pred.index, model.exog_orig.index[10:15])
    assert_allclose(pred, probs_exog[10:15], rtol=1e-12)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"which": "var_unscaled"}, "which"),
        ({"exposure": np.ones(2)}, "exposure"),
        ({"offset": np.zeros(3)}, "offset"),
        ({"exog": np.ones((2, 3))}, "exog"),
    ],
)
def test_nominal_predict_raises(kwargs, match):
    model = _nominal_multgee_model()
    kwargs = {"exog": np.ones((2, 2))} | kwargs
    with pytest.raises(ValueError, match=match):
        model.predict(np.zeros(4), **kwargs)


def test_nominal_predict_missing_drop():
    # predict without exog has one row per observation of the fit
    rng = np.random.default_rng(20261212)
    exog = tools.add_constant(rng.standard_normal((90, 2)))
    exog[5, 1] = np.nan
    endog = rng.integers(0, 3, size=90)
    groups = np.repeat(np.arange(30), 3)
    offset = np.linspace(-0.5, 0.5, 90)
    model = gee.NominalGEE(endog, exog, groups, offset=offset, missing="drop")
    res = model.fit()
    keep = np.arange(90) != 5
    probs = res.predict()
    assert probs.shape == (89, 3)
    assert_allclose(probs, res.predict(exog[keep], offset=offset[keep]), rtol=1e-12)
    assert_allclose(res.fittedvalues, probs[:, :-1].ravel(), rtol=1e-12)


@pytest.mark.parametrize("regularized", [False, True])
@pytest.mark.parametrize("ncat", [2, 3])
def test_nominal_get_prediction_expanded(ncat, regularized):
    # mu and get_prediction are those of the expanded design, which predict
    # does not return, also for fit_regularized, which returns GEEResults
    rng = np.random.default_rng(20261215)
    exog = tools.add_constant(rng.standard_normal((90, 2)))
    endog = rng.integers(0, ncat, size=90)
    groups = np.repeat(np.arange(30), 3)
    model = gee.NominalGEE(endog, exog, groups)
    res = model.fit_regularized(0.01) if regularized else model.fit()
    lin_pred = model.exog @ res.params
    mu = model.family.fitted(lin_pred)
    assert_allclose(res.mu, mu, rtol=1e-12)
    assert_allclose(res.resid_response, model.endog - mu, rtol=1e-12)
    pred = res.get_prediction(which="linear")
    se = np.sqrt(np.einsum("ij,jk,ik->i", model.exog, res.cov_params(), model.exog))
    assert_allclose(pred.predicted, lin_pred, rtol=1e-12)
    assert_allclose(pred.se, se, rtol=1e-12)


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
@pytest.mark.parametrize("engine", ["patsy", "formulaic"])
def test_nominal_predict_formula(engine, monkeypatch):
    # predict transforms a DataFrame with the formula of the model, also
    # after the results are pickled
    import pickle

    from statsmodels.formula import options as formula_options

    pytest.importorskip(engine)
    monkeypatch.setattr(formula_options, "formula_engine", engine)
    rng = np.random.default_rng(20261216)
    n = 150
    df = pd.DataFrame(
        {
            "x": rng.uniform(0.5, 3, n),
            "z": rng.choice(["a", "b", "c"], n),
            "g": np.repeat(np.arange(50), 3),
            "y": rng.integers(0, 3, n),
        }
    )
    df.loc[7, "x"] = np.nan
    new = pd.DataFrame({"x": [1.0, 2.0, 2.5], "z": ["c", "a", "b"]}, index=[4, 2, 9])

    def log(x):
        # a function of the calling namespace
        return np.log(x)

    res = gee.NominalGEE.from_formula("y ~ log(x) + C(z)", "g", df).fit()
    # Intercept, C(z)[T.b], C(z)[T.c] and log(x), in the order of both
    # formula engines
    exog = np.column_stack(
        [np.ones(3), new["z"] == "b", new["z"] == "c", np.log(new["x"])]
    )
    expected = res.model.predict(res.params, exog)

    pred = res.predict(new)
    assert isinstance(pred, pd.DataFrame)
    pd.testing.assert_index_equal(pred.index, new.index)
    assert_allclose(pred, expected, rtol=1e-12)
    assert_allclose(res.predict(df.drop(index=7)), res.predict(), rtol=1e-12)

    res_pickled = pickle.loads(pickle.dumps(res))
    assert_allclose(res_pickled.predict(new), expected, rtol=1e-12)
    assert res.model.model_spec is not None
    assert res_pickled.model.model_spec is not None


def test_nominal_model_spec_no_formula():
    # a model created from arrays has no formula specification
    model = _nominal_multgee_model()
    assert model.model_spec is None
    res = model.fit()
    assert_allclose(res.predict(model.exog_orig), res.predict(), rtol=1e-12)


def _ordinal_multgee_model(offset=False, **kwargs):
    # clustered data with an ordinal response, see gee_ordinal_multgee.R.
    # The offset of ordLORgee is added to logit P(y <= c), the offset of
    # OrdinalGEE to logit P(y > c), so that they have opposite signs.
    data = pd.read_csv(Path(__file__).parent / "results" / "gee_ordinal_multgee.csv")
    if offset:
        kwargs["offset"] = -data["off"]
    return gee.OrdinalGEE(
        data["y"], data[["x"]], data["id"], time=data["time"], **kwargs
    )


@pytest.mark.parametrize(
    "fit", ["uniform", "uniform_offset", "time.exch", "time.exch_offset"]
)
def test_ordinal_predict_multgee(fit):
    # The fitted probabilities of multgee::ordLORgee at its coefficients,
    # with two working association structures, see gee_ordinal_multgee.R.
    # ordLORgee models logit P(y <= c_j) = beta_j0 + x * beta, so that the
    # parameters of OrdinalGEE are its coefficients with the opposite sign.
    path = Path(__file__).parent / "results"
    coef = pd.read_csv(path / "gee_ordinal_multgee_coef.csv", index_col="fit")
    probs = pd.read_csv(path / "gee_ordinal_multgee_probs.csv")
    probs = probs.loc[probs["fit"] == fit, ["p1", "p2", "p3", "p4"]]
    model = _ordinal_multgee_model(offset=fit.endswith("_offset"))
    # without exog, the offset of the model is used
    pred = model.predict(-coef.loc[fit].to_numpy())
    # rtol: R writes 16 significant digits
    assert_allclose(pred[: len(probs)], probs, rtol=1e-12)


def test_ordinal_predict():
    model = _ordinal_multgee_model(offset=True)
    res = model.fit()
    exog = np.asarray(model.exog_orig)
    offset = np.asarray(model.offset_orig)
    probs = res.predict()
    assert probs.shape == (len(exog), len(model.endog_values))
    assert_allclose(probs.sum(1), 1, rtol=1e-12)
    # the expanded fitted values are P(y > c) of the thresholds c, the sums
    # of the probabilities of the larger categories
    prob_larger = probs[:, ::-1].cumsum(1)[:, -2::-1]
    assert_allclose(res.fittedvalues, prob_larger.ravel(), rtol=1e-12)
    assert_allclose(res.predict(exog, offset=offset), probs, rtol=1e-12)
    # a scalar offset is used for all observations
    assert_allclose(res.predict(offset=0.0), res.predict(exog), rtol=1e-12)

    # with exog, the offset of the model is not used
    lin_pred = res.predict(exog, which="linear")
    params = np.asarray(res.params)
    assert_allclose(lin_pred, params[:3] + exog @ params[3:, None], rtol=1e-12)
    assert_allclose(res.predict(which="linear"), lin_pred + offset[:, None], rtol=1e-12)

    # the index of a DataFrame is kept
    pred = res.predict(model.exog_orig.iloc[10:15])
    assert isinstance(pred, pd.DataFrame)
    pd.testing.assert_index_equal(pred.index, model.exog_orig.index[10:15])
    assert_allclose(pred, res.predict(exog)[10:15], rtol=1e-12)


@pytest.mark.parametrize("formula", [False, True])
@pytest.mark.parametrize("model_class", [gee.OrdinalGEE, gee.NominalGEE])
def test_multicategory_predict_1d_exog(model_class, formula):
    # With one covariate, a 1d exog of the results is a column, as for
    # OrderedModel and GLM. It was taken for one row, because the expanded
    # design has more than one column, and predict raised a ValueError.
    data = pd.read_csv(Path(__file__).parent / "results" / "gee_ordinal_multgee.csv")
    if formula:
        res = model_class.from_formula("y ~ 0 + x", "id", data).fit()
    else:
        res = model_class(data["y"], data[["x"]], data["id"]).fit()
    new = pd.Series([-1.5, 0.0, 2.0], index=[3, 1, 7], name="x")
    expected = res.model.predict(res.params, new.to_numpy()[:, None])

    pred = res.predict(new)
    pd.testing.assert_index_equal(pred.index, new.index)
    assert_allclose(pred, expected, rtol=1e-12)
    if not formula:
        assert_allclose(res.predict(new.to_numpy()), expected, rtol=1e-12)
        assert_allclose(res.predict(new.to_list()), expected, rtol=1e-12)


@pytest.mark.parametrize("kind", ["Series", "unnamed Series", "ndarray", "list"])
@pytest.mark.parametrize("model_class", [gee.OrdinalGEE, gee.NominalGEE])
def test_multicategory_1d_exog(model_class, kind):
    # A 1d exog is one covariate, as in GEE, and gives the fit of the exog
    # with one column, a DataFrame for a named Series. It raised an IndexError.
    data = pd.read_csv(Path(__file__).parent / "results" / "gee_ordinal_multgee.csv")
    x = data["x"]
    exog = {
        "Series": x,
        "unnamed Series": x.rename(None),
        "ndarray": x.to_numpy(),
        "list": x.to_list(),
    }[kind]
    exog_2d = data[["x"]] if kind == "Series" else x.to_numpy()[:, None]
    res_2d = model_class(data["y"], exog_2d, data["id"]).fit()
    res = model_class(data["y"], exog, data["id"]).fit()
    assert_equal(list(res.params.index), list(res_2d.params.index))
    assert_allclose(res.params, res_2d.params, rtol=1e-12)
    assert_allclose(res.bse, res_2d.bse, rtol=1e-12)
    assert_allclose(res.predict(), res_2d.predict(), rtol=1e-12)


@pytest.mark.parametrize(
    "make_model",
    [_ordinal_multgee_model, _nominal_multgee_model],
    ids=["ordinal", "nominal"],
)
def test_multicategory_predict_scalar_offset(make_model):
    # A scalar offset is added to the linear predictors of all observations
    # and categories, as in GLM.predict. The scalar offset of the other tests
    # is zero, which an offset that is ignored gives as well.
    res = make_model().fit()
    exog = np.asarray(res.model.exog_orig)
    offset = np.full(len(exog), 0.3)
    assert_allclose(
        res.predict(exog, offset=0.3), res.predict(exog, offset=offset), rtol=1e-12
    )
    linear = res.predict(exog, which="linear")
    assert_allclose(
        res.predict(exog, offset=0.3, which="linear"), linear + 0.3, rtol=1e-12
    )


@pytest.mark.parametrize("offset", [False, True])
def test_ordinal_predict_independence(offset):
    # With OrdinalIndependence, OrdinalGEE is the cumulative logit model, so
    # that its fit and predictions are those of OrderedModel
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    model = _ordinal_multgee_model(
        offset=offset, cov_struct=cov_struct.OrdinalIndependence()
    )
    res = model.fit()
    omod = OrderedModel(
        model.endog_orig, model.exog_orig, distr="logit", offset=model.offset_orig
    )
    ores = omod.fit(method="bfgs", gtol=1e-8, maxiter=1000, disp=0)
    thresholds = omod.transform_threshold_params(ores.params)[1:-1]
    new = pd.DataFrame({"x": [-1.5, 0.0, 2.0]}, index=[3, 1, 7])
    new_offset = np.array([0.1, 0.0, -0.2])

    # rtol: the two fits agree to the tolerance of BFGS
    assert_allclose(res.params, np.r_[-thresholds, ores.params[:1]], rtol=1e-6)
    assert_allclose(res.predict(), ores.predict(), rtol=1e-6)
    pred = res.predict(new, offset=new_offset)
    pd.testing.assert_index_equal(pred.index, new.index)
    assert_allclose(pred, ores.predict(new, offset=new_offset), rtol=1e-6)


@pytest.mark.parametrize("link", ["logit", "probit"])
def test_ordinal_predict_ordered_model(link):
    # OrderedModel models P(y <= c_j) = F(t_j - x'b) and OrdinalGEE models
    # P(y > c_j) = F(a_j + x'b), so that t_j = -a_j for a symmetric F
    from statsmodels.miscmodels.ordinal_model import OrderedModel

    links = {"logit": families.links.Logit(), "probit": families.links.Probit()}
    model = _ordinal_multgee_model(family=families.Binomial(link=links[link]))
    params = np.array([0.7, -0.6, -1.7, 0.8])
    omod = OrderedModel(model.endog_orig, model.exog_orig, distr=link)
    thresholds = omod.transform_reverse_threshold_params(np.r_[-params[:3], np.inf])
    expected = omod.predict(np.r_[params[3:], thresholds])
    # rtol: OrderedModel computes the probability p of the largest category
    # as 1 - F(t - x'b), with a relative rounding error of about eps / p,
    # 1.2e-12 for the smallest p of about 1.9e-4 with the probit link
    assert_allclose(model.predict(params), expected, rtol=1e-11)


def test_ordinal_predict_negative():
    # intercepts that are not decreasing give negative probabilities
    model = _ordinal_multgee_model()
    with pytest.warns(ValueWarning, match="negative"):
        probs = model.predict([0.7, 0.9, -1.7, 0.8])
    assert np.any(probs[:, 1] < 0)
    assert_allclose(probs.sum(1), 1, rtol=1e-12)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"which": "var_unscaled"}, "which"),
        ({"offset": np.zeros(3)}, "offset"),
        ({"exog": np.ones((2, 2))}, "exog"),
        ({"exposure": np.ones(2)}, "exposure"),
    ],
)
def test_ordinal_predict_raises(kwargs, match):
    model = _ordinal_multgee_model()
    kwargs = {"exog": np.ones((2, 1))} | kwargs
    with pytest.raises(ValueError, match=match):
        model.predict(np.zeros(4), **kwargs)
    with pytest.raises(ValueError, match="params"):
        model.predict(np.zeros(3))


def test_ordinal_predict_missing_drop():
    # predict without exog has one row per observation of the fit
    rng = np.random.default_rng(20261214)
    exog = rng.standard_normal((90, 2))
    exog[5, 1] = np.nan
    endog = rng.integers(0, 3, size=90)
    groups = np.repeat(np.arange(30), 3)
    offset = np.linspace(-0.5, 0.5, 90)
    model = gee.OrdinalGEE(endog, exog, groups, offset=offset, missing="drop")
    res = model.fit()
    keep = np.arange(90) != 5
    probs = res.predict()
    assert probs.shape == (89, 3)
    assert_allclose(probs, res.predict(exog[keep], offset=offset[keep]), rtol=1e-12)
    prob_larger = probs[:, ::-1].cumsum(1)[:, -2::-1]
    assert_allclose(res.fittedvalues, prob_larger.ravel(), rtol=1e-12)


@pytest.mark.parametrize("regularized", [False, True])
@pytest.mark.parametrize("ncat", [2, 3])
def test_ordinal_get_prediction_expanded(ncat, regularized):
    # mu and get_prediction are those of the expanded design, which predict
    # does not return, also for fit_regularized, which returns GEEResults
    rng = np.random.default_rng(20261215)
    exog = rng.standard_normal((90, 2))
    latent = exog @ [1.0, -0.5] + rng.logistic(size=90)
    endog = np.digitize(latent, [-0.5, 0.5][: ncat - 1])
    groups = np.repeat(np.arange(30), 3)
    model = gee.OrdinalGEE(endog, exog, groups)
    if regularized:
        with warnings.catch_warnings():
            # fit_regularized starts at params of zero, where the
            # thresholds are equal and the working covariance of the
            # indicators of an observation is singular
            warnings.simplefilter("ignore", SingularMatrixWarning)
            res = model.fit_regularized(0.01)
    else:
        res = model.fit()
    lin_pred = model.exog @ res.params
    mu = model.family.fitted(lin_pred)
    assert_allclose(res.mu, mu, rtol=1e-12)
    assert_allclose(res.resid_response, model.endog - mu, rtol=1e-12)
    pred = res.get_prediction(which="linear")
    se = np.sqrt(np.einsum("ij,jk,ik->i", model.exog, res.cov_params(), model.exog))
    assert_allclose(pred.predicted, lin_pred, rtol=1e-12)
    assert_allclose(pred.se, se, rtol=1e-12)


@pytest.mark.thread_unsafe(reason="changes the global formula engine")
@pytest.mark.parametrize("engine", ["patsy", "formulaic"])
def test_ordinal_predict_formula(engine, monkeypatch):
    # predict transforms a DataFrame with the formula of the model, also
    # after the results are pickled
    import pickle

    from statsmodels.formula import options as formula_options

    pytest.importorskip(engine)
    monkeypatch.setattr(formula_options, "formula_engine", engine)
    rng = np.random.default_rng(20261217)
    n = 150
    df = pd.DataFrame(
        {
            "x": rng.uniform(0.5, 3, n),
            "w": rng.standard_normal(n),
            "g": np.repeat(np.arange(50), 3),
            "y": rng.integers(0, 3, n),
        }
    )
    df.loc[7, "x"] = np.nan
    new = pd.DataFrame({"x": [1.0, 2.0, 2.5], "w": [0.1, -0.3, 0.8]}, index=[4, 2, 9])

    def log(x):
        # a function of the calling namespace
        return np.log(x)

    # without an intercept, which the thresholds replace
    res = gee.OrdinalGEE.from_formula("y ~ 0 + log(x) + w", "g", df).fit()
    exog = np.column_stack([np.log(new["x"]), new["w"]])
    expected = res.model.predict(res.params, exog)

    pred = res.predict(new)
    assert isinstance(pred, pd.DataFrame)
    pd.testing.assert_index_equal(pred.index, new.index)
    assert_allclose(pred, expected, rtol=1e-12)
    assert_allclose(res.predict(df.drop(index=7)), res.predict(), rtol=1e-12)

    res_pickled = pickle.loads(pickle.dumps(res))
    assert_allclose(res_pickled.predict(new), expected, rtol=1e-12)
    assert res.model.model_spec is not None
    assert res_pickled.model.model_spec is not None
    assert _ordinal_multgee_model().model_spec is None


def _influence_data(family):
    endog, exog, groups = _small_cluster_data()
    if isinstance(family, families.Binomial):
        endog = (endog > 1).astype(float)
    elif isinstance(family, families.Poisson):
        endog = np.round(np.exp(endog / 3))
    weights = np.random.default_rng(7254).uniform(0.5, 2, len(endog))
    return endog, exog, groups, weights


@pytest.mark.parametrize("weighted", [False, True])
def test_influence_gaussian_independence(weighted):
    # exact refits without each group
    endog, exog, groups, weights = _influence_data(families.Gaussian())
    weights = weights if weighted else None
    res = gee.GEE(endog, exog, groups, weights=weights).fit()
    infl = res.get_influence()
    d_params = []
    for g in range(12):
        ix = groups != g
        w = weights[ix] if weighted else None
        res_g = gee.GEE(endog[ix], exog[ix], groups[ix], weights=w).fit()
        d_params.append(res.params - res_g.params)
    assert_allclose(infl.d_params, d_params, rtol=1e-8)
    assert_allclose(infl.params_one, res.params - infl.d_params, rtol=1e-12)


@pytest.mark.parametrize(
    "family", [families.Gaussian(), families.Binomial(), families.Poisson()]
)
@pytest.mark.parametrize("weighted", [False, True])
def test_influence_one_step(family, weighted):
    # one scoring step from params without each group, dependence held fixed
    endog, exog, groups, weights = _influence_data(family)
    weights = weights if weighted else None
    res = gee.GEE(
        endog,
        exog,
        groups,
        family=family,
        cov_struct=cov_struct.Exchangeable(),
        weights=weights,
    ).fit()
    infl = res.get_influence()
    dep_params = res.cov_struct.dep_params
    d_params = []
    for g in range(12):
        ix = groups != g
        cs = cov_struct.Exchangeable()
        cs.dep_params = dep_params
        mod_g = gee.GEE(
            endog[ix],
            exog[ix],
            groups[ix],
            family=family,
            cov_struct=cs,
            weights=weights[ix] if weighted else None,
            update_dep=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IterationLimitWarning)
            res_g = mod_g.fit(maxiter=1, start_params=res.params)
        d_params.append(res.params - res_g.params)
    # params of the full fit solve the score equations up to ctol
    assert_allclose(infl.d_params, d_params, rtol=1e-6)
    assert_allclose(infl.leverage.sum(), 3, rtol=1e-10)


@pytest.mark.parametrize(
    "kind, make_cov",
    [
        # the default dependence structures of the two models
        ("ordinal", cov_struct.OrdinalIndependence),
        ("nominal", cov_struct.NominalIndependence),
        ("ordinal", lambda: cov_struct.GlobalOddsRatio("ordinal")),
    ],
    ids=["ordinal", "nominal", "ordinal-odds-ratio"],
)
def test_influence_multicategory(kind, make_cov):
    # OrdinalGEE and NominalGEE: one scoring step from the params without each
    # group, dependence held fixed, as in test_influence_one_step
    path = Path(__file__).parent / "results"
    data = pd.read_csv(path / f"gee_{kind}_multgee.csv")
    if kind == "ordinal":
        model_class, exog = gee.OrdinalGEE, data[["x"]]
    else:
        model_class, exog = gee.NominalGEE, tools.add_constant(data[["x"]])
    groups = data["id"].to_numpy()

    def make_model(keep, cs, update_dep):
        return model_class(
            data["y"][keep],
            exog[keep],
            groups[keep],
            time=data["time"][keep],
            cov_struct=cs,
            update_dep=update_dep,
        )

    res = make_model(np.ones(len(data), bool), make_cov(), True).fit()
    infl = res.get_influence()
    dep_params = res.cov_struct.dep_params
    d_params = []
    for g in infl.group_labels[:20]:
        cs = make_cov()
        cs.dep_params = dep_params
        mod_g = make_model(groups != g, cs, False)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IterationLimitWarning)
            res_g = mod_g.fit(maxiter=1, start_params=res.params)
        d_params.append(res.params - res_g.params)
    # rtol: params of the full fit solve the score equations up to ctol
    assert_allclose(infl.d_params[:20], d_params, rtol=1e-5)
    assert_allclose(infl.leverage.sum(), len(res.params), rtol=1e-10)


def test_influence_bias_reduced():
    # the Mancl-DeRouen covariance is the sum of outer products of d_params
    endog, exog, groups, _ = _influence_data(families.Binomial())
    mod = gee.GEE(
        endog,
        exog,
        groups,
        family=families.Binomial(),
        cov_struct=cov_struct.Exchangeable(),
    )
    res = mod.fit(cov_type="bias_reduced")
    infl = res.get_influence()
    assert_allclose(infl.d_params.T @ infl.d_params, res.cov_robust_bc, rtol=1e-10)


def test_influence_summary_frame():
    endog, exog, groups, _ = _influence_data(families.Gaussian())
    labels = np.repeat([f"g{g:02d}" for g in range(12)], 4)
    df = pd.DataFrame(exog[:, 1:], columns=["x1", "x2"])
    df["y"], df["g"] = endog, labels
    res = gee.GEE.from_formula("y ~ x1 + x2", groups="g", data=df).fit()
    infl = res.get_influence()
    frame = infl.summary_frame()
    assert_equal(list(frame.index), sorted(set(labels)))
    assert_equal(
        list(frame.columns),
        ["dfb_Intercept", "dfb_x1", "dfb_x2", "cooks_d", "leverage"],
    )
    cov_naive = res.cov_naive
    assert_allclose(
        frame.iloc[:, :3], infl.d_params / np.sqrt(np.diag(cov_naive)), rtol=1e-12
    )
    cooks = [d @ np.linalg.inv(cov_naive) @ d / 3 for d in infl.d_params]
    assert_allclose(frame["cooks_d"], cooks, rtol=1e-10)
    assert_allclose(frame["leverage"], infl.leverage, rtol=1e-12)


def test_influence_leverage_one():
    # a group with its own dummy has a leverage eigenvalue of 1
    endog, exog, groups, _ = _influence_data(families.Gaussian())
    exog = np.column_stack((exog, groups == 0))
    res = gee.GEE(endog, exog, groups).fit()
    infl = res.get_influence()
    assert np.isnan(infl.d_params[0]).all()
    assert np.isnan(infl.cooks_distance[0])
    assert np.isfinite(infl.d_params[1:]).all()


def test_influence_constraint():
    endog, exog, groups, _ = _influence_data(families.Gaussian())
    lhs = np.array([[0.0, 1.0, 1.0]])
    res = gee.GEE(endog, exog, groups, constraint=(lhs, np.zeros(1))).fit()
    with pytest.raises(NotImplementedError, match="constrained"):
        res.get_influence()


def _maee_data(family):
    rng = np.random.default_rng(3)
    # np.repeat needs intp counts, which are 32 bit on Pyodide
    sizes = rng.integers(4, 9, size=8).astype(np.intp)
    groups = np.repeat(np.arange(8), sizes)
    n = len(groups)
    exog = np.column_stack([np.ones(n), rng.normal(size=n), rng.normal(size=n)])
    u = rng.normal(size=8)[groups]
    if family == "gaussian":
        endog = exog @ [1, 0.5, -0.5] + u + rng.normal(size=n)
    else:
        lpr = exog @ [0, 0.5, -0.5] + u
        endog = (rng.uniform(size=n) < 1 / (1 + np.exp(-lpr))).astype(float)
    return endog, exog, groups


@pytest.mark.parametrize(
    "family, dep_params, params",
    [
        # fixed point of the MAEE equations computed separately with numpy
        ("gaussian", 0.3618676571316427, [1.27795243, 0.66920076, -0.52463231]),
        ("binomial", 0.2948860925990428, [0.29951264, 1.00744746, -0.66875185]),
    ],
)
def test_exchangeable_bias_correction(family, dep_params, params):
    endog, exog, groups = _maee_data(family)
    fam = {"gaussian": families.Gaussian(), "binomial": families.Binomial()}[family]
    model = gee.GEE(
        endog,
        exog,
        groups=groups,
        family=fam,
        cov_struct=cov_struct.Exchangeable(bias_correction=True),
    )
    res = model.fit(maxiter=200, ctol=1e-12)
    alpha = res.cov_struct.dep_params
    assert_allclose(alpha, dep_params, rtol=1e-8)
    assert_allclose(res.params, params, rtol=1e-6)

    # MAEE moment equations hold, with (I - H)^{-1} = V (V - D B^{-1} D')^{-1}
    lpr = exog @ res.params
    mu = fam.link.inverse(lpr)
    a = fam.variance(mu)
    d = exog * fam.link.inverse_deriv(lpr)[:, None]
    idx = [np.flatnonzero(groups == k) for k in np.unique(groups)]
    vmats = []
    for ix in idx:
        r = alpha * np.ones((len(ix), len(ix)))
        np.fill_diagonal(r, 1)
        vmats.append(np.sqrt(np.outer(a[ix], a[ix])) * r)
    bmat = sum(
        d[ix].T @ np.linalg.solve(v, d[ix]) for ix, v in zip(idx, vmats, strict=True)
    )
    diag, pair, npairs = 0.0, 0.0, 0.0
    for ix, v in zip(idx, vmats, strict=True):
        omega = d[ix] @ np.linalg.solve(bmat, d[ix].T)
        cmat = v @ np.linalg.inv(v - omega)
        e = endog[ix] - mu[ix]
        amat = np.outer(cmat @ e, e) / np.sqrt(np.outer(a[ix], a[ix]))
        diag += np.trace(amat)
        m = len(ix)
        # amat is not symmetric: both products of a pair enter, so that the
        # estimate does not depend on the order within the group
        both = (amat[j, k] + amat[k, j] for j in range(m) for k in range(j + 1, m))
        pair += sum(both) / 2
        npairs += m * (m - 1) / 2
    scale = diag / (len(endog) - exog.shape[1])
    assert_allclose(alpha, pair / npairs / scale, rtol=1e-8)

    # without the correction the estimate is unchanged
    res0 = gee.GEE(
        endog,
        exog,
        groups=groups,
        family=fam,
        cov_struct=cov_struct.Exchangeable(bias_correction=False),
    ).fit()
    res1 = gee.GEE(
        endog, exog, groups=groups, family=fam, cov_struct=cov_struct.Exchangeable()
    ).fit()
    assert_allclose(res0.cov_struct.dep_params, res1.cov_struct.dep_params, rtol=0)


@pytest.mark.parametrize("family", ["gaussian", "binomial"])
def test_exchangeable_bias_correction_row_order(family):
    # an exchangeable structure cannot depend on the order within a group
    endog, exog, groups = _maee_data(family)
    fam = {"gaussian": families.Gaussian(), "binomial": families.Binomial()}[family]
    rng = np.random.default_rng(12)
    order = np.concatenate(
        [rng.permutation(np.flatnonzero(groups == k)) for k in np.unique(groups)]
    )
    assert (order != np.arange(len(order))).any()
    res = []
    for ix in (np.arange(len(order)), order):
        model = gee.GEE(
            endog[ix],
            exog[ix],
            groups=groups[ix],
            family=fam,
            cov_struct=cov_struct.Exchangeable(bias_correction=True),
        )
        res.append(model.fit(maxiter=200, ctol=1e-12))
    alpha = [r.cov_struct.dep_params for r in res]
    assert_allclose(alpha[1], alpha[0], rtol=1e-8)
    assert_allclose(res[1].params, res[0].params, rtol=1e-6)


def test_exchangeable_bias_correction_weights():
    endog, exog, groups = _maee_data("gaussian")
    model = gee.GEE(
        endog,
        exog,
        groups=groups,
        weights=np.ones(len(endog)),
        cov_struct=cov_struct.Exchangeable(bias_correction=True),
    )
    with pytest.raises(NotImplementedError, match="weights"):
        model.fit()


def _ordinal_margeff_model(link="logit", **kwargs):
    # clustered data with an ordinal response with four categories and a
    # continuous covariate x, a dummy d and a count c, see
    # gee_ordinal_margeff_multgee.R
    path = Path(__file__).parent / "results" / "gee_ordinal_margeff_multgee.csv"
    data = pd.read_csv(path)
    links = {
        "logit": families.links.Logit(),
        "probit": families.links.Probit(),
        "cauchy": families.links.Cauchy(),
        "cloglog": families.links.CLogLog(),
        "loglog": families.links.LogLog(),
    }
    family = families.Binomial(link=links[link])
    return gee.OrdinalGEE(
        data["y"],
        data[["x", "d", "c"]],
        data["id"],
        time=data["time"],
        family=family,
        **kwargs,
    )


def _ordinal_results_at(model, params, cov):
    # results of the model at the given parameters and covariance
    res = gee.OrdinalGEEResults(
        model,
        params,
        cov,
        1.0,
        attr_kwds={"cov_type": "robust", "cov_params_default": cov},
    )
    assert_allclose(res.cov_params(), cov, rtol=1e-15)
    return res


def _ordinal_margeff_multgee_cases():
    path = Path(__file__).parent / "results"
    ref = pd.read_csv(path / "gee_ordinal_margeff_multgee_effects.csv")
    keys = ["fit", "at", "method", "discrete"]
    return [
        pytest.param(
            dict(zip(keys, key, strict=True)), group, id="-".join(map(str, key))
        )
        for key, group in ref.groupby(keys, sort=False)
    ]


@pytest.mark.parametrize("case, ref", _ordinal_margeff_multgee_cases())
def test_margeff_ordinal_multgee(case, ref):
    # The marginal effects of R's marginaleffects on fits of
    # multgee::ordLORgee, with two working association structures, at their
    # estimates and robust covariance, see gee_ordinal_margeff_multgee.R.
    # ordLORgee models
    # F^-1(P(y <= c_j)) = beta_j0 + x * beta, so that the parameters of
    # OrdinalGEE are its coefficients with the opposite sign, which leaves
    # the covariance unchanged.
    path = Path(__file__).parent / "results"
    coefs = pd.read_csv(path / "gee_ordinal_margeff_multgee_params.csv")
    coefs = coefs.loc[coefs["fit"] == case["fit"]]
    cov = coefs[[f"cov{i}" for i in range(1, 7)]].to_numpy()
    model = _ordinal_margeff_model(link=case["fit"].split("_")[0])
    res = _ordinal_results_at(model, -coefs["param"].to_numpy(), cov)
    discrete = case["discrete"]
    marg = res.get_margeff(
        at=case["at"], method=case["method"], dummy=discrete, count=discrete
    )
    assert marg.margeff.shape == (3, 4)

    rows = [["x", "d", "c"].index(term) for term in ref["term"]]
    cols = ref["category"].to_numpy()
    # rtol: R differentiates x by forward differences, which agree with the
    # analytic effects to about 3e-8, and the effects with respect to the
    # parameters by Richardson extrapolation. The changes of the dummy and
    # the count and their standard errors are exact up to that
    # extrapolation. The standard errors of x nest the two differences and
    # agree to about 5e-7.
    rtol, se_rtol = (1e-8, 1e-8) if discrete else (1e-7, 2e-6)
    assert_allclose(marg.margeff[rows, cols], ref["estimate"], rtol=rtol)
    assert_allclose(marg.margeff_se[rows, cols], ref["std_error"], rtol=se_rtol)
    if case["method"] == "dydx":
        # the probabilities sum to one, so that the effects sum to zero.
        # atol: zero up to rounding, the effects are about 0.1.
        assert_allclose(marg.margeff.sum(1), 0, atol=1e-12)


@pytest.fixture(scope="module", params=["logit", "probit"])
def ordinal_ordered_model(request):
    # With OrdinalIndependence the estimating equations are the score
    # equations of OrderedModel, so that both fits agree. OrderedModel
    # models P(y <= c_j) = F(t_j - x'b) and OrdinalGEE P(y > c_j) =
    # F(a_j + x'b), so that t_j = -a_j for a symmetric F. The parameters of
    # OrderedModel are b, t_0 and log(t_j - t_{j-1}).
    #
    # The covariances do not agree: the robust covariance of OrdinalGEE has
    # the expected information as its bread, the cluster covariance of
    # OrderedModel the observed information, which differ by up to 3% here.
    # The standard errors are compared with those of OrderedModel at the
    # covariance of OrdinalGEE, transformed by the delta method, which is
    # exact for the delta method standard errors of the marginal effects.
    from statsmodels.base.model import LikelihoodModelResults
    from statsmodels.miscmodels.ordinal_model import OrderedModel, OrderedResults

    link = request.param
    model = _ordinal_margeff_model(
        link=link, cov_struct=cov_struct.OrdinalIndependence()
    )
    res = model.fit(ctol=1e-12)
    om_model = OrderedModel(model.endog_orig, model.exog_orig, distr=link)
    res_om = om_model.fit(method="newton", tol=1e-12, disp=0)

    params = np.asarray(res.params)
    om_thresh = om_model.transform_threshold_params(res_om.params)[1:-1]
    # rtol: both fits are solved to 1e-12
    assert_allclose(np.r_[-om_thresh, res_om.params[:3]], params, rtol=1e-8)

    thresh = -params[:3]
    om_params = np.r_[params[3:], thresh[0], np.log(np.diff(thresh))]
    # the derivative of om_params with respect to params
    jac = np.zeros((6, 6))
    jac[:3, 3:] = np.eye(3)
    jac[3, 0] = -1
    jac[4:, :3] = (np.eye(3)[1:] - np.eye(3)[:-1]) / -np.diff(thresh)[:, None]
    om_cov = jac @ np.asarray(res.cov_params()) @ jac.T
    mlefit = LikelihoodModelResults(om_model, om_params, normalized_cov_params=om_cov)
    return res, res_om, OrderedResults(om_model, mlefit)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"at": at, "method": method}
        for at in ["overall", "mean", "median", "zero"]
        for method in ["dydx", "eyex", "dyex", "eydx"]
        # the elasticities with respect to x are zero at x = 0
        if not (at == "zero" and method in ("eyex", "dyex"))
    ]
    + [
        {"dummy": True},
        {"count": True},
        {"dummy": True, "count": True, "method": "eydx"},
        {"dummy": True, "count": True, "at": "mean"},
        {"atexog": {0: 1.0}},
    ],
)
def test_margeff_ordinal_ordered_model(ordinal_ordered_model, kwargs):
    # The marginal effects are those of the OrderedModel fit, and their
    # standard errors those of OrderedModel at the same covariance
    res, res_om, res_om_cov = ordinal_ordered_model
    marg = res.get_margeff(**kwargs)
    assert marg.margeff.shape == (3, 4)
    # rtol: both fits are solved to 1e-12
    assert_allclose(marg.margeff, res_om.get_margeff(**kwargs).margeff, rtol=1e-8)
    marg_om = res_om_cov.get_margeff(**kwargs)
    assert_allclose(marg.margeff, marg_om.margeff, rtol=1e-12)
    # rtol: the derivatives of the effects of continuous covariates with
    # respect to the parameters are complex step derivatives here and
    # forward differences for OrderedModel, with a relative error of about
    # 3e-7
    assert_allclose(marg.margeff_se, marg_om.margeff_se, rtol=1e-6)
    cov = marg_om.margeff_cov
    # atol: the forward differences give an absolute error of up to about
    # 5e-7 times the largest covariance, which is about 1e-3, also for the
    # covariances close to zero
    assert_allclose(marg.margeff_cov, cov, rtol=1e-6, atol=1e-6 * np.abs(cov).max())


def _ordinal_avg_effects(model, params, exog, h=1e-4):
    # the average derivative of the probabilities with respect to each
    # regressor, by central differences of predict
    effects = []
    for k in range(exog.shape[1]):
        up, down = exog.copy(), exog.copy()
        up[:, k] += h
        down[:, k] -= h
        deriv = (model.predict(params, up) - model.predict(params, down)) / (2 * h)
        effects.append(deriv.mean(0))
    return np.array(effects)


@pytest.mark.parametrize(
    "link, start_params",
    [
        ("cauchy", None),
        ("cloglog", None),
        # The GEE iterations diverge from the default start, a logit fit.
        # The start is the maximum likelihood estimate, rounded, of
        # OrderedModel with distr=stats.gumbel_l, which is the same model
        # with thresholds -a.
        ("loglog", [0.5, -0.1, -0.8, 0.4, -0.5, 0.2]),
    ],
)
def test_margeff_ordinal_links(link, start_params):
    # Links not covered by R and OrderedModel above: Cauchy, whose inverse
    # does not take complex values, so that the derivative of the effects
    # with respect to the parameters falls back to finite differences, and
    # the asymmetric CLogLog and LogLog. The effects are the average
    # derivatives of the predicted probabilities, and their covariance is
    # J V J' with J the derivative of the effects with respect to the
    # parameters, both by numerical differences.
    from statsmodels.tools.numdiff import approx_fprime

    model = _ordinal_margeff_model(link=link)
    res = model.fit(start_params=start_params)
    params = np.asarray(res.params)
    exog = np.asarray(model.exog_orig, dtype=float)
    marg = res.get_margeff()
    assert marg.margeff.shape == (3, 4)

    expected = _ordinal_avg_effects(model, params, exog)
    # rtol: central differences
    assert_allclose(marg.margeff, expected, rtol=1e-7)

    def effects(p):
        return _ordinal_avg_effects(model, p, exog).ravel("F")

    jac = approx_fprime(params, effects, epsilon=1e-4, centered=True)
    cov = jac @ np.asarray(res.cov_params()) @ jac.T
    # rtol: nested central differences here, and forward differences for
    # the Jacobian of get_margeff with the Cauchy link, which differ by up
    # to about 1e-6. atol: the covariances close to zero have an absolute
    # error of up to about 1e-8 times the largest covariance.
    assert_allclose(marg.margeff_cov, cov, rtol=1e-5, atol=1e-7 * np.abs(cov).max())
    se = np.sqrt(np.diag(cov)).reshape(3, 4, order="F")
    assert_allclose(marg.margeff_se, se, rtol=1e-6)


def test_margeff_ordinal_at_all():
    res = _ordinal_margeff_model().fit()
    marg = res.get_margeff(at="all")
    assert marg.margeff.shape == (len(res.model.exog_orig), 3, 4)
    # (f(a_{j-1} + x'b) - f(a_j + x'b)) b at each observation, with f the
    # logistic density and f = 0 below the smallest and for the largest
    # category
    params = np.asarray(res.params)
    exog = np.asarray(res.model.exog_orig)
    dens = stats.logistic.pdf(params[:3] + (exog @ params[3:])[:, None])
    dens = np.column_stack([np.zeros(len(exog)), dens, np.zeros(len(exog))])
    expected = (dens[:, :-1] - dens[:, 1:])[:, None, :] * params[3:, None]
    assert_allclose(marg.margeff, expected, rtol=1e-10)
    assert_allclose(res.get_margeff().margeff, marg.margeff.mean(0), rtol=1e-10)
    with pytest.raises(ValueError, match="Only margeff are available"):
        marg.summary_frame()


@pytest.mark.parametrize("use_t", [False, True])
def test_margeff_ordinal_summary(use_t):
    res = _ordinal_margeff_model().fit(use_t=use_t)
    marg = res.get_margeff()

    frame = marg.summary_frame(alpha=0.1)
    names = ["x", "d", "c"]
    ynames = ["y=1.0", "y=2.0", "y=3.0", "y=4.0"]
    assert list(frame.index.get_level_values("endog")) == list(np.repeat(ynames, 3))
    assert list(frame.index.get_level_values("exog")) == names * 4
    stat = "t" if use_t else "z"
    assert frame.columns[2] == stat
    assert frame.columns[3] == f"Pr(>|{stat}|)"
    # the columns of each category are those of its column of the results
    ci_frame = marg.conf_int(0.1)
    expected = np.column_stack(
        [
            a.ravel("F")
            for a in [
                marg.margeff,
                marg.margeff_se,
                marg.tvalues,
                marg.pvalues,
                ci_frame[:, 0],
                ci_frame[:, 1],
            ]
        ]
    )
    assert_allclose(frame.to_numpy(), expected, rtol=1e-12)

    dist = stats.t(res.df_resid_inference) if use_t else stats.norm
    assert_allclose(marg.pvalues, 2 * dist.sf(np.abs(marg.tvalues)), rtol=1e-12)
    ci = marg.conf_int()
    assert ci.shape == (3, 2, 4)
    q = dist.ppf(0.975)
    assert_allclose(ci[:, 0], marg.margeff - q * marg.margeff_se, rtol=1e-12)
    assert_allclose(ci[:, 1], marg.margeff + q * marg.margeff_se, rtol=1e-12)

    # One table per category: a header with the name of the category in its
    # first cell, then one row per variable. The effect is printed with 4
    # decimals and the other columns with 3, so each is compared with the
    # value rounded to half a unit of the last digit.
    table = marg.summary(alpha=0.1).tables[1].data
    block = len(names) + 1
    assert len(table) == len(ynames) * block
    for eq, yname in enumerate(ynames):
        header, *rows = table[eq * block : (eq + 1) * block]
        assert [cell.strip() for cell in header] == [
            yname,
            "dy/dx",
            "std err",
            stat,
            f"P>|{stat}|",
            "[0.05",
            "0.95]",
        ]
        assert [row[0].strip() for row in rows] == names
        cells = np.asarray([row[1:] for row in rows], dtype=float)
        assert_allclose(cells[:, 0], marg.margeff[:, eq], rtol=0, atol=5e-5)
        assert_allclose(cells[:, 1], marg.margeff_se[:, eq], rtol=0, atol=5e-4)
        assert_allclose(cells[:, 2], marg.tvalues[:, eq], rtol=0, atol=5e-4)
        assert_allclose(cells[:, 3], marg.pvalues[:, eq], rtol=0, atol=5e-4)
        assert_allclose(cells[:, 4:], marg.conf_int(0.1)[:, :, eq], rtol=0, atol=5e-4)


def test_margeff_ordinal_offset():
    # The effects would depend on the offset, which OrderedModel's margins
    # do not have
    model = _ordinal_margeff_model()
    offset = np.linspace(-0.2, 0.2, len(model.endog_orig))
    res = _ordinal_margeff_model(offset=offset).fit()
    with pytest.raises(NotImplementedError, match="Margins with offset"):
        res.get_margeff()


@pytest.mark.parametrize(
    "cov_type, error, match",
    [
        ("bogus", ValueError, "cov_type must be one of"),
        (None, TypeError, "cov_type must be a string"),
        (b"naive", TypeError, "cov_type must be a string"),
    ],
)
def test_invalid_cov_type_raises(cov_type, error, match):
    rng = np.random.default_rng(20261224)
    exog = np.column_stack((np.ones(40), rng.standard_normal(40)))
    endog = rng.standard_normal(40)
    model = gee.GEE(endog, exog, groups=np.arange(40) // 4)
    with pytest.raises(error, match=match):
        model.fit(cov_type=cov_type)
    params = model.fit().params
    with pytest.raises(error, match=match):
        gee.GEEResults(model, params, np.eye(2), 1.0, cov_type=cov_type)


def test_nested_dep_data_none_raises():
    rng = np.random.default_rng(20261224)
    endog = rng.standard_normal(40)
    with pytest.raises(TypeError, match="dep_data must be array_like"):
        gee.GEE(
            endog,
            np.ones((40, 1)),
            groups=np.arange(40) // 4,
            cov_struct=cov_struct.Nested(),
        )


@pytest.mark.parametrize("kind", ["list", "Series"])
def test_nested_dep_data_1d(kind):
    # a 1-d dep_data is one column
    rng = np.random.default_rng(20261224)
    exog = np.column_stack((np.ones(40), rng.standard_normal(40)))
    endog = rng.standard_normal(40) + np.repeat(rng.standard_normal(10), 4)
    groups = np.arange(40) // 4
    sub = np.arange(40) // 2
    dep_data = sub.tolist() if kind == "list" else pd.Series(sub)

    def fit(data):
        model = gee.GEE(
            endog, exog, groups=groups, cov_struct=cov_struct.Nested(), dep_data=data
        )
        return model.fit()

    result, expected = fit(dep_data), fit(sub[:, None])
    assert_allclose(result.params, expected.params, rtol=1e-12)
    assert_allclose(result.bse, expected.bse, rtol=1e-12)


@pytest.mark.parametrize("use_t", [False, True])
@pytest.mark.parametrize("which", [None, "mean"])
def test_nominal_get_prediction_mean_binary(which, use_t):
    # The default raised a TypeError. With two categories, the probabilities
    # and delta method standard errors are those of a binomial GEE for the
    # indicator of the first category
    rng = np.random.default_rng(20261224)
    exog = tools.add_constant(rng.standard_normal((90, 2)))
    endog = rng.integers(0, 2, size=90)
    groups = np.repeat(np.arange(30), 3)
    kwds = {"offset": np.linspace(-0.5, 0.5, 90)}
    res = gee.NominalGEE(endog, exog, groups, **kwds).fit(use_t=use_t)
    family = families.Binomial()
    ref = gee.GEE(1 - endog, exog, groups, family=family, **kwds).fit(use_t=use_t)
    assert_allclose(res.params, ref.params, rtol=1e-6)

    pred = res.get_prediction(which=which)
    expected = ref.get_prediction()
    assert_allclose(pred.predicted, expected.predicted_mean, rtol=1e-6)
    assert_allclose(pred.se, expected.se_mean, rtol=1e-6)
    ci = expected.conf_int(method="delta", alpha=0.1)
    assert_allclose(pred.conf_int(alpha=0.1), ci, rtol=1e-5, atol=1e-8)
    frame = pred.summary_frame(alpha=0.1)
    assert_allclose(frame.iloc[:, 2:], ci, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("which", [None, "mean"])
@pytest.mark.parametrize("regularized", [False, True])
def test_nominal_get_prediction_mean(regularized, which):
    # The standard errors use the derivative of a probability with respect to
    # the parameters of all categories
    from statsmodels.tools.numdiff import approx_fprime

    rng = np.random.default_rng(20261225)
    exog = pd.DataFrame(
        tools.add_constant(rng.standard_normal((90, 2))),
        columns=["const", "a", "b"],
    )
    endog = rng.integers(0, 3, size=90)
    groups = np.repeat(np.arange(30), 3)
    model = gee.NominalGEE(endog, exog, groups)
    res = model.fit_regularized(0.01) if regularized else model.fit()

    def probs(params, x=exog):
        return model.predict(params, x)[:, :-1].ravel()

    params = np.asarray(res.params)
    jac = approx_fprime(params, probs, centered=True)
    cov = np.asarray(res.cov_params())
    se = np.sqrt(np.einsum("ij,jk,ik->i", jac, cov, jac))
    pred = res.get_prediction(which=which)
    assert_allclose(pred.predicted, probs(params), rtol=1e-12)
    assert_allclose(pred.se, se, rtol=1e-6)
    q = stats.norm.ppf(0.975)
    ci = np.column_stack([pred.predicted - q * se, pred.predicted + q * se])
    assert_allclose(pred.conf_int(), ci, rtol=1e-6)

    # two rows of the expanded design for each new observation
    x_new = np.zeros((8, 6))
    x_new[::2, :3] = x_new[1::2, 3:] = np.asarray(exog)[:4]
    pred_new = res.get_prediction(x_new, which=which, row_labels=list("abcdefgh"))
    assert_allclose(pred_new.predicted, pred.predicted[:8], rtol=1e-12)
    assert_allclose(pred_new.se, se[:8], rtol=1e-6)
    assert list(pred_new.summary_frame().index) == list("abcdefgh")

    average = res.get_prediction(which="mean", average=True)
    assert_allclose(average.predicted, probs(params).mean(), rtol=1e-12)


@pytest.mark.parametrize("scale", [None, "X2", 2.5])
def test_scalar_results_are_python_scalars(scale):
    rng = np.random.default_rng(0)
    x = np.column_stack([np.ones(40), rng.normal(size=(40, 2))])
    y = x.sum(1) + rng.normal(size=40)
    groups = np.repeat(np.arange(10), 4)
    mod = gee.GEE(y, x, groups, constraint=(np.array([[0, 0, 1.0]]), np.zeros(1)))
    res = mod.fit(scale=scale)
    assert type(res.scale) is float
    assert type(res.score_norm) is float
    assert type(res.converged) is bool
    assert [type(v) for v in res.model.qic(res.params, 1.0, res.cov_params())] == (
        [float] * 3
    )
    assert type(res.cic(scale=1.0)) is float

    full = gee.GEE(y, x, groups)
    full.fit(scale=scale)
    sub = gee.GEE(y, x[:, :2], groups).fit(scale=scale)
    for test in (res.score_test(), full.compare_score_test(sub)):
        assert type(test["statistic"]) is float
        assert type(test["p-value"]) is float
        assert type(test["df"]) is int


def test_global_odds_ratio_zero_expected_value(monkeypatch):
    # the update divides by the odds ratio of the expected values
    rng = np.random.default_rng(0)
    va = cov_struct.GlobalOddsRatio("ordinal")
    model = gee.OrdinalGEE(
        rng.integers(0, 3, 60),
        rng.normal(size=(60, 1)),
        np.repeat(range(20), 3),
        cov_struct=va,
    )
    res = model.fit(maxiter=2)
    monkeypatch.setattr(va, "pooled_odds_ratio", lambda tables: 0.0)
    with np.errstate(divide="ignore"), pytest.warns(ConvergenceWarning, match="inf"):
        va.update(res.params)
    assert va.dep_params == 1.0


# Reference values from R, see results/generate_results_gee.R and
# results/generate_results_gee_categorical.R
def _load_r_reference():
    path = Path(__file__).parent / "results"
    names = ["gee_r_reference.csv", "gee_r_categorical.csv"]
    ref = pd.concat([pd.read_csv(path / name) for name in names])
    cases = {}
    for (case, stat), values in ref.groupby(["case", "stat"], sort=False)["value"]:
        cases.setdefault(case, {})[stat] = values.to_numpy()
    return cases


_R_REF = _load_r_reference()
_R_FAMILIES = {
    "gauss": families.Gaussian(),
    "pois": families.Poisson(),
    "bin": families.Binomial(),
    "gamma": families.Gamma(families.links.Log()),
    "invgauss": families.InverseGaussian(families.links.Log()),
    "negbin": families.NegativeBinomial(alpha=0.5),
}
_R_FIT = {"maxiter": 1000, "ctol": 1e-12}


def _r_cases(*prefixes):
    return [case for case in _R_REF if case.startswith(prefixes)]


def _r_data(name):
    # the data frames of generate_results_gee.R
    path = Path(__file__).parent / "results"
    if name == "equal":
        data = pd.read_csv(path / "gee_fg_mbn.csv").query("id <= 12")
    else:
        data = pd.read_csv(path / "gee_small_sample.csv")
    if name == "three":
        data = data[data.groupby("id")["id"].transform("size") > 2]
    data = data.reset_index(drop=True)
    data["pos"] = data.groupby("id").cumcount()
    return data


def _r_model(data, fam, cov, k_exog=3, **kwargs):
    yname = {"gamma": "pos", "invgauss": "pos", "negbin": "pois"}.get(fam, fam)
    endog = np.exp(data["y_gauss"] / 2) if yname == "pos" else data[f"y_{yname}"]
    exog = tools.add_constant(data[["x1", "x2"]].to_numpy())[:, :k_exog]
    kwargs.setdefault("time", data["pos"].to_numpy())
    return gee.GEE(
        endog.to_numpy(float),
        exog,
        data["id"].to_numpy(),
        family=_R_FAMILIES[fam],
        cov_struct=cov,
        **kwargs,
    )


def _r_fixed(corr, size=6):
    mat = np.full((size, size), float(corr)) if np.ndim(corr) == 0 else corr
    mat = np.array(mat)
    np.fill_diagonal(mat, 1)
    return cov_struct.Fixed(mat)


@pytest.mark.parametrize("case", _r_cases("exchangeable/", "AR-M/", "stat_M_dep/"))
def test_r_gee_structures(case):
    # params, robust and naive SE and the correlation of R gee
    name, dn, fam = case.split("/")
    ref = _R_REF[case]
    covs = {
        "exchangeable": [cov_struct.Exchangeable()],
        "AR-M": [cov_struct.Autoregressive(grid=True)],
        "stat_M_dep": [cov_struct.Stationary(max_lag=2, grid=True)],
    }[name]
    if name == "stat_M_dep" and dn == "equal":
        # With clusters of unequal size grid=False divides by the mean square of
        # all residuals, and R gee by the mean over the clusters of their mean
        # squares, as grid=True.
        covs.append(cov_struct.Stationary(max_lag=2, grid=False))
    for cov in covs:
        mod = _r_model(_r_data(dn), fam, cov)
        res = mod.fit(**_R_FIT)
        corr = np.atleast_1d(cov.dep_params)
        if name == "stat_M_dep":
            corr = corr[1:]
        assert_allclose(corr, ref["corr"], rtol=1e-8)
        assert_allclose(res.params, ref["params"], rtol=1e-8)
        assert_allclose(res.standard_errors("robust"), ref["robust"], rtol=1e-8)
        assert_allclose(res.standard_errors("naive"), ref["naive"], rtol=1e-8)
        res = mod.fit(scale="X2", **_R_FIT)
        assert_allclose(res.scale, ref["scale"], rtol=1e-8)
        assert_allclose(res.standard_errors("naive"), ref["naive_x2"], rtol=1e-8)


@pytest.mark.parametrize("case", _r_cases("fixed/"))
def test_r_gee_fixed(case):
    _, dn, fam = case.split("/")
    ref = _R_REF[case]
    corr = _R_REF["matrix"]["corr"].reshape(6, 6)
    res = _r_model(_r_data(dn), fam, cov_struct.Fixed(corr)).fit(**_R_FIT)
    assert_allclose(res.params, ref["params"], rtol=1e-8)
    assert_allclose(res.standard_errors("robust"), ref["robust"], rtol=1e-8)
    assert_allclose(res.standard_errors("naive"), ref["naive"], rtol=1e-8)


def test_r_gee_sensitivity_params():
    res = _r_model(_r_data("unequal"), "gauss", cov_struct.Exchangeable()).fit(
        **_R_FIT
    )
    for rho, held in zip([0, 0.5], res.sensitivity_params(0, 0.5, 2), strict=True):
        ref = _R_REF[f"hold/{rho}"]
        assert_allclose(held.params, ref["params"], rtol=1e-8)
        assert_allclose(held.bse, ref["robust"], rtol=1e-8)


@pytest.mark.parametrize("fam", ["gauss", "pois", "bin"])
@pytest.mark.parametrize("name", ["unstructured", "equivalence"])
def test_r_gee_unstructured(name, fam):
    # Fixed point of gee(corstr="fixed") and cov2cor of the cross products of
    # its Pearson residuals. gee(corstr="unstructured") divides them by one
    # common scale, so that its correlation is another one.
    ref = _R_REF[f"unstructured/equal/{fam}"]
    data = _r_data("equal")
    if name == "unstructured":
        cov = cov_struct.Unstructured()
    else:
        # one class for each pair of times is the unstructured correlation
        cov = cov_struct.Equivalence(labels=data["pos"].to_numpy())
    res = _r_model(data, fam, cov).fit(**_R_FIT)
    corr = cov.covariance_matrix(np.zeros(4), 0)[0]
    assert_allclose(corr, ref["corr"].reshape(4, 4), rtol=1e-8)
    assert_allclose(res.params, ref["params"], rtol=1e-8)
    assert_allclose(res.standard_errors("robust"), ref["robust"], rtol=1e-8)
    assert_allclose(res.standard_errors("naive"), ref["naive"], rtol=1e-8)


def test_r_gee_equivalence_cov():
    # One class of variances and one of covariances, with return_cov=True, is
    # the exchangeable structure of R gee
    ref = _R_REF["exchangeable/unequal/gauss"]
    data = _r_data("unequal")
    cov = cov_struct.Equivalence(labels=np.zeros(len(data)), return_cov=True)
    res = _r_model(data, "gauss", cov).fit(**_R_FIT)
    assert_allclose(cov.dep_params["0.0/0.0/v"], ref["scale"][0], rtol=1e-8)
    assert_allclose(res.params, ref["params"], rtol=1e-8)
    assert_allclose(res.bse, ref["robust"], rtol=1e-8)


@pytest.mark.parametrize("case", _r_cases("irregular/"))
def test_r_irregular_times(case):
    # fixed point of glmtoolbox::glmgee at a given correlation over the times,
    # and nls (autoregressive) or moments (stationary) for the correlation
    _, name, fam = case.split("/")
    ref = _R_REF[case]
    data = _r_data("three")
    pos = data["pos"].to_numpy()
    time = pos + (pos > 1) + (pos > 2) * (data["id"].to_numpy() % 2)
    if name == "ar":
        cov = cov_struct.Autoregressive(grid=False)
        # brent in statsmodels stops at a relative step of 1.5e-8
        rtol = 1e-6
    else:
        cov = cov_struct.Stationary(max_lag=2, grid=False)
        rtol = 1e-7
    mod = _r_model(data, fam, cov, time=time)
    with warnings.catch_warnings():
        # the noise of brent keeps the score above ctol
        warnings.simplefilter("ignore", IterationLimitWarning)
        res = mod.fit(maxiter=200, ctol=1e-12)
    corr = cov.dep_params if name == "ar" else cov.dep_params[1:]
    assert_allclose(corr, ref["corr"], rtol=rtol)
    assert_allclose(res.params, ref["params"], rtol=rtol)
    assert_allclose(res.standard_errors("robust"), ref["robust"], rtol=rtol)
    assert_allclose(res.standard_errors("naive"), ref["naive"], rtol=rtol)


def test_r_geepack_nested():
    # geese with one correlation for each number of shared levels, and its
    # scale held at SSR / (n - p); see results/generate_results_gee.R
    ref = _R_REF["nested"]
    endog, exog, groups = load_data("gee_nested_linear_1.csv")
    lev1 = np.repeat([0, 1], 5)
    lev2 = np.array([0, 0, 1, 1, 1, 2, 2, 3, 3, 3])
    dep_data = np.tile(np.column_stack((lev1, lev2)), (200, 1))
    cov = cov_struct.Nested()
    res = gee.GEE(endog, exog, groups, cov_struct=cov, dep_data=dep_data).fit(
        **_R_FIT
    )
    assert_allclose(res.scale, ref["scale"], rtol=1e-8)
    # the variance components add up to the covariance of a pair
    assert_allclose(np.cumsum(cov.dep_params) / res.scale, ref["corr"], rtol=1e-8)
    assert_allclose(res.params, ref["params"], rtol=1e-8)
    assert_allclose(res.standard_errors("robust"), ref["robust"], rtol=1e-8)
    assert_allclose(res.standard_errors("naive"), ref["naive"], rtol=1e-8)


def _r_glmgee_model(case, dn, fam, corr):
    if "/exchangeable/" in case:
        return _r_model(_r_data(dn), fam, cov_struct.Exchangeable())
    # glmgee subtracts the number of parameters from the number of pairs in the
    # autocorrelation, so its estimate is used here
    cov = cov_struct.Autoregressive(grid=True)
    cov.dep_params = corr
    return _r_model(_r_data(dn), fam, cov, update_dep=False)


@pytest.mark.parametrize("case", _r_cases("family/"))
def test_r_glmtoolbox_families(case):
    fam = case.split("/")[2]
    ref = _R_REF[case]
    mod = _r_glmgee_model(case, "equal", fam, ref["corr"][0])
    res = mod.fit(cov_type="bias_reduced", **_R_FIT)
    assert_allclose(mod.cov_struct.dep_params, ref["corr"][0], rtol=1e-8)
    assert_allclose(res.params, ref["params"], rtol=1e-8)
    assert_allclose(res.standard_errors("robust"), ref["robust"], rtol=1e-8)
    assert_allclose(res.standard_errors("naive"), ref["naive"], rtol=1e-8)
    assert_allclose(res.bse, ref["md"], rtol=1e-8)
    assert_allclose(res.cic(scale=1), ref["cic"][0], rtol=1e-7)


@pytest.mark.parametrize("fam", ["gauss", "pois", "bin"])
def test_r_glmtoolbox_cluster_weights(fam):
    # weights that are constant within clusters of equal size; otherwise the
    # normalization of the correlation differs from glmgee
    ref = _R_REF[f"weighted/{fam}"]
    data = _r_data("equal")
    weights = 0.5 + (data["id"].to_numpy() % 4) / 2
    cov = cov_struct.Exchangeable()
    res = _r_model(data, fam, cov, weights=weights).fit(**_R_FIT)
    assert_allclose(cov.dep_params, ref["corr"][0], rtol=1e-8)
    assert_allclose(res.params, ref["params"], rtol=1e-8)
    assert_allclose(res.bse, ref["robust"], rtol=1e-8)


@pytest.mark.parametrize("case", _r_cases("glmgee/"))
def test_r_glmtoolbox_diagnostics(case):
    _, name, fam = case.split("/")
    ref = _R_REF[case]
    dn = "unequal" if name == "exchangeable" else "equal"
    mod = _r_glmgee_model(case, dn, fam, ref["corr"][0])
    res = mod.fit(cov_type="bias_reduced", **_R_FIT)
    assert_allclose(mod.cov_struct.dep_params, ref["corr"][0], rtol=1e-8)
    assert_allclose(res.bse, ref["md"], rtol=1e-8)
    infl = res.get_influence()
    assert_allclose(infl.d_params.ravel(), ref["d_params"], rtol=1e-6)
    assert_allclose(infl.cooks_distance, ref["cooks"], rtol=1e-7)
    assert_allclose(infl.leverage, ref["leverage"], rtol=1e-7)
    assert_allclose(res.cic(scale=1), ref["cic"][0], rtol=1e-7)

    res = mod.fit(**_R_FIT)
    exog = np.array([[1, -1, 0.5], [1, 0, 0], [1, 2, -0.5]])
    pred = res.get_prediction(exog)
    assert_allclose(pred.predicted, ref["pred"], rtol=1e-8)
    assert_allclose(pred.se, ref["pred_se"], rtol=1e-8)


@pytest.mark.parametrize("fam", ["gauss", "pois", "bin"])
def test_r_emmeans_prediction(fam):
    ref = _R_REF[f"emmeans/{fam}"]
    res = _r_model(_r_data("unequal"), fam, cov_struct.Exchangeable()).fit(**_R_FIT)
    pred = res.get_prediction(np.array([[1, -1, 0.5], [1, 0, 0.5], [1, 2, 0.5]]))
    assert_allclose(pred.predicted, ref["pred"], rtol=1e-8)
    assert_allclose(pred.se, ref["pred_se"], rtol=1e-8)
    assert_allclose(pred.conf_int(), ref["ci"].reshape(3, 2), rtol=1e-8)


@pytest.mark.parametrize("case", _r_cases("score/"))
def test_r_score_tests(case):
    # anova(fit0, fit1, test="score") of glmtoolbox, and mmmgee.test with
    # independence
    _, name, dn, fam = case.split("/")
    ref = _R_REF[case]
    data = _r_data(dn)
    make_cov = getattr(cov_struct, name.capitalize())
    full = _r_model(data, fam, make_cov())
    for key, k_exog in [("one", 2), ("two", 1)]:
        sub = _r_model(data, fam, make_cov(), k_exog=k_exog).fit(**_R_FIT)
        test = full.compare_score_test(sub)
        values = [test["statistic"], test["df"], test["p-value"]]
        assert_allclose(values, ref[key], rtol=1e-6)

    zero = (np.eye(3)[3 - 1 :], np.zeros(1))
    linear = (np.array([[0.0, 1, 1], [0, 0, 1]]), np.array([0.2, 0.1]))
    for keys, constraint in [(["one"], zero), (["linear", "mmmgee"], linear)]:
        res = _r_model(data, fam, make_cov(), constraint=constraint).fit(**_R_FIT)
        test = res.score_test()
        values = [test["statistic"], test["df"], test["p-value"]]
        for key in keys:
            if key in ref:
                assert_allclose(values, ref[key], rtol=1e-6)


@pytest.mark.parametrize("fam", ["gauss", "bin"])
def test_r_geecrt_small_sample(fam):
    # at the correlation of geeCRT, which divides the residual products by the
    # number of pairs, without subtracting the number of parameters
    ref = _R_REF[f"geecrt/{fam}"]
    cov = cov_struct.Exchangeable()
    cov.dep_params = ref["corr"][0]
    mod = _r_model(_r_data("unequal"), fam, cov, update_dep=False)
    res = mod.fit(cov_type="bias_reduced", **_R_FIT)
    assert_allclose(res.params, ref["params"], rtol=1e-8)
    assert_allclose(res.bse, ref["md"], rtol=1e-8)
    assert_allclose(mod.fit(cov_type="fay_graubard", **_R_FIT).bse, ref["fg"], rtol=1e-8)
    # geeCRT has (I - H)^{-1} r r' and its transpose, and statsmodels
    # (I - H)^{-1/2} r r' (I - H)^{-1/2}', which agree to first order in H
    assert_allclose(
        mod.fit(cov_type="kauermann_carroll", **_R_FIT).bse, ref["kc"], rtol=1e-2
    )


def test_r_geecrt_maee():
    ref = _R_REF["maee"]
    data = _r_data("unequal")
    # each cluster also with its rows reversed, see generate_results_gee.R
    mirror = data.iloc[::-1].copy()
    mirror["id"] += 100
    cov = cov_struct.Exchangeable(bias_correction=True)
    res = _r_model(pd.concat((data, mirror)), "gauss", cov).fit(**_R_FIT)
    assert_allclose(cov.dep_params, ref["corr"][0], rtol=1e-8)
    assert_allclose(res.params, ref["params"], rtol=1e-8)
    assert_allclose(res.bse, ref["robust"], rtol=1e-8)


@pytest.mark.parametrize("case", _r_cases("pgee/"))
def test_r_pgee_regularized(case):
    _, fam, rho = case.split("/")
    ref = _R_REF[case]
    mod = _r_model(_r_data("equal"), fam, _r_fixed(rho, 4))
    res = mod.fit_regularized(0.1, maxiter=5000, ctol=1e-13, ztol=0)
    # atol: coefficients that the penalty shrinks to about 1e-7
    assert_allclose(res.params, ref["params"], rtol=1e-8, atol=1e-12)
    # not for the Gaussian family, where bse differs from PGEE by the factor
    # res.scale
    if fam != "gauss":
        assert_allclose(res.bse, ref["robust"], rtol=1e-6)


@pytest.mark.parametrize("case", _r_cases("qic/"))
def test_r_geepack_qic(case):
    _, name, fam = case.split("/")
    data = _r_data("equal")
    values = []
    for key, k_exog in [("full", 3), ("small", 2)]:
        ref = _R_REF[case][key]
        ind = _r_model(data, fam, cov_struct.Independence(), k_exog=k_exog)
        res = res_ind = ind.fit(**_R_FIT)
        if name == "exchangeable":
            # at the correlation of geepack, which divides by n
            cov = cov_struct.Exchangeable()
            cov.dep_params = ref[4]
            mod = _r_model(data, fam, cov, k_exog=k_exog, update_dep=False)
            res = mod.fit(**_R_FIT)
        # geepack has the CIC at its scale estimate, and evaluates the
        # information under independence at the params of the independence fit;
        # res.cic uses those of the fit, as glmtoolbox
        ql, qic, _ = res.model.qic(res_ind.params, 1.0, res.cov_params())
        assert_allclose(ql + qic / 2, ref[2] * ref[3], rtol=1e-7)
        if name == "independence":
            assert_allclose(res.cic(scale=1), ref[2] * ref[3], rtol=1e-7)
        ql, _, qicu = res.model.qic(res.params, 1.0, res.cov_params())
        values.append([ql, qicu, ref[1], ref[0]])
    # geepack leaves out the constants of the quasi-likelihood, so that the
    # differences between two models are compared. The quasi-likelihood of
    # statsmodels is a trapezoidal sum.
    diff = np.subtract(*values)
    assert_allclose(diff[:2], diff[2:], rtol=1e-4)


@pytest.mark.parametrize("fam", ["gauss", "pois", "bin", "gamma", "invgauss"])
def test_r_glmtoolbox_quasi_likelihood(fam):
    # differences between two fits, without the constants that depend on endog
    if fam in ["gamma", "invgauss"]:
        cases = [f"family/{cs}/{fam}" for cs in ["exchangeable", "ar-m-dependent"]]
        mods = [
            _r_glmgee_model(case, "equal", fam, _R_REF[case]["corr"][0])
            for case in cases
        ]
        ref = [_R_REF[case]["ql"][0] for case in cases]
    else:
        case = f"glmgee/exchangeable/{fam}"
        mods = [
            _r_model(
                _r_data("unequal"), fam, cov_struct.Exchangeable(), k_exog=k_exog
            )
            for k_exog in [3, 2]
        ]
        ref = [_R_REF[case][key][0] for key in ["ql", "ql_small"]]
    ql = []
    for mod in mods:
        res = mod.fit(**_R_FIT)
        ql.append(mod.qic(res.params, 1.0, res.cov_params(), n_step=20000)[0])
    # atol: the integral of statsmodels starts at -0.99999, not at -1
    assert_allclose(ql[0] - ql[1], ref[0] - ref[1], rtol=1e-6, atol=5e-6)


def _r_categorical_model(kind, offset=False, **kwargs):
    data = pd.read_csv(Path(__file__).parent / "results" / f"gee_{kind}_multgee.csv")
    if kind == "ordinal":
        # P(y > j) here and P(y <= j) in ordLORgee, so that all signs change
        if offset:
            kwargs["offset"] = -data["off"].to_numpy()
        return gee.OrdinalGEE(data["y"], data[["x"]], data["id"], **kwargs), -1
    if offset:
        kwargs["offset"] = data["off"].to_numpy()
    exog = tools.add_constant(data[["x"]])
    return gee.NominalGEE(data["y"], exog, data["id"], **kwargs), 1


@pytest.mark.parametrize("offset", ["", "_offset"])
@pytest.mark.parametrize("kind", ["ordinal", "nominal"])
def test_r_multgee_independence(kind, offset):
    # ordLORgee and nomLORgee with LORstr="independence"
    ref = _R_REF[kind + offset]
    mod, sign = _r_categorical_model(kind, offset=bool(offset))
    res = mod.fit(**_R_FIT)
    assert_allclose(sign * res.params, ref["params"], rtol=1e-8)
    assert_allclose(res.standard_errors("robust"), ref["robust"], rtol=1e-8)
    assert_allclose(res.standard_errors("naive"), ref["naive"], rtol=1e-8)


def test_r_global_odds_ratio():
    # estimating equations with VGAM::dbinom2.or and metafor::rma
    ref = _R_REF["global_odds_ratio"]
    cov = cov_struct.GlobalOddsRatio("ordinal")
    res = _r_categorical_model("ordinal", cov_struct=cov)[0].fit(**_R_FIT)
    assert_allclose(cov.crude_or, ref["crude"][0], rtol=1e-8)
    assert_allclose(cov.dep_params, ref["odds_ratio"][0], rtol=1e-8)
    assert_allclose(res.params, ref["params"], rtol=1e-8)
    assert_allclose(res.standard_errors("robust"), ref["robust"], rtol=1e-8)
    assert_allclose(res.standard_errors("naive"), ref["naive"], rtol=1e-8)


@pytest.mark.parametrize("at", ["overall", "mean"])
def test_r_nominal_margins(at):
    # marginaleffects on nomLORgee, three categories
    res = _r_categorical_model("nominal")[0].fit(**_R_FIT)
    for method in ["dydx", "eyex", "dyex", "eydx"]:
        ref = _R_REF[f"nominal_margins/{at}/{method}"]
        marg = res.get_margeff(at=at, method=method)
        assert_allclose(np.ravel(marg.margeff), ref["effect"], rtol=1e-5)
        assert_allclose(np.ravel(marg.margeff_se), ref["se"], rtol=1e-5)


@pytest.mark.parametrize("at", ["overall", "mean"])
@pytest.mark.parametrize("fam", ["bin", "pois"])
def test_r_geeglm_margins(fam, at):
    # marginaleffects on geepack::geeglm with independence
    path = Path(__file__).parent / "results"
    data = pd.read_csv(path / "gee_ordinal_margeff_multgee.csv")
    endog = data["y"] if fam == "pois" else data["y"] > 2
    exog = tools.add_constant(data[["x", "d", "c"]].astype(float))
    family = _R_FAMILIES[fam]
    res = gee.GEE(endog.astype(float), exog, data["id"], family=family).fit(**_R_FIT)
    ref = _R_REF[f"margins/{fam}"]
    assert_allclose(res.params, ref["params"], rtol=1e-7)
    assert_allclose(res.bse, ref["robust"], rtol=1e-7)
    # rtol: marginaleffects uses forward differences of the prediction
    for method in ["dydx", "eyex", "dyex", "eydx"]:
        ref = _R_REF[f"margins/{fam}/{at}/{method}"]
        marg = res.get_margeff(at=at, method=method)
        assert_allclose(marg.margeff[[0, 2]], ref["effect"], rtol=1e-4)
        assert_allclose(marg.margeff_se[[0, 2]], ref["se"], rtol=1e-4)
        assert_allclose(marg.pvalues[[0, 2]], ref["pvalue"], rtol=1e-3)
        assert_allclose(marg.conf_int()[[0, 2]].ravel(), ref["ci"], rtol=1e-3)
    for method in ["dydx", "eydx"]:
        ref = _R_REF[f"discrete/{fam}/{at}/{method}"]
        marg = res.get_margeff(at=at, method=method, dummy=True, count=True)
        assert_allclose(marg.margeff[1:], ref["effect"], rtol=1e-7)
        assert_allclose(marg.margeff_se[1:], ref["se"], rtol=1e-6)


@pytest.mark.parametrize("trailing", [(1, 1), (1, 1, 1)])
@pytest.mark.parametrize("model_class", [gee.GEE, gee.OrdinalGEE, gee.NominalGEE])
def test_time_trailing_axes_deprecated(model_class, trailing):
    rng = np.random.default_rng(2027010101)
    groups = np.repeat(np.arange(40), 4)
    time = np.tile(np.arange(4.0), 40)
    exog = tools.add_constant(rng.standard_normal((160, 1)))
    if model_class is gee.OrdinalGEE:
        exog = exog[:, 1:]
    endog = rng.integers(0, 3, size=160)

    def params(time):
        model = model_class(endog, exog, groups, time=time)
        return model.time, model.fit().params

    time_2d, expected = params(time[:, None])
    with pytest.warns(FutureWarning, match="time with more than 2 dimensions"):
        time_nd, result = params(time.reshape((160,) + trailing))
    assert_equal(time_nd, time_2d)
    assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("weights", [1, np.ones(1), np.ones((160, 2))])
@pytest.mark.parametrize("model_class", [gee.OrdinalGEE, gee.NominalGEE])
def test_multicategory_unit_weights_deprecated(model_class, weights):
    rng = np.random.default_rng(2027010102)
    groups = np.repeat(np.arange(40), 4)
    exog = rng.standard_normal((160, 2))
    endog = rng.integers(0, 3, size=160)
    expected = model_class(endog, exog, groups).fit()
    with pytest.warns(FutureWarning, match="weights of ones that are not a 1d"):
        model = model_class(endog, exog, groups, weights=weights)
    assert_allclose(model.fit().params, expected.params, rtol=1e-12)


@pytest.mark.parametrize(
    "make_model", [_ordinal_multgee_model, _nominal_multgee_model]
)
def test_multicategory_predict_design_deprecated(make_model):
    # predict of statsmodels 0.15 returned one value for each row of the
    # expanded design: the probabilities of all categories but the last one
    # that predict returns now, cumulated from the highest for OrdinalGEE
    model = make_model()
    res = model.fit()
    probs = np.asarray(res.predict(model.exog_orig))
    if make_model is _ordinal_multgee_model:
        stacked = 1 - np.cumsum(probs[:, :-1], axis=1)
    else:
        stacked = probs[:, :-1]
    stacked = stacked.ravel()

    msg = "design matrix with ncut rows per observation"
    # the rows of one observation
    rows = slice(model.ncut, 2 * model.ncut)
    with pytest.warns(FutureWarning, match=msg):
        pred = res.predict(model.exog)
    assert_allclose(pred, stacked, rtol=1e-12)
    with pytest.warns(FutureWarning, match=msg):
        pred = res.predict(model.exog[rows])
    assert_allclose(pred, stacked[rows], rtol=1e-12)
    with pytest.warns(FutureWarning, match=msg):
        pred = model.predict(res.params, model.exog, which="linear")
    assert_allclose(pred, model.exog @ res.params, rtol=1e-12)
    with pytest.warns(FutureWarning, match=msg):
        pred = res.predict(model.exog, which="var_unscaled")
    assert_allclose(pred, stacked * (1 - stacked), rtol=1e-12)


@pytest.mark.parametrize(
    "make_model", [_ordinal_multgee_model, _nominal_multgee_model]
)
def test_multicategory_predict_stacked_args_deprecated(make_model):
    model = make_model()
    res = model.fit()
    linpred = model.exog @ res.params
    prob = 1 / (1 + np.exp(-linpred))
    if make_model is _nominal_multgee_model:
        # the multinomial logit of the ncut rows of each observation
        expx = np.exp(linpred).reshape(-1, model.ncut)
        prob = (expx / (1 + expx.sum(1))[:, None]).ravel()
    nrows = model.exog.shape[0]

    with pytest.warns(FutureWarning, match="which='var_unscaled'"):
        pred = res.predict(which="var_unscaled")
    assert_allclose(pred, prob * (1 - prob), rtol=1e-12)

    offset = np.linspace(-0.5, 0.5, nrows)
    with pytest.warns(FutureWarning, match="one value for each row"):
        pred = res.predict(offset=offset, which="linear")
    assert_allclose(pred, linpred + offset, rtol=1e-12)
    with pytest.warns(FutureWarning, match="one value for each row"):
        pred = res.predict(offset=np.array([0.25]), which="linear")
    assert_allclose(pred, linpred + 0.25, rtol=1e-12)


@pytest.mark.parametrize("kind", [np.array, list])
def test_ordinal_predict_design_row_one_covariate_deprecated(kind):
    # With one covariate, a 1d row of the expanded design was read as ncut + 1
    # observations. statsmodels 0.15 returned P(y > c) of its threshold.
    model = _ordinal_multgee_model()
    res = model.fit()
    row = model.exog[model.ncut + 1]
    linpred = row @ np.asarray(res.params)
    prob = 1 / (1 + np.exp(-linpred))
    row = kind(row)

    msg = "design matrix with ncut rows per observation"
    with pytest.warns(FutureWarning, match=msg):
        pred = res.predict(row)
    assert_allclose(pred, [prob], rtol=1e-12)
    with pytest.warns(FutureWarning, match=msg):
        pred = res.predict(row, which="linear")
    assert_allclose(pred, [linpred], rtol=1e-12)
    with pytest.warns(FutureWarning, match=msg):
        pred = model.predict(res.params, row)
    assert_allclose(pred, prob, rtol=1e-12)

    # a Series and a column with the same values are observations
    values = np.asarray(row)
    expected = res.predict(values[:, None])
    assert expected.shape == (model.ncut + 1, model.ncut + 1)
    assert_allclose(res.predict(pd.Series(values)), expected, rtol=1e-12)
    assert_allclose(model.predict(res.params, pd.Series(values)), expected, rtol=1e-12)


def test_ordinal_predict_exposure_log_link_deprecated():
    rng = np.random.default_rng(2027010103)
    groups = np.repeat(np.arange(40), 4)
    exog = rng.standard_normal((160, 2))
    endog = rng.integers(0, 3, size=160)
    family = families.Binomial(link=families.links.Log())
    with warnings.catch_warnings():
        # the log link is not a safe link of the Binomial family
        warnings.simplefilter("ignore")
        model = gee.OrdinalGEE(endog, exog, groups, family=family)
    params = np.array([-1.5, -2.0, 0.1, 0.1])
    with pytest.warns(FutureWarning, match="Passing exposure to predict"):
        pred = model.predict(params, exposure=0.5)
    assert_allclose(pred, 0.5 * np.exp(model.exog @ params), rtol=1e-12)
