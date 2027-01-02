import itertools
import math
from pathlib import Path
import pickle
import warnings

import numpy as np
from numpy.testing import assert_, assert_allclose, assert_equal
import pandas as pd
from pandas.testing import assert_frame_equal, assert_index_equal, assert_series_equal
import pytest
from scipy import stats
from scipy.special import logsumexp

from statsmodels._options import option_context
from statsmodels.discrete.conditional_models import ConditionalLogit
from statsmodels.duration.hazard_regression import PHReg, PHRegResults
from statsmodels.formula._manager import FormulaManager
from statsmodels.iolib.summary2 import Summary
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    SpecificationWarning,
    ValueWarning,
)

# All the R results
from .results import (
    results_phreg_exact as exact_results,
    results_phreg_residuals as residual_results,
    results_phreg_weights as weights_results,
    survival_enet_r_results,
    survival_r_results,
)

# TODO: Include some corner cases: data sets with empty strata, strata
#      with no events, entry times after censoring times, etc.


"""
Tests of PHReg against R coxph.

Tests include entry times and stratification.

phreg_gentests.py generates the test data sets and puts them into the
results folder.

survival.R runs R on all the test data sets and constructs the
survival_r_results module.
"""

# Arguments passed to the PHReg fit method.
args = {"method": "bfgs", "disp": 0}


def get_results(n, p, ext, ties):
    if ext is None:
        coef_name = f"coef_{n:d}_{p:d}_{ties}"
        se_name = f"se_{n:d}_{p:d}_{ties}"
        time_name = f"time_{n:d}_{p:d}_{ties}"
        hazard_name = f"hazard_{n:d}_{p:d}_{ties}"
    else:
        coef_name = f"coef_{n:d}_{p:d}_{ext}_{ties}"
        se_name = f"se_{n:d}_{p:d}_{ext}_{ties}"
        time_name = f"time_{n:d}_{p:d}_{ext}_{ties}"
        hazard_name = f"hazard_{n:d}_{p:d}_{ext}_{ties}"
    coef = getattr(survival_r_results, coef_name)
    se = getattr(survival_r_results, se_name)
    time = getattr(survival_r_results, time_name)
    hazard = getattr(survival_r_results, hazard_name)
    return coef, se, time, hazard


class TestPHReg:

    # Load a data file from the results directory
    @staticmethod
    def load_file(fname):
        cur_dir = Path(__file__).resolve().parent
        df = pd.read_csv(Path(cur_dir).joinpath("results", fname), delimiter=" ", header=None)
        data = df.values
        time = data[:, 0]
        status = data[:, 1]
        entry = data[:, 2]
        exog = data[:, 3:]

        return time, status, entry, exog

    # Run a single test against R output
    @staticmethod
    def do1(fname, ties, entry_f, strata_f):

        # Read the test data.
        time, status, entry, exog = TestPHReg.load_file(fname)
        n = len(time)

        vs = fname.split("_")
        n = int(vs[2])
        p = int(vs[3].split(".")[0])
        ties1 = ties[0:3]

        # Needs to match the kronecker statement in survival.R
        strata = np.kron(range(5), np.ones(n // 5))

        # No stratification or entry times
        mod = PHReg(time, exog, status, ties=ties)
        phrb = mod.fit(**args)
        coef_r, se_r, time_r, hazard_r = get_results(n, p, None, ties1)
        assert_allclose(phrb.params, coef_r, rtol=1e-3)
        assert_allclose(phrb.bse, se_r, rtol=1e-4)
        time_h, cumhaz, surv = phrb.baseline_cumulative_hazard[0]

        # Entry times but no stratification
        phrb = PHReg(time, exog, status, entry=entry, ties=ties).fit(**args)
        coef, se, time_r, hazard_r = get_results(n, p, "et", ties1)
        assert_allclose(phrb.params, coef, rtol=1e-3)
        assert_allclose(phrb.bse, se, rtol=1e-3)

        # Stratification but no entry times
        phrb = PHReg(time, exog, status, strata=strata, ties=ties).fit(**args)
        coef, se, time_r, hazard_r = get_results(n, p, "st", ties1)
        assert_allclose(phrb.params, coef, rtol=1e-4)
        assert_allclose(phrb.bse, se, rtol=1e-4)

        # Stratification and entry times
        phrb = PHReg(time, exog, status, entry=entry, strata=strata, ties=ties).fit(
            **args
        )
        coef, se, time_r, hazard_r = get_results(n, p, "et_st", ties1)
        assert_allclose(phrb.params, coef, rtol=1e-3)
        assert_allclose(phrb.bse, se, rtol=1e-4)

        # smoke test
        time_h, cumhaz, surv = phrb.baseline_cumulative_hazard[0]

    def test_missing(self):

        rs = np.random.RandomState(34234)
        time = 50 * rs.uniform(size=200)
        status = rs.randint(0, 2, 200).astype(np.float64)
        exog = rs.normal(size=(200, 4))

        time[0:5] = np.nan
        status[5:10] = np.nan
        exog[10:15, :] = np.nan

        md = PHReg(time, exog, status, missing="drop")
        assert_allclose(len(md.endog), 185)
        assert_allclose(len(md.status), 185)
        assert_allclose(md.exog.shape, np.r_[185, 4])

    def test_formula(self):

        rs = np.random.RandomState(34234)
        time = 50 * rs.uniform(size=200)
        status = rs.randint(0, 2, 200).astype(np.float64)
        exog = rs.normal(size=(200, 4))
        entry = np.zeros_like(time)
        entry[0:10] = time[0:10] / 2

        df = pd.DataFrame(
            {
                "time": time,
                "status": status,
                "exog1": exog[:, 0],
                "exog2": exog[:, 1],
                "exog3": exog[:, 2],
                "exog4": exog[:, 3],
                "entry": entry,
            }
        )

        mod1 = PHReg(time, exog, status, entry=entry)
        rslt1 = mod1.fit()

        # works with "0 +" on RHS but issues warning
        fml = "time ~ exog1 + exog2 + exog3 + exog4"
        mod2 = PHReg.from_formula(fml, df, status=status, entry=entry)
        rslt2 = mod2.fit()

        mod3 = PHReg.from_formula(fml, df, status="status", entry="entry")
        rslt3 = mod3.fit()

        assert_allclose(rslt1.params, rslt2.params)
        assert_allclose(rslt1.params, rslt3.params)
        assert_allclose(rslt1.bse, rslt2.bse)
        assert_allclose(rslt1.bse, rslt3.bse)

    def test_formula_environment(self):
        """Test that PHReg uses the right environment for formulas."""

        def times_two(x):
            return 2 * x

        rng = np.random.default_rng(0)

        exog = rng.uniform(size=100)
        endog = np.exp(exog) * -np.log(rng.uniform(size=len(exog)))
        data = pd.DataFrame({"endog": endog, "exog": exog})

        result_direct = PHReg(endog, times_two(exog)).fit()

        result_formula = PHReg.from_formula("endog ~ times_two(exog)", data=data).fit()

        assert_allclose(result_direct.params, result_formula.params)
        assert_allclose(result_direct.bse, result_formula.bse)

    def test_formula_cat_interactions(self):

        time = np.r_[1, 2, 3, 4, 5, 6, 7, 8, 9]
        status = np.r_[1, 1, 0, 0, 1, 0, 1, 1, 1]
        x1 = np.r_[1, 1, 1, 2, 2, 2, 3, 3, 3]
        x2 = np.r_[1, 2, 3, 1, 2, 3, 1, 2, 3]
        df = pd.DataFrame({"time": time, "status": status, "x1": x1, "x2": x2})

        model1 = PHReg.from_formula(
            "time ~ C(x1) + C(x2) + C(x1)*C(x2)", status="status", data=df
        )
        assert_equal(model1.exog.shape, [9, 8])

    @option_context("future.pandas_predict", True)
    def test_predict_formula(self):

        n = 100
        rs = np.random.RandomState(34234)
        time = 50 * rs.uniform(size=n)
        status = rs.randint(0, 2, n).astype(np.float64)
        exog = rs.uniform(1, 2, size=(n, 2))

        df = pd.DataFrame(
            {"time": time, "status": status, "exog1": exog[:, 0], "exog2": exog[:, 1]}
        )

        # Works with "0 +" on RHS but issues warning
        fml = "time ~ 0 + exog1 + np.log(exog2) + exog1*exog2"
        with pytest.warns(SpecificationWarning, match="PHReg formulas should not"):
            model1 = PHReg.from_formula(fml, df, status=status)
        result1 = model1.fit()

        mgr = FormulaManager()
        dfp = mgr.get_matrices(model1.data.model_spec, df)

        pr1 = result1.predict()
        pr2 = result1.predict(exog=df)
        pr3 = model1.predict(result1.params, exog=dfp)  # No standard errors
        pr4 = model1.predict(result1.params, cov_params=result1.cov_params(), exog=dfp)

        prl = (pr1, pr2, pr3, pr4)
        for i in range(4):
            for j in range(i):
                assert_allclose(prl[i].predicted_values, prl[j].predicted_values)

        prl = (pr1, pr2, pr4)
        for i in range(3):
            for j in range(i):
                assert_allclose(prl[i].standard_errors, prl[j].standard_errors)

    def test_formula_args(self):

        rs = np.random.RandomState(34234)
        n = 200
        time = 50 * rs.uniform(size=n)
        status = rs.randint(0, 2, size=n).astype(np.float64)
        exog = rs.normal(size=(200, 2))
        offset = rs.uniform(size=n)
        entry = rs.uniform(0, 1, size=n) * time

        df = pd.DataFrame(
            {
                "time": time,
                "status": status,
                "x1": exog[:, 0],
                "x2": exog[:, 1],
                "offset": offset,
                "entry": entry,
            }
        )
        model1 = PHReg.from_formula(
            "time ~ x1 + x2", status="status", offset="offset", entry="entry", data=df
        )
        result1 = model1.fit()
        model2 = PHReg.from_formula(
            "time ~ x1 + x2",
            status=df.status,
            offset=df.offset,
            entry=df.entry,
            data=df,
        )
        result2 = model2.fit()
        assert_allclose(result1.params, result2.params)
        assert_allclose(result1.bse, result2.bse)

    def test_offset(self):

        rs = np.random.RandomState(34234)
        time = 50 * rs.uniform(size=200)
        status = rs.randint(0, 2, 200).astype(np.float64)
        exog = rs.normal(size=(200, 4))

        for ties in "breslow", "efron":
            mod1 = PHReg(time, exog, status)
            rslt1 = mod1.fit()
            offset = exog[:, 0] * rslt1.params[0]
            exog = exog[:, 1:]

            mod2 = PHReg(time, exog, status, offset=offset, ties=ties)
            rslt2 = mod2.fit()

            assert_allclose(rslt2.params, rslt1.params[1:])

    def test_post_estimation(self):
        # All regression tests
        rs = np.random.RandomState(34234)
        time = 50 * rs.uniform(size=200)
        status = rs.randint(0, 2, 200).astype(np.float64)
        exog = rs.normal(size=(200, 4))

        mod = PHReg(time, exog, status)
        rslt = mod.fit()
        mart_resid = rslt.martingale_residuals
        # R: sum(abs(resid(coxph(Surv(time, status) ~ ., ties="breslow"), "martingale")))
        assert_allclose(np.abs(mart_resid).sum(), 123.12721130671, rtol=1e-10)
        assert_allclose(mart_resid.sum(), 0, atol=1e-10)

        w_avg = rslt.weighted_covariate_averages
        assert_allclose(
            np.abs(w_avg[0]).sum(0),
            np.r_[7.31008415, 9.77608674, 10.89515885, 13.1106801],
        )

        bc_haz = rslt.baseline_cumulative_hazard
        v = [np.mean(np.abs(x)) for x in bc_haz[0]]
        # R: s <- summary(survfit(fit, newdata=data.frame(a=0, b=0, c=0, d=0)),
        #                 censored=FALSE); mean(s$time), mean(s$cumhaz),
        #                 mean(s$surv)
        w = np.r_[23.482841556421608, 0.461480058311982, 0.678245114117185]
        assert_allclose(v, w, rtol=1e-10)

        score_resid = rslt.score_residuals
        v = np.r_[0.50924792, 0.4533952, 0.4876718, 0.5441128]
        w = np.abs(score_resid).mean(0)
        assert_allclose(v, w)

        groups = rs.randint(0, 3, 200)
        mod = PHReg(time, exog, status)
        rslt = mod.fit(groups=groups)
        robust_cov = rslt.cov_params()
        v = [0.00513432, 0.01278423, 0.00810427, 0.00293147]
        w = np.abs(robust_cov).mean(0)
        assert_allclose(v, w, rtol=1e-6)

        s_resid = rslt.schoenfeld_residuals
        ii = np.flatnonzero(np.isfinite(s_resid).all(1))
        s_resid = s_resid[ii, :]
        v = np.r_[0.85154336, 0.72993748, 0.73758071, 0.78599333]
        assert_allclose(np.abs(s_resid).mean(0), v)

    @pytest.mark.smoke
    def test_summary(self):
        rs = np.random.RandomState(34234)
        time = 50 * rs.uniform(size=200)
        status = rs.randint(0, 2, 200).astype(np.float64)
        exog = rs.normal(size=(200, 4))

        mod = PHReg(time, exog, status)
        rslt = mod.fit()
        smry = rslt.summary()

        strata = np.kron(np.arange(50), np.ones(4))
        mod = PHReg(time, exog, status, strata=strata)
        rslt = mod.fit()
        smry = rslt.summary()
        msg = "3 strata dropped for having no events"
        assert_(msg in str(smry))

        groups = np.kron(np.arange(25), np.ones(8))
        mod = PHReg(time, exog, status)
        rslt = mod.fit(groups=groups)
        smry = rslt.summary()

        entry = rs.uniform(0.1, 0.8, 200) * time
        mod = PHReg(time, exog, status, entry=entry)
        rslt = mod.fit()
        smry = rslt.summary()
        msg = "200 observations have positive entry times"
        assert_(msg in str(smry))

    def test_summary_after_remove_data(self):
        # summary() must still work after remove_data() has been called
        rs = np.random.RandomState(34234)
        time = 50 * rs.uniform(size=200)
        status = rs.randint(0, 2, 200).astype(np.float64)
        exog = rs.normal(size=(200, 4))

        mod = PHReg(time, exog, status)
        res = mod.fit()

        assert isinstance(res.summary(), Summary)
        res.remove_data()
        assert isinstance(res.summary(), Summary)

    @pytest.mark.smoke
    def test_predict(self):
        # All smoke tests. We should be able to convert the lhr and hr
        # tests into real tests against R.  There are many options to
        # this function that may interact in complicated ways.  Only a
        # few key combinations are tested here.
        rs = np.random.RandomState(34234)
        endog = 50 * rs.uniform(size=200)
        status = rs.randint(0, 2, 200).astype(np.float64)
        exog = rs.normal(size=(200, 4))

        mod = PHReg(endog, exog, status)
        rslt = mod.fit()
        rslt.predict()
        for pred_type in "lhr", "hr", "cumhaz", "surv":
            rslt.predict(pred_type=pred_type)
            rslt.predict(endog=endog[0:10], pred_type=pred_type)
            rslt.predict(endog=endog[0:10], exog=exog[0:10, :], pred_type=pred_type)

    @pytest.mark.smoke
    def test_get_distribution(self):
        rs = np.random.RandomState(34234)
        n = 200
        exog = rs.normal(size=(n, 2))
        lin_pred = exog.sum(1)
        elin_pred = np.exp(-lin_pred)
        time = -elin_pred * np.log(rs.uniform(size=n))
        status = np.ones(n)
        status[0:20] = 0
        strata = np.kron(range(5), np.ones(n // 5))

        mod = PHReg(time, exog, status=status, strata=strata)
        rslt = mod.fit()

        dist = rslt.get_distribution()

        # Smoke checks
        dist.mean()
        dist.var()
        dist.std()
        dist.rvs(rng=rs)

    def test_fit_regularized(self):

        # Data set sizes
        for n, p in (50, 2), (100, 5):

            # Penalty weights
            for js, s in enumerate([0, 0.1]):

                coef_name = f"coef_{n:d}_{p:d}_{js:d}"
                params = getattr(survival_enet_r_results, coef_name)

                fname = f"survival_data_{n:d}_{p:d}.csv"
                time, status, entry, exog = self.load_file(fname)

                exog -= exog.mean(0)
                exog /= exog.std(0, ddof=1)

                model = PHReg(time, exog, status=status, ties="breslow")
                sm_result = model.fit_regularized(alpha=s)

                # The agreement is not very high, the issue may be on
                # the R side.  See below for further checks.
                assert_allclose(sm_result.params, params, rtol=0.3)

                # The penalized log-likelihood that we are maximizing.
                def plf(params, model, time, s):
                    llf = model.loglike(params) / len(time)
                    L1_wt = 1
                    llf = llf - s * (
                        (1 - L1_wt) * np.sum(params**2) / 2
                        + L1_wt * np.sum(np.abs(params))
                    )
                    return llf

                # Confirm that we are doing better than glmnet.
                llf_r = plf(params, model, time, s)
                llf_sm = plf(sm_result.params, model, time, s)
                assert_equal(np.sign(llf_sm - llf_r), 1)

    def test_invalid_ties_raises(self):
        time, status, entry, exog = self.load_file("survival_data_50_2.csv")
        with pytest.raises(ValueError, match="ties"):
            PHReg(time, exog, status=status, ties="not-a-tie-method")

    def test_fit_regularized_invalid_method_raises(self):
        time, status, entry, exog = self.load_file("survival_data_50_2.csv")
        model = PHReg(time, exog, status=status, ties="breslow")
        with pytest.raises(ValueError, match="method"):
            model.fit_regularized(method="not-a-method")


cur_dir = Path(__file__).resolve().parent
rdir = Path(cur_dir).joinpath("results")
fnames = [p.name for p in rdir.iterdir()]
fnames = [x for x in fnames if x.startswith("survival") and x.endswith(".csv")]

ties = ("breslow", "efron")
entry_f = (False, True)
strata_f = (False, True)


@pytest.mark.parametrize(
    "fname,ties,entry_f,strata_f",
    list(itertools.product(fnames, ties, entry_f, strata_f)),
)
def test_r(fname, ties, entry_f, strata_f):
    TestPHReg.do1(fname, ties, entry_f, strata_f)


# Keyword arguments of PHReg, alpha and L1_wt for each fit in
# results/generate_results_phreg_regularized.R
_reg_weights = np.tile([1, 2, 0.5, 1.5], 25)
_reg_strata = np.tile([1, 2], 50)
_reg_offset = np.tile([-0.2, 0.1, 0.3, 0, 0.4], 20)
regularized_cases = {
    "none": ((), 0, 1),
    "none_coxph": ((), 0, 1),
    "lasso": ((), 0.1, 1),
    "enet": ((), 0.05, 0.5),
    "ridge": ((), 0.05, 0),
    "ridge_coxph": ((), 0.05, 0),
    "entry": (("entry",), 0.05, 0.5),
    "strata": (("strata",), 0.05, 0.5),
    "entry_strata": (("entry", "strata"), 0.05, 0.5),
    "offset": (("offset",), 0.05, 0.5),
    # glmnet divides the log-likelihood by the sum of the weights, not by the
    # number of observations; the R script rescales its penalty accordingly
    "weights": (("weights",), 0.05, 0.5),
    "vector": ((), np.array([0.02, 0.1, 0.05, 0, 0.2]), 0.5),
}


@pytest.fixture(scope="module")
def regularized_r():
    res = pd.read_csv(rdir / "phreg_regularized.csv")
    res = {name: g["coef"].to_numpy() for name, g in res.groupby("name")}
    data = np.loadtxt(rdir / "survival_data_100_5.csv")
    return data, res


@pytest.mark.parametrize("ties", ["breslow", "efron"])
@pytest.mark.parametrize("case", list(regularized_cases))
def test_fit_regularized_r(regularized_r, case, ties):
    # R glmnet, and survival::coxph for the cases with the suffix coxph
    data, res = regularized_r
    names, alpha, L1_wt = regularized_cases[case]
    kwds = {
        "entry": data[:, 2],
        "strata": _reg_strata,
        "offset": _reg_offset,
        "weights": _reg_weights,
    }
    kwds = {name: kwds[name] for name in names}
    model = PHReg(data[:, 0], data[:, 3:], status=data[:, 1], ties=ties, **kwds)
    result = model.fit_regularized(alpha=alpha, L1_wt=L1_wt, maxiter=500)
    assert result.converged
    expected = res[f"{ties}_{case}"]
    # The convergence criterion of glmnet limits its precision to about 1e-8
    atol = 1e-10 if case.endswith("coxph") else 1e-7
    assert_allclose(result.params, expected, rtol=0, atol=atol)
    assert_equal(np.asarray(result.params) == 0, expected == 0)


@pytest.mark.parametrize("ties", ["breslow", "efron"])
def test_fit_regularized_refit_r(regularized_r, ties):
    # The variables that glmnet selects, fit by survival::coxph
    data, res = regularized_r
    model = PHReg(data[:, 0], data[:, 3:], status=data[:, 1], ties=ties)
    result = model.fit_regularized(alpha=0.1, L1_wt=1, refit=True, maxiter=500)
    assert_allclose(result.params, res[f"{ties}_refit"], rtol=1e-8)
    assert_allclose(result.bse, res[f"{ties}_refit_bse"], rtol=1e-8)


@pytest.mark.parametrize("stratified", [False, True])
def test_schoenfeld_residuals_efron_ties(stratified):
    # GH 10288.  Reference values from R 4.6.1, survival 3.8.6:
    #
    # d <- data.frame(
    #   time = c(1, 1, 2, 2, 3, 4, 4, 5, 6, 7, 8, 9),
    #   status = c(1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1),
    #   x = c(0.5, -1.2, 0.3, 1.1, -0.7, 0.8, -0.2, 1.5, -1.0, 0.4, 0.9, -0.3),
    #   z = c(1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0),
    #   g = c(0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1),
    #   entry = c(0, 0, 0, 1.5, 0, 2.5, 0, 3.5, 0, 0, 5.5, 0))
    # f <- coxph(Surv(time, status) ~ x, data = d, ties = "efron")
    # coef(f); resid(f, "schoenfeld")
    # f <- coxph(Surv(entry, time, status) ~ x + z + strata(g), data = d,
    #            ties = "efron")
    # coef(f); resid(f, "schoenfeld")
    #
    # R returns one row per event, ordered by stratum and then time.  The
    # rows below are in data order, with NaN for the censored subjects.
    time = np.array([1, 1, 2, 2, 3, 4, 4, 5, 6, 7, 8, 9.0])
    status = np.array([1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1])
    x = np.array([0.5, -1.2, 0.3, 1.1, -0.7, 0.8, -0.2, 1.5, -1.0, 0.4, 0.9, -0.3])
    z = np.array([1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0.0])
    nan = np.nan
    if stratified:
        exog = np.column_stack([x, z])
        strata = np.array([0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1])
        entry = np.array([0, 0, 0, 1.5, 0, 2.5, 0, 3.5, 0, 0, 5.5, 0])
        mod = PHReg(time, exog, status, entry=entry, strata=strata, ties="efron")
        params = [-0.69172174953, -0.01604387583]
        resid = [
            [0.91413479736, 0.5998424419],
            [-0.78586520264, -0.4001575581],
            [0.08207985669, -0.6617698174],
            [nan, nan],
            [-0.12815290248, 0.5793829822],
            [0.66277336193, -0.6627733619],
            [-0.33722663807, 0.3372266381],
            [nan, nan],
            [-0.64624439218, -0.2830406625],
            [0.23850111936, 0.4912893378],
            [nan, nan],
            [0.0, 0.0],
        ]
    else:
        mod = PHReg(time, x, status, ties="efron")
        params = [-0.6346743889]
        resid = [
            [0.71763481291],
            [-0.98236518709],
            [0.39462580605],
            [nan],
            [-0.49199674188],
            [0.90917493627],
            [-0.09082506373],
            [nan],
            [-0.67754711138],
            [0.22129854829],
            [nan],
            [0.0],
        ]
    res = mod.fit(disp=0)
    assert_allclose(res.params, params, rtol=1e-6)
    assert_allclose(res.schoenfeld_residuals, resid, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("ties", ["efron", "breslow"])
def test_schoenfeld_residuals_multiple_ties(ties):
    # Tied failure times with 3 and 4 events, the ties in the test above have
    # 2 events. Reference values from R 4.6.1, survival 3.8.6:
    #
    # d <- data.frame(
    #   time = c(1, 2, 2, 2, 3, 4, 4, 4, 4, 5, 6, 7),
    #   status = c(1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1),
    #   x = c(0.5, -1.2, 0.3, 1.1, -0.7, 0.8, -0.2, 1.5, -1.0, 0.4, 0.9, -0.3),
    #   z = c(1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0))
    # f <- coxph(Surv(time, status) ~ x + z, data = d, ties = "efron")
    # coef(f); resid(f, "schoenfeld")
    #
    # The rows of the residuals are in data order, with NaN for the censored
    # subjects.
    time = np.array([1, 2, 2, 2, 3, 4, 4, 4, 4, 5, 6, 7.0])
    status = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1])
    x = np.array([0.5, -1.2, 0.3, 1.1, -0.7, 0.8, -0.2, 1.5, -1.0, 0.4, 0.9, -0.3])
    z = np.array([1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0.0])
    nan = np.nan
    if ties == "efron":
        params = [0.126134856833, -0.199405602022]
        resid = [
            [0.253142098917, 0.540858401508],
            [-1.43787285568, -0.422328567227],
            [0.0621271443206, -0.422328567227],
            [0.862127144321, 0.577671432773],
            [nan, nan],
            [0.436516526926, -0.446470333377],
            [-0.563483473074, 0.553529666623],
            [1.13651652693, -0.446470333377],
            [-1.36348347307, -0.446470333377],
            [nan, nan],
            [0.614410360416, 0.51200863368],
            [0.0, 0.0],
        ]
    else:
        params = [0.110602036159, -0.0669040880161]
        resid = [
            [0.255356192995, 0.508801050419],
            [-1.42147107045, -0.445026923901],
            [0.0785289295504, -0.445026923901],
            [0.87852892955, 0.554973076099],
            [nan, nan],
            [0.432198849958, -0.414317906871],
            [-0.567801150042, 0.585682093129],
            [1.13219884996, -0.414317906871],
            [-1.36780115004, -0.414317906871],
            [nan, nan],
            [0.580261618521, 0.483551348767],
            [0.0, 0.0],
        ]
    res = PHReg(time, np.column_stack([x, z]), status, ties=ties).fit(disp=0)
    assert_allclose(res.params, params, rtol=1e-6)
    assert_allclose(res.schoenfeld_residuals, resid, rtol=1e-6, atol=1e-8)


def _residual_model(case):
    d = residual_results.data[case["data"]]
    exog = np.column_stack([d[c] for c in case["exog"]])
    kwds = {k: d[case[k]] for k in ("strata", "entry", "offset") if case[k]}
    mod = PHReg(d["time"], exog, d["status"], ties=case["ties"], **kwds)
    groups = d[case["groups"]] if case["groups"] else None
    return mod, groups


@pytest.mark.parametrize("name", list(residual_results.results))
def test_residuals_r(name):
    # GH 10288. Score and martingale residuals, and the naive and the robust
    # covariance of the coefficients for the Breslow and Efron approximation
    # of ties, with strata, delayed entry, an offset and clusters. The
    # reference values are from R survival 3.8.6, see results_phreg_residuals.
    # R has 0 for the residuals of observations that are not used, PHReg has NaN.
    case = residual_results.results[name]
    mod, groups = _residual_model(case)
    res = mod.fit(groups=groups, disp=0)
    assert_allclose(res.params, case["coef"], rtol=1e-6)

    used = np.isfinite(res.score_residuals).all(1)
    assert_equal(np.isfinite(res.martingale_residuals), used)
    assert_allclose(res.score_residuals[used], case["score"][used], rtol=1e-6, atol=1e-8)
    assert_allclose(
        res.martingale_residuals[used], case["martingale"][used], rtol=1e-6, atol=1e-8
    )
    assert_allclose(res.cov_params(), case["var"], rtol=1e-6)
    if "var_naive" in case:
        assert_allclose(mod.fit(disp=0).cov_params(), case["var_naive"], rtol=1e-6)


def test_residuals_not_used_observation():
    # an observation that is censored before the first event is not used, the
    # residuals are NaN and it does not contribute to the robust covariance
    case = residual_results.results["d4_efron_cluster"]
    mod, groups = _residual_model(case)
    res = mod.fit(groups=groups, disp=0)
    assert np.all(np.isnan(res.score_residuals[0]))
    assert np.isnan(res.martingale_residuals[0])
    assert np.all(np.isfinite(res.score_residuals[1:]))
    assert np.all(np.isfinite(res.cov_params()))


@pytest.mark.parametrize("name", list(residual_results.results))
def test_residuals_sums(name):
    # The score residuals add up to the score of the partial likelihood for
    # all parameters, and the martingale residuals of a stratum add up to zero.
    case = residual_results.results[name]
    mod, groups = _residual_model(case)
    res = mod.fit(groups=groups, disp=0)
    for params in (res.params, case["coef"] * 0.5 + 0.2):
        resid = mod.score_residuals(params)
        assert_allclose(np.nansum(resid, 0), mod.score(params), atol=1e-12)
    d = residual_results.data[case["data"]]
    strata = d[case["strata"]] if case["strata"] else np.zeros(len(d["time"]))
    for g in np.unique(strata):
        assert_allclose(np.nansum(res.martingale_residuals[strata == g]), 0, atol=1e-10)


def _residuals_by_definition(time, status, exog, ties, params, **kwds):
    # The score and martingale residuals from their definition, with the
    # subjects at risk found at every failure time. The covariates are
    # centered, which does not change the score residuals.
    nobs = len(time)
    strata = kwds.get("strata", np.zeros(nobs))
    entry = kwds.get("entry", np.zeros(nobs))
    weights = kwds.get("weights", np.ones(nobs))
    linpred = exog @ params + kwds.get("offset", np.zeros(nobs))
    score = np.full(exog.shape, np.nan)
    martingale = np.full(nobs, np.nan)
    for g in np.unique(strata):
        rows = np.flatnonzero(strata == g)
        t, d, a, w = time[rows], status[rows], entry[rows], weights[rows]
        x = exog[rows] - exog[rows].mean(0)
        e = np.exp(linpred[rows] - linpred[rows].max())
        resid = np.zeros(x.shape)
        compensator = np.zeros(len(rows))
        for u in np.unique(t[d == 1]):
            risk = (a <= u) & (u <= t)
            dead = (t == u) & (d == 1)
            ndeath = dead.sum()
            f = np.arange(ndeath) / ndeath if ties == "efron" else np.zeros(1)
            we = w * e
            denom = we[risk].sum() - f * we[dead].sum()
            xbar = we[risk] @ x[risk] - np.outer(f, we[dead] @ x[dead])
            xbar /= denom[:, None]
            haz = w[dead].sum() / len(f) / denom
            # The weight of a subject in each step: 1 if it is at risk, and
            # 1 - f if it fails in the steps of the Efron approximation
            share = risk[:, None] * np.where(dead[:, None], 1 - f, 1.0)
            compensator += e * (share @ haz)
            resid -= e[:, None] * ((share @ haz)[:, None] * x - (share * haz) @ xbar)
            resid[dead] += x[dead] - xbar.mean(0)
        # subjects censored before the first or entering after the last
        # failure time are not used
        used = (t >= t[d == 1].min()) & (a <= t[d == 1].max())
        score[rows[used]] = resid[used]
        martingale[rows[used]] = (d - compensator)[used]
    return score, martingale


@pytest.mark.parametrize("ties", ["breslow", "efron"])
@pytest.mark.parametrize(
    "design", ["untied", "tied", "strata", "entry", "weights", "offset"]
)
def test_residuals_definition(design, ties):
    # The risk sets and the compensators of the subjects are summed over
    # all failure times at once, the residuals are those of the definition
    rng = np.random.default_rng(10740)
    nobs = 150
    exog = rng.standard_normal((nobs, 3))
    # a calendar year
    exog[:, 2] = 2000.0 + rng.integers(0, 21, nobs)
    time = rng.exponential(size=nobs)
    status = (rng.uniform(size=nobs) < 0.8).astype(float)
    data = {
        "strata": rng.integers(0, 3, nobs),
        "entry": np.floor(4 * time * rng.uniform(size=nobs)) / 4,
        "weights": rng.uniform(0.5, 2.0, nobs),
        "offset": 0.5 * rng.standard_normal(nobs),
    }
    if design != "untied":
        time = np.ceil(4 * time) / 4
    kwds = {design: data[design]} if design in data else {}
    res = PHReg(time, exog, status, ties=ties, **kwds).fit(disp=0)
    score, martingale = _residuals_by_definition(
        time, status, exog, ties, res.params, **kwds
    )
    # A residual close to 0 is the difference of terms of the size of the
    # largest residuals, and is only accurate relative to them: atol applies
    # to the residuals divided by the largest one
    assert_equal(np.isnan(res.score_residuals), np.isnan(score))
    scale = np.nanmax(np.abs(score), 0)
    assert_allclose(res.score_residuals / scale, score / scale, rtol=1e-12, atol=1e-12)
    assert_equal(np.isnan(res.martingale_residuals), np.isnan(martingale))
    scale = np.nanmax(np.abs(martingale))
    assert_allclose(
        res.martingale_residuals / scale, martingale / scale, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize(
    "kwds",
    [{"freq_weights": "w"}, {"event": "status"}, {"tie": "efron"}, {"groups": "g"}],
)
def test_unknown_init_kwargs_warn(kwds):
    # PHReg used to swallow unknown keywords silently, e.g. ``event`` (a typo
    # for ``status``), and returned the uncensored fit without notice. Other
    # models warn (GH 7741).
    rng = np.random.default_rng(0)
    n = 20
    time = rng.exponential(size=n)
    status = rng.integers(0, 2, n)
    exog = rng.normal(size=(n, 1))
    arrays = {"w": np.ones(n), "status": status, "g": np.arange(n)}
    kw = {k: arrays.get(v, v) for k, v in kwds.items()}
    with pytest.warns(ValueWarning, match="unknown kwargs"):
        PHReg(time, exog, status=status, **kw)
    df = pd.DataFrame({"time": time, "status": status, "x": exog[:, 0]})
    with pytest.warns(ValueWarning, match="unknown kwargs"):
        PHReg.from_formula("time ~ x", df, status="status", **kw)


def test_remove_data_without_cached_values():
    # remove_data raised an AttributeError before a value was cached
    rng = np.random.default_rng(0)
    exog = rng.standard_normal((50, 2))
    res = PHReg(rng.exponential(size=50), exog).fit()
    params = np.array(res.params)
    res.remove_data()
    assert_allclose(res.params, params, rtol=1e-15)
    assert res.model.exog is None


def test_known_init_kwargs_no_warning():
    rng = np.random.default_rng(1)
    n = 40
    df = pd.DataFrame(
        {
            "time": rng.exponential(size=n),
            "status": rng.integers(0, 2, n),
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
            "s": rng.integers(0, 2, n),
            "e": np.zeros(n),
            "o": np.zeros(n),
            "w": np.ones(n),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ValueWarning)
        mod = PHReg(
            df.time,
            df[["x", "z"]],
            status=df.status,
            entry=df.e,
            strata=df.s,
            offset=df.o,
            ties="efron",
            missing="drop",
            weights=df.w,
        )
        mod_f = PHReg.from_formula(
            "time ~ x + z",
            df,
            status="status",
            entry="e",
            strata="s",
            offset="o",
            ties="efron",
            weights="w",
        )
        # A keyword that leaks into the init keywords of a model that is
        # re-created by statsmodels, e.g. from the formula interface or by
        # fit_regularized with refit, would warn here.
        for m in (mod, mod_f):
            PHReg(m.endog, m.exog, **m._get_init_kwds())
            m.fit_regularized(alpha=0.05, refit=True)


def _baseline_hazard_data():
    # Failure times on a grid of 1/8 so that there are ties; the entry
    # times are off the grid, where the risk sets of statsmodels and R agree
    rs = np.random.RandomState(5432)
    n = 80
    x1 = rs.normal(size=n)
    x2 = rs.binomial(1, 0.5, size=n).astype(np.float64)
    time = np.ceil(rs.exponential(np.exp(-0.5 * x1 + 0.3 * x2)) * 8) / 8
    status = rs.binomial(1, 0.75, size=n).astype(np.float64)
    entry = np.floor(rs.uniform(0, 0.6, size=n) * time * 8) / 8 + 1 / 16
    strata = np.repeat([0, 1], n // 2)
    offset = 0.2 * rs.normal(size=n)
    exog = np.column_stack((x1, x2))
    return time, status, exog, entry, strata, offset


@pytest.mark.parametrize(
    "kwds, match",
    [
        ({"entry": "short"}, "must all have the same length"),
        ({"endog": "negative"}, "endog must be non-negative"),
        ({"entry": "negative"}, "entry time must be non-negative"),
        ({"entry": "late"}, "entry times may not occur after"),
    ],
)
def test_invalid_data(kwds, match):
    # With missing="none" the lengths are not checked before
    time, status, exog, entry, _, _ = _baseline_hazard_data()
    values = {
        "short": entry[:-1],
        # only the first entry time is after its time
        "late": np.r_[time[0] + 1, np.zeros(len(time) - 1)],
        # only the first value is negative, and only slightly
        "negative": np.r_[-0.01, (entry if "entry" in kwds else time)[1:]],
    }
    args = {"endog": time, "exog": exog, "status": status, "missing": "none"}
    args.update({k: values[v] for k, v in kwds.items()})
    with pytest.raises(ValueError, match=match):
        PHReg(**args)


def test_groups_invalid():
    time, status, exog, _, _, _ = _baseline_hazard_data()
    mod = PHReg(time, exog, status)
    with pytest.raises(ValueError, match="len\\(groups\\) = 79 and len\\(endog\\) = 80"):
        mod.fit(groups=np.arange(79), disp=0)
    res = mod.fit(disp=0)
    with pytest.raises(ValueError, match="`groups` must be specified"):
        mod.robust_covariance(res.params)


@pytest.mark.parametrize("use_formula", [False, True])
def test_groups_missing_rows(use_formula):
    # groups with one value for each row of the data, when the model drops the
    # rows with missing values
    rng = np.random.default_rng(20261225)
    nobs = 100
    data = pd.DataFrame(
        {
            "time": rng.exponential(size=nobs),
            "x1": rng.standard_normal(nobs),
            "x2": rng.standard_normal(nobs),
            "status": rng.integers(0, 2, size=nobs).astype(float),
            "cluster": np.repeat(np.arange(20), 5),
        }
    )
    data.loc[[3, 40], "x1"] = np.nan
    data.loc[10, "status"] = np.nan
    data.loc[50, "time"] = np.nan
    clean = data.dropna()

    def model(df):
        if use_formula:
            return PHReg.from_formula("time ~ x1 + x2", df, status="status")
        return PHReg(df["time"], df[["x1", "x2"]], status=df["status"])

    res = model(data).fit(groups=data["cluster"])
    res_clean = model(clean).fit(groups=clean["cluster"])
    assert_allclose(res.bse, res_clean.bse, rtol=1e-12)
    # groups that already have one value for each observation used
    res_used = model(data).fit(groups=clean["cluster"])
    assert_allclose(res_used.bse, res_clean.bse, rtol=1e-12)
    with pytest.raises(ValueError, match="groups has 99 rows"):
        model(data).fit(groups=data["cluster"][:-1])


def test_predict_arguments():
    # The predictions from their definitions
    time, status, exog, entry, strata, offset = _baseline_hazard_data()
    res = PHReg(time, exog, status, strata=strata, offset=offset).fit(disp=0)
    mod = res.model
    params = res.params
    bhaz = res.baseline_cumulative_hazard_function

    # The model offset is only used with the model exog
    lhr = exog @ params
    pred = res.predict()
    assert_allclose(pred.predicted_values, lhr + offset, rtol=1e-12)
    se = np.sqrt(np.einsum("ij,jk,ik->i", exog, res.cov_params(), exog))
    assert_allclose(pred.standard_errors, se, rtol=1e-12)
    pred = res.predict(exog=exog)
    assert_allclose(pred.predicted_values, lhr, rtol=1e-12)
    pred = res.predict(exog=exog, offset=2 * offset)
    assert_allclose(pred.predicted_values, lhr + 2 * offset, rtol=1e-12)
    pred = mod.predict(params)
    assert_allclose(pred.predicted_values, lhr + offset, rtol=1e-12)
    assert pred.standard_errors is None
    pred = mod.predict(params, pred_only=True)
    assert isinstance(pred, np.ndarray)
    assert_allclose(pred, lhr + offset, rtol=1e-12)
    pred = mod.predict(params, pred_type="hr", pred_only=True)
    assert_allclose(pred, np.exp(lhr + offset), rtol=1e-12)

    # The model endog and strata are used with the model exog
    cumhaz = np.array([bhaz[s](t) for s, t in zip(strata, time, strict=True)])
    cumhaz *= np.exp(lhr + offset)
    surv = mod.predict(params, pred_type="surv", pred_only=True)
    assert_allclose(surv, np.exp(-cumhaz), rtol=1e-12)
    pred = res.predict(pred_type="cumhaz")
    assert_allclose(pred.predicted_values, cumhaz, rtol=1e-12)

    with pytest.raises(ValueError, match=r"Type hazard not allowed|pred_type must be"):
        res.predict(pred_type="hazard")
    with pytest.raises(ValueError, match="`endog` must be provided"):
        res.predict(exog=exog, pred_type="surv")
    with pytest.raises(ValueError, match="`strata` must be provided"):
        res.predict(exog=exog, endog=time, pred_type="surv")


@pytest.mark.parametrize("pred_type", ["lhr", "hr"])
@pytest.mark.parametrize("use_exog", [False, True])
def test_predict_params_columns_deprecated(pred_type, use_exog):
    # Each column of a 2-d params is one parameter vector
    time, status, exog, _, _, _ = _baseline_hazard_data()
    mod = PHReg(time, exog, status)
    params = np.array([[0.1, 0.2, -0.3], [0.3, 0.4, 0.5]])
    kwds = {"pred_type": pred_type, "exog": exog if use_exog else None}
    with pytest.warns(FutureWarning, match="2-d params is deprecated") as record:
        pred = mod.predict(params, **kwds).predicted_values
    assert record[0].filename == __file__
    expected = [mod.predict(col, **kwds).predicted_values for col in params.T]
    assert_allclose(pred, np.column_stack(expected), rtol=1e-12)


@pytest.mark.parametrize("use_model_offset", [False, True])
def test_predict_params_columns_offset_raises(use_model_offset):
    # With an offset the values were added along the parameter vectors and
    # not along the rows: as many vectors as rows gave wrong results
    time, status, exog, _, _, offset = _baseline_hazard_data()
    params = np.ones((2, len(time)))
    if use_model_offset:
        mod, kwds = PHReg(time, exog, status, offset=offset), {}
    else:
        mod, kwds = PHReg(time, exog, status), {"offset": offset}
    with pytest.raises(ValueError, match="params is required to have ndim 1"):
        mod.predict(params, **kwds)


@pytest.mark.parametrize("pred_type", ["hr", "surv", "cumhaz"])
def test_predict_cov_params_3d_deprecated(pred_type):
    # cov_params is only used for the standard errors of lhr
    time, status, exog, _, _, _ = _baseline_hazard_data()
    mod = PHReg(time, exog, status)
    params = [0.1, 0.2]
    with pytest.warns(FutureWarning, match="cov_params with more than 2"):
        pred = mod.predict(params, cov_params=np.eye(2)[None], pred_type=pred_type)
    expected = mod.predict(params, pred_type=pred_type)
    assert_allclose(pred.predicted_values, expected.predicted_values, rtol=1e-12)
    assert pred.standard_errors is None


@pytest.mark.parametrize("name", ["endog", "strata"])
@pytest.mark.parametrize("pred_type", ["lhr", "hr"])
def test_predict_unused_two_columns_deprecated(name, pred_type):
    # endog and strata are not used for lhr and hr
    time, status, exog, _, strata, _ = _baseline_hazard_data()
    mod = PHReg(time, exog, status, strata=strata)
    params = [0.1, 0.2]
    value = time if name == "endog" else strata
    with pytest.warns(FutureWarning, match=f"{name} with more than one column"):
        pred = mod.predict(
            params, exog=exog, pred_type=pred_type, **{name: np.c_[value, value]}
        )
    expected = mod.predict(params, exog=exog, pred_type=pred_type)
    assert_allclose(pred.predicted_values, expected.predicted_values, rtol=1e-12)


@pytest.mark.parametrize("pred_type", ["surv", "cumhaz"])
def test_predict_strata_row_deprecated(pred_type):
    time, status, exog, _, strata, _ = _baseline_hazard_data()
    mod = PHReg(time, exog, status, strata=strata)
    params = [0.1, 0.2]
    with pytest.warns(FutureWarning, match="strata with one row"):
        pred = mod.predict(params, strata=strata[None, :], pred_type=pred_type)
    expected = mod.predict(params, strata=strata, pred_type=pred_type)
    assert_allclose(pred.predicted_values, expected.predicted_values, rtol=1e-12)
    # a row without a value for each observation gave nan
    with pytest.raises(ValueError, match="strata is required to have ndim 1"):
        mod.predict(params, strata=strata[None, :-1], pred_type=pred_type)
    with pytest.raises(ValueError, match="strata is required to have ndim 1"):
        mod.predict(params, strata=np.c_[strata, strata], pred_type=pred_type)
    # more endog values than rows gave nan
    with pytest.raises(ValueError, match="strata is required to have ndim 1"):
        mod.predict(
            params,
            exog=exog[:7],
            endog=time[:9],
            strata=strata[None, :7],
            pred_type=pred_type,
        )


def test_get_distribution_exog():
    time, status, exog, _, strata, _ = _baseline_hazard_data()
    res = PHReg(time, exog, status, strata=strata).fit(disp=0)
    # The rows of exog are assigned to the strata of the model
    exog_x = exog * [2.0, 1.0]
    dist = res.model.get_distribution(res.params, exog=exog_x)
    base = res.baseline_cumulative_hazard
    start = 0
    for k, s in enumerate((0, 1)):
        n_s = np.sum(strata == s)
        # The mass at the first failure time t1 is 1 - exp(-exp(x'b) H(t1))
        p0 = dist.pk[start : start + n_s, 0]
        e_lp = -np.log1p(-p0) / base[k][1][0]
        expected = np.exp(exog_x[strata == s] @ res.params)
        assert_allclose(np.sort(e_lp), np.sort(expected), rtol=1e-10)
        start += n_s


@pytest.mark.parametrize("case", ["names", "one", "regularized"])
def test_summary_text(case):
    time, status, exog, entry, strata, _ = _baseline_hazard_data()
    if case == "one":
        # One stratum without failures, one observation with an entry time
        status = status.copy()
        status[strata == 1] = 0
        entry = np.zeros_like(time)
        entry[0] = time[0] / 2
        res = PHReg(time, exog, status, entry=entry, strata=strata).fit(disp=0)
        extra = [
            "1 stratum dropped for having no events",
            "1 observation has a positive entry time",
        ]
    elif case == "regularized":
        res = PHReg(time, exog, status).fit_regularized(alpha=0.01, refit=True)
        extra = ["Standard errors do not account for the regularization"]
    else:
        res = PHReg(time, exog, status).fit(disp=0)
        extra = []
    smry = res.summary(yname="duration", xname=["a", "b"])
    assert smry.extra_txt == [
        "Confidence intervals are for the hazard ratios",
        *extra,
    ]
    assert list(smry.tables[1].index) == ["a", "b"]
    assert smry.tables[0].iloc[1, 1] == "duration"


# R survival 3.5.8: survfit(coxph(...), newdata=data.frame(x1=0, x2=0,
# offset=0)), cumulative hazard at the first, the middle and the last failure
# time of each stratum
BASELINE_CUMHAZ_R = {
    ("plain", "breslow"): [
        [(0.125, 0.0341353190178), (2.125, 0.682645036224), (16.5, 10.0020812747)]
    ],
    ("plain", "efron"): [
        [(0.125, 0.0348228730505), (2.125, 0.699582671683), (16.5, 10.4068720607)]
    ],
    ("full", "breslow"): [
        [(0.125, 0.0755897248781), (1.5, 1.07192924254), (16.5, 6.76262507583)],
        [(0.125, 0.135127613263), (2.0, 0.814415004493), (12.0, 4.51344448635)],
    ],
    ("full", "efron"): [
        [(0.125, 0.0749621112144), (1.5, 1.14711296857), (16.5, 7.05120400531)],
        [(0.125, 0.146527081435), (2.0, 0.838837747918), (12.0, 4.61543270727)],
    ],
}


@pytest.mark.parametrize("case, ties", list(BASELINE_CUMHAZ_R))
def test_baseline_cumulative_hazard_r(case, ties):
    # The baseline cumulative hazard includes the jump at each failure time
    # and uses the Efron increments for ties="efron" (GH-8518)
    time, status, exog, entry, strata, offset = _baseline_hazard_data()
    kwds = {"ties": ties}
    if case == "full":
        kwds.update(entry=entry, strata=strata, offset=offset)
    rslt = PHReg(time, exog, status, **kwds).fit()
    base = rslt.baseline_cumulative_hazard
    expected = BASELINE_CUMHAZ_R[(case, ties)]
    assert len(base) == len(expected)
    for (time_h, cumhaz, surv), exp in zip(base, expected, strict=True):
        idx = [0, len(time_h) // 2, len(time_h) - 1]
        assert_allclose(time_h[idx], [t for t, _ in exp])
        assert_allclose(cumhaz[idx], [h for _, h in exp], rtol=1e-9)
        assert_allclose(surv, np.exp(-cumhaz))

    # The function form is 0 before the first failure time and steps at each
    # failure time
    bfunc = rslt.baseline_cumulative_hazard_function
    for k, (time_h, cumhaz, _) in enumerate(base):
        func = bfunc[rslt.model.surv.stratum_names[k]]
        assert_allclose(func(time_h[0] / 2), 0)
        assert_allclose(func(time_h), cumhaz)
        assert_allclose(func(time_h[-1] + 1), cumhaz[-1])


def test_predict_stratum_without_failures():
    # Stratum "b" has no failures. R 4.6.2, survival 3.8.12:
    # fit <- coxph(Surv(t, s) ~ x + strata(g), ties = "breslow")
    # coef(fit); basehaz(fit, centered = FALSE)
    # sf <- survfit(fit, newdata = data.frame(x = c(0.5, 0.5), g = c("a", "b")))
    # summary(sf, times = c(0.6, 1.0, 2.5))$surv
    t = np.r_[1.2, 0.5, 2.3, 0.7, 1.9, 3.1, 0.4, 2.8, 1.5, 0.9, 2.2, 1.1]
    s = np.r_[1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0]
    x = np.r_[0.3, -1.2, 0.8, 0.1, -0.5, 1.4, -0.9, 0.6, 0.2, -0.3, 1.0, -0.7]
    g = np.repeat(["a", "b"], [8, 4])
    res = PHReg(t, x[:, None], s, strata=g).fit(disp=0)
    assert_allclose(res.params, [-1.94233594964335], rtol=1e-8)

    times = np.r_[0.6, 1.0, 2.5]
    surv_r = {"a": [0.9571852, 0.8817410, 0.7096242], "b": [1.0, 1.0, 1.0]}
    for stratum, expected in surv_r.items():
        exog = np.full((3, 1), 0.5)
        strata = np.full(3, stratum)
        pred = res.predict(exog=exog, endog=times, strata=strata, pred_type="surv")
        assert_allclose(pred.predicted_values, expected, rtol=1e-6)

    # The default predictions for the model data
    cumhaz = res.predict(pred_type="cumhaz").predicted_values
    surv = res.predict(pred_type="surv").predicted_values
    bhaz = res.baseline_cumulative_hazard_function["a"]
    expected = np.r_[bhaz(t[:8]) * np.exp(x[:8] * res.params[0]), np.zeros(4)]
    assert_allclose(cumhaz, expected, rtol=1e-12)
    assert_allclose(surv, np.exp(-expected), rtol=1e-12)

    # Strata that are not in the model still raise
    with pytest.raises(KeyError):
        res.predict(exog=x[:1, None], endog=t[:1], strata=["c"], pred_type="surv")


@pytest.mark.parametrize(
    "ties, surv_r",
    [
        (
            "breslow",
            [1.0, 0.923922268404, 0.529171505363, 0.419553353485, 0.159160615087],
        ),
        (
            "efron",
            [1.0, 0.921403265444, 0.516496360281, 0.405291138026, 0.148276775781],
        ),
    ],
)
def test_predict_survival_r(ties, surv_r):
    # R: summary(survfit(fit, newdata=data.frame(x1=0.5, x2=1)),
    #            times=c(0.05, 0.125, 1.0, 1.3, 2.5))$surv
    time, status, exog, _, _, _ = _baseline_hazard_data()
    rslt = PHReg(time, exog, status, ties=ties).fit()
    times = np.r_[0.05, 0.125, 1.0, 1.3, 2.5]
    pred = rslt.predict(
        exog=np.tile([0.5, 1.0], (len(times), 1)), endog=times, pred_type="surv"
    )
    assert_allclose(pred.predicted_values, surv_r, rtol=1e-9)


def _array_like_inputs(kind, values):
    # lists, tuples and pandas Series with an index that is not 0, ..., n - 1
    if kind == "list":
        return list(values)
    if kind == "tuple":
        return tuple(values)
    return pd.Series(values, index=np.arange(len(values)) + 100)


@pytest.mark.parametrize("kind", ["list", "tuple", "series"])
def test_init_array_like(kind):
    # status, entry, strata and offset are array_like. Lists and tuples raised
    # AttributeError in the missing data handling.
    time, status, exog, entry, strata, offset = _baseline_hazard_data()
    strata = np.where(strata == 0, "a", "b")
    kwds = {"status": status, "entry": entry, "strata": strata, "offset": offset}
    res = PHReg(time, exog, ties="efron", **kwds).fit(disp=0)
    kwds_x = {k: _array_like_inputs(kind, v) for k, v in kwds.items()}
    mod_x = PHReg(time, exog, ties="efron", **kwds_x)
    assert_allclose(mod_x.loglike(res.params), res.llf, rtol=1e-12)
    assert_allclose(mod_x.score(res.params), res.model.score(res.params), atol=1e-12)
    res_x = mod_x.fit(disp=0)
    assert_allclose(res_x.params, res.params, rtol=1e-10)
    assert_allclose(res_x.bse, res.bse, rtol=1e-10)


@pytest.mark.parametrize("kind", ["list", "tuple", "series"])
@pytest.mark.parametrize("pred_type", ["lhr", "hr", "cumhaz", "surv"])
def test_predict_array_like(kind, pred_type):
    # endog, strata and offset of predict are array_like. A list of endog
    # values and Series with an index that is not 0, ..., n - 1 raised, a list
    # of string strata gave NaN, and a Series offset was aligned by its index.
    time, status, exog, entry, strata, offset = _baseline_hazard_data()
    strata = np.where(strata == 0, "a", "b")
    res = PHReg(time, exog, status, strata=strata, offset=offset).fit(disp=0)
    ix = np.r_[3, 50, 7, 61, 0, 44]
    kwds = {"endog": time[ix], "strata": strata[ix], "offset": offset[ix]}
    pred = res.predict(exog=exog[ix], pred_type=pred_type, **kwds)
    kwds_x = {k: _array_like_inputs(kind, v) for k, v in kwds.items()}
    pred_x = res.predict(exog=exog[ix], pred_type=pred_type, **kwds_x)
    assert isinstance(pred_x.predicted_values, np.ndarray)
    assert np.all(np.isfinite(pred.predicted_values))
    assert_allclose(pred_x.predicted_values, pred.predicted_values, rtol=1e-12)
    if pred_type == "lhr":
        assert_allclose(pred_x.standard_errors, pred.standard_errors, rtol=1e-12)
    # the definition of the predictions
    lhr = exog[ix] @ res.params + offset[ix]
    if pred_type in ("lhr", "hr"):
        expected = lhr if pred_type == "lhr" else np.exp(lhr)
    else:
        bhaz = res.baseline_cumulative_hazard_function
        cumhaz = [bhaz[s](t) for s, t in zip(strata[ix], time[ix], strict=True)]
        cumhaz = np.exp(lhr) * np.array(cumhaz)
        expected = cumhaz if pred_type == "cumhaz" else np.exp(-cumhaz)
    assert_allclose(pred.predicted_values, expected, rtol=1e-12)


def test_model_predict_exog_dataframe_nan():
    # PHReg.predict used a DataFrame exog as is: the standard errors were a
    # Series, and the sum over the columns skipped NaN, which gave 0
    time, status, exog, _, _, _ = _baseline_hazard_data()
    res = PHReg(time, exog, status).fit(disp=0)
    exog_nan = exog[:8].copy()
    exog_nan[[2, 5], [0, 1]] = np.nan
    frame = pd.DataFrame(exog_nan, columns=["x1", "x2"], index=np.arange(8) + 100)
    kwds = {"cov_params": res.cov_params(), "pred_type": "lhr"}
    pred = res.model.predict(res.params, exog=frame, **kwds)
    se = np.sqrt(np.einsum("ij,jk,ik->i", exog_nan, res.cov_params(), exog_nan))
    assert_equal(np.isnan(se), np.isin(np.arange(8), [2, 5]))
    assert isinstance(pred.standard_errors, np.ndarray)
    assert_allclose(pred.standard_errors, se, rtol=1e-12)
    assert_allclose(pred.predicted_values, exog_nan @ res.params, rtol=1e-12)
    # the ndarray exog and the results' predict
    for expected in (
        res.model.predict(res.params, exog=exog_nan, **kwds),
        res.predict(exog=frame),
    ):
        assert_allclose(pred.standard_errors, expected.standard_errors, rtol=1e-12)
        assert_allclose(pred.predicted_values, expected.predicted_values, rtol=1e-12)


def test_predict_invalid_arguments():
    time, status, exog, _, _, _ = _baseline_hazard_data()
    res = PHReg(time, exog, status).fit(disp=0)
    mod = res.model
    with pytest.raises(ValueError, match="pred_type"):
        res.predict(pred_type="hazard")
    # pred_type is not case sensitive
    pred = res.predict(pred_type="LHR").predicted_values
    assert_allclose(pred, exog @ res.params, rtol=1e-12)
    # several parameter vectors have no meaning for the survival function
    with pytest.raises(ValueError, match="params"):
        mod.predict(np.ones((2, 2)), pred_type="surv")
    with pytest.raises(ValueError, match="cov_params"):
        mod.predict(res.params, cov_params=np.ones((2, 2, 2)))
    with pytest.raises(ValueError, match="endog"):
        mod.predict(res.params, endog=np.ones((len(time), 2)), pred_type="surv")
    # pred_only is a bool
    with pytest.warns(FutureWarning, match="pred_only"):
        pred = mod.predict(res.params, pred_only="yes")
    assert_allclose(pred, exog @ res.params, rtol=1e-12)


@pytest.mark.parametrize("case", ["plain", "full"])
@pytest.mark.parametrize("ties", ["breslow", "efron"])
def test_get_distribution_masses(case, ties):
    # The mass of a subject at a failure time is the drop of its survival
    # function exp(-exp(linpred) * H0) at that time, with H0 the baseline
    # cumulative hazard, which includes the jump at the failure time. The mass
    # that remains after the last failure time is put on that time.
    time, status, exog, entry, strata, offset = _baseline_hazard_data()
    kwds = {"ties": ties}
    if case == "full":
        kwds.update(entry=entry, strata=strata, offset=offset)
    rslt = PHReg(time, exog, status, **kwds).fit()
    dist = rslt.get_distribution()
    base = rslt.baseline_cumulative_hazard
    surv = rslt.model.surv
    for k, (uft, cumhaz, _) in enumerate(base):
        for i in surv.stratum_rows[k]:
            linpred = exog[i] @ rslt.params
            if case == "full":
                linpred += offset[i]
            # the survival function just before each failure time
            sf = [1.0] + [np.exp(-np.exp(linpred) * h) for h in cumhaz[:-1]]
            mass = [sf[j] - sf[j + 1] for j in range(len(sf) - 1)] + [sf[-1]]
            nk = len(uft)
            assert_allclose(dist.xk[i, :nk], uft)
            assert_allclose(dist.pk[i, :nk], mass, rtol=1e-12, atol=1e-14)
            assert_allclose(dist.pk[i, nk:], 0, atol=1e-14)
            assert_allclose(dist.pk[i].sum(), 1, rtol=1e-12)
            assert_allclose(dist.mean()[i], np.dot(uft, mass), rtol=1e-12)


@pytest.mark.parametrize("case", ["plain", "full"])
def test_get_distribution_var_std(case):
    # var and std are the second central moment of each distribution and its
    # square root, here computed as E[X**2] - E[X]**2. The variance was the
    # squared mean before. Rows of observations that are not used are NaN.
    time, status, exog, entry, strata, offset = _baseline_hazard_data()
    kwds = {}
    if case == "full":
        kwds.update(entry=entry, strata=strata, offset=offset)
    dist = PHReg(time, exog, status, **kwds).fit().get_distribution()
    mean = (dist.pk * dist.xk).sum(1)
    var = (dist.pk * dist.xk**2).sum(1) - mean**2
    used = np.isfinite(dist.xk).all(1)
    assert used.sum() > len(time) // 2
    assert np.all(var[used] > 0)
    assert_allclose(dist.var(), var, rtol=1e-10)
    assert_allclose(dist.std(), np.sqrt(var), rtol=1e-10)
    assert_equal(np.isnan(dist.var()), ~used)


def test_get_distribution_scale():
    # The model has no scale parameter: scale 1 is accepted, as Mediation
    # passes the scale of the fitted model, which is 1. Another value is
    # ignored with a FutureWarning, and will raise after 0.18.
    time, status, exog, _, strata, _ = _baseline_hazard_data()
    res = PHReg(time, exog, status, strata=strata).fit(disp=0)
    assert_allclose(res.scale, 1.0, rtol=1e-15)
    dist = res.model.get_distribution(res.params)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for scale in (1, np.float64(1.0), res.scale, None):
            dist_s = res.model.get_distribution(res.params, scale=scale)
            assert_allclose(dist_s.xk, dist.xk, rtol=1e-15)
            assert_allclose(dist_s.pk, dist.pk, rtol=1e-15)
    with pytest.warns(FutureWarning, match="no scale parameter") as record:
        dist_s = res.model.get_distribution(res.params, scale=2.0)
    assert record[0].filename == __file__
    assert_allclose(dist_s.pk, dist.pk, rtol=1e-15)
    with pytest.raises(TypeError, match="scale"):
        res.model.get_distribution(res.params, scale="2")


def test_rvs_n():
    # rvs draws one value from each distribution, so n is the number of
    # distributions, as Mediation passes it. Another value is ignored with a
    # FutureWarning, and will raise after 0.18.
    time, status, exog, _, _, _ = _baseline_hazard_data()
    dist = PHReg(time, exog, status).fit(disp=0).get_distribution()
    n_dist = dist.xk.shape[0]
    expected = dist.rvs(rng=np.random.default_rng(0))
    assert expected.shape == (n_dist,)
    # Each draw is a support point of its distribution with positive mass
    pos = (dist.xk == expected[:, None]).argmax(1)
    assert np.all(dist.pk[np.arange(n_dist), pos] > 0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for n in (n_dist, np.int64(n_dist), float(n_dist), None):
            draws = dist.rvs(n, rng=np.random.default_rng(0))
            assert_allclose(draws, expected, rtol=1e-15)
    with pytest.warns(FutureWarning, match="n must be 80") as record:
        draws = dist.rvs(5, rng=np.random.default_rng(0))
    assert record[0].filename == __file__
    assert_allclose(draws, expected, rtol=1e-15)
    with pytest.raises(TypeError, match="n"):
        dist.rvs(5.5)


def test_mediation_phreg_mediator_no_warning():
    # Mediation passes the scale of the fitted mediator model to
    # get_distribution and the number of rows to rvs, so that a proportional
    # hazards mediator gives no warning.
    from statsmodels.regression.linear_model import OLS
    from statsmodels.stats.mediation import Mediation

    rng = np.random.default_rng(3121)
    n = 200
    treat = rng.integers(0, 2, n).astype(float)
    mtime = rng.exponential(np.exp(-0.5 * treat))
    mstatus = (rng.uniform(size=n) < 0.8).astype(float)
    y = 0.5 * treat + mtime + rng.normal(size=n)
    df = pd.DataFrame({"y": y, "treat": treat, "mtime": mtime, "mstatus": mstatus})
    outcome_model = OLS.from_formula("y ~ treat + mtime", data=df)
    mediator_model = PHReg.from_formula("mtime ~ treat", status="mstatus", data=df)
    med = Mediation(outcome_model, mediator_model, "treat", "mtime")
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        res = med.fit(n_rep=5, rng=np.random.default_rng(0))
    # The outcome model is linear without an interaction, so in each draw
    # the direct effect is the treatment coefficient and the mediated effect
    # does not depend on the treatment level either. The mediator times of
    # the treated are shorter, so the mediated effects are negative.
    assert_allclose(res.ADE_ctrl, res.ADE_tx, rtol=1e-10)
    assert_allclose(res.ACME_ctrl, res.ACME_tx, rtol=1e-10)
    assert np.all(res.ACME_ctrl < 0)


def _weights_model(case, weights="w"):
    d = weights_results.data
    exog = np.column_stack([d["x"], d["z"]])
    names = {"strata": "g", "offset": "off", "entry": "entry"}
    kwds = {k: d[v] for k, v in names.items() if case[k]}
    return PHReg(
        d["time"], exog, d["status"], ties=case["ties"], weights=d[weights], **kwds
    )


@pytest.mark.parametrize("name", list(weights_results.results))
def test_weights_r(name):
    # GH 2717. Case weights with the Breslow and Efron approximation of ties,
    # with strata, an offset and entry times. The reference values are from
    # R survival 3.5.8 coxph(..., weights = w), see results_phreg_weights.
    case = weights_results.results[name]
    mod = _weights_model(case)
    coef = case["coef"]

    # The functions of the model at R's estimate, so that the comparison does
    # not depend on how far each optimizer converged.
    assert_allclose(mod.loglike(coef), case["loglik"][1], rtol=1e-10)
    assert_allclose(mod.score(coef), np.zeros(2), atol=1e-9)
    assert_allclose(np.linalg.inv(-mod.hessian(coef)), case["var"], rtol=1e-10)
    assert_allclose(mod.loglike(np.zeros(2)), case["loglik"][0], rtol=1e-10)
    score = mod.score(np.zeros(2))
    score_test = score @ np.linalg.solve(-mod.hessian(np.zeros(2)), score)
    assert_allclose(score_test, case["score_test"], rtol=1e-9)

    # robust covariance with a group for each observation
    nobs = len(mod.endog)
    res = mod.fit(groups=np.arange(nobs), disp=0)
    assert_allclose(mod.robust_covariance(coef), case["var_robust"], rtol=1e-10)
    # the fit itself
    assert_allclose(res.params, coef, rtol=1e-7)
    assert_allclose(res.cov_params(), case["var_robust"], rtol=1e-6)

    if "var_cluster" not in case:
        return
    res = mod.fit(groups=weights_results.data["cl"], disp=0)
    assert_allclose(mod.robust_covariance(coef), case["var_cluster"], rtol=1e-10)
    # The residuals use the weighted risk sets and are not multiplied by the
    # case weights, as resid.coxph with weighted=FALSE. atol for the Schoenfeld
    # residuals of an event that is alone in its risk set, which are 0.
    assert_allclose(res.score_residuals, case["resid_score"], rtol=1e-7)
    assert_allclose(res.martingale_residuals, case["resid_martingale"], rtol=1e-7)
    assert_allclose(
        res.schoenfeld_residuals, case["resid_schoenfeld"], rtol=1e-7, atol=1e-10
    )


@pytest.mark.parametrize("name", list(weights_results.baseline_cumhaz))
def test_weights_baseline_cumulative_hazard_r(name):
    # With case weights, the Breslow increment is the weighted number of
    # failures over the weighted risk set, and the Efron increment uses the
    # weighted sum of the tied failures and their weighted number, as R
    # survfit.coxph, see results_phreg_weights.
    case = weights_results.results[name]
    mod = _weights_model(case)
    base = mod.baseline_cumulative_hazard(case["coef"])
    expected = weights_results.baseline_cumhaz[name]
    assert len(base) == len(expected)
    for (time, cumhaz, surv), ref in zip(base, expected, strict=True):
        assert_equal(time, ref["time"])
        assert_allclose(cumhaz, ref["cumhaz"], rtol=1e-10)
        assert_allclose(surv, np.exp(-cumhaz))


def test_weights_baseline_integer_replication():
    # With the Breslow approximation of ties, integer weights give the same
    # baseline cumulative hazard and predictions as replicating the
    # observations.
    d = weights_results.data
    case = weights_results.results["breslow_strata_offset_entry"]
    mod = _weights_model(case, weights="wi")
    rep = np.repeat(np.arange(len(d["wi"])), d["wi"].astype(np.intp))
    exog = np.column_stack([d["x"], d["z"]])
    mod_rep = PHReg(
        d["time"][rep],
        exog[rep],
        d["status"][rep],
        strata=d["g"][rep],
        offset=d["off"][rep],
        entry=d["entry"][rep],
    )
    params = np.array([0.3, -0.2])
    for bch, bch_rep in zip(
        mod.baseline_cumulative_hazard(params),
        mod_rep.baseline_cumulative_hazard(params),
        strict=True,
    ):
        assert_equal(bch[0], bch_rep[0])
        assert_allclose(bch[1], bch_rep[1], rtol=1e-12)

    times = np.r_[0.5, 1, 2.5, 4, 7, 12]
    pexog = np.tile([0.5, 1.0], (len(times), 1))
    for strata in [np.zeros(len(times)), np.ones(len(times))]:
        for pred_type in ["cumhaz", "surv"]:
            kwds = {"exog": pexog, "endog": times, "strata": strata}
            pred = mod.predict(params, pred_type=pred_type, **kwds)
            pred_rep = mod_rep.predict(params, pred_type=pred_type, **kwds)
            assert_allclose(
                pred.predicted_values, pred_rep.predicted_values, rtol=1e-12
            )


def test_weights_integer_replication():
    # With the Breslow approximation of ties, integer weights give the same
    # fit as replicating the observations. This does not hold for the Efron
    # approximation, which uses the mean weight of the tied failures, as R.
    case = weights_results.results["breslow_strata_offset_entry"]
    d = weights_results.data
    mod = _weights_model(case, weights="wi")
    rep = np.repeat(np.arange(len(d["wi"])), d["wi"].astype(np.intp))
    mod_rep = PHReg(
        d["time"][rep],
        np.column_stack([d["x"], d["z"]])[rep],
        d["status"][rep],
        strata=d["g"][rep],
        offset=d["off"][rep],
        entry=d["entry"][rep],
    )
    params = np.array([0.3, -0.2])
    assert_allclose(mod.loglike(params), mod_rep.loglike(params), rtol=1e-12)
    assert_allclose(mod.score(params), mod_rep.score(params), rtol=1e-12)
    assert_allclose(mod.hessian(params), mod_rep.hessian(params), rtol=1e-12)

    res = mod.fit(disp=0)
    res_rep = mod_rep.fit(disp=0)
    assert_allclose(res.params, res_rep.params, rtol=1e-10)
    assert_allclose(res.bse, res_rep.bse, rtol=1e-10)
    # atol for the Schoenfeld residuals of failures that are alone in their
    # risk set, which are 0 up to rounding (about 1e-14)
    for name in ["score_residuals", "martingale_residuals", "schoenfeld_residuals"]:
        assert_allclose(
            getattr(res, name)[rep], getattr(res_rep, name), rtol=1e-10, atol=1e-12
        )
    for bch, bch_rep in zip(
        res.baseline_cumulative_hazard, res_rep.baseline_cumulative_hazard, strict=True
    ):
        assert_allclose(bch[1], bch_rep[1], rtol=1e-10)

    # The penalty of fit_regularized is relative to the number of
    # observations, so the replicated data need a smaller alpha.
    res = mod.fit_regularized(alpha=0.05, L1_wt=0.5)
    res_rep = mod_rep.fit_regularized(alpha=0.05 * len(d["wi"]) / len(rep), L1_wt=0.5)
    assert_allclose(res.params, res_rep.params, rtol=1e-6)


@pytest.mark.parametrize("ties", ["breslow", "efron"])
def test_weights_ones_and_zeros(ties):
    d = weights_results.data
    exog = np.column_stack([d["x"], d["z"]])
    arrays = {"strata": d["g"], "offset": d["off"], "entry": d["entry"]}
    groups = d["cl"]

    # weights of one give the same results as no weights
    mod = PHReg(d["time"], exog, d["status"], ties=ties, **arrays)
    res = mod.fit(groups=groups, disp=0)
    weights = np.ones(len(d["time"]))
    mod1 = PHReg(d["time"], exog, d["status"], ties=ties, weights=weights, **arrays)
    res1 = mod1.fit(groups=groups, disp=0)
    assert_equal(res1.params, res.params)
    assert_equal(res1.cov_params(), res.cov_params())
    assert_equal(res1.martingale_residuals, res.martingale_residuals)

    # observations with weight zero are not used
    w = d["w"].copy()
    w[::4] = 0
    keep = w > 0
    mod0 = PHReg(d["time"], exog, d["status"], ties=ties, weights=w, **arrays)
    res0 = mod0.fit(groups=groups, disp=0)
    mod = PHReg(
        d["time"][keep],
        exog[keep],
        d["status"][keep],
        ties=ties,
        weights=w[keep],
        **{k: v[keep] for k, v in arrays.items()},
    )
    res = mod.fit(groups=groups[keep], disp=0)
    assert_allclose(res0.params, res.params, rtol=1e-12)
    assert_allclose(res0.cov_params(), res.cov_params(), rtol=1e-12)
    assert np.all(np.isnan(res0.score_residuals[~keep]))
    assert np.all(np.isnan(res0.martingale_residuals[~keep]))
    assert_allclose(res0.martingale_residuals[keep], res.martingale_residuals)


def test_weights_formula():
    d = weights_results.data
    df = pd.DataFrame(d)
    # a missing weight drops the observation
    df.loc[3, "w"] = np.nan
    mod = PHReg.from_formula(
        "time ~ x + z", df, status="status", strata="g", weights="w", ties="efron"
    )
    assert_equal(mod.weights, df["w"].drop(3).to_numpy())
    keep = df.index != 3
    mod_arr = PHReg(
        df["time"][keep],
        df[["x", "z"]][keep],
        df["status"][keep],
        strata=df["g"][keep],
        weights=df["w"][keep],
        ties="efron",
    )
    res = mod.fit(disp=0)
    assert_allclose(res.params, mod_arr.fit(disp=0).params, rtol=1e-12)
    assert_allclose(res.llf, mod_arr.loglike(res.params), rtol=1e-12)


@pytest.mark.parametrize("ties", ["breslow", "efron"])
@pytest.mark.parametrize("status", ["status", None])
def test_weights_formula_missing(ties, status):
    # Rows with a missing covariate or time are dropped by the formula code
    # before PHReg sees them; the weights of those rows must be dropped too.
    # Without status, the default status raised a shape mismatch.
    df = pd.DataFrame(weights_results.data)
    df.loc[3, "x"] = np.nan
    df.loc[10, "time"] = np.nan
    mod = PHReg.from_formula(
        "time ~ x + z", df, status=status, strata="g", weights="w", ties=ties
    )
    keep = ~df.index.isin([3, 10])
    assert_equal(mod.weights, df["w"][keep].to_numpy())
    mod_arr = PHReg(
        df["time"][keep],
        df[["x", "z"]][keep],
        None if status is None else df["status"][keep],
        strata=df["g"][keep],
        weights=df["w"][keep],
        ties=ties,
    )
    assert_equal(mod.status, mod_arr.status)
    res = mod.fit(disp=0)
    res_arr = mod_arr.fit(disp=0)
    assert_allclose(res.params, res_arr.params, rtol=1e-12)
    assert_allclose(res.cov_params(), res_arr.cov_params(), rtol=1e-10)
    assert_allclose(res.llf, res_arr.llf, rtol=1e-12)


@pytest.mark.parametrize("bad", [-1.0, np.inf, np.nan])
def test_weights_invalid(bad):
    d = weights_results.data
    w = d["w"].copy()
    w[5] = bad
    with pytest.raises(ValueError, match="weights must be finite and non-negative"):
        PHReg(d["time"], d["x"], d["status"], weights=w, missing="none")
    for missing in ("none", "drop"):
        with pytest.raises(ValueError, match="weights and endog must have the same"):
            PHReg(d["time"], d["x"], d["status"], weights=w[:5], missing=missing)
    with pytest.raises(ValueError, match="weights is required to have ndim 1"):
        PHReg(d["time"], d["x"], d["status"], weights=np.ones((40, 2)))

    # a list and an (n, 1) array of weights are accepted
    mod_arr = PHReg(d["time"], d["x"], d["status"], weights=d["w"])
    for weights in (list(d["w"]), d["w"][:, None]):
        mod = PHReg(d["time"], d["x"], d["status"], weights=weights)
        assert_equal(mod.weights, mod_arr.weights)


@pytest.mark.parametrize("ties", ["breslow", "efron"])
def test_weights_zero_for_events(ties):
    d = weights_results.data
    exog = np.column_stack([d["x"], d["z"]])
    msg = "weights must be positive for at least one observation with an event"
    with pytest.raises(ValueError, match=msg):
        PHReg(d["time"], exog, d["status"], ties=ties, weights=np.zeros(40))
    w = np.where(d["status"] == 1, 0.0, d["w"])
    with pytest.raises(ValueError, match=msg):
        PHReg(d["time"], exog, d["status"], ties=ties, weights=w, strata=d["g"])

    def check_dropped(w):
        # observations with weight zero give the same fit as dropping them
        keep = w > 0
        mod = PHReg(d["time"], exog, d["status"], ties=ties, weights=w, strata=d["g"])
        mod_keep = PHReg(
            d["time"][keep],
            exog[keep],
            d["status"][keep],
            ties=ties,
            weights=w[keep],
            strata=d["g"][keep],
        )
        params = np.array([0.3, -0.2])
        assert_allclose(mod.loglike(params), mod_keep.loglike(params), rtol=1e-12)
        assert_allclose(mod.score(params), mod_keep.score(params), rtol=1e-12)
        assert_allclose(mod.hessian(params), mod_keep.hessian(params), rtol=1e-12)
        res = mod.fit(disp=0)
        assert_allclose(res.params, mod_keep.fit(disp=0).params, rtol=1e-10)
        return mod

    # a failure with weight zero that is tied with a failure with a positive
    # weight
    fail1 = np.flatnonzero((d["time"] == 1) & (d["status"] == 1))
    assert len(fail1) > 2
    w = d["w"].copy()
    w[fail1[0]] = 0
    check_dropped(w)

    # a stratum whose events all have weight zero is not used
    g0 = d["g"] == d["g"][0]
    w = np.where(g0 & (d["status"] == 1), 0.0, d["w"])
    mod = check_dropped(w)
    assert mod.surv.nstrat == mod.surv.nstrat_orig - 1


def _exact_model(case, time="time", **kwds):
    d = exact_results.data
    exog = np.column_stack([d["x"], d["z"]])
    names = {"strata": "g", "offset": "off", "entry": "entry"}
    kwds.update({k: d[v] for k, v in names.items() if case[k]})
    return PHReg(d[time], exog, d["status"], ties="exact", **kwds)


@pytest.mark.parametrize("name", list(exact_results.results))
def test_exact_r(name):
    # GH 2386. Exact partial likelihood with heavy ties, strata, an offset and
    # entry times. The reference values are from R survival 3.5.8
    # coxph(..., ties = "exact"), see results_phreg_exact.
    case = exact_results.results[name]
    mod = _exact_model(case, time="time2" if case["entry"] else "time")
    coef = case["coef"]

    assert_allclose(mod.loglike(coef), case["loglik"][1], rtol=1e-10)
    assert_allclose(mod.score(coef), np.zeros(2), atol=1e-9)
    assert_allclose(np.linalg.inv(-mod.hessian(coef)), case["var"], rtol=1e-9)
    assert_allclose(mod.loglike(np.zeros(2)), case["loglik"][0], rtol=1e-10)
    score = mod.score(np.zeros(2))
    score_test = score @ np.linalg.solve(-mod.hessian(np.zeros(2)), score)
    assert_allclose(score_test, case["score_test"], rtol=1e-9)

    res = mod.fit(disp=0)
    assert_allclose(res.params, coef, rtol=1e-7)
    assert_allclose(res.cov_params(), case["var"], rtol=1e-6)
    assert_allclose(res.llf, case["loglik"][1], rtol=1e-10)
    # R uses the Breslow estimate of the hazard for the martingale residuals
    assert_allclose(res.martingale_residuals, case["resid_martingale"], rtol=1e-7)


@pytest.mark.parametrize("ties", ["breslow", "efron"])
def test_get_distribution_r(ties):
    # R survival::survfit.coxph, see results/generate_results_survfunc.R. The
    # mass that is left after the last failure time is put on that time, so
    # the mean is the restricted mean up to the last failure time.
    res = pd.read_csv(rdir / "survfunc_r.csv")
    res = {name: g["value"].to_numpy() for name, g in res.groupby("name")}
    data = np.loadtxt(rdir / "survival_data_100_5.csv")
    model = PHReg(data[:, 0], data[:, 3:], status=data[:, 1], ties=ties)
    result = model.fit()
    for dist in (result.get_distribution(), model.get_distribution(result.params)):
        assert_allclose(dist.mean()[:20], res[f"dist_mean_{ties}"], rtol=1e-10)
        assert_allclose(dist.xk[0], res[f"dist_times_{ties}"], rtol=1e-12)
        surv = 1 - np.cumsum(dist.pk[:3], axis=1)
        expected = res[f"dist_surv_{ties}"].reshape(3, -1)
        assert_allclose(surv[:, :-1], expected[:, :-1], rtol=0, atol=1e-12)
        assert_allclose(surv[:, -1], 0, atol=1e-12)


def test_exact_no_ties():
    # Without tied failure times the exact partial likelihood, the Breslow and
    # the Efron approximation are the same.
    d = exact_results.data
    exog = np.column_stack([d["x"], d["z"]])
    time = d["time"] + np.arange(40) / 100
    kwds = {"strata": d["g"], "offset": d["off"], "entry": d["entry"]}
    models = [
        PHReg(time, exog, d["status"], ties=t, **kwds) for t in ("breslow", "efron")
    ]
    mod = PHReg(time, exog, d["status"], ties="exact", **kwds)
    params = np.array([0.4, -0.3])
    for mod1 in models:
        assert_allclose(mod.loglike(params), mod1.loglike(params), rtol=1e-12)
        assert_allclose(mod.score(params), mod1.score(params), rtol=1e-12)
        assert_allclose(mod.hessian(params), mod1.hessian(params), rtol=1e-12)
        assert_allclose(mod.fit(disp=0).params, mod1.fit(disp=0).params, rtol=1e-10)


def test_exact_enumeration_large_linpred():
    # The exact partial likelihood, its score and Hessian against the
    # enumeration of all subsets of the risk sets of the failures. With the
    # large coefficients the linear predictors in a risk set differ by up to
    # 1094, so that exp overflows.
    d = exact_results.data
    n = 15
    time, status = d["time"][:n], d["status"][:n]
    exog = np.column_stack([d["x"][:n], d["z"][:n]])
    mod = PHReg(time, exog, status, ties="exact")
    for params in ([0.4, -0.3], [200.0, -150.0]):
        params = np.asarray(params)
        linpred = exog @ params
        like, score, hess = 0.0, np.zeros(2), np.zeros((2, 2))
        for t in np.unique(time[status == 1]):
            fail = np.flatnonzero((time == t) & (status == 1))
            subsets = itertools.combinations(np.flatnonzero(time >= t), len(fail))
            xs = np.array([exog[list(s)].sum(0) for s in subsets])
            lps = xs @ params
            prob = np.exp(lps - logsumexp(lps))
            xbar = prob @ xs
            like += linpred[fail].sum() - logsumexp(lps)
            score += exog[fail].sum(0) - xbar
            hess -= (xs - xbar).T @ ((xs - xbar) * prob[:, None])
        assert_allclose(mod.loglike(params), like, rtol=1e-12)
        assert_allclose(mod.score(params), score, rtol=1e-10, atol=1e-12)
        assert_allclose(mod.hessian(params), hess, rtol=1e-8, atol=1e-12)

    # A constant offset does not change the exact partial likelihood, also
    # if exp of it overflows.
    mod_off = PHReg(time, exog, status, ties="exact", offset=np.full(n, 1e3))
    params = np.array([0.4, -0.3])
    assert_allclose(mod_off.loglike(params), mod.loglike(params), rtol=1e-12)
    assert_allclose(mod_off.score(params), mod.score(params), rtol=1e-12)
    assert_allclose(mod_off.hessian(params), mod.hessian(params), rtol=1e-12)


def test_exact_underflow():
    # At params = 0 every subset of the risk set has the same probability.
    # With 750 failures among 1500 subjects there are about 1e450 subsets,
    # and the leading sums of the recursion underflow.
    n, d = 1500, 750
    rng = np.random.default_rng(0)
    exog = rng.normal(size=(n, 3))
    status = np.zeros(n)
    status[:d] = 1
    mod = PHReg(np.ones(n), exog, status, ties="exact")
    params = np.zeros(3)
    loglike = -math.log(math.comb(n, d))
    score = exog[:d].sum(0) - d * exog.mean(0)
    hess = -d * (n - d) / (n - 1) * np.cov(exog.T, ddof=0)
    assert_allclose(mod.loglike(params), loglike, rtol=1e-13)
    assert_allclose(mod.score(params), score, rtol=1e-12)
    assert_allclose(mod.hessian(params), hess, rtol=1e-12)

    # The linear predictors are 0, 800 and -800, in this order, and the
    # first two subjects fail. The term of the first subject underflows
    # relative to that of the second, but the subset of the two is the most
    # likely one.
    exog = np.array([[0.0], [1.0], [-1.0]])
    mod = PHReg(np.ones(3), exog, np.array([1, 1, 0]), ties="exact")
    params = np.array([800.0])
    # the subsets {0, 1}, {0, 2} and {1, 2}
    lps = np.array([800.0, -800.0, 0.0])
    xs = np.array([1.0, -1.0, 0.0])
    prob = np.exp(lps - logsumexp(lps))
    mean = prob @ xs
    assert_allclose(mod.loglike(params), 800 - logsumexp(lps), atol=1e-12)
    assert_allclose(mod.score(params), [1 - mean], atol=1e-12)
    assert_allclose(mod.hessian(params), [[mean**2 - prob @ xs**2]], atol=1e-12)


def test_exact_conditional_logit():
    # The exact partial likelihood is the likelihood of a conditional logit
    # model with a group for each risk set, in which the failures are the
    # cases. Risk sets in which all subjects fail do not contribute and are
    # left out, ConditionalLogit drops them.
    d = exact_results.data
    exog = np.column_stack([d["x"], d["z"]])
    endog, groups, rows = [], [], []
    for g in np.unique(d["g"]):
        for t in np.unique(d["time"][(d["status"] == 1) & (d["g"] == g)]):
            risk = np.flatnonzero((d["g"] == g) & (d["entry"] <= t) & (d["time"] >= t))
            fail = (d["time"][risk] == t) & (d["status"][risk] == 1)
            if fail.all():
                continue
            endog.append(fail)
            rows.append(risk)
            groups.append(np.full(len(risk), len(groups)))
    endog, rows, groups = map(np.concatenate, (endog, rows, groups))
    mod_cl = ConditionalLogit(
        endog.astype(float), exog[rows], groups=groups, offset=d["off"][rows]
    )
    mod = PHReg(
        d["time"],
        exog,
        d["status"],
        ties="exact",
        strata=d["g"],
        entry=d["entry"],
        offset=d["off"],
    )
    params = np.array([0.4, -0.3])
    assert_allclose(mod.loglike(params), mod_cl.loglike(params), rtol=1e-12)
    assert_allclose(mod.score(params), mod_cl.score(params), rtol=1e-10)
    # ConditionalLogit has a forward-difference Hessian of its score. atol:
    # rounding errors of the score of a few 1e-15 divided by the step, about
    # 6e-9, are about 1e-6, also in the small off-diagonal element
    assert_allclose(mod.hessian(params), mod_cl.hessian(params), rtol=1e-6, atol=5e-6)
    res = mod.fit(disp=0)
    assert_allclose(mod_cl.score(res.params), np.zeros(2), atol=1e-8)


def test_exact_not_implemented():
    # As in R, case weights, the score and Schoenfeld residuals and the
    # robust covariance are not available with ties="exact".
    d = exact_results.data
    exog = np.column_stack([d["x"], d["z"]])
    with pytest.raises(NotImplementedError, match="case weights"):
        PHReg(d["time"], exog, d["status"], ties="exact", weights=np.full(40, 2.0))
    mod = PHReg(d["time"], exog, d["status"], ties="exact", weights=np.ones(40))
    mod0 = PHReg(d["time"], exog, d["status"], ties="exact")
    params = np.array([0.4, -0.3])
    assert_allclose(mod.loglike(params), mod0.loglike(params), rtol=1e-14)

    res = mod0.fit(disp=0)
    with pytest.raises(NotImplementedError, match="score residuals"):
        _ = res.score_residuals
    with pytest.raises(NotImplementedError, match="Schoenfeld residuals"):
        _ = res.schoenfeld_residuals
    with pytest.raises(NotImplementedError, match="robust covariance"):
        mod0.fit(groups=np.arange(40), disp=0)
    assert "Exact" in res.summary().as_text()

    # The baseline hazard is the Breslow estimate, as in R.
    mod_b = PHReg(d["time"], exog, d["status"], ties="breslow")
    base = res.baseline_cumulative_hazard[0]
    base_b = mod_b.baseline_cumulative_hazard(res.params)[0]
    for a, b in zip(base, base_b, strict=True):
        assert_allclose(a, b, rtol=1e-14)


def test_exact_fit_regularized_not_implemented():
    # fit_regularized is not available for the exact likelihood
    d = exact_results.data
    exog = np.column_stack([d["x"], d["z"]])
    mod = PHReg(d["time"], exog, d["status"], ties="exact")
    with pytest.raises(NotImplementedError, match="fit_regularized"):
        mod.fit_regularized(alpha=0.0)


@pytest.mark.parametrize("name", list(exact_results.results))
def test_exact_martingale_residuals_sum(name):
    # With ties="exact" the cumulative hazard is the Breslow estimate, so the
    # martingale residuals of a stratum add up to 0, also away from the fit.
    case = exact_results.results[name]
    mod = _exact_model(case)
    strata = exact_results.data["g"] if case["strata"] else np.zeros(40)
    res = mod.fit(disp=0)
    for params in (res.params, np.zeros(2), res.params + [0.7, -0.4]):
        resid = mod._martingale_residuals(params)
        for g in np.unique(strata):
            assert_allclose(np.nansum(resid[strata == g]), 0, atol=1e-10)
    assert_allclose(res.martingale_residuals, mod._martingale_residuals(res.params))


def _label_data():
    # unsorted times, a shuffled index of strings, a stratum without events,
    # observations that leave before the first event and a missing value
    rng = np.random.default_rng(34958)
    n = 80
    index = pd.Index([f"r{i}" for i in rng.permutation(n)])
    data = pd.DataFrame(rng.normal(size=(n, 2)), index=index, columns=["x1", "x2"])
    data["time"] = rng.exponential(size=n)
    data["status"] = (rng.uniform(size=n) < 0.7).astype(float)
    data["strata"] = np.arange(n) % 4
    data.loc[data["strata"] == 3, "status"] = 0
    data.loc[index[[9, 50]], "time"] = 1e-6
    data.loc[index[[9, 50]], "status"] = 0
    data.loc[index[7], "x1"] = np.nan
    return data


def _fit_labels(data, ties):
    mod = PHReg(
        data["time"],
        data[["x1", "x2"]],
        status=data["status"],
        strata=data["strata"],
        ties=ties,
        missing="drop",
    )
    return mod.fit()


@pytest.mark.parametrize("ties", ["breslow", "efron"])
def test_results_labels(ties):
    data = _label_data()
    res = _fit_labels(data, ties)
    complete = data.dropna()
    res_np = PHReg(
        complete["time"].to_numpy(),
        complete[["x1", "x2"]].to_numpy(),
        status=complete["status"].to_numpy(),
        strata=complete["strata"].to_numpy(),
        ties=ties,
    ).fit()
    assert type(res_np) is PHRegResults
    names = pd.Index(["x1", "x2"])

    for attr in ("params", "bse", "standard_errors", "tvalues", "pvalues"):
        value, value_np = getattr(res, attr), getattr(res_np, attr)
        assert type(value_np) is np.ndarray
        assert_series_equal(value, pd.Series(value_np, index=names))
    for value, value_np in (
        (res.cov_params(), res_np.cov_params()),
        (res.normalized_cov_params, res_np.normalized_cov_params),
    ):
        assert type(value_np) is np.ndarray
        assert_frame_equal(value, pd.DataFrame(value_np, names, names))
    assert_frame_equal(res.conf_int(), pd.DataFrame(res_np.conf_int(), names))

    value_np = res_np.martingale_residuals
    assert type(value_np) is np.ndarray
    assert_series_equal(
        res.martingale_residuals, pd.Series(value_np, index=complete.index)
    )
    for attr in ("score_residuals", "schoenfeld_residuals"):
        value_np = getattr(res_np, attr)
        assert type(value_np) is np.ndarray
        assert_frame_equal(
            getattr(res, attr), pd.DataFrame(value_np, complete.index, names)
        )
    # the unused observations are NaN at their own labels
    unused = complete.index[complete["strata"] == 3].union(data.index[[9, 50]])
    assert res.martingale_residuals[unused].isna().all()


@pytest.mark.parametrize("ties", ["breslow", "efron"])
def test_results_labels_row_order(ties):
    # each label has the values of its observation for any order of the rows
    data = _label_data()
    res = _fit_labels(data, ties)
    res_sorted = _fit_labels(data.sort_values("time"), ties)
    for attr in ("martingale_residuals", "score_residuals", "schoenfeld_residuals"):
        value = getattr(res, attr).sort_index()
        expected = getattr(res_sorted, attr).sort_index()
        assert_allclose(value, expected, rtol=1e-10, atol=1e-12)
        assert_index_equal(value.index, expected.index)


def test_results_labels_formula():
    data = _label_data()
    res = PHReg.from_formula(
        "time ~ x1 + x2", data, status="status", strata="strata"
    ).fit()
    expected = _fit_labels(data, "breslow")
    assert_series_equal(res.params, expected.params)
    assert_series_equal(res.martingale_residuals, expected.martingale_residuals)


@pytest.mark.parametrize("alpha", [0.001, 100])
def test_results_labels_refit(alpha):
    # the refit model is fit to arrays, its results are labelled too
    data = _label_data()
    model = _fit_labels(data, "breslow").model
    with warnings.catch_warnings():
        # without selected variables the refit does not iterate
        warnings.simplefilter("ignore", ConvergenceWarning)
        res = model.fit_regularized(alpha=alpha, refit=True)
    assert (res.params != 0).all() == (alpha < 1)
    names = pd.Index(["x1", "x2"])
    assert_index_equal(res.params.index, names)
    assert_index_equal(res.bse.index, names)
    assert_index_equal(res.martingale_residuals.index, data.dropna().index)


def test_results_labels_pickle():
    res = _fit_labels(_label_data(), "breslow")
    loaded = pickle.loads(pickle.dumps(res))
    assert_series_equal(loaded.params, res.params)
    # cache a residual, which remove_data drops
    assert res.martingale_residuals.notna().any()
    res.remove_data()
    loaded = pickle.loads(pickle.dumps(res))
    assert_series_equal(loaded.params, res.params)
    assert_series_equal(loaded.bse, res.bse)


def _use_t_data():
    rng = np.random.default_rng(20270102)
    exog = rng.standard_normal((30, 2))
    time = np.round(rng.exponential(size=30) / np.exp(exog @ [0.5, 0.0]), 1) + 0.1
    status = (rng.random(30) < 0.7).astype(np.float64)
    groups = np.repeat(np.arange(6), 5)
    return time, exog, status, groups


@pytest.mark.parametrize("use_t", [None, False, True])
@pytest.mark.parametrize("with_groups", [False, True])
def test_fit_use_t(use_t, with_groups):
    time, exog, status, groups = _use_t_data()
    groups = groups if with_groups else None
    default = PHReg(time, exog, status=status).fit(groups=groups)
    res = PHReg(time, exog, status=status).fit(groups=groups, use_t=use_t)

    assert res.use_t is bool(use_t)
    assert_allclose(res.params, default.params, rtol=1e-12)
    assert_allclose(res.bse, default.bse, rtol=1e-12)
    # 2 parameters, 30 observations or 6 groups
    df = (6 if with_groups else 30) - 2
    dist = stats.t(df) if use_t else stats.norm
    tvalues = res.params / res.bse
    pvalues = 2 * dist.sf(np.abs(tvalues))
    half_width = dist.ppf(0.975) * res.bse
    conf_int = np.column_stack([res.params - half_width, res.params + half_width])
    assert_allclose(res.pvalues, pvalues, rtol=1e-12)
    assert_allclose(res.conf_int(), conf_int, rtol=1e-12)
    tt = res.t_test(np.eye(2)[0])
    assert_allclose(tt.pvalue, pvalues[0], rtol=1e-12)
    assert_allclose(tt.conf_int()[0], conf_int[0], rtol=1e-12)
    wald = res.wald_test(np.eye(2), scalar=True)
    assert wald.distribution == ("F" if use_t else "chi2")
    if use_t:
        assert_equal(wald.df_denom, df)

    columns = res.summary().tables[1].columns
    labels = ["t", "P>|t|"] if use_t else ["z", "P>|z|"]
    assert list(columns[3:5]) == labels
    assert_allclose(res.summary().tables[1]["P>|t|" if use_t else "P>|z|"], pvalues)


def test_fit_use_t_pandas():
    time, exog, status, _ = _use_t_data()
    exog = pd.DataFrame(exog, columns=["x1", "x2"])
    res = PHReg(pd.Series(time), exog, status=status).fit(use_t=True)
    assert res.use_t
    pvalues = 2 * stats.t.sf(np.abs(res.tvalues), 28)
    assert_allclose(res.pvalues, pvalues, rtol=1e-12)
    assert list(res.pvalues.index) == ["x1", "x2"]


def test_fit_use_t_not_a_bool():
    time, exog, status, _ = _use_t_data()
    with pytest.warns(FutureWarning, match="use_t must be a bool or None") as rec:
        res = PHReg(time, exog, status=status).fit(use_t=1)
    assert len(rec) == 1
    assert rec[0].filename == __file__
    assert res.use_t
