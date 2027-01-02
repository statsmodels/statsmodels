"""
Tests for discrete models

Notes
-----
DECIMAL_3 is used because it seems that there is a loss of precision
in the Stata *.dta -> *.csv output, NOT the estimator for the Poisson
tests.
"""
from statsmodels.compat.pandas import assert_index_equal
from statsmodels.compat.python import PYTHON_IMPL_WASM

# pylint: disable-msg=E1101
from pathlib import Path
import pickle
import re
import warnings

import numpy as np
from numpy.testing import (
    assert_,
    assert_allclose,
    assert_almost_equal,
    assert_array_equal,
    assert_array_less,
    assert_equal,
)
import pandas as pd
import pytest
from scipy import stats
from scipy.stats import nbinom

from statsmodels import option_context
import statsmodels.api as sm
from statsmodels.discrete import discrete_model
from statsmodels.discrete.count_model import (
    ZeroInflatedGeneralizedPoisson,
    ZeroInflatedNegativeBinomialP,
    ZeroInflatedPoisson,
)
from statsmodels.discrete.discrete_margins import _iscount, _isdummy
from statsmodels.discrete.discrete_model import (
    CountModel,
    GeneralizedPoisson,
    L1CountResultsWrapper,
    L1PoissonResultsWrapper,
    Logit,
    MNLogit,
    NegativeBinomial,
    NegativeBinomialP,
    OrderedResults,
    Poisson,
    Probit,
)
from statsmodels.discrete.truncated_model import (
    HurdleCountModel,
    TruncatedLFGeneralizedPoisson,
    TruncatedLFNegativeBinomialP,
    TruncatedLFPoisson,
)
import statsmodels.formula.api as smf
from statsmodels.genmod.tests.results import results_poisson_large_exog as large_exog
from statsmodels.iolib.summary import Summary
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    HessianInversionWarning,
    MissingDataError,
    PerfectSeparationError,
    PerfectSeparationWarning,
    SpecificationWarning,
    ValueWarning,
)
from statsmodels.tools.testing import warns_or_none

from .results.results_discrete import Anes, DiscreteL1, RandHIE, Spector
from .results.results_r import load_results_r

QC_MATCH = "QC check did not pass|Could not trim params automatically"

try:
    import cvxopt  # noqa:F401

    has_cvxopt = True
except ImportError:
    has_cvxopt = False


DECIMAL_14 = 14
DECIMAL_9 = 9
DECIMAL_4 = 4
DECIMAL_3 = 3
DECIMAL_2 = 2
DECIMAL_1 = 1
DECIMAL_0 = 0


def load_anes96():
    data = sm.datasets.anes96.load()
    data.endog = np.asarray(data.endog)
    data.exog = np.asarray(data.exog)
    return data


def load_spector():
    data = sm.datasets.spector.load()
    data.endog = np.asarray(data.endog)
    data.exog = np.asarray(data.exog)
    return data


def load_randhie():
    data = sm.datasets.randhie.load()
    data.endog = np.asarray(data.endog)
    data.exog = np.asarray(data.exog, dtype=float)
    return data


def check_jac(self, res=None):
    # moved from CheckModelResults
    if res is None:
        res1 = self.res1
    else:
        res1 = res

    exog = res1.model.exog
    # basic cross check
    jacsum = res1.model.score_obs(res1.params).sum(0)
    score = res1.model.score(res1.params)
    assert_almost_equal(jacsum, score, DECIMAL_9)  # Poisson has low precision ?

    model = res1.model
    if isinstance(model, MNLogit) or (
        isinstance(model, NegativeBinomial) and model.loglike_method == "geometric"
    ):
        # skip the rest: no score_factor and hessian_factor, geometric has no
        # alpha
        return

    # check score_factor
    # TODO: change when score_obs uses score_factor for DRYing
    s1 = res1.model.score_obs(res1.params)
    sf = res1.model.score_factor(res1.params)
    if not isinstance(sf, tuple):
        s2 = sf[:, None] * exog
    else:
        sf0, sf1 = sf
        s2 = np.column_stack((sf0[:, None] * exog, sf1))

    # The score_obs of NegativeBinomial is the complex-step derivative of
    # loglikeobs, whose rounding error is absolute: 5e-15 for scores of 4e-6
    # with NumPy 2.5 and SciPy 1.18 on Linux
    atol = 1e-12 * np.abs(s1).max() if isinstance(model, NegativeBinomial) else 0
    assert_allclose(s2, s1, rtol=1e-10, atol=atol)

    # check hessian_factor
    h1 = res1.model.hessian(res1.params)
    hf = res1.model.hessian_factor(res1.params)
    if not isinstance(hf, tuple):
        h2 = (hf * exog.T).dot(exog)
    else:
        hf0, hf1, hf2 = hf
        h00 = (hf0 * exog.T).dot(exog)
        h10 = np.atleast_2d(hf1.T.dot(exog))
        h11 = np.atleast_2d(hf2.sum(0))
        h2 = np.vstack((np.column_stack((h00, h10.T)), np.column_stack((h10, h11))))

    assert_allclose(h2, h1, rtol=1e-10)


def check_distr(res):
    distr = res.get_distribution()
    distr1 = res.model.get_distribution(res.params)
    m = res.predict()
    m2 = distr.mean()
    assert_allclose(m, np.squeeze(m2), rtol=1e-10)
    m2 = distr1.mean()
    assert_allclose(m, np.squeeze(m2), rtol=1e-10)

    v = res.predict(which="var")
    v2 = distr.var()
    assert_allclose(v, np.squeeze(v2), rtol=1e-10)


class CheckModelMixin:
    # Assertions about the Model object, as opposed to the Results
    # Assumes that mixed-in class implements:
    #   res1

    def test_fit_regularized_invalid_method(self):
        # GH#5224 check we get ValueError when passing invalid "method" arg
        model = self.res1.model

        with pytest.raises(ValueError, match=r"method"):
            model.fit_regularized(method="foo")


class CheckModelResults(CheckModelMixin):
    """
    res2 should be the test results from RModelWrap
    or the results as defined in model_results_data
    """

    def test_params(self):
        assert_almost_equal(self.res1.params, self.res2.params, DECIMAL_4)

    def test_conf_int(self):
        assert_allclose(self.res1.conf_int(), self.res2.conf_int, rtol=8e-5)

    def test_zstat(self):
        assert_almost_equal(self.res1.tvalues, self.res2.z, DECIMAL_4)

    def test_pvalues(self):
        assert_almost_equal(self.res1.pvalues, self.res2.pvalues, DECIMAL_4)

    def test_llf(self):
        assert_almost_equal(self.res1.llf, self.res2.llf, DECIMAL_4)

    def test_llnull(self):
        assert_almost_equal(self.res1.llnull, self.res2.llnull, DECIMAL_4)

    def test_llr(self):
        assert_almost_equal(self.res1.llr, self.res2.llr, DECIMAL_3)

    def test_llr_pvalue(self):
        assert_almost_equal(self.res1.llr_pvalue, self.res2.llr_pvalue, DECIMAL_4)

    def test_normalized_cov_params(self):
        # basic cross check
        cov = np.linalg.inv(-self.res1.model.hessian(self.res1.params))
        assert_allclose(self.res1.normalized_cov_params, cov, rtol=1e-6)

    def test_bse(self):
        assert_almost_equal(self.res1.bse, self.res2.bse, DECIMAL_4)

    def test_dof(self):
        assert_equal(self.res1.df_model, self.res2.df_model)
        assert_equal(self.res1.df_resid, self.res2.df_resid)

    def test_aic(self):
        assert_almost_equal(self.res1.aic, self.res2.aic, DECIMAL_3)

    def test_bic(self):
        assert_almost_equal(self.res1.bic, self.res2.bic, DECIMAL_3)

    def test_predict(self):
        assert_almost_equal(
            self.res1.model.predict(self.res1.params), self.res2.phat, DECIMAL_4
        )

    def test_predict_xb(self):
        assert_almost_equal(
            self.res1.model.predict(self.res1.params, which="linear"),
            self.res2.yhat,
            DECIMAL_4,
        )

    def test_loglikeobs(self):
        # basic cross check
        llobssum = self.res1.model.loglikeobs(self.res1.params).sum()
        assert_almost_equal(llobssum, self.res1.llf, DECIMAL_14)

    def test_jac(self):
        check_jac(self)

    def test_summary_latex(self):
        # see #7747, last line of top table was dropped
        summ = self.res1.summary()
        ltx = summ.as_latex()
        n_lines = len(ltx.splitlines())
        if not isinstance(self.res1.model, MNLogit):
            # skip MNLogit which creates several params tables
            assert n_lines == 21 + np.size(self.res1.params)
        assert "Covariance Type:" in ltx

    def test_distr(self):
        check_distr(self.res1)


class CheckBinaryResults(CheckModelResults):
    def test_cov_params(self):
        assert_almost_equal(self.res1.cov_params(), self.res2.cov_params, DECIMAL_4)

    def test_pred_table(self):
        assert_array_equal(self.res1.pred_table(), self.res2.pred_table)

    def test_resid_dev(self):
        assert_almost_equal(self.res1.resid_dev, self.res2.resid_dev, DECIMAL_4)

    def test_resid_generalized(self):
        assert_almost_equal(
            self.res1.resid_generalized, self.res2.resid_generalized, DECIMAL_4
        )

    @pytest.mark.smoke
    def test_resid_response(self):
        assert isinstance(self.res1.resid_response, np.ndarray)


class CheckMargEff:
    """
    Test marginal effects (margeff) and its options
    """

    def test_nodummy_dydxoverall(self):
        me = self.res1.get_margeff()
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_dydx, DECIMAL_4)
        assert_almost_equal(me.margeff_se, self.res2.margeff_nodummy_dydx_se, DECIMAL_4)

        me_frame = me.summary_frame()
        eff = me_frame["dy/dx"].values
        assert_allclose(eff, me.margeff, rtol=1e-13)
        assert_equal(me_frame.shape, (me.margeff.size, 6))

    def test_nodummy_dydxmean(self):
        me = self.res1.get_margeff(at="mean")
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_dydxmean, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_nodummy_dydxmean_se, DECIMAL_4
        )

    def test_nodummy_dydxmedian(self):
        me = self.res1.get_margeff(at="median")
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_dydxmedian, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_nodummy_dydxmedian_se, DECIMAL_4
        )

    def test_nodummy_dydxzero(self):
        me = self.res1.get_margeff(at="zero")
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_dydxzero, DECIMAL_4)
        # the reference values have 3 significant digits
        assert_allclose(
            me.margeff_se, self.res2.margeff_nodummy_dydxzero_se, rtol=1e-2
        )

    def test_nodummy_dyexoverall(self):
        me = self.res1.get_margeff(method="dyex")
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_dyex, DECIMAL_4)
        assert_almost_equal(me.margeff_se, self.res2.margeff_nodummy_dyex_se, DECIMAL_4)

    def test_nodummy_dyexmean(self):
        me = self.res1.get_margeff(at="mean", method="dyex")
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_dyexmean, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_nodummy_dyexmean_se, DECIMAL_4
        )

    def test_nodummy_dyexmedian(self):
        me = self.res1.get_margeff(at="median", method="dyex")
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_dyexmedian, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_nodummy_dyexmedian_se, DECIMAL_4
        )

    def test_nodummy_dyexzero(self):
        me = self.res1.get_margeff(at="zero", method="dyex")
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_dyexzero, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_nodummy_dyexzero_se, DECIMAL_4
        )

    def test_nodummy_eydxoverall(self):
        me = self.res1.get_margeff(method="eydx")
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_eydx, DECIMAL_4)
        assert_almost_equal(me.margeff_se, self.res2.margeff_nodummy_eydx_se, DECIMAL_4)

    def test_nodummy_eydxmean(self):
        me = self.res1.get_margeff(at="mean", method="eydx")
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_eydxmean, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_nodummy_eydxmean_se, DECIMAL_4
        )

    def test_nodummy_eydxmedian(self):
        me = self.res1.get_margeff(at="median", method="eydx")
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_eydxmedian, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_nodummy_eydxmedian_se, DECIMAL_4
        )

    def test_nodummy_eydxzero(self):
        me = self.res1.get_margeff(at="zero", method="eydx")
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_eydxzero, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_nodummy_eydxzero_se, DECIMAL_4
        )

    def test_nodummy_eyexoverall(self):
        me = self.res1.get_margeff(method="eyex")
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_eyex, DECIMAL_4)
        assert_almost_equal(me.margeff_se, self.res2.margeff_nodummy_eyex_se, DECIMAL_4)

    def test_nodummy_eyexmean(self):
        me = self.res1.get_margeff(at="mean", method="eyex")
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_eyexmean, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_nodummy_eyexmean_se, DECIMAL_4
        )

    def test_nodummy_eyexmedian(self):
        me = self.res1.get_margeff(at="median", method="eyex")
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_eyexmedian, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_nodummy_eyexmedian_se, DECIMAL_4
        )

    def test_nodummy_eyexzero(self):
        me = self.res1.get_margeff(at="zero", method="eyex")
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_eyexzero, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_nodummy_eyexzero_se, DECIMAL_4
        )

    def test_dummy_dydxoverall(self):
        me = self.res1.get_margeff(dummy=True)
        assert_almost_equal(me.margeff, self.res2.margeff_dummy_dydx, DECIMAL_4)
        assert_almost_equal(me.margeff_se, self.res2.margeff_dummy_dydx_se, DECIMAL_4)

    def test_dummy_dydxmean(self):
        me = self.res1.get_margeff(at="mean", dummy=True)
        assert_almost_equal(me.margeff, self.res2.margeff_dummy_dydxmean, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_dummy_dydxmean_se, DECIMAL_4
        )

    def test_dummy_eydxoverall(self):
        me = self.res1.get_margeff(method="eydx", dummy=True)
        assert_almost_equal(me.margeff, self.res2.margeff_dummy_eydx, DECIMAL_4)
        assert_almost_equal(me.margeff_se, self.res2.margeff_dummy_eydx_se, DECIMAL_4)

    def test_dummy_eydxmean(self):
        me = self.res1.get_margeff(at="mean", method="eydx", dummy=True)
        assert_almost_equal(me.margeff, self.res2.margeff_dummy_eydxmean, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_dummy_eydxmean_se, DECIMAL_4
        )

    def test_count_dydxoverall(self):
        me = self.res1.get_margeff(count=True)
        assert_almost_equal(me.margeff, self.res2.margeff_count_dydx, DECIMAL_4)
        assert_almost_equal(me.margeff_se, self.res2.margeff_count_dydx_se, DECIMAL_4)

    def test_count_dydxmean(self):
        me = self.res1.get_margeff(count=True, at="mean")
        assert_almost_equal(me.margeff, self.res2.margeff_count_dydxmean, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_count_dydxmean_se, DECIMAL_4
        )

    def test_count_dummy_dydxoverall(self):
        me = self.res1.get_margeff(count=True, dummy=True)
        assert_almost_equal(
            me.margeff, self.res2.margeff_count_dummy_dydxoverall, DECIMAL_4
        )
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_count_dummy_dydxoverall_se, DECIMAL_4
        )

    def test_count_dummy_dydxmean(self):
        me = self.res1.get_margeff(count=True, dummy=True, at="mean")
        assert_almost_equal(
            me.margeff, self.res2.margeff_count_dummy_dydxmean, DECIMAL_4
        )
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_count_dummy_dydxmean_se, DECIMAL_4
        )


@pytest.mark.parametrize("model", [Logit, Probit])
def test_binary_model_offset_series(model):
    # A pandas offset was kept as a Series. The probabilities of the probit
    # model then were Series too and the Hessian raised a ValueError that
    # the index of the Series does not match the shape of the exog.
    endog, exog, offset = _binary_offset_data()
    expected = model(endog, exog, offset=offset).fit(disp=0)
    mod = model(endog, exog, offset=pd.Series(offset, index=np.arange(60) + 100))
    assert isinstance(mod.offset, np.ndarray)
    res = mod.fit(disp=0)
    assert_allclose(res.params, expected.params, rtol=1e-10)
    assert_allclose(res.bse, expected.bse, rtol=1e-10)
    assert_allclose(res.llf, expected.llf, rtol=1e-12)
    for which in ["mean", "linear", "var"]:
        assert isinstance(res.model.predict(res.params, which=which), np.ndarray)
        assert_allclose(
            res.predict(which=which), expected.predict(which=which), rtol=1e-10
        )
    # the offset of predict
    new_offset = pd.Series(offset[:5] + 0.5, index=list("abcde"))
    pred = res.model.predict(res.params, exog=exog[:5], offset=new_offset)
    assert isinstance(pred, np.ndarray)
    assert_allclose(
        pred,
        expected.model.predict(expected.params, exog=exog[:5], offset=new_offset.values),
        rtol=1e-10,
    )


class TestProbitNewton(CheckBinaryResults):

    @classmethod
    def setup_class(cls):
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=False)
        cls.res1 = Probit(data.endog, data.exog).fit(method="newton", disp=0)
        res2 = Spector.probit
        cls.res2 = res2

    def test_init_kwargs(self):
        endog = self.res1.model.endog
        exog = self.res1.model.exog
        z = np.ones(len(endog))
        with pytest.warns(ValueWarning, match="unknown kwargs"):
            # unsupported keyword
            Probit(endog, exog, weights=z)


class TestProbitBFGS(CheckBinaryResults):

    @classmethod
    def setup_class(cls):
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=False)
        cls.res1 = Probit(data.endog, data.exog).fit(method="bfgs", disp=0)
        res2 = Spector.probit
        cls.res2 = res2


class TestProbitNM(CheckBinaryResults):

    @classmethod
    def setup_class(cls):
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=False)
        res2 = Spector.probit
        cls.res2 = res2
        cls.res1 = Probit(data.endog, data.exog).fit(method="nm", disp=0, maxiter=500)


class TestProbitPowell(CheckBinaryResults):

    @classmethod
    def setup_class(cls):
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=False)
        res2 = Spector.probit
        cls.res2 = res2
        cls.res1 = Probit(data.endog, data.exog).fit(method="powell", disp=0, ftol=1e-8)


@pytest.mark.filterwarnings("ignore:StandardizeTransform is deprecated:FutureWarning")
class TestProbitCG(CheckBinaryResults):

    @classmethod
    def setup_class(cls):
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=False)
        res2 = Spector.probit
        cls.res2 = res2

        # fmin_cg fails to converge on some machines - reparameterize
        from statsmodels.tools.transform_model import StandardizeTransform

        transf = StandardizeTransform(data.exog)
        exog_st = transf(data.exog)
        res1_st = Probit(data.endog, exog_st).fit(
            method="cg", disp=0, maxiter=1000, gtol=1e-08
        )
        start_params = transf.transform_params(res1_st.params)
        assert_allclose(start_params, res2.params, rtol=1e-5, atol=1e-6)

        cls.res1 = Probit(data.endog, data.exog).fit(
            start_params=start_params, method="cg", maxiter=1000, gtol=1e-05, disp=0
        )

        assert_array_less(cls.res1.mle_retvals["fcalls"], 100)


class TestProbitNCG(CheckBinaryResults):

    @classmethod
    def setup_class(cls):
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=False)
        res2 = Spector.probit
        cls.res2 = res2
        cls.res1 = Probit(data.endog, data.exog).fit(
            method="ncg", disp=0, avextol=1e-8, warn_convergence=False
        )
        # converges close enough but warnflag is 2 for precision loss


class TestProbitBasinhopping(CheckBinaryResults):

    @classmethod
    def setup_class(cls):
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=False)
        res2 = Spector.probit
        cls.res2 = res2
        fit = Probit(data.endog, data.exog).fit
        cls.res1 = fit(
            method="basinhopping",
            disp=0,
            niter=5,
            minimizer={"method": "L-BFGS-B", "tol": 1e-8},
            seed=0,
        )


class TestProbitMinimizeDefault(CheckBinaryResults):

    @classmethod
    def setup_class(cls):
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=False)
        res2 = Spector.probit
        cls.res2 = res2
        fit = Probit(data.endog, data.exog).fit
        cls.res1 = fit(method="minimize", disp=0, niter=5, tol=1e-8)


class TestProbitMinimizeDogleg(CheckBinaryResults):

    @classmethod
    def setup_class(cls):
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=False)
        res2 = Spector.probit
        cls.res2 = res2
        fit = Probit(data.endog, data.exog).fit
        cls.res1 = fit(
            method="minimize", disp=0, niter=5, tol=1e-8, min_method="dogleg"
        )


class TestProbitMinimizeAdditionalOptions(CheckBinaryResults):

    @classmethod
    def setup_class(cls):
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=False)
        res2 = Spector.probit
        cls.res2 = res2
        cls.res1 = Probit(data.endog, data.exog).fit(
            method="minimize",
            disp=0,
            maxiter=500,
            min_method="Nelder-Mead",
            xatol=1e-4,
            fatol=1e-4,
        )


class CheckLikelihoodModelL1:
    """
    For testing results generated with L1 regularization
    """

    def test_params(self):
        assert_almost_equal(self.res1.params, self.res2.params, DECIMAL_4)

    def test_conf_int(self):
        assert_almost_equal(self.res1.conf_int(), self.res2.conf_int, DECIMAL_4)

    def test_bse(self):
        assert_almost_equal(self.res1.bse, self.res2.bse, DECIMAL_4)

    def test_nnz_params(self):
        assert_almost_equal(self.res1.nnz_params, self.res2.nnz_params, DECIMAL_4)

    def test_aic(self):
        assert_almost_equal(self.res1.aic, self.res2.aic, DECIMAL_3)

    def test_bic(self):
        assert_almost_equal(self.res1.bic, self.res2.bic, DECIMAL_3)


class TestProbitL1(CheckLikelihoodModelL1):

    @classmethod
    def setup_class(cls):
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=True)
        alpha = np.array([0.1, 0.2, 0.3, 10])  # / data.exog.shape[0]
        cls.res1 = Probit(data.endog, data.exog).fit_regularized(
            method="l1",
            alpha=alpha,
            disp=0,
            trim_mode="auto",
            auto_trim_tol=0.02,
            acc=1e-10,
            maxiter=1000,
        )
        res2 = DiscreteL1.probit
        cls.res2 = res2

    def test_cov_params(self):
        assert_almost_equal(self.res1.cov_params(), self.res2.cov_params, DECIMAL_4)


class TestMNLogitL1(CheckLikelihoodModelL1):

    @classmethod
    def setup_class(cls):
        anes_data = load_anes96()
        anes_exog = anes_data.exog
        anes_exog = sm.add_constant(anes_exog, prepend=False)
        mlogit_mod = sm.MNLogit(anes_data.endog, anes_exog)
        alpha = 10.0 * np.ones((mlogit_mod.J - 1, mlogit_mod.K))  # / anes_exog.shape[0]
        alpha[-1, :] = 0
        cls.res1 = mlogit_mod.fit_regularized(
            method="l1",
            alpha=alpha,
            trim_mode="auto",
            auto_trim_tol=0.02,
            acc=1e-10,
            disp=0,
        )
        res2 = DiscreteL1.mnlogit
        cls.res2 = res2


class TestLogitL1(CheckLikelihoodModelL1):

    @classmethod
    def setup_class(cls):
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=True)
        cls.alpha = 3 * np.array([0.0, 1.0, 1.0, 1.0])  # / data.exog.shape[0]
        cls.res1 = Logit(data.endog, data.exog).fit_regularized(
            method="l1",
            alpha=cls.alpha,
            disp=0,
            trim_mode="size",
            size_trim_tol=1e-5,
            acc=1e-10,
            maxiter=1000,
        )
        res2 = DiscreteL1.logit
        cls.res2 = res2

    def test_cov_params(self):
        assert_almost_equal(self.res1.cov_params(), self.res2.cov_params, DECIMAL_4)


@pytest.mark.skipif(
    not has_cvxopt, reason="Skipped test_cvxopt since cvxopt is not available"
)
class TestCVXOPT:

    @classmethod
    def setup_class(cls):
        if not has_cvxopt:
            pytest.skip("Skipped test_cvxopt since cvxopt is not available")
        cls.data = sm.datasets.spector.load()
        cls.data.endog = np.asarray(cls.data.endog)
        cls.data.exog = np.asarray(cls.data.exog)
        cls.data.exog = sm.add_constant(cls.data.exog, prepend=True)

    def test_cvxopt_versus_slsqp(self):
        # Compares results from cvxopt to the standard slsqp
        self.alpha = 3.0 * np.array([0, 1, 1, 1.0])  # / self.data.endog.shape[0]
        res_slsqp = Logit(self.data.endog, self.data.exog).fit_regularized(
            method="l1",
            alpha=self.alpha,
            disp=0,
            acc=1e-10,
            maxiter=1000,
            trim_mode="auto",
        )
        res_cvxopt = Logit(self.data.endog, self.data.exog).fit_regularized(
            method="l1_cvxopt_cp",
            alpha=self.alpha,
            disp=0,
            abstol=1e-10,
            trim_mode="auto",
            auto_trim_tol=0.01,
            maxiter=1000,
        )
        # the constant is not penalized, cvxopt reported no convergence
        assert res_cvxopt.mle_retvals["converged"]
        assert_almost_equal(res_slsqp.params, res_cvxopt.params, DECIMAL_4)


@pytest.mark.skipif(not has_cvxopt, reason="cvxopt is not available")
@pytest.mark.parametrize("model", [NegativeBinomial, GeneralizedPoisson])
def test_cvxopt_scalar_alpha_unpenalized_extra_param(model):
    # A scalar alpha does not penalize the extra parameter of the model. The
    # zero penalty made cvxopt stop at maxiter and report no convergence
    data = load_randhie()
    endog = data.endog[:500]
    exog = sm.add_constant(data.exog[:500, :3], prepend=False)
    res_slsqp = model(endog, exog).fit_regularized(
        method="l1", alpha=5.0, disp=0, acc=1e-12, maxiter=1000
    )
    res_cvxopt = model(endog, exog).fit_regularized(
        method="l1_cvxopt_cp", alpha=5.0, disp=0, maxiter=200
    )
    assert res_cvxopt.mle_retvals["converged"]
    assert_allclose(res_cvxopt.params, res_slsqp.params, rtol=1e-4)


class TestSweepAlphaL1:

    @classmethod
    def setup_class(cls):
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=True)
        cls.model = Logit(data.endog, data.exog)
        cls.alphas = np.array(
            [[0.1, 0.1, 0.1, 0.1], [0.4, 0.4, 0.5, 0.5], [0.5, 0.5, 1, 1]]
        )  # / data.exog.shape[0]
        cls.res1 = DiscreteL1.sweep

    def test_sweep_alpha(self):
        for i in range(3):
            alpha = self.alphas[i, :]
            res2 = self.model.fit_regularized(
                method="l1",
                alpha=alpha,
                disp=0,
                acc=1e-10,
                trim_mode="off",
                maxiter=1000,
            )
            assert_almost_equal(res2.params, self.res1.params[i], DECIMAL_4)


class CheckL1Compatability:
    """
    Tests compatability between l1 and unregularized by setting alpha such
    that certain parameters should be effectively unregularized, and others
    should be ignored by the model.
    """

    def test_params(self):
        m = self.m
        assert_almost_equal(
            self.res_unreg.params[:m], self.res_reg.params[:m], DECIMAL_4
        )
        # The last entry should be close to zero
        # handle extra parameter of NegativeBinomial
        kvars = self.res_reg.model.exog.shape[1]
        assert_almost_equal(0, self.res_reg.params[m:kvars], DECIMAL_4)

    def test_cov_params(self):
        m = self.m
        # The restricted cov_params should be equal
        assert_almost_equal(
            self.res_unreg.cov_params()[:m, :m],
            self.res_reg.cov_params()[:m, :m],
            DECIMAL_1,
        )

    def test_df(self):
        assert_equal(self.res_unreg.df_model, self.res_reg.df_model)
        assert_equal(self.res_unreg.df_resid, self.res_reg.df_resid)

    def test_t_test(self):
        m = self.m
        kvars = self.kvars
        # handle extra parameter of NegativeBinomial
        extra = getattr(self, "k_extra", 0)
        t_unreg = self.res_unreg.t_test(np.eye(len(self.res_unreg.params)))
        t_reg = self.res_reg.t_test(np.eye(kvars + extra))
        assert_almost_equal(t_unreg.effect[:m], t_reg.effect[:m], DECIMAL_3)
        assert_almost_equal(t_unreg.sd[:m], t_reg.sd[:m], DECIMAL_3)
        assert_almost_equal(np.nan, t_reg.sd[m])
        assert_allclose(t_unreg.tvalue[:m], t_reg.tvalue[:m], atol=3e-3)
        assert_almost_equal(np.nan, t_reg.tvalue[m])

    def test_f_test(self):
        m = self.m
        kvars = self.kvars
        # handle extra parameter of NegativeBinomial
        extra = getattr(self, "k_extra", 0)
        f_unreg = self.res_unreg.f_test(np.eye(len(self.res_unreg.params))[:m])
        f_reg = self.res_reg.f_test(np.eye(kvars + extra)[:m])
        assert_allclose(f_unreg.fvalue, f_reg.fvalue, rtol=3e-5, atol=1e-3)
        assert_almost_equal(f_unreg.pvalue, f_reg.pvalue, DECIMAL_3)

    def test_bad_r_matrix(self):
        kvars = self.kvars
        with pytest.raises(ValueError):
            self.res_reg.f_test(np.eye(kvars))


class TestPoissonL1Compatability(CheckL1Compatability):

    @classmethod
    def setup_class(cls):
        cls.kvars = 10  # Number of variables
        cls.m = 7  # Number of unregularized parameters
        rand_data = load_randhie()
        rand_exog = rand_data.exog.view(float).reshape(len(rand_data.exog), -1)
        rand_exog = sm.add_constant(rand_exog, prepend=True)
        # Drop some columns and do an unregularized fit
        exog_no_PSI = rand_exog[:, : cls.m]
        mod_unreg = sm.Poisson(rand_data.endog, exog_no_PSI)
        cls.res_unreg = mod_unreg.fit(method="newton", disp=False)
        # Do a regularized fit with alpha, effectively dropping the last column
        alpha = 10 * len(rand_data.endog) * np.ones(cls.kvars)
        alpha[: cls.m] = 0
        # the solver can evaluate exp of large linear predictors
        with warns_or_none(RuntimeWarning, match="overflow encountered"):
            cls.res_reg = sm.Poisson(rand_data.endog, rand_exog).fit_regularized(
                method="l1",
                alpha=alpha,
                disp=False,
                acc=1e-10,
                maxiter=2000,
                trim_mode="auto",
            )


class TestNegativeBinomialL1Compatability(CheckL1Compatability):

    @classmethod
    def setup_class(cls):
        cls.kvars = 10  # Number of variables
        cls.m = 7  # Number of unregularized parameters
        rand_data = load_randhie()
        rand_exog = rand_data.exog.view(float).reshape(len(rand_data.exog), -1)
        rand_exog_st = (rand_exog - rand_exog.mean(0)) / rand_exog.std(0)
        rand_exog = sm.add_constant(rand_exog_st, prepend=True)
        # Drop some columns and do an unregularized fit
        exog_no_PSI = rand_exog[:, : cls.m]
        mod_unreg = sm.NegativeBinomial(rand_data.endog, exog_no_PSI)
        cls.res_unreg = mod_unreg.fit(method="newton", disp=False)
        # Do a regularized fit with alpha, effectively dropping the last column
        alpha = 10 * len(rand_data.endog) * np.ones(cls.kvars + 1)
        alpha[: cls.m] = 0
        alpha[-1] = 0  # do not penalize alpha

        mod_reg = sm.NegativeBinomial(rand_data.endog, rand_exog)
        cls.res_reg = mod_reg.fit_regularized(
            method="l1",
            alpha=alpha,
            disp=False,
            acc=1e-10,
            maxiter=2000,
            trim_mode="auto",
        )
        cls.k_extra = 1  # 1 extra parameter in nb2


class TestNegativeBinomialGeoL1Compatability(CheckL1Compatability):

    @classmethod
    def setup_class(cls):
        cls.kvars = 10  # Number of variables
        cls.m = 7  # Number of unregularized parameters
        rand_data = load_randhie()
        rand_exog = rand_data.exog.view(float).reshape(len(rand_data.exog), -1)
        rand_exog = sm.add_constant(rand_exog, prepend=True)
        # Drop some columns and do an unregularized fit
        exog_no_PSI = rand_exog[:, : cls.m]
        mod_unreg = sm.NegativeBinomial(
            rand_data.endog, exog_no_PSI, loglike_method="geometric"
        )
        cls.res_unreg = mod_unreg.fit(method="newton", disp=False)
        # Do a regularized fit with alpha, effectively dropping the last columns
        alpha = 10 * len(rand_data.endog) * np.ones(cls.kvars)
        alpha[: cls.m] = 0
        mod_reg = sm.NegativeBinomial(
            rand_data.endog, rand_exog, loglike_method="geometric"
        )
        cls.res_reg = mod_reg.fit_regularized(
            method="l1",
            alpha=alpha,
            disp=False,
            acc=1e-10,
            maxiter=2000,
            trim_mode="auto",
        )

        assert_equal(mod_reg.loglike_method, "geometric")


class TestLogitL1Compatability(CheckL1Compatability):

    @classmethod
    def setup_class(cls):
        cls.kvars = 4  # Number of variables
        cls.m = 3  # Number of unregularized parameters
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=True)
        # Do a regularized fit with alpha, effectively dropping the last column
        alpha = np.array([0, 0, 0, 10])
        cls.res_reg = Logit(data.endog, data.exog).fit_regularized(
            method="l1", alpha=alpha, disp=0, acc=1e-15, maxiter=2000, trim_mode="auto"
        )
        # Actually drop the last columnand do an unregularized fit
        exog_no_PSI = data.exog[:, : cls.m]
        # tol is at the level of rounding errors, which can keep the Newton
        # steps above it, as on Pyodide
        with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optimization"):
            cls.res_unreg = Logit(data.endog, exog_no_PSI).fit(disp=0, tol=1e-15)


class TestMNLogitL1Compatability(CheckL1Compatability):

    @classmethod
    def setup_class(cls):
        cls.kvars = 4  # Number of variables
        cls.m = 3  # Number of unregularized parameters
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=True)
        alpha = np.array([0, 0, 0, 10])
        cls.res_reg = MNLogit(data.endog, data.exog).fit_regularized(
            method="l1", alpha=alpha, disp=0, acc=1e-15, maxiter=2000, trim_mode="auto"
        )
        # Actually drop the last columnand do an unregularized fit
        exog_no_PSI = data.exog[:, : cls.m]
        # gtol=1e-15 is below what bfgs can reach
        with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"):
            cls.res_unreg = MNLogit(data.endog, exog_no_PSI).fit(
                disp=0, gtol=1e-15, method="bfgs", maxiter=1000
            )

    def test_t_test(self):
        m = self.m
        kvars = self.kvars
        t_unreg = self.res_unreg.t_test(np.eye(m))
        t_reg = self.res_reg.t_test(np.eye(kvars))
        assert_almost_equal(t_unreg.effect, t_reg.effect[:m], DECIMAL_3)
        assert_almost_equal(t_unreg.sd, t_reg.sd[:m], DECIMAL_3)
        assert_almost_equal(np.nan, t_reg.sd[m])
        assert_almost_equal(t_unreg.tvalue, t_reg.tvalue[:m], DECIMAL_3)


class TestProbitL1Compatability(CheckL1Compatability):

    @classmethod
    def setup_class(cls):
        cls.kvars = 4  # Number of variables
        cls.m = 3  # Number of unregularized parameters
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=True)
        alpha = np.array([0, 0, 0, 10])
        cls.res_reg = Probit(data.endog, data.exog).fit_regularized(
            method="l1", alpha=alpha, disp=0, acc=1e-15, maxiter=2000, trim_mode="auto"
        )
        # Actually drop the last columnand do an unregularized fit
        exog_no_PSI = data.exog[:, : cls.m]
        # tol=1e-15 is below what newton reaches in some environments: the
        # steps stall at rounding level and it does not converge in 35
        # iterations. With tol=1e-12 it converges in 6 to the same estimates.
        cls.res_unreg = Probit(data.endog, exog_no_PSI).fit(disp=0, tol=1e-12)


class CompareL1:
    """
    For checking results for l1 regularization.
    Assumes self.res1 and self.res2 are two legitimate models to be compared.
    """

    def test_basic_results(self):
        assert_almost_equal(self.res1.params, self.res2.params, DECIMAL_4)
        assert_almost_equal(self.res1.cov_params(), self.res2.cov_params(), DECIMAL_4)
        assert_almost_equal(self.res1.conf_int(), self.res2.conf_int(), DECIMAL_4)
        assert_almost_equal(self.res1.pvalues, self.res2.pvalues, DECIMAL_4)
        assert_almost_equal(self.res1.pred_table(), self.res2.pred_table(), DECIMAL_4)
        assert_almost_equal(self.res1.bse, self.res2.bse, DECIMAL_4)
        assert_almost_equal(self.res1.llf, self.res2.llf, DECIMAL_4)
        assert_almost_equal(self.res1.aic, self.res2.aic, DECIMAL_4)
        assert_almost_equal(self.res1.bic, self.res2.bic, DECIMAL_4)
        assert_almost_equal(self.res1.pvalues, self.res2.pvalues, DECIMAL_4)

        assert_(self.res1.mle_retvals["converged"] is True)


class CompareL11D(CompareL1):
    """
    Check t and f tests.  This only works for 1-d results
    """

    def test_tests(self):
        restrictmat = np.eye(len(self.res1.params.ravel()))
        assert_almost_equal(
            self.res1.t_test(restrictmat).pvalue,
            self.res2.t_test(restrictmat).pvalue,
            DECIMAL_4,
        )
        assert_almost_equal(
            self.res1.f_test(restrictmat).pvalue,
            self.res2.f_test(restrictmat).pvalue,
            DECIMAL_4,
        )


class TestL1AlphaZeroLogit(CompareL11D):
    # Compares l1 model with alpha = 0 to the unregularized model.

    @classmethod
    def setup_class(cls):
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=True)
        cls.res1 = Logit(data.endog, data.exog).fit_regularized(
            method="l1",
            alpha=0,
            disp=0,
            acc=1e-15,
            maxiter=1000,
            trim_mode="auto",
            auto_trim_tol=0.01,
        )
        cls.res2 = Logit(data.endog, data.exog).fit(disp=0, tol=1e-15)

    def test_converged(self):
        # maxiter=1 forces the non-convergence
        with pytest.warns(ConvergenceWarning, match="Maximum Likelihood optim"):
            res = self.res1.model.fit_regularized(
                method="l1",
                alpha=0,
                disp=0,
                acc=1e-15,
                maxiter=1,
                trim_mode="auto",
                auto_trim_tol=0.01,
            )

        # see #2857
        assert_(res.mle_retvals["converged"] is False)


class TestL1AlphaZeroProbit(CompareL11D):
    # Compares l1 model with alpha = 0 to the unregularized model.

    @classmethod
    def setup_class(cls):
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=True)
        cls.res1 = Probit(data.endog, data.exog).fit_regularized(
            method="l1",
            alpha=0,
            disp=0,
            acc=1e-15,
            maxiter=1000,
            trim_mode="auto",
            auto_trim_tol=0.01,
        )
        cls.res2 = Probit(data.endog, data.exog).fit(disp=0, tol=1e-15)


class TestL1AlphaZeroMNLogit(CompareL1):

    @classmethod
    def setup_class(cls):
        data = load_anes96()
        data.exog = sm.add_constant(data.exog, prepend=False)
        cls.res1 = MNLogit(data.endog, data.exog).fit_regularized(
            method="l1",
            alpha=0,
            disp=0,
            acc=1e-15,
            maxiter=1000,
            trim_mode="auto",
            auto_trim_tol=0.01,
        )
        # gtol=1e-15 is below what bfgs can reach
        with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"):
            cls.res2 = MNLogit(data.endog, data.exog).fit(
                disp=0, gtol=1e-15, method="bfgs", maxiter=1000
            )


class TestLogitNewton(CheckBinaryResults, CheckMargEff):

    @classmethod
    def setup_class(cls):
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=False)
        cls.res1 = Logit(data.endog, data.exog).fit(method="newton", disp=0)
        res2 = Spector.logit
        cls.res2 = res2

    def test_resid_pearson(self):
        assert_almost_equal(self.res1.resid_pearson, self.res2.resid_pearson, 5)

    def test_nodummy_exog1(self):
        me = self.res1.get_margeff(atexog={0: 2.0, 2: 1.0})
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_atexog1, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_nodummy_atexog1_se, DECIMAL_4
        )

    def test_nodummy_exog2(self):
        me = self.res1.get_margeff(atexog={1: 21.0, 2: 0}, at="mean")
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_atexog2, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_nodummy_atexog2_se, DECIMAL_4
        )

    def test_dummy_exog1(self):
        me = self.res1.get_margeff(atexog={0: 2.0, 2: 1.0}, dummy=True)
        assert_almost_equal(me.margeff, self.res2.margeff_dummy_atexog1, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_dummy_atexog1_se, DECIMAL_4
        )

    def test_dummy_exog2(self):
        me = self.res1.get_margeff(atexog={1: 21.0, 2: 0}, at="mean", dummy=True)
        assert_almost_equal(me.margeff, self.res2.margeff_dummy_atexog2, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_dummy_atexog2_se, DECIMAL_4
        )

    def test_diagnostic(self):
        # Hosmer-Lemeshow
        # Stata 14: `estat gof, group(5) table`
        n_groups = 5
        chi2 = 1.630883318257913
        pvalue = 0.6524
        df = 3

        import statsmodels.stats.diagnostic_gen as dia

        fitted = self.res1.predict()
        en = self.res1.model.endog
        counts = np.column_stack((en, 1 - en))
        expected = np.column_stack((fitted, 1 - fitted))
        # replicate splits in Stata estat gof
        group_sizes = [7, 6, 7, 6, 6]
        indices = np.cumsum(group_sizes)[:-1]
        res = dia.test_chisquare_binning(
            counts, expected, sort_var=fitted, bins=indices, df=None
        )
        assert_allclose(res.statistic, chi2, rtol=1e-11)
        assert_equal(res.df, df)
        assert_allclose(res.pvalue, pvalue, atol=6e-5)
        assert_equal(res.freqs.shape, (n_groups, 2))
        assert_equal(res.freqs.sum(1), group_sizes)


class TestLogitNewtonPrepend(CheckMargEff):
    # same as previous version but adjusted for add_constant prepend=True
    # bug #3695

    @classmethod
    def setup_class(cls):
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=True)
        cls.res1 = Logit(data.endog, data.exog).fit(method="newton", disp=0)
        res2 = Spector.logit
        cls.res2 = res2
        cls.slice = np.roll(np.arange(len(cls.res1.params)), 1)  # .astype(int)

    def test_resid_pearson(self):
        assert_almost_equal(self.res1.resid_pearson, self.res2.resid_pearson, 5)

    def test_nodummy_exog1(self):
        me = self.res1.get_margeff(atexog={1: 2.0, 3: 1.0})
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_atexog1, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_nodummy_atexog1_se, DECIMAL_4
        )

    def test_nodummy_exog2(self):
        me = self.res1.get_margeff(atexog={2: 21.0, 3: 0}, at="mean")
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_atexog2, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_nodummy_atexog2_se, DECIMAL_4
        )

    def test_dummy_exog1(self):
        me = self.res1.get_margeff(atexog={1: 2.0, 3: 1.0}, dummy=True)
        assert_almost_equal(me.margeff, self.res2.margeff_dummy_atexog1, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_dummy_atexog1_se, DECIMAL_4
        )

    def test_dummy_exog2(self):
        me = self.res1.get_margeff(atexog={2: 21.0, 3: 0}, at="mean", dummy=True)
        assert_almost_equal(me.margeff, self.res2.margeff_dummy_atexog2, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_dummy_atexog2_se, DECIMAL_4
        )


class TestLogitBFGS(CheckBinaryResults, CheckMargEff):

    @classmethod
    def setup_class(cls):
        data = load_spector()
        data.exog = sm.add_constant(data.exog, prepend=False)
        res2 = Spector.logit
        cls.res2 = res2
        cls.res1 = Logit(data.endog, data.exog).fit(method="bfgs", disp=0)


class TestPoissonNewton(CheckModelResults):

    @classmethod
    def setup_class(cls):
        data = load_randhie()
        exog = sm.add_constant(data.exog, prepend=False)
        cls.res1 = Poisson(data.endog, exog).fit(method="newton", disp=0)
        res2 = RandHIE.poisson
        cls.res2 = res2

    def test_margeff_overall(self):
        me = self.res1.get_margeff()
        assert_almost_equal(me.margeff, self.res2.margeff_nodummy_overall, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_nodummy_overall_se, DECIMAL_4
        )

    def test_margeff_dummy_overall(self):
        me = self.res1.get_margeff(dummy=True)
        assert_almost_equal(me.margeff, self.res2.margeff_dummy_overall, DECIMAL_4)
        assert_almost_equal(
            me.margeff_se, self.res2.margeff_dummy_overall_se, DECIMAL_4
        )

    def test_resid(self):
        assert_almost_equal(self.res1.resid, self.res2.resid, 2)

    def test_predict_prob(self):
        cur_dir = Path(__file__).resolve().parent
        path = Path(cur_dir).joinpath("results", "predict_prob_poisson.csv")
        probs_res = np.loadtxt(path, delimiter=",")

        # just check the first 100 obs. vs R to save memory
        probs = self.res1.predict_prob()[:100]
        assert_almost_equal(probs, probs_res, 8)


class CheckNegBinMixin:
    # Test methods shared by TestNegativeBinomialXYZ classes

    def test_pvalues(self):
        # R does not report a p-value for the dispersion parameter of NB2
        k = len(self.res2.pvalues)
        assert_almost_equal(self.res1.pvalues[:k], self.res2.pvalues, DECIMAL_2)


class TestNegativeBinomialNB2Newton(CheckNegBinMixin, CheckModelResults):

    @classmethod
    def setup_class(cls):
        data = load_randhie()
        exog = sm.add_constant(data.exog, prepend=False)
        cls.res1 = NegativeBinomial(data.endog, exog, "nb2").fit(
            method="newton", disp=0
        )
        res2 = RandHIE.negativebinomial_nb2_bfgs
        cls.res2 = res2

    # NOTE: The bse is much closer precitions to stata
    def test_bse(self):
        assert_almost_equal(self.res1.bse, self.res2.bse, DECIMAL_3)

    def test_params(self):
        assert_almost_equal(self.res1.params, self.res2.params, DECIMAL_4)

    def test_alpha(self):
        assert isinstance(self.res1.bse, np.ndarray)  # attaches alpha_std_err
        assert_almost_equal(self.res1.lnalpha, self.res2.lnalpha, DECIMAL_4)
        assert_almost_equal(
            self.res1.lnalpha_std_err, self.res2.lnalpha_std_err, DECIMAL_4
        )

    def test_conf_int(self):
        assert_almost_equal(self.res1.conf_int(), self.res2.conf_int, DECIMAL_3)

    def test_zstat(self):
        # R uses the expected information matrix
        assert_allclose(self.res1.tvalues[:-1], self.res2.z, rtol=0.03)

    def test_fittedvalues(self):
        assert_almost_equal(
            self.res1.fittedvalues[:10], self.res2.fittedvalues[:10], DECIMAL_3
        )

    def test_predict(self):
        assert_almost_equal(
            self.res1.predict()[:10], np.exp(self.res2.fittedvalues[:10]), DECIMAL_3
        )

    def test_predict_xb(self):
        assert_almost_equal(
            self.res1.predict(which="linear")[:10],
            self.res2.fittedvalues[:10],
            DECIMAL_3,
        )


class TestNegativeBinomialNB1Newton(CheckNegBinMixin, CheckModelResults):

    @classmethod
    def setup_class(cls):
        data = load_randhie()
        exog = sm.add_constant(data.exog, prepend=False)
        model = NegativeBinomial(data.endog, exog, "nb1")
        cls.res1 = model.fit(method="newton", maxiter=100, disp=0)
        res2 = RandHIE.negativebinomial_nb1_bfgs
        cls.res2 = res2

    def test_zstat(self):
        assert_almost_equal(self.res1.tvalues, self.res2.z, DECIMAL_1)

    def test_lnalpha(self):
        assert isinstance(self.res1.bse, np.ndarray)  # attaches alpha_std_err
        assert_almost_equal(self.res1.lnalpha, self.res2.lnalpha, 3)
        assert_almost_equal(
            self.res1.lnalpha_std_err, self.res2.lnalpha_std_err, DECIMAL_4
        )

    def test_params(self):
        assert_almost_equal(self.res1.params, self.res2.params, DECIMAL_4)

    def test_conf_int(self):
        # the bse for alpha is not high precision from the hessian
        # approximation
        assert_almost_equal(self.res1.conf_int(), self.res2.conf_int, DECIMAL_2)

    def test_predict(self):
        assert_almost_equal(
            self.res1.predict()[:10], np.exp(self.res2.fittedvalues[:10]), DECIMAL_3
        )

    def test_predict_xb(self):
        assert_almost_equal(
            self.res1.predict(which="linear")[:10],
            self.res2.fittedvalues[:10],
            DECIMAL_3,
        )


class TestNegativeBinomialNB2BFGS(CheckNegBinMixin, CheckModelResults):

    @classmethod
    def setup_class(cls):
        data = load_randhie()
        exog = sm.add_constant(data.exog, prepend=False)
        cls.res1 = NegativeBinomial(data.endog, exog, "nb2").fit(
            method="bfgs", disp=0, maxiter=1000
        )
        res2 = RandHIE.negativebinomial_nb2_bfgs
        cls.res2 = res2

    # NOTE: The bse is much closer precitions to stata
    def test_bse(self):
        assert_almost_equal(self.res1.bse, self.res2.bse, DECIMAL_3)

    def test_params(self):
        assert_almost_equal(self.res1.params, self.res2.params, DECIMAL_4)

    def test_alpha(self):
        assert isinstance(self.res1.bse, np.ndarray)  # attaches alpha_std_err
        assert_almost_equal(self.res1.lnalpha, self.res2.lnalpha, DECIMAL_4)
        assert_almost_equal(
            self.res1.lnalpha_std_err, self.res2.lnalpha_std_err, DECIMAL_4
        )

    def test_conf_int(self):
        assert_almost_equal(self.res1.conf_int(), self.res2.conf_int, DECIMAL_3)

    def test_zstat(self):
        # R uses the expected information matrix
        assert_allclose(self.res1.tvalues[:-1], self.res2.z, rtol=0.03)

    def test_fittedvalues(self):
        assert_almost_equal(
            self.res1.fittedvalues[:10], self.res2.fittedvalues[:10], DECIMAL_3
        )

    def test_predict(self):
        assert_almost_equal(
            self.res1.predict()[:10], np.exp(self.res2.fittedvalues[:10]), DECIMAL_3
        )

    def test_predict_xb(self):
        assert_almost_equal(
            self.res1.predict(which="linear")[:10],
            self.res2.fittedvalues[:10],
            DECIMAL_3,
        )


class TestNegativeBinomialNB1BFGS(CheckNegBinMixin, CheckModelResults):

    @classmethod
    def setup_class(cls):
        data = load_randhie()
        exog = sm.add_constant(data.exog, prepend=False)
        cls.res1 = NegativeBinomial(data.endog, exog, "nb1").fit(
            method="bfgs", maxiter=100, disp=0
        )
        res2 = RandHIE.negativebinomial_nb1_bfgs
        cls.res2 = res2

    def test_zstat(self):
        assert_almost_equal(self.res1.tvalues, self.res2.z, DECIMAL_1)

    def test_lnalpha(self):
        assert isinstance(self.res1.bse, np.ndarray)  # attaches alpha_std_err
        assert_almost_equal(self.res1.lnalpha, self.res2.lnalpha, 3)
        assert_almost_equal(
            self.res1.lnalpha_std_err, self.res2.lnalpha_std_err, DECIMAL_4
        )

    def test_params(self):
        assert_almost_equal(self.res1.params, self.res2.params, DECIMAL_4)

    def test_conf_int(self):
        # the bse for alpha is not high precision from the hessian
        # approximation
        assert_almost_equal(self.res1.conf_int(), self.res2.conf_int, DECIMAL_2)

    def test_predict(self):
        assert_almost_equal(
            self.res1.predict()[:10], np.exp(self.res2.fittedvalues[:10]), DECIMAL_3
        )

    def test_predict_xb(self):
        assert_almost_equal(
            self.res1.predict(which="linear")[:10],
            self.res2.fittedvalues[:10],
            DECIMAL_3,
        )


class TestNegativeBinomialGeometricBFGS(CheckNegBinMixin, CheckModelResults):
    # Cannot find another implementation of the geometric to cross-check results
    # we only test fitted values because geometric has fewer parameters
    # than nb1 and nb2
    # and we want to make sure that predict() np.dot(exog, params) works

    @classmethod
    def setup_class(cls):
        data = load_randhie()
        exog = sm.add_constant(data.exog, prepend=False)
        mod = NegativeBinomial(data.endog, exog, "geometric")
        cls.res1 = mod.fit(method="bfgs", disp=0)
        res2 = RandHIE.negativebinomial_geometric_bfgs
        cls.res2 = res2

    # the following are regression tests, could be inherited instead

    def test_aic(self):
        assert_almost_equal(self.res1.aic, self.res2.aic, DECIMAL_3)

    def test_bic(self):
        assert_almost_equal(self.res1.bic, self.res2.bic, DECIMAL_3)

    def test_conf_int(self):
        assert_almost_equal(self.res1.conf_int(), self.res2.conf_int, DECIMAL_3)

    def test_fittedvalues(self):
        assert_almost_equal(
            self.res1.fittedvalues[:10], self.res2.fittedvalues[:10], DECIMAL_3
        )

    def test_predict(self):
        assert_almost_equal(
            self.res1.predict()[:10], np.exp(self.res2.fittedvalues[:10]), DECIMAL_3
        )

    def test_params(self):
        assert_almost_equal(self.res1.params, self.res2.params, DECIMAL_3)

    def test_predict_xb(self):
        assert_almost_equal(
            self.res1.predict(which="linear")[:10],
            self.res2.fittedvalues[:10],
            DECIMAL_3,
        )

    def test_zstat(self):  # Low precision because Z vs. t
        assert_almost_equal(self.res1.tvalues, self.res2.z, DECIMAL_1)

    def test_llf(self):
        assert_almost_equal(self.res1.llf, self.res2.llf, DECIMAL_1)

    def test_llr(self):
        assert_almost_equal(self.res1.llr, self.res2.llr, DECIMAL_2)

    def test_bse(self):
        assert_almost_equal(self.res1.bse, self.res2.bse, DECIMAL_3)


class CheckMNLogitBaseZero(CheckModelResults):

    def test_margeff_overall(self):
        me = self.res1.get_margeff()
        assert_almost_equal(me.margeff, self.res2.margeff_dydx_overall, 6)
        assert_almost_equal(me.margeff_se, self.res2.margeff_dydx_overall_se, 6)
        me_frame = me.summary_frame()
        eff = me_frame["dy/dx"].values.reshape(me.margeff.shape, order="F")
        assert_allclose(eff, me.margeff, rtol=1e-13)
        assert_equal(me_frame.shape, (np.size(me.margeff), 6))

    def test_margeff_mean(self):
        me = self.res1.get_margeff(at="mean")
        assert_almost_equal(me.margeff, self.res2.margeff_dydx_mean, 7)
        assert_almost_equal(me.margeff_se, self.res2.margeff_dydx_mean_se, 7)

    def test_margeff_dummy(self):
        data = self.data
        vote = data.data["vote"]
        exog = np.column_stack((data.exog, vote))
        exog = sm.add_constant(exog, prepend=False)
        res = MNLogit(data.endog, exog).fit(method="newton", disp=0)
        me = res.get_margeff(dummy=True)
        assert_almost_equal(me.margeff, self.res2.margeff_dydx_dummy_overall, 6)
        assert_almost_equal(me.margeff_se, self.res2.margeff_dydx_dummy_overall_se, 6)
        me = res.get_margeff(dummy=True, method="eydx")
        assert_almost_equal(me.margeff, self.res2.margeff_eydx_dummy_overall, 5)
        assert_almost_equal(me.margeff_se, self.res2.margeff_eydx_dummy_overall_se, 6)

    def test_j(self):
        assert_equal(self.res1.model.J, self.res2.J)

    def test_k(self):
        assert_equal(self.res1.model.K, self.res2.K)

    def test_endog_names(self):
        assert_equal(
            self.res1._get_endog_name(None, None)[1],
            ["y=1", "y=2", "y=3", "y=4", "y=5", "y=6"],
        )

    def test_pred_table(self):
        # fitted results taken from gretl
        pred = [
            6,
            1,
            1,
            1,
            0,
            1,
            0,
            1,
            1,
            0,
            0,
            1,
            1,
            1,
            0,
            6,
            0,
            1,
            6,
            0,
            0,
            1,
            1,
            6,
            0,
            1,
            0,
            1,
            1,
            1,
            0,
            0,
            1,
            1,
            6,
            0,
            0,
            6,
            6,
            0,
            0,
            1,
            1,
            6,
            1,
            6,
            0,
            0,
            0,
            1,
            0,
            1,
            0,
            0,
            0,
            6,
            0,
            0,
            6,
            0,
            0,
            0,
            1,
            1,
            0,
            0,
            6,
            6,
            6,
            6,
            1,
            0,
            5,
            1,
            1,
            0,
            0,
            0,
            1,
            1,
            0,
            0,
            0,
            0,
            6,
            0,
            6,
            6,
            1,
            0,
            1,
            1,
            6,
            5,
            1,
            0,
            0,
            0,
            5,
            0,
            0,
            6,
            0,
            1,
            0,
            0,
            0,
            0,
            0,
            1,
            1,
            0,
            6,
            6,
            6,
            6,
            5,
            0,
            1,
            1,
            0,
            1,
            0,
            6,
            6,
            0,
            0,
            0,
            6,
            0,
            0,
            0,
            6,
            6,
            0,
            5,
            1,
            0,
            0,
            0,
            0,
            6,
            0,
            5,
            6,
            6,
            0,
            0,
            0,
            0,
            6,
            1,
            0,
            0,
            1,
            0,
            1,
            6,
            1,
            1,
            1,
            1,
            1,
            0,
            0,
            0,
            6,
            0,
            5,
            1,
            0,
            6,
            6,
            6,
            0,
            0,
            0,
            0,
            1,
            6,
            6,
            0,
            0,
            0,
            1,
            1,
            5,
            6,
            0,
            6,
            1,
            0,
            0,
            1,
            6,
            0,
            0,
            1,
            0,
            6,
            6,
            0,
            5,
            6,
            6,
            0,
            0,
            6,
            1,
            0,
            6,
            0,
            1,
            0,
            1,
            6,
            0,
            1,
            1,
            1,
            6,
            0,
            5,
            0,
            0,
            6,
            1,
            0,
            6,
            5,
            5,
            0,
            6,
            1,
            1,
            1,
            0,
            0,
            6,
            0,
            0,
            5,
            0,
            0,
            6,
            6,
            6,
            6,
            6,
            0,
            1,
            0,
            0,
            6,
            6,
            0,
            0,
            1,
            6,
            0,
            0,
            6,
            1,
            6,
            1,
            1,
            1,
            0,
            1,
            6,
            5,
            0,
            0,
            1,
            5,
            0,
            1,
            6,
            6,
            1,
            0,
            0,
            1,
            6,
            1,
            5,
            6,
            1,
            0,
            0,
            1,
            1,
            0,
            6,
            1,
            6,
            0,
            1,
            1,
            5,
            6,
            6,
            5,
            1,
            1,
            1,
            0,
            6,
            1,
            6,
            1,
            0,
            1,
            0,
            0,
            1,
            5,
            0,
            1,
            1,
            0,
            5,
            6,
            0,
            5,
            1,
            1,
            6,
            5,
            0,
            6,
            0,
            0,
            0,
            0,
            0,
            0,
            1,
            6,
            1,
            0,
            5,
            1,
            0,
            0,
            1,
            6,
            0,
            0,
            6,
            6,
            6,
            0,
            2,
            1,
            6,
            5,
            6,
            1,
            1,
            0,
            5,
            1,
            1,
            1,
            6,
            1,
            6,
            6,
            5,
            6,
            0,
            1,
            0,
            1,
            6,
            0,
            6,
            1,
            6,
            0,
            0,
            6,
            1,
            0,
            6,
            1,
            0,
            0,
            0,
            0,
            6,
            6,
            6,
            6,
            5,
            6,
            6,
            0,
            0,
            6,
            1,
            1,
            6,
            0,
            0,
            6,
            6,
            0,
            6,
            6,
            0,
            0,
            6,
            0,
            0,
            6,
            6,
            6,
            1,
            0,
            6,
            0,
            0,
            0,
            6,
            1,
            1,
            0,
            1,
            5,
            0,
            0,
            5,
            0,
            0,
            0,
            1,
            1,
            6,
            1,
            0,
            0,
            0,
            6,
            6,
            1,
            1,
            6,
            5,
            5,
            0,
            6,
            6,
            0,
            1,
            1,
            0,
            6,
            6,
            0,
            6,
            5,
            5,
            6,
            5,
            1,
            0,
            6,
            0,
            6,
            1,
            0,
            1,
            6,
            6,
            6,
            1,
            0,
            6,
            0,
            5,
            6,
            6,
            5,
            0,
            5,
            1,
            0,
            6,
            0,
            6,
            1,
            5,
            5,
            0,
            1,
            5,
            5,
            2,
            6,
            6,
            6,
            5,
            0,
            0,
            1,
            6,
            1,
            0,
            1,
            6,
            1,
            0,
            0,
            1,
            5,
            6,
            6,
            0,
            0,
            0,
            5,
            6,
            6,
            6,
            1,
            5,
            6,
            1,
            0,
            0,
            6,
            5,
            0,
            1,
            1,
            1,
            6,
            6,
            0,
            1,
            0,
            0,
            0,
            5,
            0,
            0,
            6,
            1,
            6,
            0,
            6,
            1,
            5,
            5,
            6,
            5,
            0,
            0,
            0,
            0,
            1,
            1,
            0,
            5,
            5,
            0,
            0,
            0,
            0,
            1,
            0,
            6,
            6,
            1,
            1,
            6,
            6,
            0,
            5,
            5,
            0,
            0,
            0,
            6,
            6,
            1,
            6,
            0,
            0,
            5,
            0,
            1,
            6,
            5,
            6,
            6,
            5,
            5,
            6,
            6,
            1,
            0,
            1,
            6,
            6,
            1,
            6,
            0,
            6,
            0,
            6,
            5,
            0,
            6,
            6,
            0,
            5,
            6,
            0,
            6,
            6,
            5,
            0,
            1,
            6,
            6,
            1,
            0,
            1,
            0,
            6,
            6,
            1,
            0,
            6,
            6,
            6,
            0,
            1,
            6,
            0,
            1,
            5,
            1,
            1,
            5,
            6,
            6,
            0,
            1,
            6,
            6,
            1,
            5,
            0,
            5,
            0,
            6,
            0,
            1,
            6,
            1,
            0,
            6,
            1,
            6,
            0,
            6,
            1,
            0,
            0,
            0,
            6,
            6,
            0,
            1,
            1,
            6,
            6,
            6,
            1,
            6,
            0,
            5,
            6,
            0,
            5,
            6,
            6,
            5,
            5,
            5,
            6,
            0,
            6,
            0,
            0,
            0,
            5,
            0,
            6,
            1,
            2,
            6,
            6,
            6,
            5,
            1,
            6,
            0,
            6,
            0,
            0,
            0,
            0,
            6,
            5,
            0,
            5,
            1,
            6,
            5,
            1,
            6,
            5,
            1,
            1,
            0,
            0,
            6,
            1,
            1,
            5,
            6,
            6,
            0,
            5,
            2,
            5,
            5,
            0,
            5,
            5,
            5,
            6,
            5,
            6,
            6,
            5,
            2,
            6,
            5,
            6,
            0,
            0,
            6,
            5,
            0,
            6,
            0,
            0,
            6,
            6,
            6,
            0,
            5,
            1,
            1,
            6,
            6,
            5,
            2,
            1,
            6,
            5,
            6,
            0,
            6,
            6,
            1,
            1,
            5,
            1,
            6,
            6,
            6,
            0,
            0,
            6,
            1,
            0,
            5,
            5,
            1,
            5,
            6,
            1,
            6,
            0,
            1,
            6,
            5,
            0,
            0,
            6,
            1,
            5,
            1,
            0,
            6,
            0,
            6,
            6,
            5,
            5,
            6,
            6,
            6,
            6,
            2,
            6,
            6,
            6,
            5,
            5,
            5,
            0,
            1,
            0,
            0,
            0,
            6,
            6,
            1,
            0,
            6,
            6,
            6,
            6,
            6,
            1,
            0,
            6,
            1,
            5,
            5,
            6,
            6,
            6,
            6,
            6,
            5,
            6,
            1,
            6,
            2,
            5,
            5,
            6,
            5,
            6,
            6,
            5,
            6,
            6,
            5,
            5,
            6,
            1,
            5,
            1,
            6,
            0,
            2,
            5,
            0,
            5,
            0,
            2,
            1,
            6,
            0,
            0,
            6,
            6,
            1,
            6,
            0,
            5,
            5,
            6,
            6,
            1,
            6,
            6,
            6,
            5,
            6,
            6,
            1,
            6,
            5,
            6,
            1,
            1,
            0,
            6,
            6,
            5,
            1,
            0,
            0,
            6,
            6,
            5,
            6,
            0,
            1,
            6,
            0,
            5,
            6,
            5,
            2,
            5,
            2,
            0,
            0,
            1,
            6,
            6,
            1,
            5,
            6,
            6,
            0,
            6,
            6,
            6,
            6,
            6,
            5,
        ]
        assert_array_equal(self.res1.predict().argmax(1), pred)

        # the rows should add up for pred table
        assert_array_equal(self.res1.pred_table().sum(0), np.bincount(pred))

        # note this is just a regression test, gretl does not have a prediction
        # table
        pred = [
            [126.0, 41.0, 2.0, 0.0, 0.0, 12.0, 19.0],
            [77.0, 73.0, 3.0, 0.0, 0.0, 15.0, 12.0],
            [37.0, 43.0, 2.0, 0.0, 0.0, 19.0, 7.0],
            [12.0, 9.0, 1.0, 0.0, 0.0, 9.0, 6.0],
            [19.0, 10.0, 2.0, 0.0, 0.0, 20.0, 43.0],
            [22.0, 25.0, 1.0, 0.0, 0.0, 31.0, 71.0],
            [9.0, 7.0, 1.0, 0.0, 0.0, 18.0, 140.0],
        ]
        assert_array_equal(self.res1.pred_table(), pred)

    def test_resid(self):
        assert_array_equal(self.res1.resid_misclassified, self.res2.resid)

    def test_distr(self):
        with pytest.raises(NotImplementedError):
            self.res1.get_distribution()


def _mnlogit_names_endog(kind):
    rng = np.random.default_rng(8995)
    # Every category is guaranteed to appear: three full repeats, then shuffle
    codes = rng.permutation(np.tile(np.arange(3), 8))
    if kind == "categorical":
        # Categories deliberately not in alphabetical order
        cats = ["train", "car", "bus"]
        return pd.Series(pd.Categorical.from_codes(codes, categories=cats))
    elif kind == "string":
        return np.array(["a", "b", "c"])[codes]
    return np.array([1, 2, 3])[codes]


@pytest.mark.parametrize(
    "kind, expected",
    [
        ("categorical", {0: "train", 1: "car", 2: "bus"}),
        ("string", {0: "a", 1: "b", 2: "c"}),
        # numeric endog gives the string representation of the categories
        ("numeric", {0: "1", 1: "2", 2: "3"}),
    ],
)
def test_mnlogit_names_attribute(kind, expected):
    # GH#8995: MNLogit documents a ``names`` dict mapping the column number
    # in ``wendog`` to the corresponding endogenous variable name.
    rng = np.random.default_rng(10486)
    endog = _mnlogit_names_endog(kind)
    exog = rng.standard_normal((endog.shape[0], 2))
    model = MNLogit(endog, exog)
    assert model.names == expected
    # names[j] labels column j of wendog
    labels = np.asarray(endog).astype(str)
    for j, name in model.names.items():
        assert_equal(model.wendog[:, j], (labels == name).astype(float))


@pytest.mark.parametrize(
    "kind, expected",
    [
        ("categorical", ["train", "car", "bus"]),
        ("string", ["a", "b", "c"]),
        ("numeric", [1, 2, 3]),
    ],
)
@pytest.mark.parametrize("which", ["mean", "linear", "var"])
def test_mnlogit_predict_columns(kind, expected, which):
    # GH 4804: the columns of the prediction are the endog categories
    rng = np.random.default_rng(4804)
    endog = _mnlogit_names_endog(kind)
    exog = pd.DataFrame(rng.standard_normal((endog.shape[0], 2)))
    res = MNLogit(endog, exog).fit(disp=0)
    pred = res.predict(exog.iloc[:5], which=which)
    assert pred.columns.tolist() == expected
    assert_index_equal(pred.index, exog.index[:5])
    expected_values = res.model.predict(
        np.asarray(res.params), np.asarray(exog.iloc[:5]), which=which
    )
    assert_allclose(pred, expected_values)


def test_mnlogit_predict_columns_formula():
    # GH 4804
    rng = np.random.default_rng(4804)
    df = pd.DataFrame({"y": np.tile([-1, 0, 1], 10), "x": rng.standard_normal(30)})
    res = smf.mnlogit("y ~ x", data=df).fit(disp=0)
    pred = res.predict(df.iloc[:5])
    assert pred.columns.tolist() == [-1, 0, 1]
    assert pred.columns.dtype.kind == "i"


@pytest.mark.parametrize("which", ["mean", "linear", "var"])
@pytest.mark.parametrize("kind", ["categorical", "string", "numeric"])
@option_context("future.pandas_predict", True)
def test_mnlogit_predict_in_sample_pandas(kind, which):
    # GH 4541: omitting exog preserves the training index and categories.
    endog = _mnlogit_names_endog(kind)
    exog = _mnlogit_predict_data(endog)
    index = pd.Index(np.arange(len(endog))[::-1] // 2, name="obs")
    exog.index = index
    if isinstance(endog, pd.Series):
        endog.index = index
    res = MNLogit(endog, exog).fit(disp=0)

    pred = res.predict(which=which)
    pd.testing.assert_frame_equal(pred, res.predict(exog, which=which))
    assert_index_equal(pred.index, index)
    expected_columns = {
        "categorical": ["train", "car", "bus"],
        "string": ["a", "b", "c"],
        "numeric": [1, 2, 3],
    }
    assert pred.columns.tolist() == expected_columns[kind]
    expected = res.model.predict(np.asarray(res.params), which=which)
    assert_allclose(pred, expected)


@pytest.mark.parametrize("pandas_endog", [False, True])
@pytest.mark.parametrize("pandas_exog", [False, True])
@option_context("future.pandas_predict", True)
def test_mnlogit_predict_in_sample_input_types(pandas_endog, pandas_exog):
    endog = _mnlogit_names_endog("numeric")
    exog = _mnlogit_predict_data(endog)
    index = pd.Index(np.arange(len(endog)) * 3 + 7, name="obs")
    exog.index = index
    if pandas_endog:
        endog = pd.Series(endog, index=index)
    model = MNLogit(endog, exog if pandas_exog else exog.to_numpy())
    res = model.fit(disp=0)

    pred = res.predict()
    expected = model.predict(np.asarray(res.params))
    if pandas_endog or pandas_exog:
        assert isinstance(pred, pd.DataFrame)
        assert_index_equal(pred.index, index)
        assert pred.columns.tolist() == [1, 2, 3]
    else:
        assert isinstance(pred, np.ndarray)
    assert_allclose(pred, expected)
    assert isinstance(res.predict(exog.to_numpy()), np.ndarray)


@pytest.mark.parametrize("which", ["mean", "linear", "var"])
@pytest.mark.parametrize("pandas_exog", [False, True])
@option_context("future.pandas_predict", True)
def test_mnlogit_predict_in_sample_pandas_missing(which, pandas_exog):
    # The NaN are only in exog, test_mnlogit_missing_endog has NaN in endog.
    endog = _mnlogit_names_endog("categorical")
    exog = _mnlogit_predict_data(endog)
    index = pd.Index(np.arange(len(endog))[::-1] // 2, name="obs")
    endog.index = exog.index = index
    exog.iloc[[3, 8], 0] = np.nan
    model_exog = exog if pandas_exog else exog.to_numpy()
    res = MNLogit(endog, model_exog, missing="drop").fit(disp=0)

    pred = res.predict(which=which)
    retained = exog.dropna()
    pd.testing.assert_frame_equal(pred, res.predict(retained, which=which))
    assert_index_equal(pred.index, retained.index)
    assert pred.columns.tolist() == ["train", "car", "bus"]
    expected = res.model.predict(
        np.asarray(res.params), retained.to_numpy(), which=which
    )
    assert_allclose(pred, expected)


@pytest.mark.parametrize("pandas_exog", [False, True])
def test_mnlogit_in_sample_pandas_missing_diagnostics(pandas_exog):
    endog = _mnlogit_names_endog("categorical")
    exog = _mnlogit_predict_data(endog)
    index = pd.Index(np.arange(len(endog))[::-1] // 2, name="obs")
    endog.index = exog.index = index
    exog.iloc[[3, 8], 0] = np.nan
    model_exog = exog if pandas_exog else exog.to_numpy()
    res = MNLogit(endog, model_exog, missing="drop").fit(disp=0)
    keep = exog.notna().all(axis=1).to_numpy()
    expected = MNLogit(endog.iloc[keep], exog.iloc[keep].to_numpy()).fit(disp=0)

    for name in ("resid_response", "resid_pearson", "resid_misclassified"):
        actual = getattr(res._results, name)
        assert isinstance(actual, np.ndarray)
        assert_allclose(actual, getattr(expected._results, name))
    assert_array_equal(res.pred_table(), expected.pred_table())


def _mnlogit_missing_endog_data():
    rng = np.random.default_rng(12267)
    nobs = 80
    exog = np.column_stack([np.ones(nobs), rng.standard_normal(nobs)])
    endog = rng.integers(0, 3, nobs).astype(float)
    endog[[3, 8]] = np.nan
    return endog, exog


def _check_mnlogit_missing_endog(endog, exog, codes):
    # the model with missing="drop" is the model of the complete cases
    keep = ~np.isnan(codes)
    expected = MNLogit(codes[keep], exog[keep])
    params = np.array([[0.2, -0.1], [-0.3, 0.4]])
    model = MNLogit(endog, exog, missing="drop")
    assert_equal(model.endog, expected.endog)
    assert_equal(model.wendog, expected.wendog)
    assert_equal(model.exog, expected.exog)
    assert_allclose(model.loglike(params), expected.loglike(params), rtol=1e-13)
    assert_allclose(model.score(params), expected.score(params), rtol=1e-13)
    with pytest.raises(MissingDataError):
        MNLogit(endog, exog, missing="raise")
    return model


@pytest.mark.parametrize(
    "kind", ["ndarray", "Series", "DataFrame", "object", "category"]
)
@option_context("future.pandas_predict", True)
def test_mnlogit_missing_endog(kind):
    # get_dummies coded a missing endog as a row of zeros, which the missing
    # option did not find, so that the fit used the observation
    codes, exog = _mnlogit_missing_endog_data()
    keep = ~np.isnan(codes)
    index = pd.RangeIndex(7, 7 + 3 * len(codes), 3)
    endog = codes
    if kind == "Series":
        endog = pd.Series(codes, index=index)
    elif kind == "DataFrame":
        endog = pd.DataFrame({"y": codes}, index=index)
    elif kind == "object":
        # the labels sort like the codes
        labels = np.array(["a", "b", "c"])[np.nan_to_num(codes).astype(np.intp)]
        endog = pd.Series(np.where(keep, labels, None), index=index)
    elif kind == "category":
        endog = pd.Series(codes, index=index).astype("category")
    model = _check_mnlogit_missing_endog(endog, exog, codes)
    if kind != "ndarray":
        res = model.fit(method="newton", disp=0)
        assert_index_equal(res.predict().index, index[keep])


def test_mnlogit_missing_endog_nullable(nullable_dtype):
    codes, exog = _mnlogit_missing_endog_data()
    endog = pd.Series(codes).astype(nullable_dtype)
    _check_mnlogit_missing_endog(endog, exog, codes)


@option_context("future.pandas_predict", True)
def test_mnlogit_predict_in_sample_formula_missing():
    rng = np.random.default_rng(4541)
    df = pd.DataFrame({"y": np.tile([-1, 0, 1], 10), "x": rng.standard_normal(30)})
    df.index = pd.Index(np.arange(len(df)) * 3 + 7, name="obs")
    df.loc[df.index[3], "x"] = np.nan
    res = smf.mnlogit("y ~ x", data=df).fit(disp=0)

    pred = res.predict()
    pd.testing.assert_frame_equal(pred, res.predict(df.dropna()))
    assert_index_equal(pred.index, df.dropna().index)
    assert pred.columns.tolist() == [-1, 0, 1]


def test_mnlogit_in_sample_pandas_diagnostics():
    # GH 4541: this test passes without the change of ``predict`` (the
    # diagnostics were ndarrays before it) and pins that they stay ndarrays
    # that equal those of a NumPy fit now that ``predict()`` returns a
    # DataFrame. The attributes are read from ``_results`` to get the raw
    # values, as the results wrapper converts some of them (for example
    # ``resid_misclassified`` becomes a Series).
    endog = _mnlogit_names_endog("numeric")
    exog = _mnlogit_predict_data(endog)
    res = MNLogit(endog, exog).fit(disp=0)
    expected = MNLogit(endog, exog.to_numpy()).fit(disp=0)

    for name in ("resid_response", "resid_pearson", "resid_misclassified"):
        actual = getattr(res._results, name)
        assert isinstance(actual, np.ndarray)
        assert_allclose(actual, getattr(expected, name))
    assert_array_equal(res.pred_table(), expected.pred_table())


def _mnlogit_pandas_fit(regularized):
    endog = _mnlogit_names_endog("categorical")
    exog = _mnlogit_predict_data(endog)
    index = pd.Index(np.arange(len(endog))[::-1] // 2, name="obs")
    endog.index = exog.index = index
    model = MNLogit(endog, exog)
    if regularized:
        # a mild penalty, so that the fit is regular and fast
        res = model.fit_regularized(
            method="l1", alpha=0.1, disp=0, acc=1e-10, maxiter=1000
        )
    else:
        res = model.fit(disp=0)
    return res, exog, index


# pandas GH 62820: a Categorical cannot be unpickled with pandas 2.3.3 on WASM
PICKLED = [False] if PYTHON_IMPL_WASM else [False, True]
PICKLED_IDS = ["fitted"] if PYTHON_IMPL_WASM else ["fitted", "pickled"]


@pytest.mark.parametrize("regularized", [False, True], ids=["fit", "fit_regularized"])
@pytest.mark.parametrize("pickled", PICKLED, ids=PICKLED_IDS)
@option_context("future.pandas_predict", True)
def test_mnlogit_predict_in_sample_fit_methods(regularized, pickled):
    # GH 4541: the in-sample DataFrame is kept by the results of
    # fit_regularized and by results that are pickled and unpickled
    res, exog, index = _mnlogit_pandas_fit(regularized)
    if pickled:
        res = pickle.loads(pickle.dumps(res))

    pred = res.predict()
    assert isinstance(pred, pd.DataFrame)
    assert_index_equal(pred.index, index)
    assert pred.columns.tolist() == ["train", "car", "bus"]
    assert_allclose(pred.sum(axis=1), 1.0, rtol=1e-12)
    expected = res.model.predict(np.asarray(res.params), np.asarray(exog))
    assert_allclose(pred, expected)
    pd.testing.assert_frame_equal(pred, res.predict(exog))


def _mnlogit_predict_data(endog, seed=4804):
    rng = np.random.default_rng(seed)
    exog = pd.DataFrame(
        rng.standard_normal((endog.shape[0], 2)), columns=["x1", "x2"]
    )
    return exog


@option_context("future.pandas_predict", True)
def test_mnlogit_predict_columns_index_and_types():
    # GH 4804: non-default index, one row and ndarray exog
    endog = _mnlogit_names_endog("categorical")
    exog = _mnlogit_predict_data(endog)
    res = MNLogit(endog, exog).fit(disp=0)
    exog.index = pd.Index(np.arange(endog.shape[0])[::-1] * 3 + 7, name="obs")
    expected = res.model.predict(np.asarray(res.params), np.asarray(exog))

    pred = res.predict(exog)
    assert isinstance(pred, pd.DataFrame)
    assert pred.columns.tolist() == ["train", "car", "bus"]
    assert_index_equal(pred.index, exog.index)
    assert_allclose(pred, expected)

    pred_row = res.predict(exog.iloc[[3]])
    assert pred_row.shape == (1, 3)
    assert pred_row.columns.tolist() == ["train", "car", "bus"]
    assert_index_equal(pred_row.index, exog.index[[3]])
    assert_allclose(pred_row, expected[[3]])

    # Explicit numpy exog returns arrays even for a model fit with pandas.
    for pred_arr in (res.predict(np.asarray(exog)), res.predict(exog.to_numpy())):
        assert isinstance(pred_arr, np.ndarray)
        assert_allclose(pred_arr, expected)
    pred_none = res.predict()
    pd.testing.assert_frame_equal(pred_none, pred)
    assert_allclose(pred_none, expected)


def test_mnlogit_predict_columns_numpy_endog():
    # GH 4804: numpy endog with -1, 0, 1
    rng = np.random.default_rng(4804)
    endog = rng.permutation(np.tile([-1, 0, 1], 10))
    exog = _mnlogit_predict_data(endog)
    res = MNLogit(endog, exog).fit(disp=0)
    pred = res.predict(exog.iloc[:4])
    assert pred.columns.tolist() == [-1, 0, 1]
    assert pred.columns.dtype.kind == "i"
    assert res.model.names == {0: "-1", 1: "0", 2: "1"}
    assert_allclose(pred.sum(axis=1), 1)


def test_mnlogit_predict_columns_fractional_float():
    # GH 4804: float endog that is not integer valued
    rng = np.random.default_rng(4804)
    endog = rng.permutation(np.tile([0.5, 1.5, 2.5], 10))
    exog = _mnlogit_predict_data(endog)
    msg = "endog contains values are that not int-like"
    with pytest.warns(SpecificationWarning, match=msg):
        model = MNLogit(endog, exog)
    res = model.fit(disp=0)
    pred = res.predict(exog.iloc[:4])
    assert pred.columns.tolist() == [0.5, 1.5, 2.5]
    assert pred.columns.dtype.kind == "f"
    assert model.names == {0: "0.5", 1: "1.5", 2: "2.5"}


def test_mnlogit_predict_columns_large_float():
    # GH 4804: integer valued floats that do not fit into an int64 stay floats
    rng = np.random.default_rng(4804)
    endog = rng.permutation(np.tile([1e20, 2e20, 3e20], 10))
    exog = _mnlogit_predict_data(endog)
    res = MNLogit(endog, exog).fit(disp=0)
    pred = res.predict(exog.iloc[:4])
    assert pred.columns.dtype.kind == "f"
    assert pred.columns.tolist() == [1e20, 2e20, 3e20]


def test_mnlogit_predict_without_endog_categories():
    # The results class is shared with models that do not set the categories
    endog = _mnlogit_names_endog("numeric")
    exog = _mnlogit_predict_data(endog)
    res = MNLogit(endog, exog).fit(disp=0)
    del res.model._endog_categories
    pred = res.predict(exog.iloc[:4])
    assert isinstance(pred, pd.DataFrame)
    assert pred.columns.tolist() == [0, 1, 2]


def test_mnlogit_predict_columns_nnet_multinom():
    # GH 4804: the labels and the order of the columns match R
    # R 4.6.1, nnet 7.3.20
    # set.seed(10587); n <- 40
    # x1 <- round(rnorm(n), 2); x2 <- round(rnorm(n), 2)
    # eta1 <- 0.5 + 1.0 * x1 - 0.8 * x2; eta2 <- -0.3 + 0.4 * x1 + 0.9 * x2
    # p <- cbind(1, exp(eta1), exp(eta2)); p <- p / rowSums(p)
    # code <- apply(p, 1, function(pi) sample(1:3, 1, prob = pi))
    # lab <- c("train", "car", "bus")[code]
    # y <- factor(lab, levels = c("train", "car", "bus"))  # or c("car", "bus", "train")
    # fit <- multinom(y ~ x1 + x2, data = data.frame(y, x1, x2), maxit = 5000,
    #                 reltol = 1e-14, trace = FALSE)
    # predict(fit, type = "probs")[1:4, ]
    #     train        car        bus
    # 1 0.0818139122 0.8920406460 0.0261454418
    # 2 0.4161974438 0.0771240681 0.5066784881
    # 3 0.2769852257 0.0104120139 0.7126027604
    # 4 0.4420690696 0.1970751821 0.3608557484
    # fit$deviance = 67.5350214276638 for both orders of the levels. The columns
    # of the predicted probabilities are in the order of the factor levels.
    x1 = [
        1.58, -0.66, -1.27, -0.31, -0.15, 0.1, 0.26, -1.45, -1.35, -0.34,
        -0.65, 0.04, -1.03, -0.44, 1.7, -2.48, -0.31, 0.71, 0.61, -0.36,
        -1.2, -1.37, 2.03, -0.66, -0.83, -0.28, 1.84, -0.24, 0.91, 1.01,
        0.78, 0.99, 0.2, 0.54, -1.83, -0.8, -0.67, 0.25, -0.01, -0.02,
    ]  # fmt: skip
    x2 = [
        -0.46, 0.85, 1.6, 0.45, 0.58, 0.56, -0.32, 1.66, 0.69, 2.29,
        -2, -0.63, -0.43, -0.24, -0.5, -0.24, -0.52, -0.08, -0.24, 0.41,
        0.75, -1.48, 0.48, -0.55, -0.58, -0.68, -1.83, 0.9, 1.13, 0.46,
        -0.99, 0.48, -0.29, 0.18, -2.15, 0.88, -0.29, -0.02, -0.13, 0.17,
    ]  # fmt: skip
    lab = (
        "car train bus train bus train train train bus bus "
        "car car train train car bus car train car car "
        "train train car bus train train car car bus bus "
        "car train car bus car bus car car car car"
    ).split()
    assert len(lab) == len(x1) == len(x2) == 40
    exog = pd.DataFrame({"const": 1.0, "x1": x1, "x2": x2})
    r_probs = pd.DataFrame(
        [
            [0.0818139122, 0.8920406460, 0.0261454418],
            [0.4161974438, 0.0771240681, 0.5066784881],
            [0.2769852257, 0.0104120139, 0.7126027604],
            [0.4420690696, 0.1970751821, 0.3608557484],
        ],
        columns=["train", "car", "bus"],
    )
    # the reference level is the first level, which is not the first
    # alphabetically, and then a level in the middle of the alphabet
    for levels in (["train", "car", "bus"], ["car", "bus", "train"]):
        endog = pd.Series(pd.Categorical(lab, categories=levels))
        res = MNLogit(endog, exog).fit(method="newton", tol=1e-12, disp=0)
        pred = res.predict(exog.iloc[:4])
        assert pred.columns.tolist() == levels
        assert_allclose(-2 * res.llf, 67.5350214276638, rtol=1e-8)
        assert_allclose(pred[r_probs.columns], r_probs, atol=1e-7)


class TestMNLogitNewtonBaseZero(CheckMNLogitBaseZero):
    @classmethod
    def setup_class(cls):
        cls.data = data = load_anes96()
        exog = data.exog
        exog = sm.add_constant(exog, prepend=False)
        cls.res1 = MNLogit(data.endog, exog).fit(method="newton", disp=0)
        res2 = Anes.mnlogit_basezero
        cls.res2 = res2


class TestMNLogitLBFGSBaseZero(CheckMNLogitBaseZero):
    @classmethod
    def setup_class(cls):
        cls.data = data = load_anes96()
        exog = data.exog
        exog = sm.add_constant(exog, prepend=False)
        mymodel = MNLogit(data.endog, exog)
        cls.res1 = mymodel.fit(
            method="lbfgs",
            disp=0,
            maxiter=50000,
            # m=12, pgtol=1e-7, factr=1e3, # 5 failures
            # m=20, pgtol=1e-8, factr=1e2, # 3 failures
            # m=30, pgtol=1e-9, factr=1e1, # 1 failure
            m=40,
            pgtol=1e-10,
            factr=5e0,
            loglike_and_score=mymodel.loglike_and_score,
        )
        res2 = Anes.mnlogit_basezero
        cls.res2 = res2


def test_mnlogit_basinhopping():
    rs = np.random.RandomState(332723491)

    def callb(*args):
        return 1

    x = rs.randint(0, 100, 1000)
    y = rs.randint(0, 3, 1000)
    model = MNLogit(y, sm.add_constant(x))
    # smoke tests for basinhopping and callback #8665
    model.fit(method="basinhopping", seed=rs)
    # the callback returns True and stops basinhopping early
    with pytest.warns(ConvergenceWarning, match="Maximum Likelihood optim"):
        model.fit(method="basinhopping", callback=callb, seed=rs)


def _mnlogit_array_data(nobs=80, seed=3482):
    rng = np.random.default_rng(seed)
    exog = sm.add_constant(rng.standard_normal((nobs, 2)))
    endog = rng.integers(0, 3, nobs)
    return endog, exog


@pytest.mark.parametrize(
    "to_endog",
    [
        lambda y: y.tolist(),
        lambda y: np.eye(3)[y],
        lambda y: np.eye(3, dtype=int)[y],
        lambda y: pd.DataFrame(np.eye(3)[y]),
    ],
    ids=["list", "indicator-array", "indicator-int-array", "indicator-frame"],
)
def test_mnlogit_endog_input_forms(to_endog):
    # a list, and indicator columns with one column per category, define the
    # same model as the vector of the categories
    endog, exog = _mnlogit_array_data()
    expected = MNLogit(endog, exog).fit(disp=0)
    res = MNLogit(to_endog(endog), exog).fit(disp=0)
    assert res.model.J == 3
    assert_equal(res.model.endog, endog)
    assert_equal(res.model.wendog, np.eye(3)[endog])
    assert res.model.names == {0: "0", 1: "1", 2: "2"}
    assert res.model.endog_names == "y"
    assert_allclose(res.params, expected.params, rtol=1e-8)
    assert_allclose(res.bse, expected.bse, rtol=1e-6)
    assert_allclose(res.llf, expected.llf, rtol=1e-10)


def test_mnlogit_predict_probabilities():
    from scipy import special

    endog, exog = _mnlogit_array_data()
    res = MNLogit(endog, exog).fit(disp=0)
    model = res.model
    params = np.asarray(res.params)
    # the probabilities of the J categories are the softmax of the linear
    # predictors, with zero for the reference category
    linear = np.column_stack([np.zeros(exog.shape[0]), exog @ params])
    expected = special.softmax(linear, axis=1)
    pred = model.predict(params)
    assert_allclose(pred.sum(axis=1), 1, rtol=1e-14)
    assert_allclose(pred, expected, rtol=1e-12)
    assert_allclose(model.predict(params, which="linear"), linear, rtol=1e-12)
    assert_allclose(
        model.predict(params, which="var"), expected * (1 - expected), rtol=1e-12
    )
    # a 1-dim exog is one observation
    pred_row = model.predict(params, exog=exog[3])
    assert pred_row.shape == (1, 3)
    assert_allclose(pred_row, expected[[3]], rtol=1e-12)
    assert_allclose(res.predict(exog[3]), expected[[3]], rtol=1e-12)


@pytest.mark.parametrize("model_class", [Logit, Probit, MNLogit])
@pytest.mark.parametrize("which", ["prob", "foo"])
def test_binary_predict_which_invalid(model_class, which):
    endog, exog = _mnlogit_array_data()
    if model_class is MNLogit:
        params = np.zeros((3, 2))
    else:
        endog = (endog > 0).astype(int)
        params = np.zeros(3)
    model = model_class(endog, exog)
    with pytest.raises(ValueError, match="which"):
        model.predict(params, which=which)


@pytest.mark.parametrize(
    "model_class, dist",
    [(Logit, stats.logistic), (Probit, stats.norm)],
    ids=["Logit", "Probit"],
)
def test_binary_predict_offset(model_class, dist):
    endog, exog = _mnlogit_array_data()
    endog = (endog > 0).astype(int)
    nobs = endog.shape[0]
    rng = np.random.default_rng(871)
    offset = rng.uniform(-1, 1, nobs)
    params = np.array([0.3, -0.5, 0.8])
    xb = exog @ params
    prob = dist.cdf(xb + offset)

    model = model_class(endog, exog, offset=offset)
    # the offset of the model is used for the data of the model
    assert_allclose(model.predict(params, which="linear"), xb + offset, rtol=1e-12)
    assert_allclose(model.predict(params), prob, rtol=1e-12)
    assert_allclose(model.predict(params, which="var"), prob * (1 - prob), rtol=1e-12)
    # new exog without an offset have a zero offset
    assert_allclose(model.predict(params, exog=exog[:5]), dist.cdf(xb[:5]), rtol=1e-12)
    # an offset in predict replaces the offset of the model
    new_offset = offset[:5] + 0.25
    assert_allclose(
        model.predict(params, exog=exog[:5], offset=new_offset),
        dist.cdf(xb[:5] + new_offset),
        rtol=1e-12,
    )
    assert_allclose(
        model.predict(params, offset=np.full(nobs, 0.5)),
        dist.cdf(xb + 0.5),
        rtol=1e-12,
    )


@pytest.mark.parametrize("model_class", [Logit, Probit, MNLogit])
@pytest.mark.parametrize("check_rank", [True, False])
def test_check_rank_degrees_of_freedom(model_class, check_rank):
    endog, exog = _mnlogit_array_data()
    nobs = endog.shape[0]
    if model_class is not MNLogit:
        endog = (endog > 0).astype(int)
    # a duplicated column lowers the rank by one
    exog = np.column_stack([exog, exog[:, 1]])
    rank = exog.shape[1] - 1 if check_rank else exog.shape[1]
    model = model_class(endog, exog, check_rank=check_rank)
    if model_class is MNLogit:
        # two equations that each have rank - 1 slopes
        assert_allclose(model.df_model, 2 * (rank - 1))
        assert_allclose(model.df_resid, nobs - 2 * (rank - 1) - 2)
    else:
        assert_allclose(model.df_model, rank - 1)
        assert_allclose(model.df_resid, nobs - rank)


@pytest.mark.thread_unsafe("Patches a module attribute")
def test_fit_regularized_cvxopt_not_installed(monkeypatch):
    from statsmodels.discrete import discrete_model

    monkeypatch.setattr(discrete_model, "have_cvxopt", False)
    endog, exog = _mnlogit_array_data()
    model = Logit((endog > 0).astype(int), exog)
    with pytest.raises(ValueError, match="Cannot use l1_cvxopt_cp as cvxopt"):
        model.fit_regularized(method="l1_cvxopt_cp", alpha=1.0, disp=0)


def test_mnlogit_fit_regularized_start_params():
    endog, exog = _mnlogit_array_data()
    model = MNLogit(endog, exog)
    res = model.fit(disp=0)
    start = np.asarray(res.params).ravel(order="F")
    # alpha = 0 is the unpenalized estimate, and the start is the optimum
    res_l1 = model.fit_regularized(start_params=start, alpha=0, disp=0, acc=1e-12)
    assert_allclose(res_l1.params, res.params, rtol=1e-5)
    assert_allclose(res_l1.llf, res.llf, rtol=1e-10)


def test_mnlogit_summary_yname_list():
    endog, exog = _mnlogit_array_data()
    res = MNLogit(endog, exog).fit(disp=0)
    text = res.summary(yname_list=["first", "second"]).as_text()
    assert "first" in text
    assert "second" in text
    assert "y=1" not in text


def test_perfect_prediction():
    cur_dir = Path(__file__).resolve().parent
    iris_dir = Path(cur_dir).joinpath("..", "..", "genmod", "tests", "results")
    iris_dir = Path(iris_dir).resolve()
    iris_df = pd.read_csv(Path(iris_dir).joinpath("iris.csv"))
    iris = iris_df.values

    y = iris[:, -1]
    X = iris[:, :-1]
    X = X[y != 2]
    y = y[y != 2]
    X = sm.add_constant(X, prepend=True)
    mod = Logit(y, X)
    mod.raise_on_perfect_prediction = True
    with pytest.raises(PerfectSeparationError):
        mod.fit(maxiter=1000)
    # turn off raise PerfectSeparationError
    mod.raise_on_perfect_prediction = False
    # this will raise if you set maxiter high enough with a singular matrix
    # newton warns about the separation in each iteration
    with pytest.warns(PerfectSeparationWarning, match="Perfect separation or"):
        with pytest.warns(ConvergenceWarning):
            res = mod.fit(disp=False, maxiter=50)  # should not raise but does warn
    assert_(not res.mle_retvals["converged"])

    # The following does not warn but message in summary()
    mod.fit(method="bfgs", disp=False, maxiter=50)


@pytest.mark.filterwarnings(
    "ignore::statsmodels.tools.sm_exceptions.PerfectSeparationWarning",
    "ignore::statsmodels.tools.sm_exceptions.ConvergenceWarning",
)
@pytest.mark.parametrize("model_class", [Logit, Probit])
@pytest.mark.parametrize("separation", ["complete", "quasi"])
def test_binary_summary_separation(model_class, separation):
    # the summary adds a note if the observations are predicted (almost)
    # perfectly. Newton does not converge in either case, the slope increases
    # in every iteration.
    if separation == "complete":
        x = np.concatenate([np.linspace(-3, -0.2, 20), np.linspace(0.2, 3, 20)])
        endog = (x > 0).astype(int)
    else:
        # the 10 observations at zero are not separated, 60 of 70 are
        x = np.concatenate(
            [np.linspace(-3, -0.5, 30), np.linspace(0.5, 3, 30), np.zeros(10)]
        )
        endog = np.concatenate([np.zeros(30), np.ones(30), np.tile([0, 1], 5)])
    res = model_class(endog, sm.add_constant(x)).fit(maxiter=100, disp=0)
    fitted = res.predict()
    close = (np.abs(endog - fitted) < 1e-4).mean()
    assert_allclose(close, 1.0 if separation == "complete" else 6 / 7)
    text = res.summary().as_text()
    assert ("Complete Separation" in text) == (separation == "complete")
    assert ("Possibly complete quasi-separation" in text) == (separation == "quasi")

    # results that were pickled by statsmodels 0.14 do not have the note
    # stored and the summary computes it from the data
    res_old = pickle.loads(pickle.dumps(res))
    del res_old._results._separation_etext
    text_old = res_old.summary().as_text()
    assert ("Complete Separation" in text_old) == (separation == "complete")
    assert ("Possibly complete quasi-separation" in text_old) == (separation == "quasi")


def test_binary_summary_no_separation():
    endog, exog = _mnlogit_array_data()
    res = Logit((endog > 0).astype(int), exog).fit(disp=0)
    text = res.summary().as_text()
    assert "separation" not in text


def test_poisson_predict():
    # GH: 175, make sure poisson predict works without offset and exposure
    data = load_randhie()
    exog = sm.add_constant(data.exog, prepend=True)
    res = sm.Poisson(data.endog, exog).fit(method="newton", disp=0)
    pred1 = res.predict()
    pred2 = res.predict(exog)
    assert_almost_equal(pred1, pred2)
    # exta options
    pred3 = res.predict(exog, offset=0, exposure=1)
    assert_almost_equal(pred1, pred3)
    pred3 = res.predict(exog, offset=0, exposure=2)
    assert_almost_equal(2 * pred1, pred3)
    pred3 = res.predict(exog, offset=np.log(2), exposure=1)
    assert_almost_equal(2 * pred1, pred3)


@pytest.mark.parametrize(
    "model_class, kwds",
    [
        (Poisson, {}),
        (NegativeBinomial, {}),
        (NegativeBinomialP, {"p": 2}),
        (NegativeBinomialP, {"p": 1}),
        (GeneralizedPoisson, {"p": 1}),
        (GeneralizedPoisson, {"p": 2}),
    ],
    ids=["poisson", "nb2", "nbp2", "nbp1", "gp1", "gp2"],
)
def test_predict_new_exog_ignores_model_exposure(model_class, kwds):
    # The exposure and offset of the model are those of the observations of
    # the data, predictions for new exog use exposure one and offset zero
    # unless they are given. GeneralizedPoisson and NegativeBinomialP used
    # the exposure and offset of the model, without a warning if the new exog
    # has the same number of rows as the model.
    rng = np.random.default_rng(87654)
    nobs = 100
    x = rng.normal(size=(nobs, 2))
    exog = sm.add_constant(x)
    exposure = rng.uniform(0.5, 3, size=nobs)
    offset = rng.normal(scale=0.3, size=nobs)
    mu = exposure * np.exp(offset + 0.5 + 0.3 * x[:, 0] - 0.2 * x[:, 1])
    endog = rng.negative_binomial(2, 2 / (2 + mu))
    mod = model_class(endog, exog, exposure=exposure, offset=offset, **kwds)
    res = mod.fit(disp=0)

    exog_new = exog.copy()
    exog_new[:, 1] += 1
    linpred = exog_new @ res.params[:3]
    assert_allclose(mod.predict(res.params, exog=exog_new), np.exp(linpred))
    assert_allclose(
        mod.predict(res.params, exog=exog_new, which="linear"), linpred, rtol=1e-13
    )
    assert_allclose(res.predict(exog=exog_new), np.exp(linpred), rtol=1e-13)
    assert_allclose(
        np.squeeze(mod.get_distribution(res.params, exog=exog_new).mean()),
        np.exp(linpred),
        rtol=1e-12,
    )
    # exposure and offset are used if they are given, one at a time
    assert_allclose(
        mod.predict(res.params, exog=exog_new, exposure=exposure),
        np.exp(linpred) * exposure,
        rtol=1e-13,
    )
    assert_allclose(
        mod.predict(res.params, exog=exog_new, offset=offset),
        np.exp(linpred + offset),
        rtol=1e-13,
    )
    # in-sample prediction uses the exposure and offset of the model
    assert_allclose(
        res.predict(), np.exp(exog @ res.params[:3] + np.log(exposure) + offset)
    )


@pytest.mark.parametrize(
    "model_class, kwds",
    [
        (Poisson, {}),
        (NegativeBinomial, {}),
        (NegativeBinomial, {"loglike_method": "geometric"}),
        (NegativeBinomialP, {"p": 2}),
        (GeneralizedPoisson, {"p": 1}),
    ],
    ids=["poisson", "nb2", "geometric", "nbp2", "gp1"],
)
@pytest.mark.parametrize("which", ["mean", "linear", "var", "prob"])
@pytest.mark.parametrize("kind", ["1d", "list", "nested list"])
def test_predict_exog_one_row(model_class, kwds, which, kind):
    # a 1-dim exog is one row of the design matrix, exog is array_like
    rng = np.random.default_rng(34567)
    nobs = 30
    exog = sm.add_constant(rng.normal(size=(nobs, 2)))
    endog = rng.poisson(np.exp(exog @ [0.5, 0.3, -0.2]))
    mod = model_class(endog, exog, **kwds)
    params = np.array([0.4, 0.2, -0.1, 0.3])[: 3 + mod.k_extra]
    row = exog[4]
    exog_in = {"1d": row, "list": row.tolist(), "nested list": [row.tolist()]}[kind]
    pred = mod.predict(params, exog=exog_in, which=which, y_values=np.arange(8))
    expected = mod.predict(params, exog=row[None, :], which=which, y_values=np.arange(8))
    assert pred.shape[0] == 1
    assert_allclose(pred, expected, rtol=1e-13)
    if which == "mean":
        assert_allclose(pred, np.exp(row @ params[:3])[None], rtol=1e-13)
    if which == "linear":
        assert_allclose(pred, (row @ params[:3])[None], rtol=1e-13)
    distr = mod.get_distribution(params, exog=exog_in)
    assert_allclose(np.squeeze(distr.mean()), np.exp(row @ params[:3]), rtol=1e-12)


def test_poisson_newton():
    # GH: 24, Newton does not work well sometimes
    nobs = 10000
    rs = np.random.RandomState(987689)
    x = rs.randn(nobs, 3)
    x = sm.add_constant(x, prepend=True)
    y_count = rs.poisson(np.exp(x.sum(1)))
    mod = sm.Poisson(y_count, x)
    res = mod.fit(start_params=-np.ones(4), method="newton", disp=0)
    # Newton used to diverge from these starting values, the first step is
    # now shortened if it increases the negative log-likelihood
    assert res.mle_retvals["converged"]
    # compare with the fit from the default starting values
    res_default = mod.fit(method="newton", disp=0)
    assert_allclose(res.params, res_default.params, rtol=1e-6)


def test_l1_regularized_respects_warning_filters():
    # GH#9179: an internal preliminary fit (used only to compute start_params)
    # forced ``simplefilter("always")``, which overrode the caller's warning
    # filters. As a result a ConvergenceWarning raised while fitting with
    # ``fit_regularized(method="l1", ...)`` could not be silenced.
    rng = np.random.RandomState(0)
    endog = rng.negative_binomial(1, 0.5, size=(100,))
    exog = rng.normal(size=(100, 5))

    # When the caller silences warnings, none must escape.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("ignore")
        NegativeBinomial(endog, exog).fit_regularized(
            method="l1",
            alpha=1e-12,
            trim_mode="off",
            method_kwargs={"warn_convergence": False},
            qc_verbose=False,
            disp=False,
        )
    convergence = [
        w for w in caught if issubclass(w.category, ConvergenceWarning)
    ]
    assert convergence == []

    # Sanity check that the warning is genuinely produced (so the assertion
    # above is not passing trivially): with default filters the main fit still
    # warns. The fix only stops the internal preliminary fit from overriding
    # the caller's filters.
    with pytest.warns(ConvergenceWarning):
        NegativeBinomial(endog, exog).fit_regularized(
            method="l1",
            alpha=1e-12,
            trim_mode="off",
            qc_verbose=False,
            disp=False,
        )


@pytest.mark.parametrize("model", [Logit, Probit])
def test_binary_fit_constrained_start_params(model):
    # start_params was accepted and silently replaced by None
    endog, exog, _ = _binary_offset_data()
    mod = model(endog, exog)
    start = np.array([0.4, 0.7, -0.3])

    # without iterations the optimizer returns its start, which are the
    # start_params of the model without the constrained column
    res = mod.fit_constrained(
        "x1 = 0", start_params=start, maxiter=0, warn_convergence=False, disp=0
    )
    assert_allclose(res.results_constrained.params, start[[0, 2]], rtol=1e-12)
    assert_allclose(res.params, [0.4, 0.0, -0.3], rtol=1e-12)

    # the estimate does not depend on the start
    expected = mod.fit_constrained("x1 = 0", disp=0)
    res = mod.fit_constrained("x1 = 0", start_params=start, disp=0)
    assert_allclose(res.params, expected.params, rtol=1e-6)
    assert_allclose(res.bse, expected.bse, rtol=1e-6)


def test_issue_339():
    # make sure MNLogit summary works for J != K.
    data = load_anes96()
    exog = data.exog
    # leave out last exog column
    exog = exog[:, :-1]
    exog = sm.add_constant(exog, prepend=True)
    res1 = sm.MNLogit(data.endog, exog).fit(method="newton", disp=0)
    # strip the header from the test
    smry = "\n".join(res1.summary().as_text().split("\n")[11:])
    cur_dir = Path(__file__).resolve().parent
    test_case_file = Path(cur_dir).joinpath("results", "mn_logit_summary.txt")
    with Path(test_case_file).open(encoding="utf-8") as fd:
        test_case = fd.read()
    np.testing.assert_equal(smry, test_case[:-1])
    # smoke test for summary2
    res1.summary2()  # see #3651


def test_issue_341():
    data = load_anes96()
    exog = data.exog
    # leave out last exog column
    exog = exog[:, :-1]
    exog = sm.add_constant(exog, prepend=True)
    res1 = sm.MNLogit(data.endog, exog).fit(method="newton", disp=0)
    x = exog[0]
    np.testing.assert_equal(res1.predict(x).shape, (1, 7))
    np.testing.assert_equal(res1.predict(x[None]).shape, (1, 7))


@pytest.mark.thread_unsafe(
    "Rethrowing warning can lead to spurious fails with threading"
)
def test_issue_8943():
    # full_output=0 left mle_retvals unset, so DiscreteResults.converged and
    # summary() raised TypeError: 'NoneType' object is not subscriptable.
    # fit now warns and forces full_output=True so the retvals always exist.
    data = load_spector()
    with pytest.warns(FutureWarning, match="full_output=False is deprecated"):
        res0 = sm.Logit(data.endog, data.exog).fit(full_output=0, disp=0)
    res1 = sm.Logit(data.endog, data.exog).fit(full_output=1, disp=0)
    assert res0.converged is True
    assert res1.converged is True
    np.testing.assert_allclose(res0.params, res1.params, rtol=1e-6)
    # summary() reads mle_retvals["converged"] directly, so it used to crash too
    res0.summary()


@pytest.mark.thread_unsafe(
    "Rethrowing warning can lead to spurious fails with threading"
)
def test_negative_binomial_default_alpha_param():
    with pytest.warns(
        UserWarning, match="Negative binomial dispersion parameter alpha not set"
    ):
        sm.families.NegativeBinomial()
    with pytest.warns(
        UserWarning, match="Negative binomial dispersion parameter alpha not set"
    ):
        sm.families.NegativeBinomial(link=sm.families.links.NegativeBinomial(alpha=1.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sm.families.NegativeBinomial(alpha=1.0)


def test_iscount():
    rs = np.random.RandomState(3228931)
    X = rs.random((50, 10))
    X[:, 2] = rs.randint(1, 10, size=50)
    X[:, 6] = rs.randint(1, 10, size=50)
    X[:, 4] = rs.randint(0, 2, size=50)
    X[:, 1] = rs.randint(-10, 10, size=50)  # not integers
    count_ind = _iscount(X)
    assert_equal(count_ind, [2, 6])


def test_isdummy():
    rs = np.random.RandomState(3228935)
    X = rs.random((50, 10))
    X[:, 2] = rs.randint(1, 10, size=50)
    X[:, 6] = rs.randint(0, 2, size=50)
    X[:, 4] = rs.randint(0, 2, size=50)
    X[:, 1] = rs.randint(-10, 10, size=50)  # not integers
    count_ind = _isdummy(X)
    assert_equal(count_ind, [4, 6])


def test_non_binary():
    rs = np.random.RandomState(3228933)
    y = [1, 2, 1, 2, 1, 2]
    X = rs.randn(6, 2)
    with pytest.raises(ValueError):
        Logit(y, X)
    y = [0, 1, 0, 0, 1, 0.5]
    with pytest.raises(ValueError):
        Probit(y, X)


def test_mnlogit_offset_deprecated():
    # MNLogit has no offset, the offset was accepted and silently ignored
    rng = np.random.default_rng(5271)
    nobs = 90
    exog = sm.add_constant(rng.standard_normal((nobs, 2)))
    endog = rng.integers(0, 3, nobs)
    offset = rng.uniform(-1, 1, nobs)
    expected = MNLogit(endog, exog).fit(disp=0)

    with pytest.warns(FutureWarning, match="MNLogit does not use an offset"):
        model = MNLogit(endog, exog, offset=offset)
    res = model.fit(disp=0)
    assert_allclose(res.params, expected.params, rtol=1e-10)
    assert_allclose(res.llf, expected.llf, rtol=1e-12)
    assert_allclose(res.predict(), expected.predict(), rtol=1e-10)

    data = pd.DataFrame({"y": endog, "x1": exog[:, 1], "x2": exog[:, 2]})
    with pytest.warns(FutureWarning, match="MNLogit does not use an offset"):
        res_formula = MNLogit.from_formula("y ~ x1 + x2", data, offset=offset).fit(
            disp=0
        )
    assert_allclose(res_formula.params, expected.params, rtol=1e-10)

    # no offset, no warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        MNLogit(endog, exog, offset=None)


def test_mnlogit_factor():
    dta = sm.datasets.anes96.load_pandas()
    dta["endog"] = dta.endog.replace(dict(zip(range(7), "ABCDEFG", strict=True)))
    exog = sm.add_constant(dta.exog, prepend=True)
    mod = sm.MNLogit(dta.endog, exog)
    res = mod.fit(disp=0)
    # smoke tests
    params = res.params
    res.summary()
    predicted = res.predict(exog.iloc[:5, :])
    # check endog is series with no name #8672
    endogn = dta["endog"]
    endogn.name = None
    mod = sm.MNLogit(endogn, exog)

    # with patsy
    mod = smf.mnlogit("PID ~ " + " + ".join(dta.exog.columns), dta.data)
    res2 = mod.fit(disp=0)
    params_f = res2.params
    res2.summary()
    assert_allclose(params_f, params, rtol=1e-10)
    predicted_f = res2.predict(dta.exog.iloc[:5, :])
    assert_allclose(predicted_f, predicted, rtol=1e-10)


def test_mnlogit_factor_categorical():
    dta = sm.datasets.anes96.load_pandas()
    dta["endog"] = dta.endog.replace(dict(zip(range(7), "ABCDEFG", strict=True)))
    exog = sm.add_constant(dta.exog, prepend=True)
    mod = sm.MNLogit(dta.endog, exog)
    res = mod.fit(disp=0)
    dta["endog"] = dta["endog"].astype("category")
    mod = sm.MNLogit(dta.endog, exog)
    res_cat = mod.fit(disp=0)
    assert_allclose(res.params, res_cat.params)


@pytest.mark.parametrize("use_t", [False, True])
def test_mnlogit_summary2_equations(use_t):
    # The table of each equation was labeled with the position of the equation,
    # y = 0 and y = 1, and not with its category. The first equation is that of
    # the category after the reference category. The columns of the statistic
    # and the p-value always were those of the t distribution.
    rng = np.random.default_rng(5)
    nobs = 90
    exog = sm.add_constant(rng.standard_normal((nobs, 2)))
    endog = np.array(["red", "green", "blue"])[rng.integers(0, 3, nobs)]
    res = MNLogit(endog, exog).fit(disp=0, use_t=use_t)
    # the categories are sorted, the reference category is blue
    assert res.model.names == {0: "blue", 1: "green", 2: "red"}

    tables = res.summary2().tables[1:]
    assert len(tables) == 2
    stat, pvalue = ("t", "P>|t|") if use_t else ("z", "P>|z|")
    for i, (table, label) in enumerate(zip(tables, ["y=green", "y=red"], strict=True)):
        assert list(table.columns[:5]) == [label, "Coef.", "Std.Err.", stat, pvalue]
        assert_allclose(table["Coef."], np.asarray(res.params)[:, i], rtol=1e-12)
        assert_allclose(table["Std.Err."], np.asarray(res.bse)[:, i], rtol=1e-12)
        assert_allclose(table[pvalue], np.asarray(res.pvalues)[:, i], rtol=1e-12)


def test_formula_missing_exposure():
    # see 2083
    rs = np.random.RandomState(473989724)
    d = {
        "Foo": [1, 2, 10, 149],
        "Bar": [1, 2, 3, np.nan],
        "constant": [1] * 4,
        "exposure": rs.uniform(size=4),
        "x": [1, 3, 2, 1.5],
    }
    df = pd.DataFrame(d)

    # should work
    mod1 = smf.poisson("Foo ~ Bar", data=df, exposure=df["exposure"])
    assert_(type(mod1.exposure) is np.ndarray, msg="Exposure is not ndarray")

    # make sure this raises
    exposure = pd.Series(rs.uniform(size=5))
    df.loc[3, "Bar"] = 4  # nan not relevant for ValueError for shape mismatch
    with pytest.raises(ValueError):
        sm.Poisson(df.Foo, df[["constant", "Bar"]], exposure=exposure)


def test_discrete_ordered_results_deprecated():
    # No model returns this class, the OrderedModel has its own results
    rng = np.random.default_rng(8251)
    exog = sm.add_constant(rng.standard_normal((50, 2)))
    endog = (exog[:, 1] + rng.standard_normal(50) > 0).astype(int)
    model = Logit(endog, exog)
    res = model.fit(disp=0)
    with pytest.warns(FutureWarning, match="OrderedResults"):
        ordered = OrderedResults(model, res._results)
    assert_allclose(ordered.params, res.params, rtol=1e-12)


def test_predict_with_exposure():
    # Case where CountModel.predict is called with exog = None and exposure
    # or offset not-None
    # See 3565

    # Setup copied from test_formula_missing_exposure
    import pandas as pd

    d = {
        "Foo": [1, 2, 10, 149],
        "Bar": [1, 2, 3, 4],
        "constant": [1] * 4,
        "exposure": [np.exp(1)] * 4,
        "x": [1, 3, 2, 1.5],
    }
    df = pd.DataFrame(d)

    mod1 = CountModel.from_formula("Foo ~ Bar", data=df, exposure=df["exposure"])

    params = np.array([1, 0.4])
    pred = mod1.predict(params, which="linear")
    # No exposure is passed, so default to using mod1.exposure, which
    # should have been logged
    X = df[["constant", "Bar"]].values  # mod1.exog
    expected = np.dot(X, params) + 1
    assert_allclose(pred, expected)
    # The above should have passed without the current patch.  The next
    # test would fail under the old code

    pred2 = mod1.predict(params, exposure=[np.exp(2)] * 4, which="linear")
    expected2 = expected + 1
    assert_allclose(pred2, expected2)


def _count_model_data(nobs=300, seed=20261212):
    # negative binomial data with exposure and offset
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(nobs, 2))
    exog = sm.add_constant(x)
    exposure = rng.uniform(0.5, 3.0, size=nobs)
    offset = rng.normal(scale=0.2, size=nobs)
    mu = exposure * np.exp(offset + 0.5 + 0.3 * x[:, 0] - 0.2 * x[:, 1])
    endog = rng.negative_binomial(2, 2 / (2 + mu))
    return endog, exog, exposure, offset


def _var_poisson(mu, alpha):
    return mu


def _var_geometric(mu, alpha):
    return mu + mu**2


def _var_nb2(mu, alpha):
    return mu + alpha * mu**2


def _var_nb1(mu, alpha):
    return mu * (1 + alpha)


def _var_gp1(mu, alpha):
    return mu * (1 + alpha) ** 2


def _var_gp2(mu, alpha):
    return mu * (1 + alpha * mu) ** 2


def _var_nbp15(mu, alpha):
    return mu + alpha * mu**1.5


# model class, keywords, variance as a function of mu and alpha
COUNT_MODEL_CASES = [
    pytest.param(Poisson, {}, _var_poisson, id="poisson"),
    pytest.param(NegativeBinomial, {}, _var_nb2, id="nb2"),
    pytest.param(
        NegativeBinomial, {"loglike_method": "nb1"}, _var_nb1, id="nb1"
    ),
    pytest.param(
        NegativeBinomial,
        {"loglike_method": "geometric"},
        _var_geometric,
        id="geometric",
    ),
    pytest.param(NegativeBinomialP, {"p": 2}, _var_nb2, id="nbp2"),
    pytest.param(NegativeBinomialP, {"p": 1}, _var_nb1, id="nbp1"),
    pytest.param(NegativeBinomialP, {"p": 1.5}, _var_nbp15, id="nbp1.5"),
    pytest.param(GeneralizedPoisson, {"p": 1}, _var_gp1, id="gp1"),
    pytest.param(GeneralizedPoisson, {"p": 2}, _var_gp2, id="gp2"),
]


@pytest.mark.parametrize("cls, kwds, var_func", COUNT_MODEL_CASES)
@pytest.mark.parametrize("which", ["offset", "exposure"])
def test_count_model_offset_exposure_length_mismatch(cls, kwds, var_func, which):
    endog, exog, _, _ = _count_model_data(nobs=30)
    with pytest.raises(ValueError, match=f"{which} is not the same length"):
        cls(endog, exog, **kwds, **{which: np.ones(len(endog) + 1)})


@pytest.mark.parametrize(
    "cls",
    [CountModel, Poisson, NegativeBinomial, NegativeBinomialP, GeneralizedPoisson],
)
def test_count_model_predict_which_invalid(cls):
    # the models raise for a value of which that they do not know
    endog, exog, _, _ = _count_model_data(nobs=30)
    mod = cls(endog, exog)
    params = np.array([0.1, 0.1, 0.1, 0.5])[: exog.shape[1] + mod.k_extra]
    with pytest.raises(ValueError, match="which"):
        mod.predict(params, which="foo")


def test_countmodel_predict_which_prob_not_available():
    # CountModel has no distribution, only mean and linear are available
    endog, exog, _, _ = _count_model_data(nobs=30)
    mod = CountModel(endog, exog)
    params = np.array([0.1, 0.1, 0.1])
    assert_allclose(mod.predict(params, which="lin"), exog @ params, rtol=1e-13)
    with pytest.raises(ValueError, match="which"):
        mod.predict(params, which="prob")


@pytest.mark.parametrize("cls, kwds, var_func", COUNT_MODEL_CASES)
def test_count_model_predict_which_moments(cls, kwds, var_func):
    # the predicted probabilities have to sum to one and have the predicted
    # mean and variance, with and without the offset and exposure of the model
    endog, exog, exposure, offset = _count_model_data(nobs=40)
    mod = cls(endog, exog, offset=offset, exposure=exposure, **kwds)
    params = np.array([0.1, 0.2, -0.1, 0.1])[: exog.shape[1] + mod.k_extra]
    alpha = params[-1]
    y_values = np.arange(1500)

    def check(pred_kwds, linpred):
        mu = np.exp(linpred)
        assert_allclose(mod.predict(params, which="mean", **pred_kwds), mu)
        assert_allclose(mod.predict(params, which="linear", **pred_kwds), linpred)
        var = var_func(mu, alpha)
        assert_allclose(mod.predict(params, which="var", **pred_kwds), var, rtol=1e-12)
        prob = mod.predict(params, which="prob", y_values=y_values, **pred_kwds)
        assert prob.shape == (len(mu), len(y_values))
        assert_allclose(prob.sum(1), 1, rtol=1e-8)
        # the tail of the distribution beyond y_values is negligible
        assert_allclose(prob @ y_values, mu, rtol=1e-7)
        second = (prob * (y_values - mu[:, None]) ** 2).sum(1)
        assert_allclose(second, var, rtol=1e-6)

        distr = mod.get_distribution(params, **pred_kwds)
        assert_allclose(np.squeeze(distr.mean()), mu, rtol=1e-12)
        assert_allclose(np.squeeze(distr.var()), var, rtol=1e-10)
        assert_allclose(distr.pmf(y_values[:200, None]).T, prob[:, :200], rtol=1e-10)

    linpred = exog @ params[:3] + np.log(exposure) + offset
    check({}, linpred)

    # new exog, with exposure and offset that are not those of the model
    exog_new = exog[3:13] * 1.1
    exposure_new = exposure[:10] + 0.1
    offset_new = offset[5:15]
    linpred_new = exog_new @ params[:3] + np.log(exposure_new) + offset_new
    check(
        {"exog": exog_new, "exposure": exposure_new, "offset": offset_new},
        linpred_new,
    )

    # in-sample, but exposure or offset replace those of the model
    check(
        {"exposure": exposure + 1},
        exog @ params[:3] + np.log(exposure + 1) + offset,
    )
    check(
        {"offset": offset - 1},
        exog @ params[:3] + np.log(exposure) + offset - 1,
    )


def test_negative_binomial_invalid_loglike_method():
    endog, exog, _, _ = _count_model_data(nobs=30)
    with pytest.raises(ValueError, match="Likelihood type"):
        NegativeBinomial(endog, exog, loglike_method="nb3")


@pytest.mark.parametrize("loglike_method, p", [("nb2", 2), ("nb1", 1)])
@pytest.mark.parametrize(
    "kwds", [{}, {"cov_type": "HC0", "demean": False}], ids=["nonrobust", "hc0"]
)
def test_negative_binomial_score_test_exog_extra(loglike_method, p, kwds):
    # score_test with exog_extra raised AttributeError. nb2 and nb1 are
    # NegativeBinomialP with p=2 and p=1, so the tests are the same.
    endog, exog, _, _ = _count_model_data(nobs=300)
    rng = np.random.default_rng(12267)
    extra = np.column_stack([exog[:, 1] ** 2, rng.standard_normal(300)])
    res_p = NegativeBinomialP(endog, exog, p=p).fit(method="newton", disp=0)
    params = res_p.params
    res = NegativeBinomial(endog, exog, loglike_method=loglike_method).fit(disp=0)
    for exog_extra in (extra, (extra, None), (None, extra[:, :1])):
        expected = res_p.score_test(
            exog_extra=exog_extra, params_constrained=params, **kwds
        )
        result = res.score_test(
            exog_extra=exog_extra, params_constrained=params, **kwds
        )
        assert_allclose(result.statistic, expected.statistic, rtol=1e-12)
        assert_allclose(result.pvalue, expected.pvalue, rtol=1e-12)
        assert result.k_constraint == expected.k_constraint

    # the statistic from the score and Hessian of the model with the extra
    # columns, which NegativeBinomial computes with its own formulas
    k = exog.shape[1]
    params_full = np.r_[params[:k], 0, 0, params[k]]
    mod_full = NegativeBinomial(
        endog, np.column_stack([exog, extra]), loglike_method=loglike_method
    )
    score = mod_full.score(params_full)
    expected = score @ np.linalg.solve(-mod_full.hessian(params_full), score)
    result = res.score_test(exog_extra=extra, params_constrained=params)
    assert_allclose(result.statistic, expected, rtol=1e-10)


@pytest.mark.parametrize("loglike_method", ["nb2", "nb1", "geometric"])
def test_negative_binomial_parameterization(loglike_method):
    # nb2 and nb1 are NegativeBinomialP with p=parameterization; geometric,
    # which has no alpha, is nb2 with alpha=1
    endog, exog, _, _ = _count_model_data(nobs=100)
    mod = NegativeBinomial(endog, exog, loglike_method=loglike_method)
    beta = np.array([0.5, 0.2, -0.1])
    if loglike_method == "geometric":
        assert mod.parameterization is None
        params, p, alpha = beta, 2, 1.0
    else:
        assert mod.parameterization == {"nb2": 2, "nb1": 1}[loglike_method]
        params, p, alpha = np.r_[beta, 0.7], mod.parameterization, 0.7
    mod_p = NegativeBinomialP(endog, exog, p=p)
    params_p = np.r_[beta, alpha]
    assert_allclose(mod.loglike(params), mod_p.loglike(params_p), rtol=1e-12)
    mu = np.exp(exog @ beta)
    var = mod.predict(params, which="var")
    assert_allclose(var, mu + alpha * mu**p, rtol=1e-12)


@pytest.mark.parametrize("loglike_method", ["nb2", "nb1"])
def test_negative_binomial_score_factor_endog(loglike_method):
    # score_factor with endog is that of the model with this endog, whose
    # score_obs is the complex-step derivative of loglikeobs
    endog, exog, _, _ = _count_model_data(nobs=100)
    endog_new = np.random.default_rng(12267).permutation(endog)
    params = np.array([0.5, 0.2, -0.1, 0.7])
    mod = NegativeBinomial(endog, exog, loglike_method=loglike_method)
    mod_new = NegativeBinomial(endog_new, exog, loglike_method=loglike_method)
    dparams, dalpha = mod.score_factor(params, endog=endog_new)
    score_obs = np.column_stack([dparams[:, None] * exog, dalpha])
    expected = mod_new.score_obs(params)
    # atol: the rounding error of the complex-step derivative is absolute
    atol = 1e-12 * np.abs(expected).max()
    assert_allclose(score_obs, expected, rtol=1e-10, atol=atol)
    assert not np.allclose(score_obs, mod.score_obs(params), rtol=1e-3)


def test_negative_binomial_geometric_score_test_exog_extra():
    endog, exog, _, _ = _count_model_data(nobs=100)
    res = NegativeBinomial(endog, exog, loglike_method="geometric").fit(disp=0)
    extra = exog[:, 1:2] ** 2
    with pytest.raises(NotImplementedError, match="geometric"):
        res.score_test(exog_extra=extra)
    with pytest.raises(NotImplementedError, match="geometric"):
        res.score_test(exog_extra=(extra, None))
    with pytest.raises(NotImplementedError, match="geometric"):
        res.model.hessian_factor(res.params)


@pytest.mark.parametrize(
    "n", [None, 3, [0, 2, 5], np.arange(4)], ids=["none", "int", "list", "array"]
)
@pytest.mark.parametrize("use_exog", [False, True])
def test_poisson_results_predict_prob(n, use_exog):
    endog, exog, exposure, offset = _count_model_data(nobs=60)
    res = Poisson(endog, exog, offset=offset, exposure=exposure).fit(disp=0)
    if use_exog:
        kwds = {"exog": exog[:7], "exposure": exposure[:7], "offset": offset[:7]}
        mu = np.exp(exog[:7] @ res.params + np.log(exposure[:7]) + offset[:7])
    else:
        kwds = {}
        mu = np.exp(exog @ res.params + np.log(exposure) + offset)
    prob = res.predict_prob(n=n, **kwds)
    counts = np.arange(endog.max() + 1) if n is None else np.atleast_1d(n)
    assert prob.shape == (len(mu), len(counts))
    assert_allclose(prob, stats.poisson.pmf(counts[None, :], mu[:, None]), rtol=1e-12)


@pytest.mark.parametrize("formula", [False, True])
def test_poisson_results_predict_prob_dataframe(formula):
    # With a DataFrame exog, predict returns a Series, which pandas 3 does not
    # index with [:, None]
    endog, exog, exposure, _ = _count_model_data(nobs=60)
    data = pd.DataFrame({"y": endog, "a": exog[:, 1], "b": exog[:, 2]})
    if formula:
        res = Poisson.from_formula("y ~ a + b", data).fit(disp=0)
        new = data.iloc[:7]
    else:
        exog_df = pd.DataFrame(exog, columns=["const", "a", "b"])
        res = Poisson(data["y"], exog_df).fit(disp=0)
        new = exog_df.iloc[:7]
    prob = res.predict_prob(exog=new, exposure=exposure[:7])
    mu = np.exp(exog[:7] @ np.asarray(res.params)) * exposure[:7]
    counts = np.arange(endog.max() + 1)
    assert isinstance(prob, np.ndarray)
    assert_allclose(prob, stats.poisson.pmf(counts[None, :], mu[:, None]), rtol=1e-12)


@pytest.mark.parametrize("cls, kwds", [(Poisson, {}), (NegativeBinomial, {})])
def test_count_model_derivatives_default_exog(cls, kwds):
    # The derivatives that are used by the margins use the exog of the model
    # if exog is not given. The delta method for the average marginal effect
    # has the standard error of get_margeff.
    from statsmodels.stats._delta_method import NonlinearDeltaCov
    from statsmodels.tools.numdiff import approx_fprime

    endog, exog, exposure, offset = _count_model_data(nobs=200)
    mod = cls(endog, exog, offset=offset, exposure=exposure, **kwds)
    res = mod.fit(disp=0)
    k = exog.shape[1]
    # predict with exog uses exposure one and offset zero
    mu = np.exp(exog @ res.params[:k])

    # derivative of the prediction with respect to the parameters, here for
    # the mean prediction, alpha does not enter the mean
    dpred = mod._derivative_predict(res.params).mean(0)
    dpred_num = approx_fprime(
        res.params[:k], lambda p: mod.predict(np.r_[p, res.params[k:]], exog).mean()
    )
    assert_allclose(dpred, dpred_num, rtol=1e-6)
    assert_allclose(dpred, (mu[:, None] * exog).mean(0), rtol=1e-12)

    def avg_margeff(params):
        return mod._derivative_exog(params).mean(0)

    assert_allclose(avg_margeff(res.params), mu.mean() * res.params[:k], rtol=1e-12)
    # get_margeff does not support an offset or exposure
    mod0 = cls(endog, exog, **kwds)
    res0 = mod0.fit(disp=0)

    def avg_margeff0(params):
        return mod0._derivative_exog(params).mean(0)

    marg = res0.get_margeff(at="overall")
    nlp = NonlinearDeltaCov(avg_margeff0, res0.params, res0.cov_params())
    # get_margeff excludes the constant
    assert_allclose(nlp.predicted()[1:k], marg.margeff, rtol=1e-12)
    assert_allclose(nlp.se_vectorized()[1:k], marg.margeff_se, rtol=1e-6)


def test_binary_pred_table_zeros():
    # see 2968
    nobs = 10
    y = np.zeros(nobs)
    y[[1, 3]] = 1

    res = Logit(y, np.ones(nobs)).fit(disp=0)
    expected = np.array([[8.0, 0.0], [2.0, 0.0]])
    assert_equal(res.pred_table(), expected)

    res = MNLogit(y, np.ones(nobs)).fit(disp=0)
    expected = np.array([[8.0, 0.0], [2.0, 0.0]])
    assert_equal(res.pred_table(), expected)


class TestGeneralizedPoisson_p2:
    # Test Generalized Poisson model

    @classmethod
    def setup_class(cls):
        data = load_randhie()
        data.exog = sm.add_constant(data.exog, prepend=False)
        mod = GeneralizedPoisson(data.endog, data.exog, p=2)
        cls.res1 = mod.fit(method="newton", disp=0)
        res2 = RandHIE.generalizedpoisson_gp2
        cls.res2 = res2

    def test_bse(self):
        assert_allclose(self.res1.bse, self.res2.bse, atol=1e-5)

    def test_params(self):
        assert_allclose(self.res1.params, self.res2.params, atol=1e-5)

    def test_alpha(self):
        assert_allclose(self.res1.lnalpha, self.res2.lnalpha)
        assert_allclose(self.res1.lnalpha_std_err, self.res2.lnalpha_std_err, atol=1e-5)

    def test_conf_int(self):
        assert_allclose(self.res1.conf_int(), self.res2.conf_int, atol=1e-3)

    def test_aic(self):
        assert_allclose(self.res1.aic, self.res2.aic)

    def test_bic(self):
        assert_allclose(self.res1.bic, self.res2.bic)

    def test_df(self):
        assert_equal(self.res1.df_model, self.res2.df_model)

    def test_llf(self):
        assert_allclose(self.res1.llf, self.res2.llf)

    def test_wald(self):
        result = self.res1.wald_test(np.eye(len(self.res1.params))[:-2], scalar=True)
        assert_allclose(result.statistic, self.res2.wald_statistic)
        assert_allclose(result.pvalue, self.res2.wald_pvalue, atol=1e-15)

    def test_t(self):
        unit_matrix = np.identity(self.res1.params.size)
        t_test = self.res1.t_test(unit_matrix)
        assert_allclose(self.res1.tvalues, t_test.tvalue)

    def test_jac(self):
        check_jac(self)

    def test_distr(self):
        check_distr(self.res1)


class TestGeneralizedPoisson_transparams:
    # Test Generalized Poisson model

    @classmethod
    def setup_class(cls):
        data = load_randhie()
        data.exog = sm.add_constant(data.exog, prepend=False)
        cls.res1 = GeneralizedPoisson(data.endog, data.exog, p=2).fit(
            method="newton", disp=0
        )
        res2 = RandHIE.generalizedpoisson_gp2
        cls.res2 = res2

    def test_bse(self):
        assert_allclose(self.res1.bse, self.res2.bse, atol=1e-5)

    def test_params(self):
        assert_allclose(self.res1.params, self.res2.params, atol=1e-5)

    def test_alpha(self):
        assert_allclose(self.res1.lnalpha, self.res2.lnalpha)
        assert_allclose(self.res1.lnalpha_std_err, self.res2.lnalpha_std_err, atol=1e-5)

    def test_conf_int(self):
        assert_allclose(self.res1.conf_int(), self.res2.conf_int, atol=1e-3)

    def test_aic(self):
        assert_allclose(self.res1.aic, self.res2.aic)

    def test_bic(self):
        assert_allclose(self.res1.bic, self.res2.bic)

    def test_df(self):
        assert_equal(self.res1.df_model, self.res2.df_model)

    def test_llf(self):
        assert_allclose(self.res1.llf, self.res2.llf)


# Reference values for mdvis on the exog of load_randhie plus a constant, in
# the order (exog, const), alpha last. bse excludes alpha.
# Source: R, MASS::glm.nb (nb2 coefficients, alpha = 1 / theta);
# glmmTMB::glmmTMB with family nbinom2 (bse, llf), nbinom1 (alpha is sigma)
# and genpois (variance sigma * mu, alpha = sqrt(sigma) - 1). gp2 are the
# stored values of RandHIE.generalizedpoisson_gp2.
RANDHIE_TRANSPARAMS_REF = {
    "nb2": {
        "params": [
            -0.0579469530277,
            -0.267787714919,
            0.0412060760536,
            -0.0381376799345,
            0.26891577038,
            0.0381637443562,
            -0.0441338820795,
            0.0172521837076,
            0.17796079435,
            0.663556089748,
            1 / 0.773423112733,
        ],
        "bse": [
            0.00608972566899,
            0.0226930867963,
            0.00414699285205,
            0.00339951515685,
            0.0299450932548,
            0.00146318588172,
            0.020052287744,
            0.0361450764034,
            0.0742612779163,
            0.0247709626593,
        ],
        "llf": -43383.6620766,
    },
    "nb1": {
        "params": [
            -0.0653168319733,
            -0.296022876536,
            0.0411865812964,
            -0.032028771071,
            0.190662068851,
            0.031871663158,
            -0.0332533391419,
            -0.0485053642765,
            0.111807930734,
            0.757277787113,
            3.73115427174,
        ],
        "bse": [
            0.00536044347065,
            0.0197006077539,
            0.00335806493925,
            0.00301158750337,
            0.0238002086531,
            0.00107378575167,
            0.0167181651537,
            0.0298048139032,
            0.0546887438036,
            0.02147278863,
        ],
        "llf": -43278.7561292,
    },
    "gp1": {
        "params": [
            -0.0670535024144,
            -0.305083931556,
            0.0417483992738,
            -0.0324343239915,
            0.183572540009,
            0.0319362538745,
            -0.034261519045,
            -0.0553773845754,
            0.0995047388019,
            0.762437937535,
            np.sqrt(5.35711279393) - 1,
        ],
        "bse": [
            0.00533503069301,
            0.01960138337,
            0.00333094080452,
            0.00299687633599,
            0.0237265984623,
            0.00106771088328,
            0.0165732950235,
            0.0297196815853,
            0.0551620033336,
            0.0216145564725,
        ],
        "llf": -43096.5065487,
    },
}


@pytest.mark.parametrize(
    "model_class, kwds, ref",
    [
        (NegativeBinomialP, {"p": 2}, "nb2"),
        (NegativeBinomialP, {"p": 1}, "nb1"),
        (GeneralizedPoisson, {"p": 1}, "gp1"),
        (GeneralizedPoisson, {"p": 2}, "gp2"),
    ],
    ids=["nbp2", "nbp1", "gp1", "gp2"],
)
def test_count_use_transparams_bfgs(model_class, kwds, ref):
    # use_transparams with a gradient method must find the same maximum
    # likelihood estimate as the fit in terms of alpha
    data = load_randhie()
    exog = sm.add_constant(data.exog, prepend=False)
    mod = model_class(data.endog, exog, **kwds)
    res = mod.fit(method="bfgs", maxiter=100, disp=0, use_transparams=True)
    res_plain = mod.fit(method="bfgs", maxiter=100, disp=0, use_transparams=False)

    if ref == "gp2":
        ref_gp2 = RandHIE.generalizedpoisson_gp2
        ref = {"params": ref_gp2.params, "bse": ref_gp2.bse[:-1], "llf": ref_gp2.llf}
    else:
        ref = RANDHIE_TRANSPARAMS_REF[ref]

    assert res.mle_retvals["converged"]
    # params are alpha and not log(alpha) and the transformation is switched
    # off after the fit
    assert not mod._transparams
    # the references are from other optimizers: rtol is above the precision
    # of the bfgs estimates
    assert_allclose(res.params, ref["params"], rtol=2e-3)
    assert_allclose(res.bse[:-1], ref["bse"], rtol=2e-3)
    assert_allclose(res.llf, ref["llf"], rtol=1e-8)
    assert_allclose(res.params, res_plain.params, rtol=1e-3)
    assert_allclose(res.bse, res_plain.bse, rtol=1e-3)
    assert_allclose(res.llf, res_plain.llf, rtol=1e-8)


@pytest.mark.parametrize(
    "model_class, kwds",
    [(NegativeBinomialP, {"p": 2}), (GeneralizedPoisson, {"p": 1})],
    ids=["nbp2", "gp1"],
)
def test_count_use_transparams_start_params(model_class, kwds):
    # start_params are given with alpha, as for the fit without
    # transformation, and the log is taken internally. Starting at the
    # estimate, one iteration must not move away from it.
    data = load_randhie()
    exog = sm.add_constant(data.exog, prepend=False)
    mod = model_class(data.endog, exog, **kwds)
    res_plain = mod.fit(method="bfgs", maxiter=100, disp=0, use_transparams=False)
    start = res_plain.params.copy()
    res = mod.fit(
        start_params=start,
        method="bfgs",
        maxiter=1,
        disp=0,
        use_transparams=True,
    )
    # the user's start_params are not modified
    assert_allclose(start, res_plain.params, rtol=1e-14)
    assert_allclose(res.params, res_plain.params, rtol=1e-5)


@pytest.mark.parametrize(
    "model_class, kwds",
    [(NegativeBinomialP, {"p": 2}), (GeneralizedPoisson, {"p": 1})],
    ids=["nbp2", "gp1"],
)
def test_count_use_transparams_score(model_class, kwds):
    # The optimizer uses the score in terms of log(alpha). The check is in
    # the callback, where the model works with log(alpha) during the fit, at
    # the iterates, which are away from the estimate and its zero score.
    from statsmodels.tools.numdiff import approx_fprime

    data = load_randhie()
    exog = sm.add_constant(data.exog, prepend=False)
    mod = model_class(data.endog, exog, **kwds)
    scores = []

    def callback(params):
        scores.append(
            (mod.score(params), approx_fprime(params, mod.loglike, centered=True))
        )

    with pytest.warns(ConvergenceWarning):
        mod.fit(
            method="bfgs",
            maxiter=3,
            disp=0,
            use_transparams=True,
            callback=callback,
        )
    assert len(scores) > 0
    for score, score_num in scores:
        # atol: the numerical derivative of a loglikelihood of about 4e4 has
        # an error of about 1e-5
        assert_allclose(score, score_num, rtol=1e-5, atol=1e-3)


# fit optimizes over log(alpha): NegativeBinomial nb1 and nb2,
# NegativeBinomialP and ZeroInflatedNegativeBinomialP with every method except
# newton and ncg, GeneralizedPoisson with use_transparams
LOG_ALPHA_CASES = [
    pytest.param(NegativeBinomial, {}, {}, id="nb2"),
    pytest.param(NegativeBinomial, {"loglike_method": "nb1"}, {}, id="nb1"),
    pytest.param(GeneralizedPoisson, {"p": 1}, {"use_transparams": True}, id="gp1"),
    pytest.param(GeneralizedPoisson, {"p": 2}, {"use_transparams": True}, id="gp2"),
    pytest.param(NegativeBinomialP, {"p": 1}, {"use_transparams": True}, id="nbp1"),
    pytest.param(NegativeBinomialP, {"p": 2}, {"use_transparams": True}, id="nbp2"),
    pytest.param(NegativeBinomialP, {"p": 1.5}, {}, id="nbp1.5-default"),
]
# These data have no zero inflation: the Hessian of the zero-inflated model
# is singular at the start_params of test_count_log_alpha_cov_params_at_start
LOG_ALPHA_CASES_ZI = LOG_ALPHA_CASES + [
    pytest.param(ZeroInflatedNegativeBinomialP, {"p": 2}, {}, id="zinbp2"),
]


@pytest.mark.parametrize("model_class, kwds, fit_kwds", LOG_ALPHA_CASES_ZI)
def test_count_log_alpha_hessian(model_class, kwds, fit_kwds):
    # The optimizer uses the Hessian in terms of log(alpha), consistent with
    # the score (#3747). As for the score above, the check is in the
    # callback, at the iterates, where the score is not zero.
    from statsmodels.tools.numdiff import approx_hess3

    endog, exog, _, _ = _count_model_data()
    mod = model_class(endog, exog, **kwds)
    hessians = []

    def callback(params):
        hessians.append((mod.hessian(params), approx_hess3(params, mod.loglike)))

    with pytest.warns(ConvergenceWarning):
        mod.fit(
            method="bfgs",
            maxiter=3,
            disp=0,
            callback=callback,
            skip_hessian=True,
            **fit_kwds,
        )
    assert len(hessians) > 0
    for hess, hess_num in hessians:
        # atol: the numerical Hessian of a loglikelihood of about -600 has an
        # absolute error of up to about 5e-4 here
        assert_allclose(hess, hess_num, rtol=1e-5, atol=2e-3)


@pytest.mark.parametrize("loglike_method", ["nb2", "nb1"])
def test_negbin_fit_dogleg(loglike_method):
    # dogleg uses the Hessian. With the Hessian in terms of alpha, while the
    # optimizer works with log(alpha), it stopped far from the maximum (#3747)
    endog, exog, _, _ = _count_model_data()
    mod = NegativeBinomial(endog, exog, loglike_method=loglike_method)
    res_newton = mod.fit(method="newton", disp=0)
    res = mod.fit(method="minimize", min_method="dogleg", gtol=1e-8, disp=0)
    assert res.mle_retvals["converged"]
    # both are at the interior maximum, about 1e-12 apart here, the
    # tolerance allows for other platforms
    assert_allclose(res.params, res_newton.params, rtol=1e-6)
    assert_allclose(res.bse, res_newton.bse, rtol=1e-6)
    assert_allclose(res.llf, res_newton.llf, rtol=1e-12)


@pytest.mark.parametrize("model_class, kwds, fit_kwds", LOG_ALPHA_CASES_ZI)
def test_count_log_alpha_cov_params(model_class, kwds, fit_kwds):
    # After the fit over log(alpha), the covariance of the parameters is the
    # inverse of the negative Hessian with respect to alpha at the estimate,
    # as in the fit over alpha, and there is none with skip_hessian
    endog, exog, _, _ = _count_model_data()
    mod = model_class(endog, exog, **kwds)
    res = mod.fit(method="bfgs", maxiter=200, disp=0, **fit_kwds)
    cov = np.linalg.inv(-mod.hessian(res.params))
    assert_allclose(res.cov_params(), cov, rtol=1e-10)

    res_skip = mod.fit(
        method="bfgs", maxiter=200, disp=0, skip_hessian=True, **fit_kwds
    )
    assert_allclose(res_skip.params, res.params, rtol=1e-13)
    assert np.all(np.isnan(res_skip.bse))


@pytest.mark.parametrize("model_class, kwds, fit_kwds", LOG_ALPHA_CASES)
@pytest.mark.parametrize(
    "alpha, invertible",
    [pytest.param(0.05, True, id="alpha0.05"), pytest.param(10.0, False, id="alpha10")],
)
def test_count_log_alpha_cov_params_at_start(
    model_class, kwds, fit_kwds, alpha, invertible
):
    # With maxiter=0 the results are at start_params. The covariance is from
    # the Hessian with respect to alpha. Here, at alpha=0.05, it is negative
    # definite, but the Hessian with respect to log(alpha) is not; at
    # alpha=10 it is the reverse.
    from statsmodels.tools.sm_exceptions import HessianInversionWarning

    endog, exog, _, _ = _count_model_data()
    mod = model_class(endog, exog, **kwds)
    start = mod.fit(method="newton", disp=0).params
    start[-1] = alpha
    hessian = mod.hessian(start)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = mod.fit(start_params=start, method="bfgs", maxiter=0, disp=0, **fit_kwds)
    categories = {w.category for w in caught}
    assert_allclose(res.params, start, rtol=1e-14)
    if invertible:
        assert len(caught) == 1
        assert categories == {ConvergenceWarning}
        assert_allclose(res.cov_params(), np.linalg.inv(-hessian), rtol=1e-10)
    else:
        assert len(caught) == 2
        assert categories == {ConvergenceWarning, HessianInversionWarning}
        assert np.all(np.isnan(res.bse))


class TestGeneralizedPoisson_p1:
    # Test Generalized Poisson model

    @classmethod
    def setup_class(cls):
        cls.data = load_randhie()
        cls.data.exog = sm.add_constant(cls.data.exog, prepend=False)
        cls.res1 = GeneralizedPoisson(cls.data.endog, cls.data.exog, p=1).fit(
            method="newton", disp=0
        )

    def test_llf(self):
        poisson_llf = sm.Poisson(self.data.endog, self.data.exog).loglike(
            self.res1.params[:-1]
        )
        genpoisson_llf = sm.GeneralizedPoisson(
            self.data.endog, self.data.exog, p=1
        ).loglike(list(self.res1.params[:-1]) + [0])
        assert_allclose(genpoisson_llf, poisson_llf)

    def test_score(self):
        poisson_score = sm.Poisson(self.data.endog, self.data.exog).score(
            self.res1.params[:-1]
        )
        genpoisson_score = sm.GeneralizedPoisson(
            self.data.endog, self.data.exog, p=1
        ).score(list(self.res1.params[:-1]) + [0])
        assert_allclose(genpoisson_score[:-1], poisson_score, atol=1e-9)

    def test_hessian(self):
        poisson_score = sm.Poisson(self.data.endog, self.data.exog).hessian(
            self.res1.params[:-1]
        )
        genpoisson_score = sm.GeneralizedPoisson(
            self.data.endog, self.data.exog, p=1
        ).hessian(list(self.res1.params[:-1]) + [0])
        assert_allclose(genpoisson_score[:-1, :-1], poisson_score, atol=1e-10)

    def test_t(self):
        unit_matrix = np.identity(self.res1.params.size)
        t_test = self.res1.t_test(unit_matrix)
        assert_allclose(self.res1.tvalues, t_test.tvalue)

    def test_fit_regularized(self):
        model = self.res1.model

        # do not penalize constant and dispersion parameter
        alpha = np.ones(len(self.res1.params))
        alpha[-2:] = 0
        # the first prints currently a warning, irrelevant here
        # the QC check of the SLSQP solution can fail, it depends on scipy
        with warns_or_none(ConvergenceWarning, match=QC_MATCH):
            res_reg1 = model.fit_regularized(alpha=alpha * 0.01, disp=0)
        res_reg2 = model.fit_regularized(alpha=alpha * 100, disp=0)
        res_reg3 = model.fit_regularized(alpha=alpha * 1000, disp=0)

        assert_allclose(res_reg1.params, self.res1.params, atol=5e-5)
        assert_allclose(res_reg1.bse, self.res1.bse, atol=1e-5)

        # check shrinkage, regression numbers
        assert_allclose(
            (self.res1.params[:-2] ** 2).mean(), 0.016580955543320779, rtol=1e-5
        )
        assert_allclose(
            (res_reg1.params[:-2] ** 2).mean(), 0.016580734975068664, rtol=1e-5
        )
        assert_allclose(
            (res_reg2.params[:-2] ** 2).mean(), 0.010672558641545994, rtol=1e-5
        )
        assert_allclose(
            (res_reg3.params[:-2] ** 2).mean(), 0.00035544919793048415, rtol=1e-5
        )

    def test_init_kwds(self):
        kwds = self.res1.model._get_init_kwds()
        assert_("p" in kwds)
        assert_equal(kwds["p"], 1)

    def test_distr(self):
        check_distr(self.res1)


class TestGeneralizedPoisson_underdispersion:

    @classmethod
    def setup_class(cls):
        cls.expected_params = [1, -0.5, -0.05]
        rs = np.random.RandomState(1234)
        nobs = 200
        exog = np.ones((nobs, 2))
        exog[: nobs // 2, 1] = 2
        mu_true = np.exp(exog.dot(cls.expected_params[:-1]))
        cls.endog = sm.distributions.genpoisson_p.rvs(
            mu_true,
            cls.expected_params[-1],
            1,
            size=len(mu_true),
            random_state=rs,
        )
        model_gp = sm.GeneralizedPoisson(cls.endog, exog, p=1)
        cls.res = model_gp.fit(
            method="nm", xtol=1e-6, maxiter=5000, maxfun=5000, disp=0
        )

    def test_basic(self):
        res = self.res
        endog = res.model.endog
        # check random data generation, regression test
        assert_allclose(endog.mean(), 1.42, rtol=1e-3)
        assert_allclose(endog.var(), 1.2836, rtol=1e-3)

        # check estimation
        assert_allclose(res.params, self.expected_params, atol=0.07, rtol=0.1)
        assert_(res.mle_retvals["converged"] is True)
        assert_allclose(res.mle_retvals["fopt"], 1.418753161722015, rtol=0.01)

    def test_newton(self):
        # check newton optimization with start_params
        res = self.res
        res2 = res.model.fit(start_params=res.params, method="newton", disp=0)
        assert_allclose(
            res.model.score(res.params), np.zeros(len(res2.params)), atol=0.01
        )
        assert_allclose(
            res.model.score(res2.params), np.zeros(len(res2.params)), atol=1e-10
        )
        assert_allclose(res.params, res2.params, atol=1e-4)

    def test_mean_var(self):
        assert_allclose(
            self.res.predict().mean(), self.endog.mean(), atol=1e-1, rtol=1e-1
        )

        assert_allclose(
            self.res.predict().mean() * self.res._dispersion_factor.mean(),
            self.endog.var(),
            atol=2e-1,
            rtol=2e-1,
        )

    def test_predict_prob(self):
        res = self.res
        endog = res.model.endog
        freq = np.bincount(endog.astype(int))

        pr = res.predict(which="prob")
        pr2 = sm.distributions.genpoisson_p.pmf(
            np.arange(6)[:, None], res.predict(), res.params[-1], 1
        ).T
        assert_allclose(pr, pr2, rtol=1e-10, atol=1e-10)

        expected = pr.sum(0)
        # add expected obs from right tail to last bin
        expected[-1] += pr.shape[0] - expected.sum()
        # scipy requires observed and expected add to the same at rtol=1e-8
        assert_allclose(freq.sum(), expected.sum(), rtol=1e-13)

        from scipy import stats

        chi2 = stats.chisquare(freq, expected)
        # numbers are regression test, we should not reject
        assert_allclose(chi2[:], (0.5511787456691261, 0.9901293016678583), rtol=0.01)

    def test_jac(self):
        check_jac(self, res=self.res)

    def test_distr(self):
        check_distr(self.res)

    def test_use_transparams(self):
        # alpha > 0 imposed on underdispersed data: the dispersion goes to
        # zero and the model to Poisson, which has the same loglikelihood at
        # the same mean parameters. The default starting value of the
        # dispersion is negative here and has to be positive in log(alpha).
        mod = self.res.model
        res_poi = sm.Poisson(self.endog, mod.exog).fit(disp=0)
        res = mod.fit(method="bfgs", maxiter=200, disp=0, use_transparams=True)
        assert res.mle_retvals["converged"]
        assert res.params[-1] >= 0
        assert_allclose(res.params[:-1], res_poi.params, rtol=1e-3)
        assert_allclose(res.llf, res_poi.llf, rtol=1e-5)


GP_NBP_CASES = [
    pytest.param(GeneralizedPoisson, {"p": 1}, id="gp1"),
    pytest.param(GeneralizedPoisson, {"p": 2}, id="gp2"),
    pytest.param(NegativeBinomialP, {"p": 2}, id="nbp2"),
    pytest.param(NegativeBinomialP, {"p": 1}, id="nbp1"),
]


@pytest.mark.parametrize("cls, kwds", GP_NBP_CASES)
def test_gp_nbp_fit_use_transparams_nm(cls, kwds):
    # use_transparams optimizes over lnalpha, the results are for alpha
    endog, exog, _, _ = _count_model_data(nobs=500, seed=9876)
    mod = cls(endog, exog, **kwds)
    res0 = mod.fit(method="newton", disp=0)
    res1 = mod.fit(
        method="nm",
        use_transparams=True,
        disp=0,
        maxiter=4000,
        maxfun=8000,
        xtol=1e-10,
        ftol=1e-14,
    )
    assert res1.mle_retvals["converged"]
    # alpha is not transformed after the fit
    assert not mod._transparams
    assert_allclose(res1.llf, mod.loglike(res1.params), rtol=1e-13)
    # both are at the interior maximum. Nelder-Mead stops at a relative
    # distance of 1e-5 or less from it, a tolerance of 1e-4 is generous.
    assert_allclose(res1.params, res0.params, rtol=1e-4)
    assert_allclose(res1.llf, res0.llf, rtol=1e-9)
    assert_allclose(res1.bse, res0.bse, rtol=1e-3)


@pytest.mark.parametrize("cls, kwds", GP_NBP_CASES)
def test_gp_nbp_fit_use_transparams_ignored(cls, kwds):
    # newton and ncg do not use the transformation
    endog, exog, _, _ = _count_model_data(nobs=200)
    mod = cls(endog, exog, **kwds)
    res0 = mod.fit(method="newton", disp=0)
    with pytest.warns(RuntimeWarning, match="use_transparams"):
        res1 = mod.fit(method="newton", use_transparams=True, disp=0)
    assert_allclose(res1.params, res0.params, rtol=1e-12)
    assert_allclose(res1.bse, res0.bse, rtol=1e-10)


def test_nbp_fit_use_transparams_not_bool():
    # a value that is not a bool is converted to one with a FutureWarning
    endog, exog, _, _ = _count_model_data(nobs=200)
    mod = NegativeBinomialP(endog, exog, p=2)
    res0 = mod.fit(method="bfgs", use_transparams=False, disp=0)
    with pytest.warns(FutureWarning, match="use_transparams"):
        res1 = mod.fit(method="bfgs", use_transparams=0.0, disp=0)
    assert_allclose(res1.params, res0.params, rtol=1e-12)


@pytest.mark.parametrize("cls, kwds", GP_NBP_CASES)
def test_gp_nbp_fit_callback(cls, kwds):
    endog, exog, _, _ = _count_model_data(nobs=200)
    mod = cls(endog, exog, **kwds)
    iterates = []
    res = mod.fit(method="bfgs", callback=lambda x: iterates.append(x.copy()), disp=0)
    assert len(iterates) > 1
    # the last iterate is the estimate. The callback gets the parameters of
    # the optimizer, with log(alpha) in the fit of NegativeBinomialP over it.
    last = iterates[-1]
    if cls is NegativeBinomialP:
        last[-1] = np.exp(last[-1])
    assert_allclose(last, res.params, rtol=1e-12)


@pytest.mark.parametrize("cls, kwds", GP_NBP_CASES)
def test_gp_nbp_fit_offset_exposure(cls, kwds):
    # starting values come from a Poisson fit with the offset and exposure of
    # the model, the estimate is at an interior maximum of the loglikelihood
    endog, exog, exposure, offset = _count_model_data(nobs=300)
    mod1 = cls(endog, exog, exposure=exposure, offset=offset, **kwds)
    mod2 = cls(endog, exog, offset=np.log(exposure) + offset, **kwds)
    res1 = mod1.fit(method="newton", disp=0)
    res2 = mod2.fit(method="newton", disp=0)
    assert res1.mle_retvals["converged"]
    # the score is of the order of the number of observations away from
    # the maximum for parameters that are off by 0.01
    assert_allclose(mod1.score(res1.params), 0, atol=1e-6)
    assert_allclose(res1.params, res2.params, rtol=1e-8)
    assert_allclose(res1.bse, res2.bse, rtol=1e-8)
    assert_allclose(res1.llf, res2.llf, rtol=1e-12)
    # without the exposure and offset the estimates are different
    res3 = cls(endog, exog, **kwds).fit(method="newton", disp=0)
    assert np.abs(res3.params[:-1] - res1.params[:-1]).max() > 0.05


@pytest.mark.parametrize(
    "cls, kwds",
    GP_NBP_CASES
    + [
        pytest.param(NegativeBinomial, {}, id="nb2"),
        pytest.param(NegativeBinomial, {"loglike_method": "nb1"}, id="nb1"),
    ],
)
@pytest.mark.parametrize("use_start", [False, True])
def test_gp_nbp_nb_fit_regularized_scalar_alpha(cls, kwds, use_start):
    # a scalar penalty weight applies to the regression parameters, not to
    # the dispersion parameter
    endog, exog, exposure, offset = _count_model_data(nobs=300, seed=7654)
    mod = cls(endog, exog, offset=offset, exposure=exposure, **kwds)
    k_params = exog.shape[1] + 1
    start = {}
    if use_start:
        start["start_params"] = mod.fit(disp=0).params
    weights = np.full(k_params, 100.0)
    weights[-1] = 0
    with warns_or_none(ConvergenceWarning, match=QC_MATCH):
        res_vec = mod.fit_regularized(alpha=weights, disp=0, **start)
    with warns_or_none(ConvergenceWarning, match=QC_MATCH):
        res_sc = mod.fit_regularized(alpha=100.0, disp=0, **start)
    assert_allclose(res_sc.params, res_vec.params, rtol=1e-10)
    # the penalty is large enough to trim the slope parameters, the
    # dispersion parameter is not penalized, it is not trimmed
    assert res_sc.trimmed[1:-1].all()
    assert not res_sc.trimmed[-1]
    assert_allclose(res_sc.params[1:-1], 0, atol=1e-12)
    assert res_sc.params[-1] > 0


@pytest.mark.parametrize("cls, kwds", GP_NBP_CASES)
def test_gp_nbp_fit_regularized_no_penalty(cls, kwds):
    # fit_regularized with alpha=0 is maximum likelihood
    endog, exog, exposure, _ = _count_model_data(nobs=300, seed=7654)
    mod = cls(endog, exog, exposure=exposure, **kwds)
    res = mod.fit(method="newton", disp=0)
    with warns_or_none(ConvergenceWarning, match=QC_MATCH):
        res_reg = mod.fit_regularized(alpha=0, disp=0)
    # the optimizers of fit_regularized stop with tolerance 1e-6 in the
    # parameters at the interior optimum
    assert_allclose(res_reg.params, res.params, rtol=2e-4)
    assert_allclose(res_reg.llf, res.llf, rtol=1e-8)


class TestNegativeBinomialPNB2Newton(CheckNegBinMixin, CheckModelResults):

    @classmethod
    def setup_class(cls):
        data = load_randhie()
        exog = sm.add_constant(data.exog, prepend=False)
        mod = NegativeBinomialP(data.endog, exog, p=2)
        cls.res1 = mod.fit(method="newton", disp=0)
        res2 = RandHIE.negativebinomial_nb2_bfgs
        cls.res2 = res2

    # NOTE: The bse is much closer precitions to stata
    def test_bse(self):
        assert_allclose(self.res1.bse, self.res2.bse, atol=1e-3, rtol=1e-3)

    def test_params(self):
        assert_allclose(self.res1.params, self.res2.params, atol=1e-7)

    def test_alpha(self):
        assert isinstance(self.res1.bse, np.ndarray)  # attaches alpha_std_err
        assert_allclose(self.res1.lnalpha, self.res2.lnalpha)
        assert_allclose(self.res1.lnalpha_std_err, self.res2.lnalpha_std_err, atol=1e-7)

    def test_conf_int(self):
        assert_allclose(self.res1.conf_int(), self.res2.conf_int, atol=1e-3, rtol=1e-3)

    def test_zstat(self):
        # R uses the expected information matrix
        assert_allclose(self.res1.tvalues[:-1], self.res2.z, rtol=0.03)

    def test_fittedvalues(self):
        assert_allclose(self.res1.fittedvalues[:10], self.res2.fittedvalues[:10])

    def test_predict(self):
        assert_allclose(self.res1.predict()[:10], np.exp(self.res2.fittedvalues[:10]))

    def test_predict_xb(self):
        assert_allclose(
            self.res1.predict(which="linear")[:10], self.res2.fittedvalues[:10]
        )


class TestNegativeBinomialPNB1Newton(CheckNegBinMixin, CheckModelResults):

    @classmethod
    def setup_class(cls):
        data = load_randhie()
        exog = sm.add_constant(data.exog, prepend=False)
        mod = NegativeBinomialP(data.endog, exog, p=1)
        cls.res1 = mod.fit(method="newton", maxiter=100, disp=0)
        res2 = RandHIE.negativebinomial_nb1_bfgs
        cls.res2 = res2

    def test_zstat(self):
        assert_allclose(self.res1.tvalues, self.res2.z, atol=5e-3, rtol=5e-3)

    def test_lnalpha(self):
        assert isinstance(self.res1.bse, np.ndarray)  # attaches alpha_std_err
        assert_allclose(self.res1.lnalpha, self.res2.lnalpha)
        assert_allclose(self.res1.lnalpha_std_err, self.res2.lnalpha_std_err)

    def test_params(self):
        assert_allclose(self.res1.params, self.res2.params)

    def test_conf_int(self):
        # the bse for alpha is not high precision from the hessian
        # approximation
        assert_allclose(self.res1.conf_int(), self.res2.conf_int, atol=1e-3, rtol=1e-3)

    def test_predict(self):
        assert_allclose(
            self.res1.predict()[:10],
            np.exp(self.res2.fittedvalues[:10]),
            atol=1e-3,
            rtol=1e-3,
        )

    def test_predict_xb(self):
        assert_allclose(
            self.res1.predict(which="linear")[:10],
            self.res2.fittedvalues[:10],
            atol=1e-3,
            rtol=1e-3,
        )


class TestNegativeBinomialPNB2BFGS(CheckNegBinMixin, CheckModelResults):

    @classmethod
    def setup_class(cls):
        data = load_randhie()
        exog = sm.add_constant(data.exog, prepend=False)
        cls.res1 = NegativeBinomialP(data.endog, exog, p=2).fit(
            method="bfgs", disp=0, maxiter=1000
        )
        res2 = RandHIE.negativebinomial_nb2_bfgs
        cls.res2 = res2

    # NOTE: The bse is much closer precitions to stata
    def test_bse(self):
        assert_allclose(self.res1.bse, self.res2.bse, atol=1e-3, rtol=1e-3)

    def test_params(self):
        assert_allclose(self.res1.params, self.res2.params, atol=1e-3, rtol=1e-3)

    def test_alpha(self):
        assert isinstance(self.res1.bse, np.ndarray)  # attaches alpha_std_err
        assert_allclose(self.res1.lnalpha, self.res2.lnalpha, atol=1e-5, rtol=1e-5)
        assert_allclose(
            self.res1.lnalpha_std_err, self.res2.lnalpha_std_err, atol=1e-5, rtol=1e-5
        )

    def test_conf_int(self):
        assert_allclose(self.res1.conf_int(), self.res2.conf_int, atol=1e-3, rtol=1e-3)

    def test_zstat(self):
        # R uses the expected information matrix
        assert_allclose(self.res1.tvalues[:-1], self.res2.z, rtol=0.03)

    def test_fittedvalues(self):
        assert_allclose(
            self.res1.fittedvalues[:10],
            self.res2.fittedvalues[:10],
            atol=1e-4,
            rtol=1e-4,
        )

    def test_predict(self):
        assert_allclose(
            self.res1.predict()[:10],
            np.exp(self.res2.fittedvalues[:10]),
            atol=1e-3,
            rtol=1e-3,
        )

    def test_predict_xb(self):
        assert_allclose(
            self.res1.predict(which="linear")[:10],
            self.res2.fittedvalues[:10],
            atol=1e-3,
            rtol=1e-3,
        )


class TestNegativeBinomialPNB1BFGS(CheckNegBinMixin, CheckModelResults):

    @classmethod
    def setup_class(cls):
        data = load_randhie()
        exog = sm.add_constant(data.exog, prepend=False)
        cls.res1 = NegativeBinomialP(data.endog, exog, p=1).fit(
            method="bfgs", maxiter=100, disp=0
        )
        res2 = RandHIE.negativebinomial_nb1_bfgs
        cls.res2 = res2

    def test_bse(self):
        assert_allclose(self.res1.bse, self.res2.bse, atol=5e-3, rtol=5e-3)

    def test_aic(self):
        assert_allclose(self.res1.aic, self.res2.aic, atol=0.5, rtol=0.5)

    def test_bic(self):
        assert_allclose(self.res1.bic, self.res2.bic, atol=0.5, rtol=0.5)

    def test_llf(self):
        assert_allclose(self.res1.llf, self.res2.llf, atol=1e-3, rtol=1e-3)

    def test_llr(self):
        assert_allclose(self.res1.llf, self.res2.llf, atol=1e-3, rtol=1e-3)

    def test_zstat(self):
        assert_allclose(self.res1.tvalues, self.res2.z, atol=0.5, rtol=0.5)

    def test_lnalpha(self):
        assert_allclose(self.res1.lnalpha, self.res2.lnalpha, atol=1e-3, rtol=1e-3)
        assert_allclose(
            self.res1.lnalpha_std_err, self.res2.lnalpha_std_err, atol=1e-3, rtol=1e-3
        )

    def test_params(self):
        assert_allclose(self.res1.params, self.res2.params, atol=5e-2, rtol=5e-2)

    def test_conf_int(self):
        # the bse for alpha is not high precision from the hessian
        # approximation
        assert_allclose(self.res1.conf_int(), self.res2.conf_int, atol=5e-2, rtol=5e-2)

    def test_predict(self):
        assert_allclose(
            self.res1.predict()[:10],
            np.exp(self.res2.fittedvalues[:10]),
            atol=5e-3,
            rtol=5e-3,
        )

    def test_predict_xb(self):
        assert_allclose(
            self.res1.predict(which="linear")[:10],
            self.res2.fittedvalues[:10],
            atol=5e-3,
            rtol=5e-3,
        )

    def test_init_kwds(self):
        kwds = self.res1.model._get_init_kwds()
        assert_("p" in kwds)
        assert_equal(kwds["p"], 1)


class TestNegativeBinomialPL1Compatability(CheckL1Compatability):
    @classmethod
    def setup_class(cls):
        cls.kvars = 10  # Number of variables
        cls.m = 7  # Number of unregularized parameters
        rand_data = load_randhie()
        rand_data.endog = np.asarray(rand_data.endog)
        rand_data.exog = np.asarray(rand_data.exog, dtype=float)
        rand_exog = rand_data.exog.view(float).reshape(len(rand_data.exog), -1)
        rand_exog_st = (rand_exog - rand_exog.mean(0)) / rand_exog.std(0)
        rand_exog = sm.add_constant(rand_exog_st, prepend=True)
        # Drop some columns and do an unregularized fit
        exog_no_PSI = rand_exog[:, : cls.m]
        mod_unreg = sm.NegativeBinomialP(rand_data.endog, exog_no_PSI)
        cls.res_unreg = mod_unreg.fit(method="newton", disp=0)
        # Do a regularized fit with alpha, effectively dropping the last column
        alpha = 10 * len(rand_data.endog) * np.ones(cls.kvars + 1)
        alpha[: cls.m] = 0
        alpha[-1] = 0  # do not penalize alpha

        mod_reg = sm.NegativeBinomialP(rand_data.endog, rand_exog)
        cls.res_reg = mod_reg.fit_regularized(
            method="l1",
            alpha=alpha,
            disp=False,
            acc=1e-10,
            maxiter=2000,
            trim_mode="auto",
        )
        cls.k_extra = 1  # 1 extra parameter in nb2


class TestNegativeBinomialPPredictProb:

    def test_predict_prob_p1(self):
        expected_params = [1, -0.5]
        rs = np.random.RandomState(1234)
        nobs = 200
        exog = np.ones((nobs, 2))
        exog[: nobs // 2, 1] = 2
        mu_true = np.exp(exog.dot(expected_params))
        alpha = 0.05
        size = 1.0 / alpha * mu_true
        prob = size / (size + mu_true)
        endog = nbinom.rvs(size, prob, size=len(mu_true), random_state=rs)

        res = sm.NegativeBinomialP(endog, exog).fit(disp=0)

        mu = res.predict()
        size = 1.0 / alpha * mu
        prob = size / (size + mu)

        probs = res.predict(which="prob")
        assert_allclose(
            probs, nbinom.pmf(np.arange(8)[:, None], size, prob).T, atol=1e-2, rtol=1e-2
        )

        probs_ex = res.predict(exog=exog[[0, -1]], which="prob")
        assert_allclose(probs_ex, probs[[0, -1]], rtol=1e-10, atol=1e-15)

    def test_predict_prob_p2(self):
        expected_params = [1, -0.5]
        rs = np.random.RandomState(1234)
        nobs = 200
        exog = np.ones((nobs, 2))
        exog[: nobs // 2, 1] = 2
        mu_true = np.exp(exog.dot(expected_params))
        alpha = 0.05
        size = 1.0 / alpha
        prob = size / (size + mu_true)
        endog = nbinom.rvs(size, prob, size=len(mu_true), random_state=rs)

        res = sm.NegativeBinomialP(endog, exog, p=2).fit(disp=0)

        mu = res.predict()
        size = 1.0 / alpha
        prob = size / (size + mu)

        assert_allclose(
            res.predict(which="prob"),
            nbinom.pmf(np.arange(8)[:, None], size, prob).T,
            atol=1e-2,
            rtol=1e-2,
        )


class CheckNull:

    @classmethod
    def _get_data(cls):
        x = np.array([20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0])
        nobs = len(x)
        exog = np.column_stack((np.ones(nobs), x))
        endog = np.array([469, 5516, 6854, 6837, 5952, 4066, 3242])
        return endog, exog

    def test_llnull(self):
        # the fit can fail to converge for the models with a flat likelihood
        with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"):
            res = self.model.fit(start_params=self.start_params, disp=0)
        res._results._attach_nullmodel = True
        llf0 = res.llnull
        res_null0 = res.res_null
        assert_allclose(llf0, res_null0.llf, rtol=1e-6)

        res_null1 = self.res_null
        assert_allclose(llf0, res_null1.llf, rtol=1e-6)
        # Note default convergence tolerance does not get lower rtol
        # from different starting values (using bfgs)
        assert_allclose(res_null0.params, res_null1.params, rtol=5e-5)


class TestPoissonNull(CheckNull):

    @classmethod
    def setup_class(cls):
        endog, exog = cls._get_data()
        cls.model = Poisson(endog, exog)
        cls.res_null = Poisson(endog, exog[:, 0]).fit(start_params=[8.5], disp=0)
        # use start params to avoid warnings
        cls.start_params = [8.5, 0]


class TestNegativeBinomialNB1Null(CheckNull):

    @classmethod
    def setup_class(cls):
        endog, exog = cls._get_data()
        cls.model = NegativeBinomial(endog, exog, loglike_method="nb1")
        cls.model_null = NegativeBinomial(endog, exog[:, 0], loglike_method="nb1")
        # bfgs can fail to converge in the flat likelihood of the null model
        with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"):
            cls.res_null = cls.model_null.fit(
                start_params=[8, 1000], method="bfgs", gtol=1e-08, maxiter=300, disp=0
            )
        # for convergence with bfgs, I needed to round down alpha start_params
        cls.start_params = np.array([7.730452, 2.01633068e-02, 1763.0])


class TestNegativeBinomialNB2Null(CheckNull):

    @classmethod
    def setup_class(cls):
        endog, exog = cls._get_data()
        cls.model = NegativeBinomial(endog, exog, loglike_method="nb2")
        cls.model_null = NegativeBinomial(endog, exog[:, 0], loglike_method="nb2")
        cls.res_null = cls.model_null.fit(
            start_params=[8, 0.5], method="bfgs", gtol=1e-06, maxiter=300, disp=0
        )
        cls.start_params = np.array([8.07216448, 0.01087238, 0.44024134])


class TestNegativeBinomialNBP2Null(CheckNull):

    @classmethod
    def setup_class(cls):
        endog, exog = cls._get_data()
        cls.model = NegativeBinomialP(endog, exog, p=2)
        cls.model_null = NegativeBinomialP(endog, exog[:, 0], p=2)
        cls.res_null = cls.model_null.fit(
            start_params=[8, 1], method="bfgs", gtol=1e-06, maxiter=300, disp=0
        )
        cls.start_params = np.array([8.07216448, 0.01087238, 0.44024134])

    def test_start_null(self):
        endog, exog = self.model.endog, self.model.exog
        model_nb2 = NegativeBinomial(endog, exog, loglike_method="nb2")
        sp1 = model_nb2._get_start_params_null()
        sp0 = self.model._get_start_params_null()
        assert_allclose(sp0, sp1, rtol=1e-12)


class TestNegativeBinomialNBP1Null(CheckNull):

    @classmethod
    def setup_class(cls):
        endog, exog = cls._get_data()
        cls.model = NegativeBinomialP(endog, exog, p=1.0)
        cls.model_null = NegativeBinomialP(endog, exog[:, 0], p=1)
        # bfgs can fail to converge in the flat likelihood of the null model
        with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"):
            cls.res_null = cls.model_null.fit(
                start_params=[8, 1], method="bfgs", gtol=1e-06, maxiter=300, disp=0
            )
        cls.start_params = np.array([7.730452, 2.01633068e-02, 1763.0])

    def test_start_null(self):
        endog, exog = self.model.endog, self.model.exog
        model_nb2 = NegativeBinomial(endog, exog, loglike_method="nb1")
        sp1 = model_nb2._get_start_params_null()
        sp0 = self.model._get_start_params_null()
        assert_allclose(sp0, sp1, rtol=1e-12)


class TestGeneralizedPoissonNull(CheckNull):

    @classmethod
    def setup_class(cls):
        endog, exog = cls._get_data()
        cls.model = GeneralizedPoisson(endog, exog, p=1.5)
        cls.model_null = GeneralizedPoisson(endog, exog[:, 0], p=1.5)
        # bfgs can fail to converge in the flat likelihood of the null model
        with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optim"):
            cls.res_null = cls.model_null.fit(
                start_params=[8.4, 1], method="bfgs", gtol=1e-08, maxiter=300, disp=0
            )
        cls.start_params = np.array([6.91127148, 0.04501334, 0.88393736])


def test_null_options():
    # this is a "nice" case because we only check that options are used
    # correctly
    rs = np.random.RandomState(332723492)
    nobs = 10
    exog = np.ones((20, 2))
    exog[: nobs // 2, 1] = 0
    mu = np.exp(exog.sum(1))
    endog = rs.poisson(mu)
    res = Poisson(endog, exog).fit(start_params=np.log([1, 1]), disp=0)
    llnull0 = res.llnull
    assert_(hasattr(res, "res_llnull") is False)
    res.set_null_options(attach_results=True)
    # default optimization
    lln = res.llnull  # access to trigger computation
    assert_allclose(
        res.res_null.mle_settings["start_params"], np.log(endog.mean()), rtol=1e-10
    )
    assert_equal(res.res_null.mle_settings["optimizer"], "bfgs")
    assert_allclose(lln, llnull0)

    res.set_null_options(attach_results=True, start_params=[0.5], method="nm")
    lln = res.llnull  # access to trigger computation
    assert_allclose(res.res_null.mle_settings["start_params"], [0.5], rtol=1e-10)
    assert_equal(res.res_null.mle_settings["optimizer"], "nm")

    res.summary()  # call to fill cache
    assert_("prsquared" in res._cache)
    assert_equal(res._cache["llnull"], lln)

    assert_("prsquared" in res._cache)
    assert_equal(res._cache["llnull"], lln)

    # check setting cache
    res.set_null_options(llnull=999)
    assert_("prsquared" not in res._cache)
    assert_equal(res._cache["llnull"], 999)


@option_context("future.pandas_predict", True)
def test_optim_kwds_prelim():
    # test that fit options for preliminary fit is correctly transmitted

    cur_dir = Path(__file__).resolve().parent
    filepath = Path(cur_dir).joinpath("results", "sm3533.csv")
    df = pd.read_csv(filepath)

    features = ["pp"]
    X = (df[features] - df[features].mean()) / df[features].std()
    y = df["num"].values
    exog = sm.add_constant(X[features].copy())
    # offset=np.log(df['population'].values + 1)
    # offset currently not used
    offset = None

    # we use "nm", "bfgs" does not work for Poisson/exp with older scipy
    optim_kwds_prelim = dict(method="nm", maxiter=5000)
    model = Poisson(y, exog, offset=offset)
    res_poi = model.fit(disp=0, **optim_kwds_prelim)

    model = NegativeBinomial(y, exog, offset=offset)
    res = model.fit(disp=0, optim_kwds_prelim=optim_kwds_prelim)

    assert_allclose(res.mle_settings["start_params"][:-1], res_poi.params, rtol=1e-4)
    assert_equal(res.mle_settings["optim_kwds_prelim"], optim_kwds_prelim)
    assert_allclose(res.predict().mean(), y.mean(), rtol=0.1)

    # NBP22 and GPP p=1.5 also fail on older scipy with bfgs, use nm instead
    optim_kwds_prelim = dict(method="nm", maxiter=5000)
    model = NegativeBinomialP(y, exog, offset=offset, p=2)
    res = model.fit(disp=0, optim_kwds_prelim=optim_kwds_prelim)

    assert_allclose(res.mle_settings["start_params"][:-1], res_poi.params, rtol=1e-4)
    assert_equal(res.mle_settings["optim_kwds_prelim"], optim_kwds_prelim)
    assert_allclose(res.predict().mean(), y.mean(), rtol=0.1)

    # GPP with p=1.5 converges correctly,
    # GPP fails when p=2 even with good start_params
    model = GeneralizedPoisson(y, exog, offset=offset, p=1.5)
    res = model.fit(disp=0, maxiter=200, optim_kwds_prelim=optim_kwds_prelim)

    assert_allclose(res.mle_settings["start_params"][:-1], res_poi.params, rtol=1e-4)
    assert_equal(res.mle_settings["optim_kwds_prelim"], optim_kwds_prelim)
    # rough check that convergence makes sense
    assert_allclose(res.predict().mean(), y.mean(), rtol=0.1)


@pytest.mark.parametrize("p", [0.5, 1, 1.2, 1.5, 1.8, 2, 2.5, 3])
def test_negbinp_hessian_numdiff(p):
    # the cross derivative of params and alpha was only correct for p=1, 2
    from statsmodels.tools.numdiff import approx_hess

    rng = np.random.default_rng(7461)
    nobs = 500
    exog = sm.add_constant(0.4 * rng.normal(size=(nobs, 2)))
    mu = np.exp(exog @ [0.6, 0.3, -0.2])
    endog = rng.negative_binomial(2, 2 / (2 + mu))
    offset = 0.3 * rng.normal(size=nobs)
    model = NegativeBinomialP(endog, exog, offset=offset, p=p)
    params = np.array([0.5, 0.2, -0.1, 0.6])

    hess = model.hessian(params)
    hess_num = approx_hess(params, model.loglike)
    # approx_hess has an error of up to 5e-7 times the largest entry of the
    # Hessian (measured for these p), while the smallest entries are 4e-4 to
    # 1e-2 times the largest, so rtol alone is too tight for them: atol is
    # 1e-5 times the largest entry, a margin of about 20 over the error.
    assert_allclose(hess, hess_num, rtol=1e-4, atol=1e-5 * np.abs(hess_num).max())

    # the hessian factors are the observation-wise blocks of the hessian
    hf0, hf1, hf2 = model.hessian_factor(params)
    assert_allclose((hf0 * exog.T) @ exog, hess[:-1, :-1], rtol=1e-10)
    assert_allclose(hf1 @ exog, hess[-1, :-1], rtol=1e-10)
    assert_allclose(hf2.sum(), hess[-1, -1], rtol=1e-10)


@pytest.mark.parametrize("p", [1.5, 2.5])
def test_negbinp_bse_p15(p):
    # bse is nan for p=2.5 and the newton fit does not converge for p=1.5
    # if the cross derivative of params and alpha is wrong
    from statsmodels.tools.numdiff import approx_hess

    rng = np.random.default_rng(7461)
    nobs = 1000
    exog = sm.add_constant(0.4 * rng.normal(size=(nobs, 2)))
    mu = np.exp(exog @ [0.6, 0.3, -0.2])
    endog = rng.negative_binomial(2, 2 / (2 + mu))
    model = NegativeBinomialP(endog, exog, p=p)
    res = model.fit(method="newton", disp=0)
    assert res.mle_retvals["converged"]
    hess_num = approx_hess(res.params, model.loglike)
    bse_num = np.sqrt(np.diag(np.linalg.inv(-hess_num)))
    assert np.all(np.isfinite(res.bse))
    assert_allclose(res.bse, bse_num, rtol=1e-5)


@pytest.mark.parametrize("loglike_method", ["nb1", "nb2"])
@pytest.mark.parametrize("state", ["new", "unpickled"])
def test_negbin_alpha_outside_fit(loglike_method, state):
    # outside of fit, the last parameter is alpha, not log(alpha), both in a
    # new model instance and in the model of unpickled results
    rng = np.random.default_rng(3214)
    nobs = 200
    exog = sm.add_constant(rng.normal(size=(nobs, 2)))
    mu = np.exp(exog @ [0.5, 0.3, -0.2])
    endog = rng.negative_binomial(2, 2 / (2 + mu))
    res = NegativeBinomial(endog, exog, loglike_method=loglike_method).fit(disp=0)
    if state == "new":
        model = NegativeBinomial(endog, exog, loglike_method=loglike_method)
    else:
        # pickled before llf is computed and cached
        res_unpickled = pickle.loads(pickle.dumps(res))
        model = res_unpickled.model

    params = res.params
    alpha = params[-1]
    mu = np.exp(exog @ params[:-1])
    if loglike_method == "nb2":
        size = 1 / alpha
        model_p = NegativeBinomialP(endog, exog, p=2)
    else:
        size = mu / alpha
        model_p = NegativeBinomialP(endog, exog, p=1)
    llf_scipy = nbinom.logpmf(endog, size, size / (size + mu)).sum()

    assert_allclose(model.loglike(params), llf_scipy, rtol=1e-12)
    assert_allclose(model.loglike(params), res.llf, rtol=1e-12)
    assert_allclose(model.score(params), model_p.score(params), atol=1e-8)
    assert_allclose(model.hessian(params), model_p.hessian(params), rtol=1e-8)
    if state == "unpickled":
        assert_allclose(res_unpickled.llf, llf_scipy, rtol=1e-12)
        assert_allclose(res_unpickled.aic, res.aic, rtol=1e-12)
        assert_allclose(res_unpickled.llr, res.llr, rtol=1e-10)


def _negbin_alpha_data():
    rng = np.random.default_rng(3214)
    nobs = 200
    exog = sm.add_constant(rng.normal(size=(nobs, 2)))
    mu = np.exp(exog @ [0.5, 0.3, -0.2])
    endog = rng.negative_binomial(2, 2 / (2 + mu))
    return endog, exog


@pytest.mark.parametrize("loglike_method", ["nb1", "nb2"])
@pytest.mark.parametrize("failure", ["callback", "start_params"])
def test_negbin_alpha_after_failed_fit(loglike_method, failure):
    # a fit that raises must not leave the model reading log(alpha)
    endog, exog = _negbin_alpha_data()
    model = NegativeBinomial(endog, exog, loglike_method=loglike_method)
    res = model.fit(disp=0)
    llf = res.llf  # llf is computed from the model, read it before the failure

    def stop(xk):
        raise RuntimeError("stop the optimizer")

    if failure == "callback":
        with pytest.raises(RuntimeError, match="stop the optimizer"):
            model.fit(callback=stop, disp=0)
    else:
        # one parameter too few; its last value, a negative coefficient, is
        # taken for alpha and its log is NaN before the error
        with np.errstate(invalid="ignore"), pytest.raises(ValueError):
            model.fit(start_params=res.params[:-1], disp=0)
    assert_allclose(model.loglike(res.params), llf, rtol=1e-12)
    # the same instance can be fit again
    assert_allclose(model.fit(disp=0).params, res.params, rtol=1e-6)


@pytest.mark.parametrize(
    "model_class, kwds",
    [
        pytest.param(NegativeBinomialP, {"p": 1.5}, id="nbp"),
        pytest.param(ZeroInflatedNegativeBinomialP, {"p": 2}, id="zinbp"),
    ],
)
def test_nbp_alpha_after_failed_fit(model_class, kwds):
    # as test_negbin_alpha_after_failed_fit, for the fits over log(alpha) of
    # NegativeBinomialP and ZeroInflatedNegativeBinomialP
    endog, exog = _negbin_alpha_data()
    model = model_class(endog, exog, **kwds)
    res = model.fit(disp=0)
    llf = res.llf

    def stop(xk):
        raise RuntimeError("stop the optimizer")

    with pytest.raises(RuntimeError, match="stop the optimizer"):
        model.fit(callback=stop, disp=0)
    assert_allclose(model.loglike(res.params), llf, rtol=1e-12)
    assert_allclose(model.fit(disp=0).params, res.params, rtol=1e-6)


@pytest.mark.parametrize("loglike_method", ["nb1", "nb2"])
def test_negbin_save_load(loglike_method, tmp_path):
    # llf is computed from the loaded model after load, summary included
    endog, exog = _negbin_alpha_data()
    res = NegativeBinomial(endog, exog, loglike_method=loglike_method).fit(disp=0)
    fname = tmp_path / "negbin.pickle"
    res.save(fname)
    res_loaded = sm.load(fname)

    for attr in ("llf", "aic", "bic", "llr", "prsquared"):
        assert_allclose(getattr(res_loaded, attr), getattr(res, attr), rtol=1e-10)
    pattern = r"Log-Likelihood:\s+(\S+)"
    llf_text = re.search(pattern, str(res_loaded.summary())).group(1)
    assert_allclose(float(llf_text), res.llf, rtol=1e-4)


def test_unchanging_degrees_of_freedom():
    data = load_randhie()
    # see GH3734
    warnings.simplefilter("error")
    model = sm.NegativeBinomial(data.endog, data.exog, loglike_method="nb2")
    params = np.array(
        [
            -0.05654134,
            -0.21213734,
            0.08783102,
            -0.02991825,
            0.22902315,
            0.06210253,
            0.06799444,
            0.08406794,
            0.18530092,
            1.36645186,
        ]
    )

    res1 = model.fit(start_params=params, disp=0)
    assert_equal(res1.df_model, 8)

    reg_params = np.array(
        [
            -0.04854,
            -0.15019404,
            0.08363671,
            -0.03032834,
            0.17592454,
            0.06440753,
            0.01584555,
            0.0,
            0.0,
            1.36984628,
        ]
    )

    res2 = model.fit_regularized(alpha=100, start_params=reg_params, disp=0)
    assert_(res2.df_model != 8)
    # If res2.df_model == res1.df_model, then this test is invalid.

    res3 = model.fit(start_params=params, disp=0)
    # Test that the call to `fit_regularized` did not
    # modify model.df_model inplace.
    assert_equal(res3.df_model, res1.df_model)
    assert_equal(res3.df_resid, res1.df_resid)


def test_mnlogit_float_name():
    df = pd.DataFrame({"A": [0.0, 1.1, 1.1, 0, 1.1], "B": [0, 1, 0, 1, 1]})
    with pytest.warns(
        SpecificationWarning, match="endog contains values are that not int-like"
    ):
        result = smf.mnlogit(formula="A ~ B", data=df).fit()
    summ = result.summary().as_text()
    assert "A=1.1" in summ


def test_cov_confint_pandas():
    data = sm.datasets.anes96.load_pandas()
    exog = sm.add_constant(data.exog, prepend=False)
    res1 = sm.MNLogit(data.endog, exog).fit(method="newton", disp=0)
    cov = res1.cov_params()
    ci = res1.conf_int()
    se = np.sqrt(np.diag(cov))
    se2 = (ci.iloc[:, 1] - ci.iloc[:, 0]) / (2 * stats.norm.ppf(0.975))
    assert_allclose(se, se2)
    assert_index_equal(ci.index, cov.index)
    assert_index_equal(cov.index, cov.columns)
    assert isinstance(ci.index, pd.MultiIndex)


def test_mlogit_t_test():
    # GH669, check t_test works in multivariate model
    data = sm.datasets.anes96.load()
    exog = sm.add_constant(data.exog, prepend=False)
    res1 = sm.MNLogit(data.endog, exog).fit(disp=0)
    r = np.ones(res1.cov_params().shape[0])
    t1 = res1.t_test(r, future_shape=True)
    f1 = res1.f_test(r)

    exog = sm.add_constant(data.exog, prepend=False)
    endog, exog = np.asarray(data.endog), np.asarray(exog)
    res2 = sm.MNLogit(endog, exog).fit(disp=0)
    t2 = res2.t_test(r, future_shape=True)
    f2 = res2.f_test(r)

    assert_allclose(t1.effect, t2.effect)
    assert_allclose(f1.statistic, f2.statistic)

    tt = res1.t_test(np.eye(np.size(res2.params)))
    assert_allclose(tt.tvalue.reshape(6, 6, order="F"), res1.tvalues.to_numpy())
    tt = res2.t_test(np.eye(np.size(res2.params)))
    assert_allclose(tt.tvalue.reshape(6, 6, order="F"), res2.tvalues)

    wt = res1.wald_test(np.eye(np.size(res2.params))[0], scalar=True)
    assert_allclose(wt.pvalue, res1.pvalues.to_numpy()[0, 0])

    tt = res1.t_test("y1_logpopul", future_shape=True)
    wt = res1.wald_test("y1_logpopul", scalar=True)
    assert_allclose(tt.pvalue, wt.pvalue)

    wt = res1.wald_test("y1_logpopul, y2_logpopul", scalar=True)
    # regression test
    assert_allclose(wt.statistic, 5.68660562, rtol=1e-8)


def _mnlogit_coercion_data(nobs=80, seed=3482):
    rng = np.random.default_rng(seed)
    exog = sm.add_constant(rng.standard_normal((nobs, 2)))
    endog = rng.integers(0, 3, nobs)
    return endog, exog


def test_mnlogit_array_like_inputs():
    from statsmodels.tools.numdiff import approx_fprime_cs

    endog, exog = _mnlogit_coercion_data()
    model = MNLogit(endog, exog)
    params = np.array([0.2, -0.3, 0.5, 0.1, 0.4, -0.2])
    params_2d = params.reshape(3, 2, order="F")
    # lists, and the (K, J - 1) shape of the params of the results
    for method in ["score", "score_obs", "hessian"]:
        func = getattr(model, method)
        expected = func(params)
        assert_allclose(func(params.tolist()), expected, rtol=1e-12)
        assert_allclose(func(params_2d), expected, rtol=1e-12)
    # complex parameters keep their imaginary part
    assert_allclose(
        model.hessian(params), approx_fprime_cs(params, model.score), rtol=1e-8
    )

    pred = model.predict(params_2d, exog=exog[:4])
    assert_allclose(
        model.predict(params_2d.tolist(), exog=exog[:4].tolist()), pred, rtol=1e-12
    )
    assert_allclose(
        model.predict(params_2d, exog=exog[1].tolist()), pred[[1]], rtol=1e-12
    )
    assert_allclose(
        model.predict(params_2d, exog=pd.DataFrame(exog[:4])), pred, rtol=1e-12
    )
    # the flattened params of the model, in column major order
    assert_allclose(model.predict(params, exog=exog[:4]), pred, rtol=1e-12)
    # complex exog is used by the complex step derivatives
    pred_cs = model.predict(params_2d, exog=exog[:4] + 1e-20j)
    assert np.iscomplexobj(pred_cs)
    assert_allclose(pred_cs.real, pred, rtol=1e-12)
    assert np.all(pred_cs.imag != 0)


def test_mnlogit_start_params_shape():
    # the params of a results instance have the shape (K, J - 1) and the
    # flattened params are in column major order
    endog, exog = _mnlogit_coercion_data()
    model = MNLogit(endog, exog)
    res = model.fit(disp=0, tol=1e-12)
    res_2d = model.fit(start_params=res.params, disp=0)
    res_flat = model.fit(start_params=np.asarray(res.params).ravel(order="F"), disp=0)
    assert_allclose(res_2d.params, res.params, rtol=1e-5)
    assert_allclose(res_flat.params, res_2d.params, rtol=1e-10)
    # started at the optimum
    assert res_2d.mle_retvals["iterations"] <= 2


def test_mnlogit_derivatives_for_margins():
    from statsmodels.tools.numdiff import approx_fprime

    endog, exog = _mnlogit_coercion_data()
    model = MNLogit(endog, exog)
    params = np.array([0.2, -0.3, 0.5, 0.1, 0.4, -0.2])
    params_2d = params.reshape(3, 2, order="F")

    # the derivative of the probabilities of each observation with respect to
    # the flattened params, with respect to the columns of the exog
    d_params = model._derivative_predict(params)
    assert d_params.shape == (exog.shape[0], 3, 6)
    for i in [0, 7]:
        numerical = approx_fprime(
            params,
            lambda p, i=i: model.predict(p, exog=exog[[i]])[0],
            centered=True,
        )
        # the central difference has an error of order step**2, about 1e-10
        assert_allclose(d_params[i], numerical, rtol=1e-6, atol=1e-8)
    # the shape of the params of the results gives the same
    assert_allclose(model._derivative_predict(params_2d), d_params, rtol=1e-14)
    assert_allclose(
        model._derivative_predict(params, exog=exog), d_params, rtol=1e-14
    )

    d_exog = model._derivative_exog(params)
    assert_allclose(model._derivative_exog(params, exog=exog), d_exog, rtol=1e-14)
    assert_allclose(model._derivative_exog(params_2d), d_exog, rtol=1e-14)
    # the derivative of each probability with respect to each column of exog,
    # in row major order of the (J, K) array
    assert d_exog.shape == (exog.shape[0], 9)
    for i in [0, 7]:
        numerical = approx_fprime(
            exog[i],
            lambda x: model.predict(params_2d, exog=x[None])[0],
            centered=True,
        )
        # the central difference has an error of order step**2, about 1e-10
        assert_allclose(d_exog[i].reshape(3, 3), numerical, rtol=1e-6, atol=1e-8)


def test_mnlogit_resid_response():
    # GH7096, resid_response raised ValueError because the base class
    # subtracted the nobs x J predicted probabilities from the 1-dim endog
    data = load_anes96()
    exog = sm.add_constant(data.exog, prepend=False)
    res = MNLogit(data.endog, exog).fit(method="newton", disp=0)

    resid = res.resid_response
    assert_equal(resid.shape, (res.model.endog.shape[0], res.model.J))
    assert_allclose(resid, res.model.wendog - res.predict(), rtol=1e-13)
    # each row is an indicator vector minus a probability vector
    assert_allclose(resid.sum(1), np.zeros(res.model.endog.shape[0]), atol=1e-10)

    # with two categories this reduces to the binary response residual
    data = load_spector()
    exog = sm.add_constant(data.exog, prepend=False)
    res_mnl = MNLogit(data.endog, exog).fit(method="newton", disp=0)
    res_logit = Logit(data.endog, exog).fit(method="newton", disp=0)
    assert_allclose(res_mnl.resid_response[:, 1], res_logit.resid_response, rtol=1e-7)
    assert_allclose(res_mnl.resid_response[:, 0], -res_logit.resid_response, rtol=1e-7)


@pytest.mark.parametrize("kind", ["dummy", "count"])
def test_mnlogit_margeff_dummy_count(kind):
    # GH5488, get_margeff with dummy=True or count=True raised a ValueError
    # in _derivative_predict whenever the number of exog columns K differed
    # from the number of choices J
    from statsmodels.tools.numdiff import approx_fprime

    rng = np.random.default_rng(5488)
    nobs = 500
    exog = sm.add_constant(
        np.column_stack(
            [
                rng.normal(size=nobs),
                rng.poisson(2, size=nobs),
                rng.random(nobs) > 0.5,
            ]
        ).astype(float)
    )
    endog = rng.integers(0, 3, size=nobs)
    mod = MNLogit(endog, exog)
    res = mod.fit(disp=0)
    assert mod.K != mod.J

    col = 3 if kind == "dummy" else 2

    def effect(params):
        params = params.reshape(mod.K, mod.J - 1, order="F")
        exog0, exog1 = exog.copy(), exog.copy()
        if kind == "dummy":
            exog0[:, col] = 0
            exog1[:, col] = 1
            step = 1
        else:
            exog0[:, col] -= 1
            exog1[:, col] += 1
            step = 2
        diff = mod.predict(params, exog1) - mod.predict(params, exog0)
        return (diff / step).mean(0)

    marg = res.get_margeff(**{kind: True})
    params = res.params.ravel(order="F")
    jac = approx_fprime(params, effect, centered=True)
    se = np.sqrt(np.diag(jac @ res.cov_params() @ jac.T))
    # margeff excludes the constant column
    assert_allclose(marg.margeff[col - 1], effect(params), rtol=1e-10)
    assert_allclose(marg.margeff_se[col - 1], se, rtol=1e-6)


@pytest.mark.parametrize("k_choices", [3, 4])
def test_mnlogit_margeff_dummy_and_count_together(k_choices):
    # GH5488, dummy=True and count=True in the same call, with K = 5 columns
    # different from the number of choices J and signal in the data, so that
    # the marginal effects are not close to zero
    from statsmodels.tools.numdiff import approx_fprime

    rng = np.random.default_rng(8442 + k_choices)
    nobs = 1500
    x = rng.normal(size=nobs)
    count = rng.poisson(2, size=nobs)
    dummy1 = rng.random(nobs) > 0.5
    dummy2 = rng.random(nobs) > 0.7
    exog = sm.add_constant(np.column_stack([x, count, dummy1, dummy2]).astype(float))
    beta = rng.normal(scale=0.5, size=(exog.shape[1], k_choices - 1))
    prob = np.exp(np.column_stack([np.zeros(nobs), exog @ beta]))
    prob /= prob.sum(1, keepdims=True)
    endog = (rng.random(nobs)[:, None] > prob.cumsum(1)).sum(1)
    mod = MNLogit(endog, exog)
    res = mod.fit(disp=0)
    assert mod.K != mod.J

    def effects(params):
        params = params.reshape(mod.K, mod.J - 1, order="F")
        out = []
        for col, kind in [(2, "count"), (3, "dummy"), (4, "dummy")]:
            exog0, exog1 = exog.copy(), exog.copy()
            if kind == "dummy":
                exog0[:, col] = 0
                exog1[:, col] = 1
                step = 1
            else:
                exog0[:, col] -= 1
                exog1[:, col] += 1
                step = 2
            diff = mod.predict(params, exog1) - mod.predict(params, exog0)
            out.append((diff / step).mean(0))
        return np.concatenate(out)

    marg = res.get_margeff(dummy=True, count=True)
    params = res.params.ravel(order="F")
    expected = effects(params)
    jac = approx_fprime(params, effects, centered=True)
    se = np.sqrt(np.diag(jac @ res.cov_params() @ jac.T))
    # margeff excludes the constant column, rows 1 to 3 are count, dummy1, dummy2
    assert_allclose(marg.margeff[1:4].ravel(), expected, rtol=1e-8)
    assert_allclose(marg.margeff_se[1:4].ravel(), se, rtol=1e-5)
    assert np.abs(expected).max() > 0.01


@pytest.mark.parametrize(
    "k_exog, k_choices",
    [(2, 3), (2, 4), (3, 3)],
    ids=["K3-J3", "K3-J4", "K4-J3"],
)
@pytest.mark.parametrize("at", ["overall", "all", "mean", "median"])
@pytest.mark.parametrize("method", ["eyex", "dyex"])
def test_mnlogit_margeff_elasticity(method, at, k_exog, k_choices):
    # get_margeff with eyex or dyex raised a broadcasting error in
    # _derivative_exog, or was incorrect if K = J and at is not "overall".
    # K is the number of columns of exog with the constant and J is the
    # number of choices, K = J, K < J and K > J are covered
    from statsmodels.tools.numdiff import approx_fprime

    rng = np.random.default_rng(1055 + 10 * k_exog + k_choices)
    nobs = 1000
    exog = sm.add_constant(rng.uniform(1, 3, size=(nobs, k_exog)))
    beta = rng.normal(scale=0.5, size=(exog.shape[1], k_choices - 1))
    prob = np.exp(np.column_stack([np.zeros(nobs), exog @ beta]))
    prob /= prob.sum(1, keepdims=True)
    endog = (rng.random(nobs)[:, None] > prob.cumsum(1)).sum(1)
    mod = MNLogit(endog, exog)
    res = mod.fit(disp=0)
    assert mod.K == k_exog + 1
    assert mod.J == k_choices
    if at in ("overall", "all"):
        exog_at = exog
    elif at == "mean":
        exog_at = exog.mean(0, keepdims=True)
    else:
        exog_at = np.median(exog, axis=0, keepdims=True)

    def effects(params):
        # complex step derivative of predict with respect to each regressor
        params = params.reshape(mod.K, mod.J - 1, order="F")
        pred = mod.predict(params, exog_at)
        out = []
        for col in range(1, exog.shape[1]):
            exog_c = exog_at.astype(complex)
            exog_c[:, col] += 1e-20j
            deriv = mod.predict(params, exog_c).imag / 1e-20
            deriv *= exog_at[:, col : col + 1]
            if method == "eyex":
                deriv /= pred
            out.append(deriv)
        if at == "all":
            # one row of elasticities per observation, shape (nobs, K - 1, J)
            return np.stack(out, axis=1)
        return np.concatenate([deriv.mean(0) for deriv in out])

    marg = res.get_margeff(at=at, method=method)
    params = res.params.ravel(order="F")
    expected = effects(params)
    if at == "all":
        # the delta method standard errors are not available for at="all"
        assert marg.margeff.shape == (nobs, k_exog, k_choices)
        assert_allclose(marg.margeff, expected, rtol=1e-10)
        return
    jac = approx_fprime(params, effects, centered=True)
    se = np.sqrt(np.diag(jac @ res.cov_params() @ jac.T))
    assert_allclose(marg.margeff.ravel(), expected, rtol=1e-10)
    assert_allclose(marg.margeff_se.ravel(), se, rtol=1e-6)


def _fit_logit_for_summary():
    data = load_spector()
    data.exog = sm.add_constant(data.exog, prepend=False)
    return Logit(data.endog, data.exog).fit(method="newton", disp=0)


def _fit_probit_for_summary():
    data = load_spector()
    data.exog = sm.add_constant(data.exog, prepend=False)
    return Probit(data.endog, data.exog).fit(method="newton", disp=0)


def _fit_poisson_for_summary():
    data = load_randhie()
    exog = sm.add_constant(data.exog, prepend=False)
    return Poisson(data.endog, exog).fit(method="newton", disp=0)


def _fit_mnlogit_for_summary():
    data = load_anes96()
    exog = sm.add_constant(data.exog, prepend=False)
    return MNLogit(data.endog, exog).fit(method="newton", disp=0)


def _fit_negative_binomial_for_summary():
    data = load_randhie()
    exog = sm.add_constant(data.exog, prepend=False)
    return NegativeBinomial(data.endog, exog, "nb2").fit(method="newton", disp=0)


def _fit_negative_binomial_p_for_summary():
    data = load_randhie()
    exog = sm.add_constant(data.exog, prepend=False)
    return NegativeBinomialP(data.endog, exog, p=2).fit(method="newton", disp=0)


def _fit_generalized_poisson_for_summary():
    data = load_randhie()
    data.exog = sm.add_constant(data.exog, prepend=False)
    return GeneralizedPoisson(data.endog, data.exog, p=2).fit(method="newton", disp=0)


@pytest.mark.parametrize(
    "fit_func",
    [
        _fit_logit_for_summary,
        _fit_probit_for_summary,
        _fit_poisson_for_summary,
        _fit_mnlogit_for_summary,
        _fit_negative_binomial_for_summary,
        _fit_negative_binomial_p_for_summary,
        _fit_generalized_poisson_for_summary,
    ],
    ids=[
        "Logit",
        "Probit",
        "Poisson",
        "MNLogit",
        "NegativeBinomial",
        "NegativeBinomialP",
        "GeneralizedPoisson",
    ],
)
def test_summary_after_remove_data(fit_func):
    # summary() must still work after remove_data() has been called
    res = fit_func()
    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


@pytest.mark.parametrize(
    "model_class, kwds",
    [
        (NegativeBinomial, {"loglike_method": "nb2"}),
        (NegativeBinomial, {"loglike_method": "nb1"}),
        (NegativeBinomialP, {"p": 2}),
        (GeneralizedPoisson, {"p": 2}),
    ],
    ids=["nb2", "nb1", "nbp", "gpoisson"],
)
@pytest.mark.parametrize("constant", [True, False])
def test_dispersion_models_aic_bic_without_constant(model_class, kwds, constant):
    # the penalty is the number of parameters with and without a constant,
    # the dispersion parameter is one of them
    rng = np.random.default_rng(81)
    nobs = 500
    exog = rng.uniform(0.5, 2, size=(nobs, 2))
    mean = np.exp(exog @ [0.4, 0.3])
    endog = rng.negative_binomial(2, 2 / (2 + mean))
    if constant:
        exog = sm.add_constant(exog)
    res = model_class(endog, exog, **kwds).fit(disp=0)
    k_params = np.size(res.params)
    assert k_params == exog.shape[1] + 1
    aic = -2 * res.llf + 2 * k_params
    bic = -2 * res.llf + np.log(nobs) * k_params
    assert_allclose(res.aic, aic, rtol=1e-12)
    assert_allclose(res.bic, bic, rtol=1e-12)
    assert_allclose(res.info_criteria("aic"), aic, rtol=1e-12)
    assert_allclose(res.info_criteria("bic"), bic, rtol=1e-12)


def test_binary_results_info_criteria():
    # BinaryResults.info_criteria is exported but had no direct test
    # coverage. With dk_params=0 it must reproduce the aic/bic attributes
    # exactly, and dk_params must shift the parameter count by exactly that
    # amount.
    rng = np.random.default_rng(0)
    n = 200
    x = rng.normal(size=(n, 2))
    exog = sm.add_constant(x)
    p = 1 / (1 + np.exp(-(exog @ [0.2, 0.8, -0.5])))
    endog = rng.binomial(1, p)

    res = Logit(endog, exog).fit(disp=0)

    assert_allclose(res.info_criteria("aic"), res.aic)
    assert_allclose(res.info_criteria("bic"), res.bic)
    assert_allclose(res.info_criteria("AIC"), res.aic)

    assert_allclose(res.info_criteria("aic", dk_params=2), res.aic + 4)

    nobs = res.df_model + res.df_resid + 1
    k_params = res.df_model + 1 + 2
    expected_bic = -2 * res.llf + k_params * np.log(nobs)
    assert_allclose(res.info_criteria("bic", dk_params=2), expected_bic)

    with pytest.raises(ValueError, match="crit"):
        res.info_criteria("not-a-real-criterion")


def test_mnlogit_info_criteria():
    # the number of parameters are the parameters of all J - 1 equations,
    # info_criteria agrees with aic and bic, nobs is the number of observations
    res = _fit_mnlogit_for_summary()
    # 6 exog variables and 6 equations
    assert res.params.shape == (6, 6)
    k_params = res.params.size
    aic = -2 * res.llf + 2 * k_params
    bic = -2 * res.llf + np.log(res.nobs) * k_params
    assert_allclose(res.aic, aic, rtol=1e-12)
    assert_allclose(res.bic, bic, rtol=1e-12)
    assert_allclose(res.info_criteria("aic"), aic, rtol=1e-12)
    assert_allclose(res.info_criteria("bic"), bic, rtol=1e-12)
    assert_allclose(res.info_criteria("aic", dk_params=3), aic + 6, rtol=1e-12)
    expected = bic + 3 * np.log(res.nobs)
    assert_allclose(res.info_criteria("bic", dk_params=3), expected, rtol=1e-12)


def test_im_ratio_nonrobust_and_robust():
    rng = np.random.RandomState(74125)
    n = 200
    exog = sm.add_constant(rng.standard_normal((n, 2)))
    endog = rng.poisson(np.exp(exog @ [0.2, 0.3, -0.1]))

    res = sm.Poisson(endog, exog).fit(disp=0)
    hess = res.model.hessian(res.params)
    score_obs = res.model.score_obs(res.params)
    cov_score = score_obs.T @ score_obs
    expected = np.linalg.inv(-hess) @ cov_score
    assert_allclose(res.im_ratio, expected, rtol=1e-10)

    res_robust = sm.Poisson(endog, exog).fit(disp=0, cov_type="HC0")
    expected_robust = res_robust.cov_params() @ (-hess)
    assert_allclose(res_robust.im_ratio, expected_robust, rtol=1e-10)


def _simulated_results_data():
    # exog with a constant and two normal regressors, a binary, a Poisson and
    # a negative binomial endog from the same linear predictor
    rng = np.random.default_rng(20261212)
    nobs = 250
    exog = sm.add_constant(rng.standard_normal((nobs, 2)))
    prob = 1 / (1 + np.exp(-(exog @ [0.2, 0.8, -0.5])))
    mean = np.exp(exog @ [0.3, 0.4, -0.2])
    return (
        exog,
        rng.binomial(1, prob),
        rng.poisson(mean),
        rng.negative_binomial(2, 2 / (2 + mean)),
    )


def _fit_simulated(kind):
    exog, y_bin, y_count, y_nb = _simulated_results_data()
    if kind == "logit":
        return Logit(y_bin, exog).fit(disp=0)
    elif kind == "probit":
        return Probit(y_bin, exog).fit(disp=0)
    elif kind == "poisson":
        return Poisson(y_count, exog).fit(disp=0)
    return NegativeBinomial(y_nb, exog).fit(disp=0)


def _mean_and_derivative(kind, linpred):
    # mean function and its derivative for the index models
    if kind == "logit":
        mean = 1 / (1 + np.exp(-linpred))
        return mean, mean * (1 - mean)
    elif kind == "probit":
        return stats.norm.cdf(linpred), stats.norm.pdf(linpred)
    return np.exp(linpred), np.exp(linpred)


def _llnull_closed_form(res):
    # the maximum of the likelihood of a model with only a constant
    model = res.model
    if isinstance(model, MNLogit):
        counts = model.wendog.sum(0)
        return np.sum(counts * np.log(counts / counts.sum()))
    endog = np.asarray(model.endog)
    nobs = endog.shape[0]
    if isinstance(model, (Logit, Probit)):
        n1 = endog.sum()
        return n1 * np.log(n1 / nobs) + (nobs - n1) * np.log(1 - n1 / nobs)
    return stats.poisson.logpmf(endog, endog.mean()).sum()


@pytest.mark.parametrize(
    "fit_func",
    [
        lambda: _fit_simulated("logit"),
        lambda: _fit_simulated("probit"),
        lambda: _fit_simulated("poisson"),
        _fit_logit_for_summary,
        _fit_mnlogit_for_summary,
    ],
    ids=["logit", "probit", "poisson", "logit-spector", "mnlogit-anes"],
)
def test_llnull_closed_form(fit_func):
    # constant only models have closed form solutions for the maximum
    # likelihood: the fractions of the outcomes for the binary and
    # multinomial models, and the mean for Poisson
    res = fit_func()
    llnull = _llnull_closed_form(res)
    assert_allclose(res.llnull, llnull, rtol=1e-8)
    llr = 2 * (res.llf - llnull)
    assert_allclose(res.llr, llr, rtol=1e-8)
    assert_allclose(res.prsquared, 1 - res.llf / llnull, rtol=1e-8)
    # the tail probability is extremely small for anes96, use the same llr
    assert_allclose(res.llr_pvalue, stats.chi2.sf(res.llr, res.df_model), rtol=1e-8)


def test_set_null_options_updates_dependent_attributes():
    # llr, llr_pvalue and prsquared are cached and use llnull
    res = _fit_simulated("logit")
    assert res.llr > 0
    assert res.llr_pvalue < 1
    assert res.prsquared > 0

    res.set_null_options(llnull=-150.0)
    llr = 2 * (res.llf + 150.0)
    assert_allclose(res.llnull, -150.0, rtol=1e-12)
    assert_allclose(res.llr, llr, rtol=1e-12)
    assert_allclose(res.prsquared, 1 + res.llf / 150.0, rtol=1e-12)
    assert_allclose(res.llr_pvalue, stats.chi2.sf(llr, res.df_model), rtol=1e-12)
    assert f"{res.llnull:#8.5g}" in str(res.summary())


@pytest.mark.parametrize(
    "fit_func",
    [
        lambda: _fit_simulated("logit"),
        lambda: _fit_simulated("probit"),
        lambda: _fit_simulated("poisson"),
        lambda: _fit_simulated("nb"),
        _fit_negative_binomial_p_for_summary,
        _fit_generalized_poisson_for_summary,
        _fit_mnlogit_for_summary,
    ],
    ids=["logit", "probit", "poisson", "nb2", "nbp", "gpoisson", "mnlogit"],
)
def test_aic_bic_count_all_parameters(fit_func):
    # the penalty is the number of estimated parameters, including the
    # dispersion parameter and the parameters of each equation of MNLogit
    res = fit_func()
    k_params = np.size(res.params)
    assert_allclose(res.aic, -2 * res.llf + 2 * k_params, rtol=1e-12)
    assert_allclose(res.bic, -2 * res.llf + np.log(res.nobs) * k_params, rtol=1e-12)


@pytest.mark.parametrize("kind", ["logit", "probit", "poisson", "nb"])
def test_info_criteria_aic_bic(kind):
    res = _fit_simulated(kind)
    k_params = np.size(res.params)
    for dk_params in [0, 1, 2.5]:
        k = k_params + dk_params
        assert_allclose(
            res.info_criteria("aic", dk_params=dk_params),
            -2 * res.llf + 2 * k,
            rtol=1e-12,
        )
        assert_allclose(
            res.info_criteria("bic", dk_params=dk_params),
            -2 * res.llf + np.log(res.nobs) * k,
            rtol=1e-12,
        )


@pytest.mark.parametrize("kind", ["logit", "probit", "poisson"])
def test_info_criteria_tic_gbic(kind):
    # Takeuchi and generalized BIC, computed from the score and the Hessian
    res = _fit_simulated(kind)
    model = res.model
    score_obs = model.score_obs(res.params)
    info = -model.hessian(res.params)
    # ratio of the outer product of the scores and the information matrix
    imr = np.linalg.solve(info, score_obs.T @ score_obs)
    k_params = np.size(res.params)

    tic = -2 * res.llf + 2 * np.trace(imr)
    assert_allclose(res.info_criteria("tic"), tic, rtol=1e-8)

    gbic = -2 * res.llf + k_params * np.log(res.nobs) - np.linalg.slogdet(imr)[1]
    gbicp = gbic + np.trace(imr)
    gbic_res = res.info_criteria("gbic")
    assert_allclose(gbic_res, [gbic, gbicp], rtol=1e-8)


def _parse_params_table(text, names):
    # the numbers in the rows of the parameter table of summary()
    rows = {}
    for line in text.splitlines():
        tokens = line.split()
        if tokens and tokens[0] in names and tokens[0] not in rows:
            rows[tokens[0]] = [float(token) for token in tokens[1:]]
    return rows


@pytest.mark.parametrize("kind", ["logit", "poisson", "nb"])
def test_summary_arguments(kind):
    res = _fit_simulated(kind)
    k_params = np.size(res.params)
    xname = ["c", "v1", "v2", "disp"][:k_params]
    alpha = 0.1
    smry = res.summary(yname="outcome", xname=xname, title="Custom title", alpha=alpha)
    text = str(smry)
    assert "Custom title" in text
    assert "outcome" in text
    assert "[0.05" in text
    assert "0.95]" in text
    assert re.search(r"Covariance Type:\s+nonrobust", text)

    # numbers are printed with 3 decimals
    table = _parse_params_table(text, xname)
    ci = np.asarray(res.conf_int(alpha=alpha))
    expected = np.column_stack(
        [res.params, res.bse, res.tvalues, res.pvalues, ci[:, 0], ci[:, 1]]
    )
    for i, name in enumerate(xname):
        assert_allclose(table[name], expected[i], rtol=0, atol=1e-3)

    # the summary information
    numbers = {
        "No. Observations:": res.nobs,
        "Df Residuals:": res.df_resid,
        "Df Model:": res.df_model,
        "Pseudo R-squ.:": res.prsquared,
        "Log-Likelihood:": res.llf,
        "LL-Null:": res.llnull,
        "LLR p-value:": res.llr_pvalue,
    }
    for label, value in numbers.items():
        match = re.search(re.escape(label) + r"\s+(\S+)", text)
        assert match is not None
        assert_allclose(float(match.group(1)), value, rtol=1e-3)


def test_summary_default_names_and_constraint_note():
    res = _fit_simulated("poisson")
    text = str(res.summary())
    assert "Poisson Regression Results" in text
    for name in ["const", "x1", "x2"]:
        assert name in text
    res_constr = res.model.fit_constrained("x1 = 0.5", disp=0)
    assert "linear equality constraints" in str(res_constr.summary())
    assert "linear equality constraints" in str(res_constr.summary2())


@pytest.mark.parametrize("kind", ["logit", "nb"])
def test_summary2_arguments(kind):
    res = _fit_simulated(kind)
    k_params = np.size(res.params)
    xname = ["c", "v1", "v2", "disp"][:k_params]
    alpha = 0.1
    smry = res.summary2(xname=xname, yname="outcome", title="Custom title", alpha=alpha)
    text = str(smry)
    assert "Custom title" in text
    assert "outcome" in text
    info, params = smry.tables
    assert list(params.index) == xname
    assert list(params.columns) == ["Coef.", "Std.Err.", "z", "P>|z|", "[0.05", "0.95]"]
    ci = np.asarray(res.conf_int(alpha=alpha))
    expected = np.column_stack(
        [res.params, res.bse, res.tvalues, res.pvalues, ci[:, 0], ci[:, 1]]
    )
    assert_allclose(params.to_numpy(dtype=float), expected, rtol=1e-12)
    info_values = {
        row[0]: row[1] for row in info.to_numpy().tolist()
    } | {row[2]: row[3] for row in info.to_numpy().tolist()}
    assert_allclose(float(info_values["AIC:"]), res.aic, rtol=1e-6)
    assert_allclose(float(info_values["BIC:"]), res.bic, rtol=1e-6)
    assert_allclose(float(info_values["Log-Likelihood:"]), res.llf, rtol=1e-3)
    assert_allclose(float(info_values["LL-Null:"]), res.llnull, rtol=1e-3)


@pytest.mark.parametrize("kind", ["poisson", "nb", "logit"])
def test_get_distribution_exog(kind):
    # the distribution at new exog has the predicted mean and variance
    res = _fit_simulated(kind)
    new = res.model.exog[:5] * 0.8
    params = np.asarray(res.params)
    distr = res.get_distribution(exog=new)
    mean, _ = _mean_and_derivative(kind if kind != "nb" else "poisson", new @ params[:3])
    assert_allclose(distr.mean(), mean, rtol=1e-10)
    if kind == "poisson":
        var = mean
        assert_allclose(distr.pmf(2), stats.poisson.pmf(2, mean), rtol=1e-10)
    elif kind == "nb":
        # NB2 variance, alpha is the last parameter
        var = mean + params[-1] * mean**2
    else:
        var = mean * (1 - mean)
        assert_allclose(distr.pmf(1), mean, rtol=1e-10)
    assert_allclose(distr.var(), var, rtol=1e-8)
    # default exog is the model's exog
    full = res.get_distribution()
    assert full.mean().shape[0] == res.model.exog.shape[0]


def test_get_distribution_formula_transform():
    # a data frame is transformed with the formula by default
    rng = np.random.default_rng(1212)
    data = pd.DataFrame({"x": rng.uniform(1, 3, 120)})
    data["y"] = rng.poisson(np.exp(0.2 * np.log(data["x"]) + 0.5))
    res = smf.poisson("y ~ np.log(x)", data).fit(disp=0)
    new = pd.DataFrame({"x": [1.5, 2.5]})
    distr = res.get_distribution(exog=new)
    expected = np.exp(res.params.iloc[0] + res.params.iloc[1] * np.log(new["x"]))
    assert_allclose(distr.mean(), expected, rtol=1e-10)
    new_exog = np.column_stack([np.ones(2), np.log(new["x"])])
    distr2 = res.get_distribution(exog=new_exog, transform=False)
    assert_allclose(distr2.mean(), expected, rtol=1e-10)


@pytest.mark.parametrize("kind", ["logit", "probit", "poisson"])
def test_get_prediction_delta_method(kind):
    # prediction standard errors by the delta method and the confidence
    # intervals of the mean by the transformation of the interval of the
    # linear predictor
    res = _fit_simulated(kind)
    rows = res.model.exog[:6] * 0.9
    cov = np.asarray(res.cov_params())
    linpred = rows @ np.asarray(res.params)
    se_lin = np.sqrt(np.einsum("ij,jk,ik->i", rows, cov, rows))
    mean, dmean = _mean_and_derivative(kind, linpred)
    crit = stats.norm.ppf(0.975)

    pred = res.get_prediction(rows)
    assert_allclose(pred.predicted, mean, rtol=1e-10)
    assert_allclose(pred.se, dmean * se_lin, rtol=1e-8)
    ci = pred.conf_int()
    low, _ = _mean_and_derivative(kind, linpred - crit * se_lin)
    upp, _ = _mean_and_derivative(kind, linpred + crit * se_lin)
    assert_allclose(ci[:, 0], low, rtol=1e-8)
    assert_allclose(ci[:, 1], upp, rtol=1e-8)

    pred_lin = res.get_prediction(rows, which="linear")
    assert_allclose(pred_lin.predicted, linpred, rtol=1e-10)
    assert_allclose(pred_lin.se, se_lin, rtol=1e-8)
    ci_lin = pred_lin.conf_int()
    assert_allclose(ci_lin[:, 0], linpred - crit * se_lin, rtol=1e-8)
    assert_allclose(ci_lin[:, 1], linpred + crit * se_lin, rtol=1e-8)

    # the mean over the observations, with and without weights
    weights = np.linspace(0.5, 1.5, rows.shape[0])
    for agg_weights, w in [(None, np.ones(rows.shape[0])), (weights, weights)]:
        pred_avg = res.get_prediction(
            rows, average=True, agg_weights=agg_weights
        )
        jac = (w[:, None] * dmean[:, None] * rows).mean(0)
        se_avg = np.sqrt(jac @ cov @ jac)
        avg = (w * mean).mean()
        assert_allclose(pred_avg.predicted, avg, rtol=1e-10)
        assert_allclose(pred_avg.se, se_avg, rtol=1e-8)
        ci_avg = pred_avg.conf_int()
        assert_allclose(ci_avg[0, 0], avg - crit * se_avg, rtol=1e-8)
        assert_allclose(ci_avg[0, 1], avg + crit * se_avg, rtol=1e-8)


def test_get_prediction_use_t_cluster():
    # with use_t the confidence intervals use the t distribution with
    # df_resid degrees of freedom, and with cluster robust covariance with
    # the number of clusters minus one degrees of freedom
    exog, _, y_count, _ = _simulated_results_data()
    groups = np.repeat(np.arange(25), 10)
    rows = exog[:4]
    for fit_kwds, df in [
        ({}, 250 - 3),
        ({"cov_type": "cluster", "cov_kwds": {"groups": groups}}, 24),
    ]:
        res = Poisson(y_count, exog).fit(disp=0, use_t=True, **fit_kwds)
        cov = np.asarray(res.cov_params())
        linpred = rows @ np.asarray(res.params)
        se_lin = np.sqrt(np.einsum("ij,jk,ik->i", rows, cov, rows))
        crit = stats.t.ppf(0.975, df)

        ci = res.get_prediction(rows).conf_int()
        assert_allclose(ci[:, 0], np.exp(linpred - crit * se_lin), rtol=1e-8)
        assert_allclose(ci[:, 1], np.exp(linpred + crit * se_lin), rtol=1e-8)
        ci = res.get_prediction(rows, which="linear").conf_int()
        assert_allclose(ci[:, 0], linpred - crit * se_lin, rtol=1e-8)
        assert_allclose(ci[:, 1], linpred + crit * se_lin, rtol=1e-8)


def test_get_prediction_prob_y_values():
    # probabilities of given outcomes of a Poisson model with the delta method
    # standard errors: d pmf(y) / d mean = pmf(y - 1) - pmf(y)
    res = _fit_simulated("poisson")
    rows = res.model.exog[:5]
    y_values = np.arange(4)
    cov = np.asarray(res.cov_params())
    mean = np.exp(rows @ np.asarray(res.params))
    pmf = stats.poisson.pmf(y_values, mean[:, None])
    pmf_lag = stats.poisson.pmf(y_values - 1, mean[:, None])

    pred = res.get_prediction(rows, which="prob", y_values=y_values)
    assert_allclose(pred.predicted, pmf, rtol=1e-8)
    jac = (pmf_lag - pmf)[:, :, None] * mean[:, None, None] * rows[:, None, :]
    se = np.sqrt(np.einsum("nyj,jk,nyk->ny", jac, cov, jac))
    assert_allclose(pred.se, se, rtol=1e-6)

    pred_avg = res.get_prediction(rows, which="prob", y_values=y_values, average=True)
    assert_allclose(pred_avg.predicted, pmf.mean(0), rtol=1e-8)
    jac_avg = jac.mean(0)
    se_avg = np.sqrt(np.einsum("yj,jk,yk->y", jac_avg, cov, jac_avg))
    assert_allclose(pred_avg.se, se_avg, rtol=1e-6)


@pytest.mark.parametrize("nrows", [1, 5])
def test_get_prediction_prob_one_y_value(nrows):
    # se was a column next to 1-d predicted, so that tvalues had shape (n, n)
    # and conf_int had shape (n, 2 n)
    res = _fit_simulated("poisson")
    rows = res.model.exog[:nrows]
    cov = np.asarray(res.cov_params())
    mean = np.exp(rows @ np.asarray(res.params))
    pmf = stats.poisson.pmf(1, mean)
    # d pmf(1) / d params = (pmf(0) - pmf(1)) * mean * x
    jac = ((stats.poisson.pmf(0, mean) - pmf) * mean)[:, None] * rows
    se = np.sqrt(np.einsum("ij,jk,ik->i", jac, cov, jac))
    crit = stats.norm.ppf(0.975)

    pred = res.get_prediction(rows, which="prob", y_values=[1])
    assert_allclose(pred.predicted, pmf, rtol=1e-8, strict=True)
    assert_allclose(pred.se, se, rtol=1e-6, strict=True)
    assert_allclose(pred.tvalues, pmf / se, rtol=1e-6, strict=True)
    ci = np.column_stack([pmf - crit * se, pmf + crit * se])
    assert_allclose(pred.conf_int(), ci, rtol=1e-6, strict=True)
    frame = pred.summary_frame()
    assert_allclose(frame, np.column_stack([pmf, se, ci]), rtol=1e-6)


def test_get_prediction_prob_one_row():
    # se had shape (1, 3) next to predicted with shape (3,)
    res = _fit_simulated("poisson")
    y_values = np.arange(3)
    row, others = res.model.exog[:1], res.model.exog[:4]
    pred = res.get_prediction(row, which="prob", y_values=y_values)
    expected = res.get_prediction(others, which="prob", y_values=y_values)
    assert_allclose(pred.predicted, expected.predicted[0], strict=True)
    assert_allclose(pred.se, expected.se[0], strict=True)
    assert pred.conf_int().shape == (3, 2)
    assert pred.summary_frame().shape == (3, 4)


@pytest.mark.parametrize("kind", ["logit", "poisson"])
def test_get_prediction_average_1d(kind):
    # the average is one prediction, as the prediction of one row
    res = _fit_simulated(kind)
    pred = res.get_prediction(average=True)
    for name in ["predicted", "var_pred", "se", "tvalues"]:
        assert getattr(pred, name).shape == (1,), name
    assert pred.conf_int().shape == (1, 2)
    assert pred.summary_frame().shape == (1, 4)


def test_summary_yname_list_mnlogit():
    # names of the equations in the parameter tables of MNLogit
    res = _fit_mnlogit_for_summary()
    names = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    text = str(res.summary(yname="resp", yname_list=names))
    headers = [line.split()[0] for line in text.splitlines() if "coef" in line]
    assert headers == names
    assert "resp" in text
    text = str(res.summary(yname="resp"))
    headers = [line.split()[0] for line in text.splitlines() if "coef" in line]
    assert headers == [f"resp={i}" for i in range(1, 7)]


def test_summary_yname_list_ignored_single_equation():
    # yname_list is only used by the equations of MNLogit
    res = _fit_simulated("logit")
    text = str(res.summary(yname="resp", yname_list=["a", "b"]))
    other = str(res.summary(yname="resp"))
    # the summary has the time of day, which differs if a second ends between
    # the two calls
    clock = re.compile(r"\d\d:\d\d:\d\d")
    assert clock.sub("", text) == clock.sub("", other)
    assert "resp" in text


@pytest.mark.parametrize("kind", ["logit", "poisson"])
def test_get_influence(kind):
    # the leverage of a canonical link GLM is w_i x_i' (X' W X)^{-1} x_i with
    # the variance function as weights
    res = _fit_simulated(kind)
    exog = res.model.exog
    mean = np.asarray(res.predict())
    weights = mean * (1 - mean) if kind == "logit" else mean
    leverage = weights * np.einsum(
        "ij,jk,ik->i", exog, np.linalg.inv((exog.T * weights) @ exog), exog
    )
    infl = res.get_influence()
    assert_allclose(infl.hat_matrix_diag, leverage, rtol=1e-8, atol=1e-14)
    assert_allclose(
        infl.resid_studentized,
        res.resid_pearson / np.sqrt(1 - leverage),
        rtol=1e-8,
    )

    family = sm.families.Binomial() if kind == "logit" else sm.families.Poisson()
    res_glm = sm.GLM(res.model.endog, exog, family=family).fit()
    infl_glm = res_glm.get_influence()
    assert_allclose(infl.hat_matrix_diag, infl_glm.hat_matrix_diag, rtol=1e-6)
    assert_allclose(infl.cooks_distance[0], infl_glm.cooks_distance[0], rtol=1e-5)


@pytest.mark.parametrize("kind", ["logit", "probit", "poisson", "nb"])
def test_fitted_values_and_residuals(kind):
    res = _fit_simulated(kind)
    exog = res.model.exog
    endog = np.asarray(res.model.endog)
    params = np.asarray(res.params)
    linpred = exog @ params[:3]
    mean, _ = _mean_and_derivative("poisson" if kind == "nb" else kind, linpred)
    if kind == "poisson":
        var = mean
    elif kind == "nb":
        # NB2 variance, alpha is the last parameter
        var = mean + params[-1] * mean**2
    else:
        var = mean * (1 - mean)
    assert_allclose(res.fittedvalues, linpred, rtol=1e-10)
    assert_allclose(res.resid_response, endog - mean, rtol=1e-10)
    assert_allclose(res.resid_pearson, (endog - mean) / np.sqrt(var), rtol=1e-8)


def test_results_pickle_with_callback_and_l1():
    # the callback and the function for the covariance of the l1 penalized
    # models cannot be pickled and are removed
    exog, _, y_count, _ = _simulated_results_data()
    model = Poisson(y_count, exog)
    res = model.fit(disp=0, callback=lambda params: None)
    res_l1 = model.fit_regularized(alpha=0.01, disp=0, trim_mode="off")
    for result in [res, res_l1]:
        loaded = pickle.loads(pickle.dumps(result))
        assert_allclose(loaded.params, result.params, rtol=1e-12)
        assert_allclose(loaded.bse, result.bse, rtol=1e-12)
        assert_allclose(loaded.llf, result.llf, rtol=1e-12)
        assert_allclose(loaded.predict(exog[:3]), result.predict(exog[:3]), rtol=1e-12)
        assert loaded.mle_settings["callback"] is None
    assert loaded.mle_settings["cov_params_func"] is None


def test_generalized_poisson_score_p_var_prob_nonzero():
    rng = np.random.RandomState(74123)
    n = 300
    exog = sm.add_constant(rng.standard_normal((n, 2)))
    lin = exog @ [0.5, 0.2, -0.1]
    endog = rng.poisson(np.exp(lin))

    mod = GeneralizedPoisson(endog, exog, p=2)
    res = mod.fit(disp=0)

    # _score_p is d(loglike)/dp holding the fitted params fixed, where
    # "p" here is the parameterization exponent (mod.parameterization =
    # p_ctor - 1), not one of the fitted params. Check it against a
    # central finite difference over models built with perturbed p.
    eps = 1e-6
    mod_hi = GeneralizedPoisson(endog, exog, p=2 + eps)
    mod_lo = GeneralizedPoisson(endog, exog, p=2 - eps)
    numeric = (mod_hi.loglike(res.params) - mod_lo.loglike(res.params)) / (2 * eps)
    assert_allclose(mod._score_p(res.params), numeric, rtol=1e-4)

    # _var and _prob_nonzero: GP2 closed forms (p=2 -> pm1 = 1 in the
    # variance formula), cross-checked against direct evaluation.
    mu = mod.predict(res.params)
    alpha = res.params[-1]
    expected_var = mu * (1 + alpha * mu) ** 2
    assert_allclose(mod._var(mu, res.params), expected_var, rtol=1e-12)

    expected_prob_nz = 1 - np.exp(-mu / (1 + alpha * mu))
    assert_allclose(mod._prob_nonzero(mu, res.params), expected_prob_nz,
                    rtol=1e-12)
    # a genuine probability
    assert np.all(mod._prob_nonzero(mu, res.params) > 0)
    assert np.all(mod._prob_nonzero(mu, res.params) < 1)


def test_poisson_cdf_pdf_match_scipy():
    rng = np.random.RandomState(999)
    n = 50
    endog = rng.poisson(4, size=n)
    exog = sm.add_constant(rng.standard_normal((n, 1)))
    mod = sm.Poisson(endog, exog)

    X = rng.standard_normal(n)
    lam = np.exp(X)
    assert_allclose(mod.cdf(X), stats.poisson.cdf(endog, lam), rtol=1e-12)
    assert_allclose(mod.pdf(X), stats.poisson.pmf(endog, lam), rtol=1e-12)


def test_count_model_fit_regularized_direct():
    # CountModel.fit_regularized is never reached through any of its own
    # subclasses: Poisson/GeneralizedPoisson/NegativeBinomial(P) each define
    # their own fit_regularized override that explicitly calls
    # super(CountModel, self).fit_regularized(...), deliberately skipping
    # over CountModel's own version. Exercise CountModel.fit_regularized
    # directly (unbound, called on a Poisson instance) to test it.
    rng = np.random.default_rng(20230817)
    nobs = 200
    exog = np.column_stack(
        (np.ones(nobs), rng.standard_normal(nobs), rng.standard_normal(nobs))
    )
    beta = np.array([0.3, 0.5, -0.4])
    endog = rng.poisson(np.exp(exog @ beta))

    mod = Poisson(endog, exog)
    res_unreg = mod.fit(disp=0)

    # alpha=0 (no penalty) should numerically recover the unregularized MLE
    res_direct = CountModel.fit_regularized(
        mod, alpha=0, disp=0, trim_mode="off"
    )
    assert isinstance(res_direct, L1CountResultsWrapper)
    assert_allclose(res_direct.params, res_unreg.params, atol=5e-5, rtol=5e-5)

    # CountModel.fit_regularized and Poisson's own fit_regularized override
    # both delegate to the identical DiscreteModel.fit_regularized call, so
    # with identical arguments they must return numerically identical
    # parameters -- only the results-wrapper class differs.
    res_poisson_reg = mod.fit_regularized(alpha=0, disp=0, trim_mode="off")
    assert isinstance(res_poisson_reg, L1PoissonResultsWrapper)
    assert_allclose(res_direct.params, res_poisson_reg.params, atol=0, rtol=0)

    # A large L1 penalty shrinks parameters toward zero.
    res_big = CountModel.fit_regularized(mod, alpha=25.0, disp=0)
    assert np.all(np.abs(res_big.params) <= np.abs(res_unreg.params) + 1e-8)
    assert np.any(np.abs(res_big.params) < np.abs(res_unreg.params) - 1e-3)


@pytest.mark.skipif(PYTHON_IMPL_WASM, reason="LinAlgError not raised on WASM")
def test_cov_params_func_l1_raises_on_nonfinite_hessian():
    # cov_params_func_l1's LinAlgError guard only ever caught a singular
    # Hessian: np.linalg.inv does not raise on non-finite input, it
    # silently returns an all-NaN matrix, so a NaN (or inf) Hessian used to
    # produce a results object whose every standard error, z-value, p-value
    # and confidence interval was NaN, with no error raised at all.
    rng = np.random.default_rng(0)
    nobs = 50
    exog = np.column_stack([np.ones(nobs), rng.standard_normal(nobs)])
    endog = rng.poisson(np.exp(0.5 + 0.3 * exog[:, 1]))
    mod = Poisson(endog, exog)

    class _NonFiniteHessianModel:
        # Anything with a .hessian(params) is accepted by
        # cov_params_func_l1 -- it never touches `self`, only the
        # `likelihood_model` argument -- so a minimal stand-in is enough to
        # exercise the guard directly and deterministically, rather than
        # trying to coax a real optimizer into landing on a NaN Hessian.
        def hessian(self, params):
            H = -np.eye(len(params))
            H[0, 1] = H[1, 0] = np.nan
            return H

    xopt = np.zeros(2)
    retvals = {"trimmed": np.array([False, False])}
    with pytest.raises(np.linalg.LinAlgError, match="non-finite"):
        mod.cov_params_func_l1(_NonFiniteHessianModel(), xopt, retvals)

    # The pre-existing singular-but-finite path is unaffected by the new
    # check -- still reaches np.linalg.inv and still raises its own,
    # differently-worded LinAlgError.
    class _SingularHessianModel:
        def hessian(self, params):
            return -np.ones((len(params), len(params)))

    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        mod.cov_params_func_l1(_SingularHessianModel(), xopt, retvals)


def test_logit_family_is_binomial():
    rng = np.random.RandomState(998)
    n = 50
    exog = sm.add_constant(rng.standard_normal((n, 1)))
    endog = rng.binomial(1, 0.5, n)
    mod = Logit(endog, exog)
    assert isinstance(mod.family, sm.families.Binomial)


class TestMNLogitScoreTest:
    """Tests for MNLogit score_test with exog_extra (GH#9273).

    The score_test variable addition test previously crashed because MNLogit
    did not implement score_factor or hessian_factor. This test class verifies
    that the fix works correctly.
    """

    @classmethod
    def setup_class(cls):
        np.random.seed(789)
        n = 500
        X = np.random.randn(n, 3)
        X = sm.add_constant(X)
        x_extra = np.random.randn(n, 2)
        X_full = np.column_stack((X, x_extra))

        # Generate y from the restricted model (no effect of extra vars)
        beta = np.array([[0.5, -0.3], [0.2, 0.1], [-0.1, 0.4], [0.3, -0.2]])
        linpred = X @ beta
        pr = np.exp(np.column_stack((np.zeros(n), linpred)))
        pr = pr / pr.sum(axis=1, keepdims=True)
        y = np.array([np.random.choice(3, p=p) for p in pr])

        cls.model_drop = sm.MNLogit(y, X)
        cls.model_full = sm.MNLogit(y, X_full)
        cls.exog_extra = x_extra
        cls.nobs = n

    def test_score_test_smoke(self):
        """score_test with exog_extra should not crash (GH#9273)."""
        res_drop = self.model_drop.fit(disp=0)
        test_result = res_drop.score_test(exog_extra=self.exog_extra)
        assert np.isfinite(test_result.statistic)
        assert 0 <= test_result.pvalue <= 1
        # 2 extra columns * (J-1=2) equations = 4 constraints
        assert test_result.k_constraint == 4

    def test_score_test_df(self):
        """k_constraints should equal k_extra * (J-1)."""
        res_drop = self.model_drop.fit(disp=0)
        # Single extra column
        test_result = res_drop.score_test(exog_extra=self.exog_extra[:, :1])
        assert test_result.k_constraint == 2
        # Two extra columns
        test_result = res_drop.score_test(exog_extra=self.exog_extra)
        assert test_result.k_constraint == 4

    def test_score_wald_equivalence(self):
        """Score test should be close to Wald test from the full model."""
        res_drop = self.model_drop.fit(disp=0)
        res_full = self.model_full.fit(disp=0)

        test_result = res_drop.score_test(exog_extra=self.exog_extra)
        lm_stat, lm_pval = test_result

        # Build restriction matrix for Wald test on full model
        K_full = self.model_full.exog.shape[1]  # 6
        n_eq = self.model_full.J - 1  # 2
        k_extra = self.exog_extra.shape[1]  # 2
        r_matrix = np.zeros((k_extra * n_eq, K_full * n_eq))
        for eq in range(n_eq):
            for k in range(k_extra):
                row = eq * k_extra + k
                col = eq * K_full + (K_full - k_extra + k)
                r_matrix[row, col] = 1.0

        wald = res_full.wald_test(r_matrix, scalar=True)
        wald_stat = float(wald.statistic)

        # Under correct specification, LM and Wald should be close
        assert_allclose(lm_stat, wald_stat, rtol=0.3)

    def test_score_test_hc0(self):
        """HC0 robust covariance should work for MNLogit score_test."""
        res_drop = self.model_drop.fit(disp=0)
        res = res_drop.score_test(
            exog_extra=self.exog_extra, cov_type="HC0", demean=True
        )
        assert np.isfinite(res.statistic)
        assert 0 <= res.pvalue <= 1
        assert res.k_constraint == 4

    def test_score_factor_consistency(self):
        """score_factor should reproduce score_obs via Kronecker product."""
        res = self.model_drop.fit(disp=0)
        params = np.asarray(res.params).ravel("F")
        model = res.model

        sf = model.score_factor(params)
        score_obs_from_factor = (
            sf[:, :, None] * model.exog[:, None, :]
        ).reshape(self.nobs, -1)
        score_obs = model.score_obs(params)
        assert_allclose(score_obs_from_factor, score_obs, rtol=1e-10)

    def test_hessian_factor_consistency(self):
        """hessian_factor should reproduce hessian via block structure."""
        res = self.model_drop.fit(disp=0)
        params = np.asarray(res.params).ravel("F")
        model = res.model

        hf = model.hessian_factor(params)
        K = model.K
        n_eq = model.J - 1
        hessian_from_factor = np.empty((n_eq * K, n_eq * K))
        for j in range(n_eq):
            for ll in range(n_eq):
                hessian_from_factor[j*K:(j+1)*K, ll*K:(ll+1)*K] = (
                    (model.exog.T * hf[:, j, ll]) @ model.exog
                )
        hessian = model.hessian(params)
        assert_allclose(hessian_from_factor, hessian, rtol=1e-10)

    @pytest.mark.singleton_randomstate
    def test_score_test_4_categories(self):
        """score_test should work with J=4 categories."""
        np.random.seed(456)
        n = 300
        X = np.random.randn(n, 2)
        X = sm.add_constant(X)
        y_probs = np.random.dirichlet([1, 1, 1, 1], size=n)
        y = np.array([np.random.choice(4, p=p) for p in y_probs])

        model = sm.MNLogit(y, X)
        result = model.fit(disp=0)

        exog_extra = np.random.randn(n, 1)
        test_result = result.score_test(exog_extra=exog_extra)
        assert np.isfinite(test_result.statistic)
        assert 0 <= test_result.pvalue <= 1
        # 1 extra column * (J-1=3) equations = 3 constraints
        assert test_result.k_constraint == 3


@pytest.mark.parametrize("link_name", ["Logit", "Probit"])
def test_binary_model_matches_glm_binomial(link_name):
    # Logit and Probit are the binomial GLM with the logit and probit link
    from statsmodels.genmod import families

    rng = np.random.default_rng(47109)
    nobs = 150
    exog = sm.add_constant(rng.standard_normal((nobs, 2)))
    offset = rng.uniform(-0.5, 0.5, nobs)
    if link_name == "Logit":
        model_class = Logit
        noise = rng.logistic(size=nobs)
    else:
        model_class = Probit
        noise = rng.standard_normal(nobs)
    endog = (exog @ [0.2, 0.9, -0.7] + offset + noise > 0).astype(int)
    family = families.Binomial(link=getattr(families.links, link_name)())
    model = model_class(endog, exog, offset=offset)
    glm = sm.GLM(endog, exog, family=family, offset=offset)

    # parameters that are not the optimum
    params = np.array([0.1, 0.5, -0.4])
    assert_allclose(model.loglike(params), glm.loglike(params, scale=1.0), rtol=1e-12)
    assert_allclose(model.score(params), glm.score(params, scale=1.0), rtol=1e-9)
    assert_allclose(
        model.hessian(params),
        glm.hessian(params, scale=1.0, observed=True),
        rtol=1e-9,
    )

    res = model.fit(disp=0, tol=1e-12)
    res_glm = glm.fit()
    # the optimizers stop at different points, the GLM is IRLS
    assert_allclose(res.params, res_glm.params, rtol=1e-5)
    assert_allclose(res.llf, res_glm.llf, rtol=1e-9)
    assert_allclose(res.llnull, res_glm.llnull, rtol=1e-9)
    assert_allclose(res.aic, res_glm.aic, rtol=1e-9)
    assert_allclose(res.bic, res_glm.bic, rtol=1e-9)
    # the covariance of the discrete model is the inverse of the observed
    # information, which the GLM uses only for the canonical link
    cov = np.linalg.inv(-glm.hessian(res.params, scale=1.0, observed=True))
    assert_allclose(res.bse, np.sqrt(np.diag(cov)), rtol=1e-8)

    mu = res.predict()
    assert_allclose(mu, family.fitted(res.model.predict(res.params, which="linear")))
    assert_allclose(res.resid_response, endog - mu, rtol=1e-12)
    assert_allclose(
        res.resid_pearson, (endog - mu) / np.sqrt(mu * (1 - mu)), rtol=1e-12
    )
    assert_allclose(res.resid_dev, family.resid_dev(endog, mu), rtol=1e-9)


def test_mnlogit_two_categories_match_logit():
    rng = np.random.default_rng(90210)
    nobs = 120
    exog = sm.add_constant(rng.standard_normal((nobs, 2)))
    endog = (exog @ [0.1, 0.8, -0.6] + rng.logistic(size=nobs) > 0).astype(int)
    mnlogit = MNLogit(endog, exog)
    logit = Logit(endog, exog)

    # fixed parameters that are not the optimum
    params = np.array([0.3, -0.2, 0.5])
    assert_allclose(mnlogit.loglike(params), logit.loglike(params), rtol=1e-12)
    assert_allclose(mnlogit.score(params), logit.score(params), rtol=1e-10)
    assert_allclose(mnlogit.score_obs(params), logit.score_obs(params), rtol=1e-10)
    assert_allclose(mnlogit.hessian(params), logit.hessian(params), rtol=1e-10)
    prob = logit.predict(params)
    assert_allclose(
        mnlogit.predict(params[:, None]), np.column_stack((1 - prob, prob)), rtol=1e-12
    )

    res = mnlogit.fit(disp=0, tol=1e-12)
    res_logit = logit.fit(disp=0, tol=1e-12)
    assert_allclose(np.asarray(res.params)[:, 0], res_logit.params, rtol=1e-6)
    assert_allclose(np.asarray(res.bse)[:, 0], res_logit.bse, rtol=1e-6)
    assert_allclose(res.cov_params(), res_logit.cov_params(), rtol=1e-6)
    assert_allclose(np.asarray(res.conf_int())[0], res_logit.conf_int(), rtol=1e-6)
    assert_allclose(res.llf, res_logit.llf, rtol=1e-10)
    assert_allclose(res.llnull, res_logit.llnull, rtol=1e-8)
    assert_allclose(res.aic, res_logit.aic, rtol=1e-10)
    assert_allclose(res.bic, res_logit.bic, rtol=1e-10)
    assert_allclose(res.df_model, res_logit.df_model)
    assert_allclose(res.df_resid, res_logit.df_resid)
    assert_equal(res.pred_table(), res_logit.pred_table())
    assert_allclose(res.resid_response[:, 1], res_logit.resid_response, rtol=1e-6)
    assert_allclose(res.resid_response[:, 0], -res_logit.resid_response, rtol=1e-6)


def test_mnlogit_derivatives_numerical():
    from statsmodels.tools.numdiff import approx_fprime

    endog, exog = _mnlogit_array_data()
    model = MNLogit(endog, exog)
    # parameters that are not the optimum, 3 coefficients in 2 equations
    params = np.array([0.2, -0.3, 0.5, 0.1, 0.4, -0.2])

    score = approx_fprime(params, model.loglike, centered=True)
    assert_allclose(model.score(params), score, rtol=1e-6)
    hessian = approx_fprime(params, model.score, centered=True)
    assert_allclose(model.hessian(params), hessian, rtol=1e-6)
    # the log-likelihood of an observation sums the columns of loglikeobs
    jac = approx_fprime(params, lambda p: model.loglikeobs(p).sum(1), centered=True)
    # atol: the error of the centered difference is of the order 1e-10
    assert_allclose(model.score_obs(params), jac, rtol=1e-6, atol=1e-8)
    assert_allclose(model.score_obs(params).sum(0), model.score(params), rtol=1e-12)
    assert_allclose(model.loglikeobs(params).sum(), model.loglike(params), rtol=1e-12)
    llf, score = model.loglike_and_score(params)
    assert_allclose(llf, model.loglike(params), rtol=1e-12)
    assert_allclose(score, model.score(params), rtol=1e-12)


@pytest.mark.parametrize("model_class", [Logit, Probit])
def test_binary_derivatives_complex_step(model_class):
    # complex step derivatives of the log-likelihood are exact and need the
    # log-likelihood to accept complex parameters
    from statsmodels.tools.numdiff import approx_fprime_cs

    endog, exog = _mnlogit_array_data()
    model = model_class((endog > 0).astype(int), exog)
    params = np.array([0.3, -0.2, 0.5])
    assert_allclose(
        model.score(params), approx_fprime_cs(params, model.loglike), rtol=1e-9
    )
    assert_allclose(
        model.score_obs(params), approx_fprime_cs(params, model.loglikeobs), rtol=1e-9
    )
    assert_allclose(
        model.hessian(params), approx_fprime_cs(params, model.score), rtol=1e-8
    )


def test_logit_complex_step_extreme_linpred():
    # the complex log-likelihood does not overflow for a large linear
    # predictor of either sign
    from scipy import special

    from statsmodels.tools.numdiff import approx_fprime_cs

    x = np.array([-800.0, -30.0, -1.0, 0.5, 30.0, 800.0])
    endog = np.array([1, 0, 1, 0, 0, 1])
    exog = np.column_stack((np.ones(x.shape[0]), x))
    model = Logit(endog, exog)
    params = np.array([0.0, 1.0])
    q = 2 * endog - 1
    # log Phi(z) = -log(1 + exp(-z)), evaluated stably with the log of expit
    expected = special.log_expit(q * x)
    assert_allclose(model.loglikeobs(params), expected, rtol=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        score_cs = approx_fprime_cs(params, model.loglike)
        jac_cs = approx_fprime_cs(params, model.loglikeobs)
    # the score of the observations is (y - expit(x)) * (1, x)
    expected_jac = (endog - special.expit(x))[:, None] * exog
    assert_allclose(jac_cs, expected_jac, rtol=1e-9)
    assert_allclose(score_cs, expected_jac.sum(0), rtol=1e-9)


def _mnlogit_multinom_data():
    # 60 observations with 3 categories, generated by simulation in R
    x1 = np.array(
        [1.62, 0.29, -0.2, 0.7, -0.36, -0.51, -0.73, 1.76, 0.07, 1.78, 1.65, -0.11,
         -0.9, -0.67, 0.58, 0.51, 0.1, -1.02, 0.08, 1.29, -0.2, 1.71, -0.19, -0.33,
         -0.12, -0.08, -1.26, 0.15, 0.65, -0.44, -1.82, 2.38, 0.64, 0.28, 0.62, 2.38,
         1.58, -0.15, -1.25, 1.31, 0.32, 1.68, -1.28, 0.88, 0.41, -0.47, 0.06, -1.63,
         0.06, 1.22, -0.08, 0.33, -0.68, -1.69, -0.66, -0.66, 1.02, -0.41, 0.43,
         -0.64]
    )  # fmt: skip
    x2 = np.array(
        [-1.48, -0.71, 0.67, -0.87, -0.74, 1.12, 0.4, -1.33, 0.84, -0.03, -0.03,
         -1.45, -0.16, -0.1, -1.41, 0.48, -0.33, 1.11, -0.58, -0.82, -0.6, -1.09,
         1.69, 1.04, -0.23, 0.43, 0.79, 0.89, -0.32, 0.8, 0.0, -1.06, 1.91, 0.55,
         2.11, -0.15, 0.62, -0.88, 0.38, 0.93, -0.19, -1.16, 1.6, -0.96, 0.09, -1.7,
         0.69, 0.77, -0.66, -2.73, -0.09, 1.18, 0.35, 0.02, -0.66, -0.07, 0.22, 1.41,
         -1.08, 0.58]
    )  # fmt: skip
    y = np.array(
        [0, 1, 0, 1, 1, 2, 2, 0, 2, 1, 1, 1, 1, 2, 1, 2, 2, 2, 0, 1, 0, 2, 2, 2, 1,
         0, 2, 2, 1, 0, 2, 1, 0, 2, 2, 1, 1, 0, 0, 0, 1, 1, 2, 0, 2, 0, 0, 2, 2, 1,
         1, 2, 1, 0, 0, 2, 0, 2, 1, 2]
    )  # fmt: skip
    groups = np.repeat(np.arange(12), 5)
    return y, sm.add_constant(np.column_stack((x1, x2))), groups


def test_mnlogit_multinom_reference():
    # Reference values from R: nnet::multinom(factor(y) ~ x1 + x2, Hess=TRUE,
    # reltol=1e-15, maxit=1000) for the estimates, vcov and logLik, and the
    # package sandwich, sandwich(model) for HC0, vcovCL(model, cluster=g,
    # type="HC0", cadjust=FALSE) for clusters and kernHAC(model,
    # prewhite=FALSE, bw=3, kernel="Bartlett", adjust=FALSE) for HAC. The
    # coefficients are ordered by equation, like the flattened params.
    endog, exog, groups = _mnlogit_multinom_data()
    params = [-0.267690142288, 0.564404273903, -0.510830647425,
              -0.0407787842167, -0.447037696929, 1.08574632189]  # fmt: skip
    bse = {
        "nonrobust": [0.403296185844, 0.390254875702, 0.432069050576,
                      0.380789501266, 0.414297270256, 0.459964265708],
        "HC0": [0.379611988146, 0.396616057932, 0.409426044928,
                0.394876157964, 0.436188529386, 0.499772137489],
        "cluster": [0.350063448636, 0.345620060485, 0.358388750299,
                    0.358095358583, 0.447244664836, 0.384928198506],
        "HAC": [0.371995543856, 0.388812169119, 0.415563132913,
                0.37135304651, 0.422134236025, 0.447781866923],
    }  # fmt: skip
    fit_kwds = {
        "nonrobust": {},
        "HC0": {},
        "cluster": {
            "cov_kwds": {
                "groups": groups,
                "use_correction": False,
                "df_correction": False,
            }
        },
        "HAC": {"cov_kwds": {"maxlags": 2, "use_correction": False}},
    }
    model = MNLogit(endog, exog)
    for cov_type, expected in bse.items():
        res = model.fit(disp=0, tol=1e-12, cov_type=cov_type, **fit_kwds[cov_type])
        assert res.cov_type == cov_type
        assert_allclose(np.asarray(res.params).ravel(order="F"), params, rtol=1e-6)
        assert_allclose(np.asarray(res.bse).ravel(order="F"), expected, rtol=1e-6)
    assert_allclose(res.llf, -52.0758165363, rtol=1e-10)
    assert_allclose(res.aic, 116.151633073, rtol=1e-10)


@pytest.mark.parametrize("model_class", [Logit, Probit])
def test_binary_derivatives_for_margins(model_class):
    # The derivatives of the predicted probability that the marginal effects use,
    # without exog the exog of the model is used
    from scipy import stats

    endog, exog = _mnlogit_array_data()
    model = model_class((endog > 0).astype(int), exog)
    params = np.array([0.2, -0.3, 0.5])
    dist = stats.logistic if model_class is Logit else stats.norm
    pdf = dist.pdf(exog @ params)[:, None]

    d_params = model._derivative_predict(params)
    assert_allclose(d_params, pdf * exog, rtol=1e-12)
    assert_allclose(model._derivative_predict(params, exog=exog), d_params, rtol=1e-14)
    d_exog = model._derivative_exog(params)
    assert_allclose(d_exog, pdf * params, rtol=1e-12)
    assert_allclose(model._derivative_exog(params, exog=exog), d_exog, rtol=1e-14)
    # an offset shifts the linear predictor
    offset = np.linspace(-0.5, 0.5, exog.shape[0])
    pdf_off = dist.pdf(exog @ params + offset)[:, None]
    assert_allclose(
        model._derivative_predict(params, offset=offset), pdf_off * exog, rtol=1e-12
    )


def test_logit_loglikeobs_extreme_linpred():
    # gh-3923: log(cdf(z)) overflowed in exp for large |z|, producing -inf
    # loglikeobs values and RuntimeWarnings.  The logaddexp-based
    # computation is stable and agrees with the stable reference.
    from scipy.special import log_expit

    n = 50
    z = np.linspace(-1e4, 1e4, n)
    X = np.column_stack([np.ones(n), z])
    y = np.ones(n, dtype=int)  # integer endog exercises the asarray path
    params = np.array([0.0, 1.0])

    model = sm.Logit(y, X)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loglikeobs = model.loglikeobs(params)
        loglike = model.loglike(params)

    assert np.all(np.isfinite(loglikeobs))
    assert np.all(np.isfinite(loglike))
    assert_allclose(loglikeobs, log_expit(z), rtol=1e-14)
    assert_allclose(loglike, loglikeobs.sum(), rtol=1e-14)


def test_probit_loglikeobs_extreme_linpred():
    # log(clip(cdf(z), eps, 1)) was flat at log(eps) for z below about -8
    # and log(cdf(z)) underflows to -inf below about -38.  The log_ndtr
    # based computation is exact and agrees with the stable reference.
    from scipy import stats

    n = 50
    z = np.linspace(-1e4, 1e4, n)
    X = np.column_stack([np.ones(n), z])
    y = np.ones(n, dtype=int)
    params = np.array([0.0, 1.0])

    model = sm.Probit(y, X)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loglikeobs = model.loglikeobs(params)
        loglike = model.loglike(params)
        score_obs = model.score_obs(params)
        hessian = model.hessian(params)

    assert np.all(np.isfinite(loglikeobs))
    assert np.all(np.isfinite(score_obs))
    assert np.all(np.isfinite(hessian))
    assert_allclose(loglikeobs, stats.norm.logcdf(z), rtol=1e-14)
    assert_allclose(loglike, loglikeobs.sum(), rtol=1e-14)
    # score factor is the inverse Mills ratio phi(z) / Phi(z)
    mills = np.exp(stats.norm.logpdf(z) - stats.norm.logcdf(z))
    assert_allclose(score_obs, mills[:, None] * X, rtol=1e-12)


def _mnlogit_formula_data(nobs=120):
    rng = np.random.default_rng(9475)
    x = rng.normal(size=nobs)
    code = rng.choice(3, size=nobs, p=[0.3, 0.3, 0.4])
    code = np.where(rng.uniform(size=nobs) < 0.5, (code + (x > 0)) % 3, code)
    choice = np.array(["bus", "car", "train"])[code]
    return pd.DataFrame(
        {
            "x": x,
            "z": rng.normal(size=nobs),
            "code": code,
            "choice": choice,
            "ordered": pd.Categorical(choice, categories=["train", "car", "bus"]),
            "flag": choice == "car",
        }
    )


@pytest.mark.filterwarnings(
    "ignore::statsmodels.tools.sm_exceptions.SpecificationWarning"
)
@pytest.mark.parametrize(
    "lhs, get_endog, endog_name, names",
    [
        (
            "choice",
            lambda d: d["choice"],
            "choice",
            {0: "bus", 1: "car", 2: "train"},
        ),
        (
            "ordered",
            lambda d: d["ordered"],
            "ordered",
            {0: "train", 1: "car", 2: "bus"},
        ),
        ("C(code)", lambda d: d["code"], "C(code)", {0: "0", 1: "1", 2: "2"}),
        (
            "C(code, levels=[2, 0, 1])",
            lambda d: pd.Series(
                pd.Categorical(d["code"], categories=[2, 0, 1]), name="code"
            ),
            "C(code, levels=[2, 0, 1])",
            {0: "2", 1: "0", 2: "1"},
        ),
        ("flag", lambda d: d["flag"], "flag", None),
    ],
)
def test_mnlogit_formula_categorical_endog(lhs, get_endog, endog_name, names):
    # GH#9475: the formula engine expands a str, bool or categorical response
    # into one indicator column per category, and this was rejected
    data = _mnlogit_formula_data()
    res = MNLogit.from_formula(f"{lhs} ~ x + z", data).fit(disp=0)
    mod = res.model
    assert mod.endog_names == endog_name
    if names is not None:
        # the labels of the categories, not those of the columns of the design
        assert mod.names == names
        summ = res.summary().as_text()
        assert f"{endog_name}={names[1]}" in summ
        assert f"{endog_name}={names[2]}" in summ

    # same as the array API with the response as endog
    exog = pd.DataFrame({"Intercept": 1.0, "x": data["x"], "z": data["z"]})
    expected = MNLogit(get_endog(data), exog).fit(disp=0)
    assert mod.J == expected.model.J
    assert_equal(mod.wendog, expected.model.wendog)
    assert_allclose(res.params.to_numpy(), expected.params.to_numpy(), rtol=1e-8)
    assert_allclose(res.bse.to_numpy(), expected.bse.to_numpy(), rtol=1e-6)
    assert_allclose(res.llf, expected.llf, rtol=1e-10)
    assert_equal(res.params.index.to_numpy(), expected.params.index.to_numpy())
    if names is not None:
        assert_equal(mod.names, expected.model.names)
        assert_equal(
            res.cov_params().columns.to_numpy(),
            expected.cov_params().columns.to_numpy(),
        )
        newdata = data.iloc[:5]
        assert_allclose(
            res.predict(newdata), expected.predict(exog.iloc[:5]), rtol=1e-8
        )


@pytest.mark.filterwarnings(
    "ignore::statsmodels.tools.sm_exceptions.SpecificationWarning"
)
def test_mnlogit_formula_categorical_endog_missing():
    data = _mnlogit_formula_data()
    data["choice"] = data["choice"].astype(object)
    data.loc[3, "choice"] = None
    data.loc[7, "x"] = np.nan
    res = MNLogit.from_formula("choice ~ x", data).fit(disp=0)
    assert res.nobs == data.shape[0] - 2
    assert res.model.endog_names == "choice"

    keep = data.drop(index=[3, 7])
    exog = pd.DataFrame({"Intercept": 1.0, "x": keep["x"]})
    expected = MNLogit(keep["choice"], exog).fit(disp=0)
    assert_allclose(res.params.to_numpy(), expected.params.to_numpy(), rtol=1e-8)
    assert_equal(res.model.names, expected.model.names)


@pytest.mark.parametrize(
    "lhs",
    [
        "x + z",  # two numeric columns
        "choice + z",  # a categorical and a numeric column
        "C(code) + choice",  # two categorical variables
        "choice:ordered",  # an interaction of two categorical variables
        "choice:z",  # a categorical interacted with a numeric variable
    ],
)
def test_mnlogit_formula_multiple_column_endog_raises(lhs):
    # only a single categorical variable can be expanded to the categories
    data = _mnlogit_formula_data()
    with pytest.raises(ValueError, match=r"multiple columns.*single categorical"):
        MNLogit.from_formula(f"{lhs} ~ x", data)


def test_probit_extreme_observation_fit():
    # One extreme, misclassified observation drives q * XB to -60 at
    # reasonable params.  The clipped loglike and score were far from the
    # exact values there, the unclipped hessian was nan, and bfgs stopped
    # at a spurious optimum with nan standard errors.
    from scipy import optimize, stats

    from statsmodels.tools.numdiff import approx_fprime_cs, approx_hess

    rng = np.random.default_rng(1)
    n = 300
    x = rng.standard_normal(n)
    y = (1.5 * x + rng.standard_normal(n) > 0).astype(int)
    x = np.append(x, 40.0)
    y = np.append(y, 0)
    X = np.column_stack([np.ones(n + 1), x])
    q = 2 * y - 1
    model = sm.Probit(y, X)

    params = np.array([0.0, 1.5])
    z = q * (X @ params)
    assert z.min() < -50
    assert_allclose(model.loglike(params), stats.norm.logcdf(z).sum(), rtol=1e-12)
    mills = np.exp(stats.norm.logpdf(z) - stats.norm.logcdf(z))
    assert_allclose(model.score(params), X.T @ (q * mills), rtol=1e-12)
    assert_allclose(model.score(params), approx_fprime_cs(params, model.loglike), rtol=1e-8)
    assert_allclose(model.hessian(params), approx_hess(params, model.loglike), rtol=1e-4)

    # both optimizers agree with a direct minimization of the exact loglike
    ref = optimize.minimize(
        lambda b: -stats.norm.logcdf(q * (X @ b)).sum(), params, method="BFGS"
    )
    for method in ["newton", "bfgs"]:
        res = model.fit(method=method, disp=0, maxiter=200)
        assert res.mle_retvals["converged"]
        assert_allclose(res.params, ref.x, rtol=1e-4)
        assert_allclose(res.llf, -ref.fun, rtol=1e-8)
        assert np.all(np.isfinite(res.bse))


@pytest.mark.parametrize(
    "model_class",
    [
        Poisson,
        NegativeBinomial,
        NegativeBinomialP,
        GeneralizedPoisson,
        ZeroInflatedPoisson,
        ZeroInflatedNegativeBinomialP,
        TruncatedLFPoisson,
    ],
)
def test_use_t_honored_nonrobust(model_class):
    # regression test for GH#10307: fit(use_t=True) was silently ignored
    # under the default (nonrobust) covariance, while robust cov_types
    # honored it. The requested Student-t inference must be preserved.
    # Poisson was not affected.
    rng = np.random.default_rng(0)
    n = 400
    x = rng.standard_normal(n)
    exog = np.column_stack([np.ones(n), x])
    mu = np.exp(0.5 + 0.3 * x)
    # overdispersed counts with extra zeros, zeros are dropped for truncation
    endog = rng.negative_binomial(2, 2 / (2 + mu))
    endog = np.where(rng.uniform(size=n) < 0.3, 0, endog)
    if model_class is TruncatedLFPoisson:
        exog, endog = exog[endog > 0], endog[endog > 0]

    res = model_class(endog, exog).fit(disp=0, use_t=True)
    assert res.cov_type == "nonrobust"
    assert res.use_t is True
    tvalues = res.params / res.bse
    assert_allclose(res.tvalues, tvalues)
    assert_allclose(
        res.pvalues, 2 * stats.t.sf(np.abs(tvalues), res.df_resid), rtol=1e-8
    )
    crit = stats.t.ppf(0.975, res.df_resid)
    ci = np.column_stack([res.params - crit * res.bse, res.params + crit * res.bse])
    assert_allclose(res.conf_int(), ci)

    # the default and an explicit use_t=False are still normal based
    for kwds in [{}, {"use_t": False}]:
        res_z = model_class(endog, exog).fit(disp=0, **kwds)
        assert res_z.use_t is False
        assert_allclose(res_z.params, res.params)
        assert_allclose(
            res_z.pvalues, 2 * stats.norm.sf(np.abs(res_z.tvalues)), rtol=1e-8
        )


def test_binary_model_offset_length_mismatch():
    # Logit/Probit used to leak a bare numpy broadcast error at fit time
    # for a mismatched offset; CountModel already rejects it up front
    rs = np.random.RandomState(12345)
    endog = (rs.standard_normal(40) > 0).astype(int)
    exog = np.column_stack([np.ones(40), rs.standard_normal((40, 2))])
    with pytest.raises(ValueError, match="offset is not the same length as endog"):
        Logit(endog, exog, offset=np.ones(10))
    with pytest.raises(ValueError, match="offset is not the same length as endog"):
        Probit(endog, exog, offset=np.ones(10))
    # a correctly sized offset still fits
    res = Logit(endog, exog, offset=np.zeros(40)).fit(disp=0)
    assert res.params.shape == (3,)


def _binary_offset_data():
    rs = np.random.RandomState(8264)
    nobs = 60
    exog = np.column_stack([np.ones(nobs), rs.standard_normal((nobs, 2))])
    endog = (rs.standard_normal(nobs) + exog[:, 1] > 0).astype(float)
    offset = 0.1 * rs.standard_normal(nobs)
    return endog, exog, offset


@pytest.mark.parametrize("kind", ["ndarray", "DataFrame"])
@pytest.mark.parametrize("model", [Logit, Probit])
def test_binary_model_offset_one_column(model, kind):
    # An offset with one column is used as 1d, as in GLM and the count models.
    # It raised a ValueError.
    endog, exog, offset = _binary_offset_data()

    def column(value):
        value = value[:, None]
        return pd.DataFrame(value, columns=["off"]) if kind == "DataFrame" else value

    expected = model(endog, exog, offset=offset).fit(disp=0)
    mod = model(endog, exog, offset=column(offset))
    assert mod.offset.shape == (60,)
    res = mod.fit(disp=0)
    assert_allclose(res.params, expected.params, rtol=1e-10)
    assert_allclose(res.bse, expected.bse, rtol=1e-10)

    # another offset in predict
    for which in ["mean", "linear", "var"]:
        pred = res.predict(exog[:5], offset=column(offset[5:10]), which=which)
        desired = expected.predict(exog[:5], offset=offset[5:10], which=which)
        assert pred.shape == (5,)
        assert_allclose(pred, desired, rtol=1e-10)
    pred = res.get_prediction(exog[:5], offset=column(offset[5:10]))
    desired = expected.get_prediction(exog[:5], offset=offset[5:10])
    assert_allclose(pred.summary_frame(), desired.summary_frame(), rtol=1e-10)

    # missing values are dropped with the rows of the other data
    offset[[5, 17]] = np.nan
    res = model(endog, exog, offset=column(offset), missing="drop").fit(disp=0)
    expected = model(endog, exog, offset=offset, missing="drop").fit(disp=0)
    assert_allclose(res.params, expected.params, rtol=1e-10)

    with pytest.raises(ValueError, match="offset must have ndim <= 1"):
        model(endog, exog, offset=np.ones((60, 2)))


@pytest.mark.parametrize("model", [Logit, Probit])
def test_binary_model_offset_missing_drop(model):
    # The missing value handling drops the same rows from endog, exog and
    # offset, and the offset passed in has the length of the data before the
    # rows were dropped. The length check compared the argument with the
    # reduced endog and rejected such a model.
    endog, exog, offset = _binary_offset_data()
    nobs = endog.shape[0]
    exog_nan = exog.copy()
    exog_nan[[5, 17], 1] = np.nan
    keep = np.ones(nobs, dtype=bool)
    keep[[5, 17]] = False
    expected = model(endog[keep], exog[keep], offset=offset[keep]).fit(disp=0)

    mod = model(endog, exog_nan, offset=offset, missing="drop")
    assert mod.endog.shape[0] == nobs - 2
    assert mod.offset.shape[0] == nobs - 2
    res = mod.fit(disp=0)
    assert_allclose(res.params, expected.params, rtol=1e-8)
    assert_allclose(res.llf, expected.llf, rtol=1e-10)

    # the same with pandas objects
    res_pd = model(
        pd.Series(endog), pd.DataFrame(exog_nan), offset=pd.Series(offset), missing="drop"
    ).fit(disp=0)
    assert_allclose(res_pd.params.to_numpy(), expected.params, rtol=1e-8)

    # a missing value in the offset itself drops the row
    offset_nan = offset.copy()
    offset_nan[[5, 17]] = np.nan
    res_off = model(endog, exog, offset=offset_nan, missing="drop").fit(disp=0)
    assert_allclose(res_off.params, expected.params, rtol=1e-8)


@pytest.mark.parametrize("model", [Logit, Probit])
def test_binary_model_offset_formula_missing(model):
    # formula models drop rows with missing values by default
    endog, exog, offset = _binary_offset_data()
    df = pd.DataFrame({"y": endog, "a": exog[:, 1], "b": exog[:, 2]})
    df.loc[[5, 17], "a"] = np.nan
    res = model.from_formula("y ~ a + b", df, offset=offset).fit(disp=0)
    keep = df.notna().all(axis=1).to_numpy()
    assert res.nobs == keep.sum()
    expected = model(endog[keep], exog[keep], offset=offset[keep]).fit(disp=0)
    assert_allclose(res.params.to_numpy(), expected.params, rtol=1e-8)


@pytest.mark.parametrize("model", [Logit, Probit])
@pytest.mark.parametrize(
    "offset",
    [0.3, np.float64(0.3), 1, np.array(0.3)],
    ids=["float", "np.float64", "int", "0-d array"],
)
def test_binary_model_scalar_offset(model, offset):
    # a scalar offset broadcasts and was accepted before the length check
    endog, exog, _ = _binary_offset_data()
    res = model(endog, exog, offset=offset).fit(disp=0)
    expected = model(endog, exog, offset=np.full(endog.shape[0], float(offset))).fit(disp=0)
    assert_allclose(res.params, expected.params, rtol=1e-8)


@pytest.mark.parametrize(
    "model", [Poisson, NegativeBinomial, GeneralizedPoisson, NegativeBinomialP]
)
@pytest.mark.parametrize(
    "extra, value",
    [
        ("offset", 0.3),
        ("offset", np.float64(0.3)),
        ("offset", np.array(0.3)),
        ("exposure", 2),
        ("exposure", 2.0),
        ("exposure", np.array(2.0)),
    ],
    ids=[
        "offset-float",
        "offset-np-float",
        "offset-0d-array",
        "exposure-int",
        "exposure-float",
        "exposure-0d-array",
    ],
)
def test_count_model_scalar_offset_exposure(model, extra, value):
    endog = np.array([0, 1, 2, 1, 3, 2, 1, 4])
    exog = np.column_stack(
        (np.ones(endog.shape[0]), np.linspace(-1, 1, endog.shape[0]))
    )
    scalar_model = model(endog, exog, **{extra: value})
    vector_model = model(endog, exog, **{extra: np.full(endog.shape[0], value)})

    params = np.full(scalar_model.exog.shape[1] + scalar_model.k_extra, 0.1)
    params[0] = 0.2
    if scalar_model.k_extra:
        params[-1] = 0.5
    extra_value = np.log(float(value)) if extra == "exposure" else float(value)
    expected_linear = exog @ params[: exog.shape[1]] + extra_value

    assert_allclose(scalar_model.predict(params, which="linear"), expected_linear)
    assert_allclose(scalar_model.predict(params), np.exp(expected_linear))
    assert_allclose(scalar_model.predict(params), vector_model.predict(params))
    assert_allclose(
        scalar_model.get_distribution(params).mean(),
        vector_model.get_distribution(params).mean(),
    )


@pytest.mark.parametrize("extra", ["offset", "exposure"])
def test_count_model_scalar_offset_exposure_fit(extra):
    endog = np.array([0, 1, 2, 1, 3, 2, 1, 4])
    exog = np.column_stack(
        (np.ones(endog.shape[0]), np.linspace(-1, 1, endog.shape[0]))
    )
    value = 0.3 if extra == "offset" else 2.0
    scalar_res = Poisson(endog, exog, **{extra: value}).fit(disp=0)
    vector_res = Poisson(endog, exog, **{extra: np.full(endog.shape[0], value)}).fit(
        disp=0
    )
    assert_allclose(scalar_res.params, vector_res.params, rtol=1e-10)
    assert_allclose(scalar_res.llf, vector_res.llf, rtol=1e-10)
    assert_allclose(scalar_res.fittedvalues, vector_res.fittedvalues, rtol=1e-10)


@pytest.mark.parametrize("extra", ["offset", "exposure"])
def test_count_model_rejects_wrong_length_offset_exposure(extra):
    endog = np.array([0, 1, 2, 1, 3, 2, 1, 4])
    exog = np.column_stack(
        (np.ones(endog.shape[0]), np.linspace(-1, 1, endog.shape[0]))
    )
    with pytest.raises(ValueError, match=f"{extra} is not the same length as endog"):
        Poisson(endog, exog, **{extra: np.ones(3)})


_TRUNCATED_SCALAR_MODELS = [
    TruncatedLFPoisson,
    TruncatedLFNegativeBinomialP,
    TruncatedLFGeneralizedPoisson,
]


def _truncated_scalar_data():
    rng = np.random.default_rng(321)
    nobs = 60
    exog = np.column_stack([np.ones(nobs), rng.normal(size=nobs)])
    endog = rng.poisson(np.exp(0.4 + 0.3 * exog[:, 1]))
    # zeros are dropped by the default truncation=0 mask, so masking must
    # leave a nontrivial subset of rows
    endog[:12] = 0
    return endog, exog


@pytest.mark.parametrize("model_class", _TRUNCATED_SCALAR_MODELS)
@pytest.mark.parametrize("extra", ["offset", "exposure"])
@pytest.mark.parametrize(
    "value", [0.3, np.float64(0.3), np.array(0.3)],
    ids=["float", "np-float", "0d-array"],
)
def test_truncated_scalar_offset_exposure(model_class, extra, value):
    # TruncatedLFGeneric.__init__ used to index a scalar offset/exposure with
    # a boolean mask and raised IndexError.  A scalar must broadcast just as
    # it does for the untruncated count models.
    endog, exog = _truncated_scalar_data()
    scalar_mod = model_class(endog, exog, **{extra: value})
    vector_mod = model_class(endog, exog, **{extra: np.full(len(endog), value)})

    stored = getattr(scalar_mod, extra)
    assert np.ndim(stored) == 0
    expected = np.log(float(value)) if extra == "exposure" else float(value)
    assert_allclose(float(stored), expected, rtol=1e-14)

    params = np.full(exog.shape[1] + scalar_mod.k_extra, 0.1)
    if scalar_mod.k_extra:
        params[-1] = 0.5

    for which in ["mean", "linear", "mean-main", "prob-base"]:
        assert_allclose(
            scalar_mod.predict(params, which=which),
            vector_mod.predict(params, which=which),
            rtol=1e-12,
        )
    assert_allclose(scalar_mod.loglikeobs(params), vector_mod.loglikeobs(params))
    assert_allclose(scalar_mod.loglike(params), vector_mod.loglike(params))
    assert_allclose(scalar_mod.score(params), vector_mod.score(params), rtol=1e-10)


@pytest.mark.parametrize("extra", ["offset", "exposure"])
def test_truncated_scalar_offset_exposure_nonzero_truncation(extra):
    # same guard must work when the truncation mask removes counts > 0 too
    endog, exog = _truncated_scalar_data()
    value = 0.3 if extra == "offset" else 2.0
    scalar_mod = TruncatedLFPoisson(
        endog, exog, truncation=1, **{extra: value}
    )
    vector_mod = TruncatedLFPoisson(
        endog, exog, truncation=1, **{extra: np.full(len(endog), value)}
    )
    params = np.array([0.2, 0.1])
    assert_allclose(scalar_mod.loglike(params), vector_mod.loglike(params))
    assert_allclose(scalar_mod.predict(params), vector_mod.predict(params))
    assert_allclose(
        scalar_mod.predict(params, which="prob"),
        vector_mod.predict(params, which="prob"),
    )


def test_truncated_scalar_offset_and_exposure_together():
    endog, exog = _truncated_scalar_data()
    scalar_mod = TruncatedLFPoisson(endog, exog, offset=0.3, exposure=2.0)
    vector_mod = TruncatedLFPoisson(
        endog, exog,
        offset=np.full(len(endog), 0.3),
        exposure=np.full(len(endog), 2.0),
    )
    assert np.ndim(scalar_mod.offset) == 0
    assert np.ndim(scalar_mod.exposure) == 0
    # exposure is logged once by CountModel, not twice
    assert_allclose(float(scalar_mod.exposure), np.log(2.0), rtol=1e-14)
    params = np.array([0.2, 0.1])
    assert_allclose(scalar_mod.loglike(params), vector_mod.loglike(params))
    assert_allclose(scalar_mod.predict(params), vector_mod.predict(params))


@pytest.mark.parametrize("model_class", _TRUNCATED_SCALAR_MODELS)
def test_truncated_scalar_offset_exposure_fit(model_class):
    endog, exog = _truncated_scalar_data()
    kwargs = {"offset": 0.3, "exposure": 2.0}
    scalar_res = model_class(endog, exog, **kwargs).fit(disp=0)
    vector_kwargs = {
        key: np.full(len(endog), val) for key, val in kwargs.items()
    }
    vector_res = model_class(endog, exog, **vector_kwargs).fit(disp=0)
    assert scalar_res.nobs == vector_res.nobs
    assert_allclose(scalar_res.params, vector_res.params, rtol=1e-8)
    assert_allclose(scalar_res.llf, vector_res.llf, rtol=1e-8)
    assert_allclose(scalar_res.fittedvalues, vector_res.fittedvalues, rtol=1e-8)


@pytest.mark.parametrize(
    "model_class, formula",
    [
        (TruncatedLFPoisson, "y ~ x"),
        (ZeroInflatedPoisson, "y ~ x"),
    ],
)
def test_count_formula_missing_drop_scalar_offset_exposure(model_class, formula):
    # scalar offset/exposure must survive the formula row-dropping path
    rng = np.random.default_rng(99)
    nobs = 80
    x = rng.normal(size=nobs)
    y = rng.poisson(np.exp(0.5 + 0.2 * x))
    df = pd.DataFrame({"y": y, "x": x})
    df.loc[7, "x"] = np.nan

    kwargs = {"offset": 0.3, "exposure": 2.0, "missing": "drop"}
    scalar_mod = model_class.from_formula(formula, data=df, **kwargs)
    # compare against a vector model built on the post-drop data, since the
    # formula machinery does not realign bare ndarray extras when dropping
    # rows (patsy only realigns columns found in the data frame)
    endog, exog = scalar_mod.endog, scalar_mod.exog
    vector_mod = model_class(
        endog, exog,
        offset=np.full(len(endog), 0.3),
        exposure=np.full(len(endog), 2.0),
    )
    valid = np.isfinite(df["x"].to_numpy())
    expected_nobs = int((df.loc[valid, "y"].to_numpy() > 0).sum()) if (
        model_class is TruncatedLFPoisson
    ) else int(valid.sum())
    assert scalar_mod.endog.shape[0] == expected_nobs
    assert np.ndim(scalar_mod.offset) == 0
    assert np.ndim(scalar_mod.exposure) == 0

    params = np.full(scalar_mod.exog.shape[1] + scalar_mod.k_extra, 0.1)
    if scalar_mod.k_extra:
        params[-1] = 0.5
    assert_allclose(scalar_mod.predict(params), vector_mod.predict(params))
    assert_allclose(scalar_mod.loglike(params), vector_mod.loglike(params))

    scalar_res = scalar_mod.fit(disp=0)
    vector_res = vector_mod.fit(disp=0)
    assert_allclose(scalar_res.params, vector_res.params, rtol=1e-7)
    assert_allclose(scalar_res.llf, vector_res.llf, rtol=1e-7)


def test_negativebinomial_rejects_alpha_kwarg():
    # alpha was swallowed by **kwargs and silently ignored even though the
    # dispersion parameter is estimated, not fixed, for this model
    y = np.random.RandomState(987234).poisson(2, size=50)
    x = np.ones((50, 2))
    with pytest.raises(TypeError, match="alpha"):
        NegativeBinomial(y, x, loglike_method="nb1", alpha=0.5)

    # the estimator itself keeps working
    mod = NegativeBinomial(y, x, loglike_method="nb1")
    assert mod.k_extra == 1


@pytest.mark.parametrize("start", [np.zeros(2), np.array([1.0, 0.0])])
def test_poisson_newton_large_exog_starting_values(start):
    # The full Newton steps from these starting values need 96 and 36
    # iterations, the limit is far below that.
    exog = sm.add_constant(large_exog.x_large)
    res = Poisson(large_exog.y_large, exog).fit(
        start_params=start, method="newton", disp=0, maxiter=20
    )
    assert res.mle_retvals["converged"]
    assert_allclose(res.params, large_exog.params_large, rtol=1e-8)
    assert_allclose(res.bse, large_exog.bse_large, rtol=1e-6)
    assert_allclose(res.llf, large_exog.llf_large, rtol=1e-10)


@pytest.mark.parametrize("start", [np.zeros(2), np.array([1.0, 0.0])])
def test_poisson_newton_overflow_starting_values(start):
    # Newton from zeros overflowed in the first step and returned nan params
    # with converged True. From [1, 0] it did not converge in 100 iterations.
    exog = sm.add_constant(large_exog.x_overflow)
    res = Poisson(large_exog.y_overflow, exog).fit(
        start_params=start, method="newton", disp=0, maxiter=100
    )
    assert res.mle_retvals["converged"]
    assert_allclose(res.params, large_exog.params_overflow, rtol=1e-8)
    assert_allclose(res.bse, large_exog.bse_overflow, rtol=1e-6)
    assert_allclose(res.llf, large_exog.llf_overflow, rtol=1e-10)


def test_newton_nonfinite_start_reports_nonconvergence():
    # exp overflows at the start and at every step. The fit reports that it did
    # not converge, with finite parameters, and the overflow is not reported
    # for the parameters at which the fit stops.
    exog = sm.add_constant(large_exog.x_large)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = Poisson(large_exog.y_large, exog).fit(
            start_params=[1000.0, 1000.0], method="newton", disp=0
        )
    assert any(issubclass(w.category, ConvergenceWarning) for w in caught)
    assert not any(issubclass(w.category, RuntimeWarning) for w in caught)
    assert not res.mle_retvals["converged"]
    assert res.mle_retvals["warnflag"] == 2
    assert np.all(np.isfinite(res.params))


@pytest.mark.parametrize("value", ["False", 1, None])
def test_newton_step_halving_invalid(value):
    exog = sm.add_constant(large_exog.x_large)
    exception = ValueError if isinstance(value, str) else TypeError
    with pytest.raises(exception, match="step_halving"):
        Poisson(large_exog.y_large, exog).fit(
            method="newton", disp=0, step_halving=value
        )


@pytest.mark.parametrize("int_type", [np.int8, np.uint8, np.int64])
@pytest.mark.parametrize(
    "model_class, p",
    [
        (NegativeBinomialP, 1),
        (NegativeBinomialP, 2),
        (GeneralizedPoisson, 1),
        (GeneralizedPoisson, 2),
    ],
)
def test_p_numpy_int_scalar(model_class, p, int_type):
    # A NumPy integer p kept its dtype in the parameterization. uint8 wrapped
    # around in 2 - p, so that NB-2 had no standard errors and GP-2 gave
    # wrong estimates
    rng = np.random.default_rng(6)
    exog = np.column_stack([np.ones(200), rng.standard_normal(200)])
    mu = np.exp(0.5 + 0.3 * exog[:, 1])
    endog = rng.negative_binomial(2, 2 / (2 + mu))
    expected = model_class(endog, exog, p=p).fit(disp=0)
    res = model_class(endog, exog, p=int_type(p)).fit(disp=0)
    assert_allclose(res.params, expected.params, rtol=1e-12)
    assert_allclose(res.bse, expected.bse, rtol=1e-12)
    assert_allclose(res.llf, expected.llf, rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16])
@pytest.mark.parametrize("func", ["cdf", "pdf"])
@pytest.mark.parametrize("model_class", [Logit, Probit])
def test_binary_cdf_pdf_small_integers(model_class, func, dtype):
    # -X and X**2 of small integers wrapped around, and exp of int8 has half
    # precision
    mod = model_class([0, 1, 1], np.ones(3))
    x = np.array([0, 1, 2, 20], dtype=dtype)
    result = getattr(mod, func)(x)
    assert_allclose(result, getattr(mod, func)(x.astype(float)), rtol=1e-14)
    dist = stats.logistic if model_class is Logit else stats.norm
    assert_allclose(result, getattr(dist, func)([0.0, 1, 2, 20]), rtol=1e-12)


def _offset_exposure_data(binary):
    rng = np.random.default_rng(2002)
    exog = np.column_stack([np.ones(200), rng.standard_normal(200)])
    log_area = pd.Series(rng.uniform(0, 1, size=200), name="log_area")
    n_years = pd.Series(rng.uniform(1, 3, size=200), name="n_years")
    linpred = log_area.to_numpy() + exog @ [0.2, 0.3]
    if binary:
        endog = (linpred + rng.logistic(size=200) > 0).astype(float)
    else:
        mu = n_years.to_numpy() * np.exp(linpred)
        endog = rng.negative_binomial(2, 2 / (2 + mu))
    return endog, exog, log_area, n_years


@pytest.mark.parametrize("method", ["summary", "summary2"])
@pytest.mark.parametrize("model_class", [Logit, Probit])
def test_summary_names_offset_binary(model_class, method):
    # GH 2002
    endog, exog, log_area, _ = _offset_exposure_data(binary=True)
    res = model_class(endog, exog, offset=log_area).fit(disp=0)
    assert res.model.offset_name == "log_area"
    assert res.model.exposure_name is None
    text = str(getattr(res, method)())
    assert re.search(r"Offset:\s+log_area\s", text)
    assert "Exposure:" not in text

    res = model_class(endog, exog).fit(disp=0)
    assert res.model.offset_name is None
    assert "Offset:" not in str(getattr(res, method)())


@pytest.mark.parametrize("method", ["summary", "summary2"])
def test_summary_mnlogit_ignored_offset(method):
    # GH 2002, MNLogit ignores the offset, so the summary must not show it
    endog, exog, log_area, _ = _offset_exposure_data(binary=False)
    endog = np.minimum(endog, 2)
    with pytest.warns(FutureWarning, match="MNLogit does not use an offset"):
        res = MNLogit(endog, exog, offset=log_area).fit(disp=0)
    assert res.model.offset_name is None
    # the summary fits the null model, which warns again
    with pytest.warns(FutureWarning, match="MNLogit does not use an offset"):
        summary = getattr(res, method)()
    assert "Offset:" not in str(summary)


@pytest.mark.parametrize("method", ["summary", "summary2"])
@pytest.mark.parametrize("use_offset", [True, False])
@pytest.mark.parametrize("use_exposure", [True, False])
@pytest.mark.parametrize(
    "model_class",
    [
        Poisson,
        NegativeBinomial,
        NegativeBinomialP,
        GeneralizedPoisson,
        ZeroInflatedPoisson,
        TruncatedLFPoisson,
    ],
)
def test_summary_names_offset_exposure_count(
    model_class, use_exposure, use_offset, method
):
    # GH 2002
    endog, exog, log_area, n_years = _offset_exposure_data(binary=False)
    if model_class is TruncatedLFPoisson:
        endog = endog + 1
    mod = model_class(
        endog,
        exog,
        offset=log_area if use_offset else None,
        exposure=n_years if use_exposure else None,
    )
    assert mod.offset_name == ("log_area" if use_offset else None)
    assert mod.exposure_name == ("n_years" if use_exposure else None)
    res = mod.fit(method="bfgs", maxiter=500, disp=0)
    text = str(getattr(res, method)())
    assert bool(re.search(r"Offset:\s+log_area\s", text)) is use_offset
    assert ("Offset:" in text) is use_offset
    assert bool(re.search(r"Exposure:\s+n_years\s", text)) is use_exposure
    assert ("Exposure:" in text) is use_exposure


@pytest.mark.parametrize("method", ["summary", "summary2"])
def test_summary_offset_exposure_without_name(method):
    # GH 2002, arrays and a Series without a name
    endog, exog, log_area, n_years = _offset_exposure_data(binary=False)
    res = Poisson(
        endog, exog, offset=log_area.to_numpy(), exposure=n_years.rename(None)
    ).fit(disp=0)
    text = str(getattr(res, method)())
    assert re.search(r"Offset:\s+offset\s", text)
    assert re.search(r"Exposure:\s+exposure\s", text)


@pytest.mark.parametrize("method", ["summary", "summary2"])
@pytest.mark.parametrize("use_offset", [True, False])
def test_summary_offset_with_constraints(use_offset, method):
    # GH 2002, fit_constrained uses an offset internally, which is not one
    # that the user gave
    endog, exog, log_area, _ = _offset_exposure_data(binary=False)
    offset = log_area if use_offset else None
    res = Poisson(endog, exog, offset=offset).fit_constrained("x1 = 0.3", disp=0)
    text = str(getattr(res, method)())
    assert ("Offset:" in text) is use_offset


def test_summary_offset_pickle_and_remove_data():
    # GH 2002
    endog, exog, log_area, _ = _offset_exposure_data(binary=False)
    res = Poisson(endog, exog, offset=log_area).fit(disp=0)
    res.summary()
    res.remove_data()
    res = pickle.loads(pickle.dumps(res))
    assert re.search(r"Offset:\s+log_area\s", str(res.summary()))


@pytest.mark.parametrize("regularized", [False, True])
@pytest.mark.parametrize("model", [Logit, Probit, MNLogit, Poisson, NegativeBinomial])
def test_summary_aic_bic(model, regularized):
    # GH 926
    rng = np.random.default_rng(926)
    exog = sm.add_constant(rng.normal(size=(300, 2)))
    if model in (Logit, Probit):
        endog = rng.binomial(1, 0.4, size=300)
    elif model is MNLogit:
        endog = rng.integers(0, 3, size=300)
    else:
        endog = rng.negative_binomial(2, 0.4, size=300)
    mod = model(endog, exog)
    if regularized:
        # the L1 results count only the nonzero parameters
        res = mod.fit_regularized(alpha=5, disp=0)
    else:
        res = mod.fit(disp=0, maxiter=200)
    text = str(res.summary())
    for label, value in [("AIC:", res.aic), ("BIC:", res.bic)]:
        match = re.search(re.escape(label) + r"\s+(\S+)", text)
        assert match is not None
        assert_allclose(float(match.group(1)), value, rtol=1e-3)


COUNTS = np.array([1, 0, 2, 1, 3, 2, 2, 4, 3, 5, 4, 6, 5, 7, 9, 8, 11, 10, 14, 13.0])
INCOME = 20000 + 2500.0 * np.arange(20)
# R 4.6.2, glm(y ~ income, family = poisson, epsilon = 1e-14)
INCOME_PARAMS = [-0.932292831553904, 5.377918129884e-05]
INCOME_BSE = [0.429770543971161, 7.79318161763934e-06]
INCOME_LLF = -34.9033541254003


@pytest.mark.parametrize("method", ["newton", "bfgs"])
def test_poisson_large_regressor(method):
    # the default start had a slope of 0.001, where exp overflows
    exog = sm.add_constant(INCOME)
    res = Poisson(COUNTS, exog).fit(method=method, disp=0)
    # whether bfgs reports convergence this close to the maximum depends on
    # rounding, and so on the platform
    rtol = 1e-3
    if method == "newton":
        assert res.mle_retvals["converged"]
        rtol = 1e-5
    assert_allclose(res.params, INCOME_PARAMS, rtol=rtol)
    assert_allclose(res.bse, INCOME_BSE, rtol=rtol)
    assert_allclose(res.llf, INCOME_LLF, rtol=1e-7)


def test_poisson_cpunish():
    # INCOME is in dollars. R 4.6.2, glm(..., family = poisson,
    # epsilon = 1e-14)
    data = sm.datasets.cpunish.load_pandas()
    res = Poisson(data.endog, sm.add_constant(data.exog)).fit(disp=0)
    params = [
        -4.77021297749857,
        0.000256665757281164,
        0.0736758796884093,
        -0.0924867021346138,
        0.000188737655712807,
        2.31082770008959,
        -19.1276588258603,
    ]
    bse = [
        2.65988101436776,
        5.22405153396566e-05,
        0.0797666786287487,
        0.0237612186762385,
        0.000735789284198369,
        0.428947372457564,
        4.29383706345275,
    ]
    assert res.mle_retvals["converged"]
    assert_allclose(res.params, params, rtol=1e-8)
    assert_allclose(res.bse, bse, rtol=1e-8)
    assert_allclose(res.llf, -32.1255985877262, rtol=1e-10)


def test_poisson_large_regressor_collinear():
    # newton raises for a singular Hessian, with or without large regressors
    exog = np.column_stack([np.ones(20), INCOME, 2 * INCOME])
    res = Poisson(COUNTS, exog).fit(method="bfgs", disp=0)
    assert res.df_model == 1
    assert_allclose(res.llf, INCOME_LLF, rtol=1e-7)
    assert_allclose(res.params @ [0, 1, 2], INCOME_PARAMS[1], rtol=1e-3)


def test_poisson_calendar_year_lbfgs():
    # R 4.6.2, logLik of glm(y ~ year, family = poisson). lbfgs stops early
    # for a regressor that is not centered. From the start with a slope of
    # 0.001 it stopped 28 below the maximum and reported convergence
    exog = sm.add_constant(2000.0 + np.arange(20))
    res = Poisson(COUNTS, exog).fit(method="lbfgs", disp=0)
    assert_allclose(res.llf, -34.9033541254003, atol=0.2)


def test_truncated_poisson_large_regressor():
    # the estimates do not depend on the units of the regressor
    endog = COUNTS[COUNTS > 0]
    units = INCOME[COUNTS > 0]
    res = TruncatedLFPoisson(endog, sm.add_constant(units)).fit(method="newton", disp=0)
    res_scaled = TruncatedLFPoisson(endog, sm.add_constant(units / 1e4)).fit(
        method="newton", disp=0
    )
    assert_allclose(res.params * [1, 1e4], res_scaled.params, rtol=1e-8)
    assert_allclose(res.llf, res_scaled.llf, rtol=1e-10)


def test_poisson_start_small_regressors():
    # slopes of 0.001 and the log mean, as before, if exog is small
    exog = sm.add_constant(np.arange(20) / 10)
    res = Poisson(COUNTS, exog).fit(maxiter=0, disp=0, warn_convergence=False)
    assert_allclose(res.params, [np.log(COUNTS.mean()), 0.001], rtol=1e-12)


@pytest.mark.parametrize(
    "model_class",
    [
        GeneralizedPoisson,
        NegativeBinomialP,
        ZeroInflatedPoisson,
        ZeroInflatedNegativeBinomialP,
        ZeroInflatedGeneralizedPoisson,
        TruncatedLFPoisson,
        TruncatedLFNegativeBinomialP,
        HurdleCountModel,
    ],
)
def test_summary_aic_bic_count_models(model_class):
    # GH 926, the summaries of the models with a dispersion parameter and of
    # the zero-inflated, truncated and hurdle models show the rows as well
    rng = np.random.default_rng(926)
    nobs = 400
    x = rng.standard_normal(nobs)
    exog = np.column_stack([np.ones(nobs), x])
    mu = np.exp(0.5 + 0.3 * x)
    # overdispersed counts with extra zeros, zeros are dropped for truncation
    endog = rng.negative_binomial(2, 2 / (2 + mu))
    endog = np.where(rng.uniform(size=nobs) < 0.3, 0, endog)
    if model_class in (TruncatedLFPoisson, TruncatedLFNegativeBinomialP):
        exog, endog = exog[endog > 0], endog[endog > 0]
    res = model_class(endog, exog).fit(disp=0, maxiter=300)
    text = str(res.summary())
    for label, value in [("AIC:", res.aic), ("BIC:", res.bic)]:
        match = re.search(re.escape(label) + r"\s+(\S+)", text)
        assert match is not None
        assert_allclose(float(match.group(1)), value, rtol=1e-3)


# results/generate_results_count.R: glmmTMB for GP1 with underdispersion
# (family genpois) and for the geometric model (family nbinom2 with theta fixed
# at 1), a likelihood written with VGAM::dgenpois2 for GP with p=1.5
@pytest.mark.parametrize(
    "case, model_class, endog, kwds",
    [
        ("gp1_under", GeneralizedPoisson, "y_under", {"p": 1}),
        ("gp1.5", GeneralizedPoisson, "y_gp2", {"p": 1.5}),
        ("geometric", NegativeBinomial, "y_nb2", {"loglike_method": "geometric"}),
    ],
)
def test_count_r(case, model_class, endog, kwds):
    data, results = load_results_r("count")
    ref = results[case]
    model = model_class(data[endog], sm.add_constant(data[["x1", "x2"]]), **kwds)
    # the default optimizer stops early, newton is started from its estimate
    start = model.fit(maxiter=1000, disp=False)
    assert_allclose(start.params, ref["params"], rtol=1e-3)
    res = model.fit(start_params=start.params, method="newton", tol=1e-8, disp=False)
    assert_allclose(res.params, ref["params"], rtol=1e-6)
    assert_allclose(res.bse, ref["bse"], rtol=5e-6)
    assert_allclose(res.llf, ref["llf"], rtol=1e-10)


def _check_l1_r(model, ref, rtol=2e-5):
    # Reference values from results/generate_results_l1.R. They satisfy the
    # optimality conditions to about 1e-9, SLSQP limits the precision.
    alpha = np.asarray(ref["alpha"], dtype=float)
    # trim_mode "auto" does not trim if the solution fails its check
    res = model.fit_regularized(
        alpha=alpha, acc=1e-13, maxiter=2000, trim_mode="size", size_trim_tol=1e-5,
        disp=0,
    )
    expected = np.asarray(ref["params"])
    nonzero = expected != 0
    params = np.asarray(res.params).ravel("F")
    assert_equal(params != 0, nonzero)
    assert_allclose(params, expected, rtol=rtol)
    # the standard errors ignore the penalty, nan for a parameter that is zero
    bse = np.asarray(res.bse).ravel("F")
    assert_allclose(bse[nonzero], ref["bse"], rtol=2e-6)
    assert np.isnan(bse[~nonzero]).all()
    # llf is not at its maximum, so that it is first order in params
    assert_allclose(res.llf, ref["llf"], rtol=1e-6)
    nnz = ref["nnz"]
    assert_allclose(res.aic, -2 * ref["llf"] + 2 * nnz, rtol=1e-6)
    bic = -2 * ref["llf"] + nnz * np.log(len(model.endog))
    assert_allclose(res.bic, bic, rtol=1e-6)


# glmnet for the first six cases, glmnet with the MLE of the dispersion
# parameter for nb2, an optimizer in R for the others
@pytest.mark.parametrize(
    "case, model_class, endog, kwds",
    [
        ("logit", Logit, "y_bin", {}),
        ("probit", Probit, "y_bin", {}),
        ("poisson", Poisson, "y_count", {}),
        ("poisson_offset", Poisson, "y_count", {}),
        ("geometric", NegativeBinomial, "y_count", {"loglike_method": "geometric"}),
        ("mnlogit", MNLogit, "y_cat", {}),
        ("nb2", NegativeBinomial, "y_count", {}),
        ("nb1", NegativeBinomial, "y_count", {"loglike_method": "nb1"}),
        ("nb2", NegativeBinomialP, "y_count", {"p": 2}),
        ("nb1", NegativeBinomialP, "y_count", {"p": 1}),
        ("gp1", GeneralizedPoisson, "y_count", {"p": 1}),
        ("gp2", GeneralizedPoisson, "y_count", {"p": 2}),
    ],
)
def test_fit_regularized_r(case, model_class, endog, kwds):
    data, results = load_results_r("l1")
    if case == "poisson_offset":
        kwds = {"offset": 0.1 * data["x3"]}
    exog = sm.add_constant(data[["x1", "x2", "x3"]])
    _check_l1_r(model_class(data[endog], exog, **kwds), results[case])


@pytest.mark.skipif(not has_cvxopt, reason="cvxopt is not available")
@pytest.mark.parametrize(
    "case, model_class, endog",
    [
        ("logit", Logit, "y_bin"),
        ("probit", Probit, "y_bin"),
        ("mnlogit", MNLogit, "y_cat"),
    ],
)
def test_fit_regularized_cvxopt_r(case, model_class, endog):
    data, results = load_results_r("l1")
    exog = sm.add_constant(data[["x1", "x2", "x3"]])
    model = model_class(data[endog], exog)
    ref = results[case]
    tol = dict.fromkeys(["abstol", "reltol", "feastol"], 1e-12)
    res = model.fit_regularized(
        method="l1_cvxopt_cp", alpha=np.asarray(ref["alpha"], float), disp=0, **tol
    )
    params = np.asarray(res.params).ravel("F")
    assert_allclose(params, ref["params"], rtol=1e-6)


# name, endog, class and options of the models in generate_results_discrete.R
MODELS_R = {
    "logit": ("y_bin", Logit, {}),
    "probit": ("y_bin", Probit, {}),
    "poisson": ("y_count", Poisson, {}),
    "nb2": ("y_count", NegativeBinomialP, {"p": 2}),
    "nb1": ("y_count", NegativeBinomialP, {"p": 1}),
    "gp1": ("y_count", GeneralizedPoisson, {"p": 1}),
    "gp2": ("y_count", GeneralizedPoisson, {"p": 2}),
    "mnlogit": ("y_cat", MNLogit, {}),
}


def _fit_r(name, columns=("x1", "x2", "x3"), **fit_kwds):
    data, _ = load_results_r("discrete")
    endog, model_class, kwds = MODELS_R[name]
    exog = sm.add_constant(data[list(columns)])
    model = model_class(data[endog], exog, **kwds)
    # newton after the default optimizer, for the precision of the estimates
    start = np.asarray(model.fit(maxiter=1000, disp=0).params).ravel("F")
    return model.fit(start_params=start, method="newton", tol=1e-10, disp=0, **fit_kwds)


# stats::anova(test="Rao") for the canonical links (mnlogit in its Poisson
# form), score and observed information of the full model in glmmTMB for the
# others, the generalized score test of glmtoolbox for HC0
@pytest.mark.parametrize(
    "case",
    ["logit", "poisson", "mnlogit", "probit", "nb2", "nb1", "gp1"]
    + ["logit_hc0", "poisson_hc0"],
)
def test_score_test_r(case):
    data, results = load_results_r("discrete")
    ref = results["score_test"][case]
    name = case.removesuffix("_hc0")
    robust = name != case
    # demean=False is the statistic of glmtoolbox
    kwds = {"cov_type": "HC0", "demean": False} if robust else {}
    res = _fit_r(name, ["x1"])
    actual = res.score_test(exog_extra=data[["x2", "x3"]], **kwds)
    assert_allclose(actual.statistic, ref["statistic"], rtol=1e-8)
    assert_allclose(actual.pvalue, ref["pvalue"], rtol=1e-7)
    assert actual.k_constraint == (4 if name == "mnlogit" else 2)

    # the same test in terms of the parameters of the full model
    if case not in ("mnlogit", "logit_hc0", "poisson_hc0"):
        params = np.insert(np.asarray(res.params), 2, [0, 0])
        actual = _fit_r(name).score_test(params_constrained=params, k_constraints=2)
        assert_allclose(actual.statistic, ref["statistic"], rtol=1e-8)


@pytest.mark.parametrize("name", ["nb2", "gp2"])
def test_score_test_dispersion_r(name):
    # alpha = a0 + a1 x3, likelihood in R with dnbinom and VGAM::dgenpois2
    data, results = load_results_r("discrete")
    ref = results["score_test"][f"{name}_dispersion"]
    actual = _fit_r(name, ["x1"]).score_test(exog_extra=(None, data[["x3"]]))
    # numerical derivatives in R
    assert_allclose(actual.statistic, ref["statistic"], rtol=1e-5)
    assert_allclose(actual.pvalue, ref["pvalue"], rtol=1e-5)


@pytest.mark.parametrize("name", ["logit", "poisson"])
def test_info_criteria_r(name):
    # sandwich::bread and sandwich::meat for tic and gbic
    ref = load_results_r("discrete")[1]["info_criteria"][name]
    res = _fit_r(name)
    for crit in ("aic", "bic", "tic"):
        assert_allclose(res.info_criteria(crit), ref[crit], rtol=1e-10)
    expected = [ref["gbic"], ref["gbicp"]]
    assert_allclose(res.info_criteria("gbic"), expected, rtol=1e-10)


@pytest.mark.parametrize("name", ["logit", "probit", "poisson", "nb2", "nb1", "gp1"])
def test_get_prediction_r(name):
    # predict(se.fit=TRUE) of glm and glmmTMB, marginaleffects for averages
    data, results = load_results_r("discrete")
    ref = results["predict"][name]
    res = _fit_r(name)
    exog = res.model.exog[:5]
    # agg_weights are not normalized
    weights = (data["x3"] + 1) / (data["x3"] + 1).mean()
    actual = {
        "mean": res.get_prediction(exog),
        "linear": res.get_prediction(exog, which="linear"),
        "average": res.get_prediction(average=True),
        "weighted": res.get_prediction(average=True, agg_weights=weights.to_numpy()),
    }
    # the optimizer of glmmTMB limits the precision
    rtol = 1e-9 if name in ("logit", "poisson") else 1e-5
    for key, pred in actual.items():
        assert_allclose(pred.predicted, ref[key]["predicted"], rtol=rtol)
        assert_allclose(pred.se, ref[key]["se"], rtol=rtol)


@pytest.mark.parametrize("name", ["score", "score_obs", "hessian"])
def test_mnlogit_params_trailing_axis_deprecated(name):
    rng = np.random.default_rng(4829)
    exog = np.column_stack((np.ones(100), rng.standard_normal((100, 2))))
    endog = rng.integers(0, 3, 100)
    model = MNLogit(endog, exog)
    params = rng.standard_normal((3, 2))
    expected = getattr(model, name)(params)
    with pytest.warns(FutureWarning, match=r"shape \(K, J - 1, 1\)"):
        result = getattr(model, name)(params[:, :, None])
    assert_allclose(result, expected, rtol=1e-13)
    with pytest.raises(ValueError, match="params must have ndim <= 2"):
        getattr(model, name)(params[None])


def test_negativebinomial_alpha_none_deprecated():
    rng = np.random.default_rng(4830)
    exog = np.column_stack((np.ones(100), rng.standard_normal(100)))
    endog = rng.poisson(np.exp(exog @ [0.5, 0.3]))
    expected = NegativeBinomial(endog, exog).fit(disp=0)
    with pytest.warns(FutureWarning, match="alpha=None is ignored"):
        model = NegativeBinomial(endog, exog, alpha=None)
    res = model.fit(disp=0)
    assert_allclose(res.params, expected.params, rtol=1e-10)
    with pytest.raises(TypeError, match="does not accept an alpha keyword"):
        NegativeBinomial(endog, exog, alpha=0.5)


def _large_regressor_model(name):
    # a regressor like an income in dollars, and the model with the regressor
    # standardized, where the optimizers have no difficulty
    rng = np.random.default_rng(81234)
    nobs = 400
    z = rng.standard_normal(nobs)
    w = rng.standard_normal(nobs)
    income = np.exp(10.5 + 0.5 * z)
    mean, std = income.mean(), income.std()
    x = (income - mean) / std
    eta = 0.5 + 0.4 * x - 0.3 * w
    if name in ("Logit", "Probit"):
        endog = (rng.random(nobs) < 1 / (1 + np.exp(-eta))).astype(float)
    elif name == "MNLogit":
        endog = np.digitize(eta + rng.logistic(size=nobs), [0, 1])
    elif name == "Poisson":
        endog = rng.poisson(np.exp(eta))
    else:
        endog = rng.negative_binomial(2, 2 / (2 + np.exp(eta)))
    cls = getattr(sm, name)
    model = cls(endog, np.column_stack((np.ones(nobs), income, w)))
    scaled = cls(endog, np.column_stack((np.ones(nobs), x, w)))
    # start at the model with a constant, the default start of the count
    # models is not the subject here
    start = None
    if name == "Poisson":
        start = [np.log(endog.mean()), 0, 0]
    elif name in ("NegativeBinomial", "GeneralizedPoisson"):
        start = [np.log(endog.mean()), 0, 0, 0.5]
    return model, scaled, std, start


@pytest.mark.parametrize("method", ["bfgs", "lbfgs", "cg", "ncg"])
@pytest.mark.parametrize(
    "name",
    ["Logit", "Probit", "MNLogit", "Poisson", "NegativeBinomial", "GeneralizedPoisson"],
)
def test_fit_polish_large_regressor(name, method):
    model, scaled, std, start = _large_regressor_model(name)
    expected = scaled.fit(method="newton", maxiter=100, disp=0)
    res = model.fit(start_params=start, method=method, disp=0)
    assert res.mle_retvals["converged"] is True
    assert_allclose(res.llf, expected.llf, rtol=1e-8)
    params = np.asarray(res.params)
    bse = np.asarray(res.bse)
    assert_allclose(params[1] * std, np.asarray(expected.params)[1], rtol=1e-3)
    assert_allclose(bse[1] * std, np.asarray(expected.bse)[1], rtol=1e-3)
    polish = res.mle_retvals["polish"]
    assert_allclose(polish["llf_after"], res.llf, rtol=1e-12)
    if name in ("Logit", "Probit") and method == "bfgs":
        # the only fits that reach the maximum without the steps
        return
    assert polish["steps"] > 0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.fit(start_params=start, method=method, disp=0, polish=False)
    assert "polish" not in res.mle_retvals
    if method in ("lbfgs", "ncg"):
        assert res.llf < expected.llf - 0.05


def test_fit_polish_maxiter():
    # a fit that stops at a limit that is given stays there
    model, _, _, _ = _large_regressor_model("Logit")
    with pytest.warns(ConvergenceWarning, match="failed to converge"):
        res = model.fit(method="bfgs", maxiter=1, disp=0)
    assert res.mle_retvals["converged"] is False
    assert "polish" not in res.mle_retvals


def test_fit_polish_still_short(monkeypatch):
    monkeypatch.setattr(discrete_model, "_POLISH_STEPS", 1)
    model, _, _, _ = _large_regressor_model("Logit")
    start = [0, 1e-4, 0]
    with pytest.warns(ConvergenceWarning, match="failed to converge"):
        res = model.fit(start_params=start, method="ncg", avextol=1e6, disp=0)
    assert res.mle_retvals["converged"] is False
    assert res.mle_retvals["polish"]["steps"] == 1


def test_fit_polish_score_without_curvature():
    # one observation dominates the Hessian at this start, so that it looks
    # singular, but the score is large in the other directions
    model, _, _, _ = _large_regressor_model("Poisson")
    params = np.array([0, 1e-3, 0])
    _, gain = model._newton_step(params, ())
    assert gain > 1e3


def test_fit_polish_collinear():
    model, _, _, start = _large_regressor_model("Logit")
    expected = model.fit(method="lbfgs", disp=0)
    exog = np.column_stack((model.exog, model.exog[:, 1]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", HessianInversionWarning)
        res = Logit(model.endog, exog).fit(method="lbfgs", disp=0)
    assert res.mle_retvals["converged"] is True
    assert_allclose(res.llf, expected.llf, rtol=1e-8)


def test_fit_polish_disp(capsys):
    model, _, _, _ = _large_regressor_model("Logit")
    res = model.fit(method="ncg")
    out = capsys.readouterr().out
    assert f"Newton steps after the optimizer: {res.mle_retvals['polish']['steps']}" in out
    assert f"Function value after these steps: {-res.llf / res.nobs:f}" in out
