"""
Created on Sun May 10 12:39:33 2015

Author: Josef Perktold
License: BSD-3
"""

from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels.base._penalized import PenalizedMixin
import statsmodels.base._penalties as smpen
from statsmodels.discrete.discrete_model import (
    Logit,
    NegativeBinomialP,
    Poisson,
    Probit,
)
from statsmodels.genmod.families import family
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tools.testing import Holder, warns_or_none


class PoissonPenalized(PenalizedMixin, Poisson):
    pass


class LogitPenalized(PenalizedMixin, Logit):
    pass


class ProbitPenalized(PenalizedMixin, Probit):
    pass


class GLMPenalized(PenalizedMixin, GLM):
    pass


class NegativeBinomialPPenalized(PenalizedMixin, NegativeBinomialP):
    pass


class CheckPenalizedPoisson:

    @classmethod
    def setup_class(cls):
        # simulate data
        rs = np.random.RandomState(987865)

        nobs, k_vars = 500, 10
        k_nonzero = 4
        x = (rs.rand(nobs, k_vars) + 0.5 * (rs.rand(nobs, 1) - 0.5)) * 2 - 1
        x *= 1.2
        x[:, 0] = 1
        beta = np.zeros(k_vars)
        beta[:k_nonzero] = 1.0 / np.arange(1, k_nonzero + 1)
        linpred = x.dot(beta)
        y = cls._generate_endog(linpred)

        cls.k_nonzero = k_nonzero
        cls.x = x
        cls.y = y

        # defaults to be overwritten by subclasses
        cls.rtol = 1e-4
        cls.atol = 1e-6
        cls.exog_index = slice(None, None, None)
        cls.k_params = k_vars
        cls.skip_hessian = False  # can be overwritten in _initialize
        cls.penalty = smpen.SCADSmoothed(0.1, c0=0.0001)  # default for tests
        cls._initialize()

    @classmethod
    def _generate_endog(cls, linpred):
        mu = np.exp(linpred)
        rs = np.random.RandomState(999)
        y = rs.poisson(mu)
        return y

    def test_params_table(self):
        res1 = self.res1
        res2 = self.res2
        assert_equal((res1.params != 0).sum(), self.k_params)
        assert_allclose(
            res1.params[self.exog_index], res2.params, rtol=self.rtol, atol=self.atol
        )
        assert_allclose(
            res1.bse[self.exog_index], res2.bse, rtol=self.rtol, atol=self.atol
        )
        with warnings.catch_warnings():
            # silence scipy distribution warnigns becaus of zero bse
            warnings.simplefilter("ignore", RuntimeWarning)
            assert_allclose(
                res1.pvalues[self.exog_index],
                res2.pvalues,
                rtol=self.rtol,
                atol=self.atol,
            )
        assert_allclose(res1.predict(), res2.predict(), rtol=0.05)

    @pytest.mark.smoke
    def test_summary(self):
        self.res1.summary()

    @pytest.mark.smoke
    def test_summary2(self):
        summ = self.res1.summary2()
        assert isinstance(summ.as_latex(), str)
        assert isinstance(summ.as_html(), str)
        assert isinstance(summ.as_text(), str)

    def test_numdiff(self):
        res1 = self.res1

        # avoid checking score at MLE, score close to zero
        p = res1.params * 0.98
        # GLM concentrates out scale which affects derivatives, see #4616
        kwds = {"scale": 1} if isinstance(res1.model, GLM) else {}

        assert_allclose(
            res1.model.score(p, **kwds)[self.exog_index],
            res1.model.score_numdiff(p, **kwds)[self.exog_index],
            rtol=0.025,
        )

        if not self.skip_hessian:
            idx = self.exog_index
            h1 = res1.model.hessian(res1.params, **kwds)[idx, idx]
            h2 = res1.model.hessian_numdiff(res1.params, **kwds)[idx, idx]
            assert_allclose(h1, h2, rtol=0.02)


class TestPenalizedPoissonNonePenal(CheckPenalizedPoisson):

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x

        modp = Poisson(y, x)
        cls.res2 = modp.fit(disp=0)

        mod = PoissonPenalized(y, x)  # default no penalty
        mod.pen_weight = 0
        cls.res1 = mod.fit(method="bfgs", maxiter=100, disp=0)

        cls.atol = 5e-6


class TestPenalizedPoissonNoPenal(CheckPenalizedPoisson):
    # TODO: check, adjust cov_type

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x

        modp = Poisson(y, x)
        cls.res2 = modp.fit(disp=0)

        mod = PoissonPenalized(y, x)
        mod.pen_weight = 0
        cls.res1 = mod.fit(method="bfgs", maxiter=100, disp=0)

        cls.atol = 5e-6


class TestPenalizedGLMPoissonNoPenal(CheckPenalizedPoisson):
    # TODO: check, adjust cov_type

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x

        modp = GLM(y, x, family=family.Poisson())
        cls.res2 = modp.fit()

        mod = GLMPenalized(y, x, family=family.Poisson(), penal=cls.penalty)
        mod.pen_weight = 0
        cls.res1 = mod.fit(method="bfgs", maxiter=100, disp=0)

        cls.atol = 5e-6


class TestPenalizedPoissonOracle(CheckPenalizedPoisson):
    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x
        modp = Poisson(y, x[:, : cls.k_nonzero])
        cls.res2 = modp.fit(disp=0)

        mod = PoissonPenalized(y, x, penal=cls.penalty)
        mod.pen_weight *= 1.5
        mod.penal.tau = 0.05
        cls.res1 = mod.fit(method="bfgs", maxiter=100, disp=0)

        cls.exog_index = slice(None, cls.k_nonzero, None)

        cls.atol = 5e-3


class TestPenalizedGLMPoissonOracle(CheckPenalizedPoisson):
    # TODO: check, adjust cov_type

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x
        modp = GLM(y, x[:, : cls.k_nonzero], family=family.Poisson())
        cls.res2 = modp.fit()

        mod = GLMPenalized(y, x, family=family.Poisson(), penal=cls.penalty)
        mod.pen_weight *= 1.5  # same as discrete Poisson
        mod.penal.tau = 0.05
        cls.res1 = mod.fit(method="bfgs", maxiter=100)

        cls.exog_index = slice(None, cls.k_nonzero, None)

        cls.atol = 5e-3


class TestPenalizedPoissonOracleHC(CheckPenalizedPoisson):

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x
        cov_type = "HC0"
        modp = Poisson(y, x[:, : cls.k_nonzero])
        cls.res2 = modp.fit(cov_type=cov_type, method="bfgs", maxiter=100, disp=0)

        mod = PoissonPenalized(y, x, penal=cls.penalty)
        mod.pen_weight *= 1.5
        mod.penal.tau = 0.05
        cls.res1 = mod.fit(cov_type=cov_type, method="bfgs", maxiter=100, disp=0)

        cls.exog_index = slice(None, cls.k_nonzero, None)

        cls.atol = 5e-3

    def test_cov_type(self):
        res1 = self.res1
        res2 = self.res2

        assert_equal(self.res1.cov_type, "HC0")
        cov_kwds = {
            "description": "Standard Errors are heteroscedasticity robust (HC0)",
            "adjust_df": False,
            "use_t": False,
            "scaling_factor": None,
        }
        assert_equal(self.res1.cov_kwds, cov_kwds)
        # numbers are regression test using bfgs
        params = np.array(
            [
                0.96817787574701109,
                0.43674374940137434,
                0.33096260487556745,
                0.27415680046693747,
            ]
        )
        bse = np.array(
            [
                0.028126650444581985,
                0.033099984564283147,
                0.033184585514904545,
                0.034282504130503301,
            ]
        )
        assert_allclose(res2.params[: self.k_nonzero], params, atol=1e-5)
        assert_allclose(res2.bse[: self.k_nonzero], bse, rtol=1e-6)
        assert_allclose(res1.params[: self.k_nonzero], params, atol=self.atol)
        assert_allclose(res1.bse[: self.k_nonzero], bse, rtol=0.02)


class TestPenalizedGLMPoissonOracleHC(CheckPenalizedPoisson):

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x
        cov_type = "HC0"
        modp = GLM(y, x[:, : cls.k_nonzero], family=family.Poisson())
        cls.res2 = modp.fit(cov_type=cov_type, method="bfgs", maxiter=100, disp=0)

        mod = GLMPenalized(y, x, family=family.Poisson(), penal=cls.penalty)
        mod.pen_weight *= 1.5  # same as ddiscrete Poisson
        mod.penal.tau = 0.05
        cls.res1 = mod.fit(cov_type=cov_type, method="bfgs", maxiter=100, disp=0)

        cls.exog_index = slice(None, cls.k_nonzero, None)

        cls.atol = 5e-3


class TestPenalizedPoissonGLMOracleHC(CheckPenalizedPoisson):
    # compare discrete Poisson and GLM-Poisson

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x
        cov_type = "HC0"
        modp = PoissonPenalized(y, x, penal=cls.penalty)
        modp.pen_weight *= 1.5  # same as discrete Poisson 1.5
        modp.penal.tau = 0.05
        cls.res2 = modp.fit(cov_type=cov_type, method="bfgs", maxiter=100, disp=0)

        mod = GLMPenalized(y, x, family=family.Poisson(), penal=cls.penalty)
        mod.pen_weight *= 1.5  # same as discrete Poisson 1.5
        mod.penal.tau = 0.05
        cls.res1 = mod.fit(cov_type=cov_type, method="bfgs", maxiter=100, disp=0)

        cls.exog_index = slice(None, None, None)

        cls.atol = 1e-4


class TestPenalizedPoissonOraclePenalized(CheckPenalizedPoisson):

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x
        modp = PoissonPenalized(y, x[:, : cls.k_nonzero], penal=cls.penalty)
        cls.res2 = modp.fit(method="bfgs", maxiter=100, disp=0)

        mod = PoissonPenalized(y, x, penal=cls.penalty)
        # mod.pen_weight *= 1.5
        # mod.penal.tau = 0.05
        cls.res1 = mod.fit(method="bfgs", maxiter=100, trim=False, disp=0)

        cls.exog_index = slice(None, cls.k_nonzero, None)

        cls.atol = 1e-3


class TestPenalizedPoissonOraclePenalized2(CheckPenalizedPoisson):

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x
        modp = PoissonPenalized(y, x[:, : cls.k_nonzero], penal=cls.penalty)
        modp.pen_weight *= 10  # need to penalize more to get oracle selection
        modp.penal.tau = 0.05
        sp2 = np.array([0.96817921, 0.43673551, 0.33096011, 0.27416614])
        cls.res2 = modp.fit(start_params=sp2 * 0.5, method="bfgs", maxiter=100, disp=0)

        params_notrim = np.array(
            [
                9.68178874e-01,
                4.36744981e-01,
                3.30965041e-01,
                2.74161883e-01,
                -2.58988461e-06,
                -1.24352640e-06,
                4.48584458e-08,
                -2.46876149e-06,
                -1.02471074e-05,
                -4.39248098e-06,
            ]
        )

        mod = PoissonPenalized(y, x, penal=cls.penalty)
        mod.pen_weight *= 10  # need to penalize more to get oracle selection
        mod.penal.tau = 0.05
        cls.res1 = mod.fit(
            start_params=params_notrim * 0.5,
            method="bfgs",
            maxiter=100,
            trim=True,
            disp=0,
        )

        cls.exog_index = slice(None, cls.k_nonzero, None)

        cls.atol = 1e-8
        cls.k_params = cls.k_nonzero

    def test_zeros(self):

        # first test for trimmed result
        assert_equal(self.res1.params[self.k_nonzero :], 0)
        # we also set bse to zero, TODO: check fit_regularized
        assert_equal(self.res1.bse[self.k_nonzero :], 0)


class TestPenalizedPoissonOraclePenalized2HC(CheckPenalizedPoisson):

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x
        cov_type = "HC0"
        modp = PoissonPenalized(y, x[:, : cls.k_nonzero], penal=cls.penalty)
        modp.pen_weight *= 10  # need to penalize more to get oracle selection
        modp.penal.tau = 0.05
        sp2 = np.array([0.96817921, 0.43673551, 0.33096011, 0.27416614])
        cls.res2 = modp.fit(
            start_params=sp2 * 0.5,
            cov_type=cov_type,
            method="bfgs",
            maxiter=100,
            disp=0,
        )

        params_notrim = np.array(
            [
                9.68178874e-01,
                4.36744981e-01,
                3.30965041e-01,
                2.74161883e-01,
                -2.58988461e-06,
                -1.24352640e-06,
                4.48584458e-08,
                -2.46876149e-06,
                -1.02471074e-05,
                -4.39248098e-06,
            ]
        )

        mod = PoissonPenalized(y, x, penal=cls.penalty)
        mod.pen_weight *= 10  # need to penalize more to get oracle selection
        mod.penal.tau = 0.05
        cls.res1 = mod.fit(
            start_params=params_notrim * 0.5,
            cov_type=cov_type,
            method="bfgs",
            maxiter=100,
            trim=True,
            disp=0,
        )

        cls.exog_index = slice(None, cls.k_nonzero, None)
        cls.atol = 1e-12
        cls.k_params = cls.k_nonzero

    def test_cov_type(self):
        res1 = self.res1
        res2 = self.res2

        assert_equal(self.res1.cov_type, "HC0")
        assert_equal(self.res1.results_constrained.cov_type, "HC0")
        cov_kwds = {
            "description": "Standard Errors are heteroscedasticity robust (HC0)",
            "adjust_df": False,
            "use_t": False,
            "scaling_factor": None,
        }
        assert_equal(self.res1.cov_kwds, cov_kwds)
        assert_equal(self.res1.cov_kwds, self.res1.results_constrained.cov_kwds)

        # numbers are regression test using bfgs
        params = np.array(
            [
                0.96817787574701109,
                0.43674374940137434,
                0.33096260487556745,
                0.27415680046693747,
            ]
        )
        bse = np.array(
            [
                0.028126650444581985,
                0.033099984564283147,
                0.033184585514904545,
                0.034282504130503301,
            ]
        )
        assert_allclose(res2.params[: self.k_nonzero], params, atol=1e-5)
        assert_allclose(res2.bse[: self.k_nonzero], bse, rtol=5e-6)
        assert_allclose(res1.params[: self.k_nonzero], params, atol=1e-5)
        assert_allclose(res1.bse[: self.k_nonzero], bse, rtol=5e-6)


# the following classes are copies of Poisson with model adjustments


class CheckPenalizedLogit(CheckPenalizedPoisson):

    @classmethod
    def _generate_endog(cls, linpred):
        mu = 1 / (1 + np.exp(-linpred + linpred.mean() - 0.5))
        rs = np.random.RandomState(999)
        y = rs.rand(len(mu)) < mu
        return y


class TestPenalizedLogitNoPenal(CheckPenalizedLogit):
    # TODO: check, adjust cov_type

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x

        modp = Logit(y, x)
        cls.res2 = modp.fit(disp=0)

        mod = LogitPenalized(y, x, penal=cls.penalty)
        mod.pen_weight = 0
        cls.res1 = mod.fit(disp=0)

        cls.atol = 1e-4  # why not closer ?


class TestPenalizedLogitOracle(CheckPenalizedLogit):
    # TODO: check, adjust cov_type

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x
        modp = Logit(y, x[:, : cls.k_nonzero])
        cls.res2 = modp.fit(disp=0)

        mod = LogitPenalized(y, x, penal=cls.penalty)
        mod.pen_weight *= 0.5
        mod.penal.tau = 0.05
        cls.res1 = mod.fit(method="bfgs", maxiter=100, disp=0)

        cls.exog_index = slice(None, cls.k_nonzero, None)

        cls.atol = 5e-3


class TestPenalizedGLMLogitOracle(CheckPenalizedLogit):
    # TODO: check, adjust cov_type

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x
        modp = GLM(y, x[:, : cls.k_nonzero], family=family.Binomial())
        cls.res2 = modp.fit(disp=0)

        mod = GLMPenalized(y, x, family=family.Binomial(), penal=cls.penalty)
        mod.pen_weight *= 0.5
        mod.penal.tau = 0.05
        cls.res1 = mod.fit(method="bfgs", maxiter=100, disp=0)

        cls.exog_index = slice(None, cls.k_nonzero, None)

        cls.atol = 5e-3


class TestPenalizedLogitOraclePenalized(CheckPenalizedLogit):
    # TODO: check, adjust cov_type

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x
        modp = LogitPenalized(y, x[:, : cls.k_nonzero], penal=cls.penalty)
        cls.res2 = modp.fit(method="bfgs", maxiter=100, disp=0)

        mod = LogitPenalized(y, x, penal=cls.penalty)
        # mod.pen_weight *= 1.5
        # mod.penal.tau = 0.05
        cls.res1 = mod.fit(method="bfgs", maxiter=100, trim=False, disp=0)

        cls.exog_index = slice(None, cls.k_nonzero, None)

        cls.atol = 1e-3


class TestPenalizedLogitOraclePenalized2(CheckPenalizedLogit):

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x
        modp = LogitPenalized(y, x[:, : cls.k_nonzero], penal=cls.penalty)
        modp.pen_weight *= 0.5
        modp.penal.tau = 0.05
        # The refit of the trimmed fit starts at the estimates of the first
        # fit, so that both fits need a small gtol to agree
        fit_kwds = {"method": "bfgs", "maxiter": 1000, "gtol": 1e-8, "disp": 0}
        cls.res2 = modp.fit(**fit_kwds)

        mod = LogitPenalized(y, x, penal=cls.penalty)
        mod.pen_weight *= 0.5
        mod.penal.tau = 0.05
        cls.res1 = mod.fit(trim=True, **fit_kwds)

        cls.exog_index = slice(None, cls.k_nonzero, None)

        cls.atol = 1e-8
        cls.k_params = cls.k_nonzero

    def test_zeros(self):

        # test for trimmed result
        assert_equal(self.res1.params[self.k_nonzero :], 0)
        # we also set bse to zero
        assert_equal(self.res1.bse[self.k_nonzero :], 0)


# the following classes are copies of Poisson with model adjustments
class CheckPenalizedBinomCount(CheckPenalizedPoisson):

    @classmethod
    def _generate_endog(cls, linpred):
        mu = 1 / (1 + np.exp(-linpred + linpred.mean() - 0.5))
        rs = np.random.RandomState(999)
        n_trials = 5 * np.ones(len(mu), int)
        n_trials[: len(mu) // 2] += 5
        y = rs.binomial(n_trials, mu)
        return np.column_stack((y, n_trials - y))


class TestPenalizedGLMBinomCountNoPenal(CheckPenalizedBinomCount):
    # TODO: check, adjust cov_type

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x
        x = x[:, :4]
        offset = -0.25 * np.ones(len(y))  # also check offset
        modp = GLM(y, x, family=family.Binomial(), offset=offset)
        cls.res2 = modp.fit(method="bfgs", max_start_irls=100)

        mod = GLMPenalized(
            y, x, family=family.Binomial(), offset=offset, penal=cls.penalty
        )
        mod.pen_weight = 0
        cls.res1 = mod.fit(
            method="bfgs",
            max_start_irls=3,
            maxiter=100,
            disp=0,
            start_params=cls.res2.params * 0.9,
        )

        cls.atol = 1e-10
        cls.k_params = 4

    def test_deriv(self):
        res1 = self.res1
        res2 = self.res2
        assert_allclose(
            res1.model.score(res2.params * 0.98),
            res2.model.score(res2.params * 0.98),
            rtol=1e-10,
        )
        assert_allclose(
            res1.model.score_obs(res2.params * 0.98),
            res2.model.score_obs(res2.params * 0.98),
            rtol=1e-10,
        )


class TestPenalizedGLMBinomCountOracleHC(CheckPenalizedBinomCount):
    # TODO: There are still problems with this case
    # using the standard optimization, I get convergence failures and
    # different estimates depending on details, e.g., small changes in pen_weight
    # most likely convexity fails with SCAD in this case

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x
        offset = -0.25 * np.ones(len(y))  # also check offset
        cov_type = "HC0"
        modp = GLM(y, x[:, : cls.k_nonzero], family=family.Binomial(), offset=offset)
        cls.res2 = modp.fit(cov_type=cov_type, method="newton", maxiter=1000, disp=0)

        mod = GLMPenalized(
            y, x, family=family.Binomial(), offset=offset, penal=cls.penalty
        )
        mod.pen_weight *= 1  # lower than in other cases
        mod.penal.tau = 0.05
        # bfgs convergence of the nonconvex SCAD case is not stable, see TODO
        with warns_or_none(ConvergenceWarning, match="Maximum Likelihood"):
            cls.res1 = mod.fit(
                cov_type=cov_type, method="bfgs", max_start_irls=0, maxiter=100, disp=0
            )

        cls.exog_index = slice(None, cls.k_nonzero, None)

        cls.atol = 1e-3


class TestPenalizedGLMBinomCountOracleHC2(CheckPenalizedBinomCount):
    # TODO: There are still problems with this case, see other class
    # with trimming of small parameters, needs larger trim threshold

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x
        offset = -0.25 * np.ones(len(y))  # also check offset
        cov_type = "HC0"
        modp = GLM(y, x[:, : cls.k_nonzero], family=family.Binomial(), offset=offset)
        cls.res2 = modp.fit(cov_type=cov_type, method="newton", maxiter=1000, disp=0)

        mod = GLMPenalized(
            y, x, family=family.Binomial(), offset=offset, penal=cls.penalty
        )
        mod.pen_weight *= 1  # lower than in other cases
        mod.penal.tau = 0.05
        # bfgs convergence of the nonconvex SCAD case is not stable, see TODO
        with warns_or_none(ConvergenceWarning, match="Maximum Likelihood"):
            cls.res1 = mod.fit(
                cov_type=cov_type,
                method="bfgs",
                max_start_irls=0,
                maxiter=100,
                disp=0,
                trim=0.001,
            )

        cls.exog_index = slice(None, cls.k_nonzero, None)

        cls.atol = 1e-3
        cls.k_params = cls.k_nonzero


# the following classes are copies of Poisson with model adjustments
class CheckPenalizedGaussian(CheckPenalizedPoisson):

    @classmethod
    def _generate_endog(cls, linpred):
        sig_e = np.sqrt(0.1)
        rs = np.random.RandomState(999)
        y = linpred + sig_e * rs.rand(len(linpred))
        return y


class TestPenalizedGLMGaussianOracleHC(CheckPenalizedGaussian):

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x
        # adding 10 to avoid strict rtol at predicted values close to zero
        y = y + 10
        cov_type = "HC0"
        modp = GLM(y, x[:, : cls.k_nonzero], family=family.Gaussian())
        cls.res2 = modp.fit(cov_type=cov_type, method="bfgs", maxiter=100, disp=0)

        mod = GLMPenalized(y, x, family=family.Gaussian(), penal=cls.penalty)
        mod.pen_weight *= 1.5  # same as discrete Poisson
        mod.penal.tau = 0.05
        cls.res1 = mod.fit(cov_type=cov_type, method="bfgs", maxiter=100, disp=0)

        cls.exog_index = slice(None, cls.k_nonzero, None)

        cls.atol = 5e-6
        cls.rtol = 1e-6


class TestPenalizedGLMGaussianOracleHC2(CheckPenalizedGaussian):
    # with trimming

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x
        # adding 10 to avoid strict rtol at predicted values close to zero
        y = y + 10
        cov_type = "HC0"
        modp = GLM(y, x[:, : cls.k_nonzero], family=family.Gaussian())
        cls.res2 = modp.fit(cov_type=cov_type, method="bfgs", maxiter=100, disp=0)

        mod = GLMPenalized(y, x, family=family.Gaussian(), penal=cls.penalty)
        mod.pen_weight *= 1.5  # same as discrete Poisson
        mod.penal.tau = 0.05
        cls.res1 = mod.fit(
            cov_type=cov_type, method="bfgs", maxiter=100, disp=0, trim=True
        )

        cls.exog_index = slice(None, cls.k_nonzero, None)
        cls.k_params = cls.k_nonzero
        cls.atol = 1e-5
        cls.rtol = 1e-5


class TestPenalizedGLMGaussianL2(CheckPenalizedGaussian):
    # L2 penalty on redundant exog

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x
        # adding 10 to avoid strict rtol at predicted values close to zero
        y = y + 10
        cov_type = "HC0"
        modp = GLM(y, x[:, : cls.k_nonzero], family=family.Gaussian())
        cls.res2 = modp.fit(cov_type=cov_type, method="bfgs", maxiter=100, disp=0)

        weights = (np.arange(x.shape[1]) >= 4).astype(float)
        mod = GLMPenalized(
            y,
            x,
            family=family.Gaussian(),
            penal=smpen.L2ConstraintsPenalty(weights=weights),
        )
        # make pen_weight large to force redundant to close to zero
        mod.pen_weight *= 500
        cls.res1 = mod.fit(
            cov_type=cov_type, method="bfgs", maxiter=100, disp=0, trim=False
        )

        cls.exog_index = slice(None, cls.k_nonzero, None)
        cls.k_params = x.shape[1]
        cls.atol = 1e-5
        cls.rtol = 1e-5


@pytest.fixture(scope="module")
def poisson_ridge_data():
    rng = np.random.default_rng(4321)
    exog = np.column_stack((np.ones(200), rng.standard_normal((200, 2))))
    endog = rng.poisson(np.exp(0.5 + 0.3 * exog[:, 1]))
    return endog, exog


def test_penalized_derivatives_pen_weight(poisson_ridge_data):
    # With an L2 penalty, the penalized log-likelihood and its derivatives
    # are those of the model minus pen_weight times the closed-form penalty.
    # An explicit pen_weight overrides the one of the model.
    endog, exog = poisson_ridge_data
    weights = np.array([0.0, 1.0, 2.0])
    mod = PoissonPenalized(
        endog, exog, penal=smpen.L2(weights=weights), pen_weight=5.0
    )
    mod_unpen = Poisson(endog, exog)
    params = np.array([0.4, 0.2, -0.1])
    pen_weight = 3.0
    pen_deriv = 2 * weights * params
    llf = mod_unpen.loglike(params) - pen_weight * np.sum(weights * params**2)
    score = mod_unpen.score(params) - pen_weight * pen_deriv
    hessian = mod_unpen.hessian(params) - pen_weight * np.diag(2 * weights)
    assert_allclose(mod.loglike(params, pen_weight=pen_weight), llf, rtol=1e-13)
    assert_allclose(mod.score(params, pen_weight=pen_weight), score, rtol=1e-13)
    assert_allclose(
        mod.score_obs(params, pen_weight=pen_weight),
        mod_unpen.score_obs(params) - pen_weight / len(endog) * pen_deriv,
        rtol=1e-13,
    )
    assert_allclose(mod.hessian(params, pen_weight=pen_weight), hessian, rtol=1e-13)
    for method, rtol in [("fd", 1e-7), ("cs", 1e-12)]:
        assert_allclose(
            mod.score_numdiff(params, pen_weight=pen_weight, method=method),
            score,
            rtol=rtol,
        )
    assert_allclose(
        mod.hessian_numdiff(params, pen_weight=pen_weight), hessian, rtol=1e-5
    )
    with pytest.raises(ValueError, match="method not recognized"):
        mod.score_numdiff(params, method="bad")


def test_trim_nothing_dropped(poisson_ridge_data):
    # No parameter is below the threshold of trim, the estimates are those
    # of the ridge regression of the elastic net with
    # alpha = 2 * pen_weight * weights / nobs
    endog, exog = poisson_ridge_data
    weights = np.array([0.0, 1.0, 1.0])
    penal = smpen.L2(weights=weights)
    mod = PoissonPenalized(endog, exog, penal=penal, pen_weight=4.0)
    res = mod.fit(method="newton", trim=True, disp=0)
    res_enet = GLM(endog, exog, family=family.Poisson()).fit_regularized(
        alpha=2 * 4.0 * weights / len(endog), L1_wt=0.0, cnvrg_tol=1e-12
    )
    assert np.all(np.abs(res.params) > 1e-4)
    assert_allclose(res.params, res_enet.params, rtol=1e-5)


@pytest.mark.parametrize("position", [0, 2])
def test_trim_drops_small_parameter(position):
    # The parameter of an irrelevant column is shrunk below the threshold of
    # trim and set to zero, also when it is the first parameter. The other
    # parameters are larger than c * tau of the SCAD penalty, where the
    # penalty is flat, so the trimmed estimates are the unpenalized MLE of
    # the model without the irrelevant column.
    rng = np.random.default_rng(20261218)
    nobs = 500
    x = rng.standard_normal((nobs, 3))
    endog = rng.poisson(np.exp(0.5 + 0.5 * x[:, 1] - 0.45 * x[:, 2]))
    exog_keep = np.column_stack((np.ones(nobs), x[:, 1:]))
    exog = np.insert(exog_keep, position, x[:, 0], axis=1)
    keep = np.arange(4) != position
    mod = PoissonPenalized(endog, exog, penal=smpen.SCADSmoothed(0.1, c0=0.0001))
    fit_kwds = {"method": "bfgs", "disp": 0, "maxiter": 1000, "gtol": 1e-8}
    res_notrim = mod.fit(**fit_kwds)
    assert 0 < np.abs(res_notrim.params[position]) < 1e-4

    res = mod.fit(trim=True, **fit_kwds)
    res_mle = Poisson(endog, exog_keep).fit(method="newton", tol=1e-12, disp=0)
    # the penalty is flat beyond c * tau = 0.37
    assert np.all(np.abs(res_mle.params) > 0.4)
    assert_equal(res.params[position], 0)
    assert_equal(res.bse[position], 0)
    # bfgs stops at the tolerance of its gradient, a relative difference of
    # about 3e-9 here
    assert_allclose(res.params[keep], res_mle.params, rtol=1e-6)
    assert_allclose(res.bse[keep], res_mle.bse, rtol=1e-6)


def test_logit_ridge_trim_mgcv():
    # The parameter of the column x**3 is shrunk below the trim threshold, the
    # trimmed fit is the ridge regression of R mgcv without this column, see
    # gam/tests/results/generate_results_logit_gam.R
    results_dir = Path(__file__).resolve().parents[2] / "gam" / "tests" / "results"
    data = pd.read_csv(results_dir / "prediction_from_mgcv.csv")
    expected = pd.read_csv(results_dir / "results_logit_gam.csv")
    expected = expected.loc[expected["case"] == "trim", "value"].to_numpy()
    params, bse, (loglik, penalized) = np.split(expected, [3, 6])

    x = data["x"].to_numpy() / data["x"].max()
    exog = np.column_stack((np.ones(len(x)), x, x**3, x**2))
    keep = [0, 1, 3]
    penal = smpen.L2(weights=np.array([0, 0.5, 1e6, 2]))
    mod = LogitPenalized(data["ybin"].to_numpy(), exog, penal=penal, pen_weight=1)
    res = mod.fit(trim=True, disp=0, maxiter=1000, gtol=1e-8)
    assert res.params[2] == 0
    assert_allclose(res.params[keep], params, rtol=1e-5)
    assert_allclose(res.bse[keep], bse, rtol=1e-5)
    assert_allclose(mod.loglike(res.params, pen_weight=0), loglik, rtol=1e-9)
    # llf includes the penalty
    assert_allclose(res.llf, penalized, rtol=1e-9)


@pytest.fixture(scope="module")
def trim_data():
    # The slopes of columns 1 and 3 are in the part of the SCAD penalty with
    # tau = 0.1 that shrinks them, the penalized fits set the slopes of the
    # columns 2, 4 and 5 to less than the trim threshold.
    rng = np.random.default_rng(20261219)
    nobs = 2000
    exog = np.column_stack((np.ones(nobs), rng.standard_normal((nobs, 5))))
    linpred = 0.2 + 0.3 * exog[:, 1] - 0.25 * exog[:, 3]
    binomial = (rng.uniform(size=nobs) < 1 / (1 + np.exp(-linpred))).astype(float)
    poisson = rng.poisson(np.exp(linpred))
    mean = np.exp(linpred)
    negbin = rng.negative_binomial(2, 2 / (2 + mean))
    keep = np.array([True, True, False, True, False, False])
    return Holder(
        exog=exog, binomial=binomial, poisson=poisson, negbin=negbin, keep=keep
    )


@pytest.mark.parametrize("restricted", [False, True])
@pytest.mark.parametrize(
    "fam, endog_name, pen_weight",
    [(family.Binomial, "binomial", 800.0), (family.Poisson, "poisson", 2000.0)],
)
def test_trim_refit_subset_penalty(trim_data, fam, endog_name, pen_weight, restricted):
    # The trimmed fit is the penalized fit on the kept columns with the
    # penalty weights of the kept parameters, plus zeros for the trimmed
    # parameters. The intercept is not penalized. The restriction selects
    # the slopes, so that its rows have the weights of the slopes and the
    # penalty is the same as without the restriction.
    endog = getattr(trim_data, endog_name)
    exog = trim_data.exog
    keep = trim_data.keep
    weights = np.array([0, 1, 1, 0.5, 1, 1])
    if restricted:
        penal = smpen.SCADSmoothed(
            0.1, c0=1e-4, weights=weights[1:], restriction=np.eye(6)[1:]
        )
    else:
        penal = smpen.SCADSmoothed(0.1, c0=1e-4, weights=weights)
    mod = GLMPenalized(endog, exog, family=fam(), penal=penal, pen_weight=pen_weight)
    res_notrim = mod.fit(method="newton", disp=0)
    assert np.all(np.abs(res_notrim.params[keep]) > 0.05)
    assert np.all(np.abs(res_notrim.params[~keep]) < 5e-5)

    res = mod.fit(method="newton", trim=True, disp=0)
    penal_keep = smpen.SCADSmoothed(0.1, c0=1e-4, weights=weights[keep])
    mod_keep = GLMPenalized(
        endog, exog[:, keep], family=fam(), penal=penal_keep, pen_weight=pen_weight
    )
    res_keep = mod_keep.fit(method="newton", disp=0)
    assert res.results_constrained.method == "newton"
    assert_equal(res.params[~keep], 0)
    assert_equal(res.bse[~keep], 0)
    # both newton fits converge to the same estimates, the relative
    # difference is about 1e-15 here
    assert_allclose(res.params[keep], res_keep.params, rtol=1e-8)
    assert_allclose(res.bse[keep], res_keep.bse, rtol=1e-8)


def test_trim_refit_method_start_params(trim_data):
    # The refit of the kept parameters uses the requested method and starts
    # at the estimates of the first fit. The trimmed results keep the names
    # of the exog DataFrame.
    names = ["const", "x1", "x2", "x3", "x4", "x5"]
    exog = pd.DataFrame(trim_data.exog, columns=names)
    keep = trim_data.keep
    weights = np.array([0, 1, 1, 0.5, 1, 1])
    penal = smpen.SCADSmoothed(0.1, c0=1e-4, weights=weights)
    mod = PoissonPenalized(trim_data.poisson, exog, penal=penal)
    res_notrim = mod.fit(method="newton", disp=0)
    res = mod.fit(method="newton", trim=True, disp=0)
    assert res.mle_settings["optimizer"] == "newton"
    # the first fit of fit(trim=True) is the same computation as res_notrim
    assert_allclose(
        res.mle_settings["start_params"],
        res_notrim.params.to_numpy()[keep],
        rtol=1e-13,
    )
    assert res.params.index.tolist() == names
    assert_equal(res.params.to_numpy()[~keep], 0)

    penal_keep = smpen.SCADSmoothed(0.1, c0=1e-4, weights=weights[keep])
    mod_keep = PoissonPenalized(
        trim_data.poisson, trim_data.exog[:, keep], penal=penal_keep
    )
    res_keep = mod_keep.fit(method="newton", disp=0)
    assert_allclose(res.params.to_numpy()[keep], res_keep.params, rtol=1e-8)


@pytest.mark.filterwarnings(
    "error::statsmodels.tools.sm_exceptions.ConvergenceWarning"
)
def test_trim_refit_extra_params(trim_data):
    # The refit keeps the extra parameter alpha of NegativeBinomialP with its
    # penalty weight.
    keep = np.append(trim_data.keep, True)
    weights = np.array([0, 1, 1, 0.5, 1, 1, 0])
    penal = smpen.SCADSmoothed(0.1, c0=1e-4, weights=weights)
    mod = NegativeBinomialPPenalized(trim_data.negbin, trim_data.exog, penal=penal)
    # newton does not converge for the full model, and with a smaller gtol
    # bfgs loses precision before its gradient reaches the tolerance
    fit_kwds = {"method": "bfgs", "disp": 0, "maxiter": 1000, "gtol": 1e-6}
    res_notrim = mod.fit(**fit_kwds)
    assert np.all(np.abs(res_notrim.params[~keep]) < 5e-5)

    res = mod.fit(trim=True, **fit_kwds)
    penal_keep = smpen.SCADSmoothed(0.1, c0=1e-4, weights=weights[keep])
    mod_keep = NegativeBinomialPPenalized(
        trim_data.negbin, trim_data.exog[:, keep[:-1]], penal=penal_keep
    )
    res_keep = mod_keep.fit(**fit_kwds)
    assert_equal(res.params[~keep], 0)
    # bfgs stops at the tolerance of its gradient, a relative difference of
    # about 6e-6 here
    assert_allclose(res.params[keep], res_keep.params, rtol=1e-4)
    assert_allclose(res.bse[keep], res_keep.bse, rtol=1e-4)


def _penalized_ls_sandwich(endog, exog, restriction, pen_weight):
    """Closed form of the L2 penalized least squares estimate

    The penalty weight is scaled by the OLS residual variance ``s2``::

        A = X'X + pen_weight * s2 * R'R
        params = A^{-1} X'y

    The covariance is the sandwich ``scale * A^{-1} X'X A^{-1}`` with
    ``scale = ssr / (nobs - edf)``, where ``edf = trace(S S')`` for the
    smoother ``S = X A^{-1} X'``. p-values use the normal distribution.
    """
    nobs, k_vars = exog.shape
    xx = exog.T @ exog
    resid_ols = endog - exog @ np.linalg.solve(xx, exog.T @ endog)
    s2 = resid_ols @ resid_ols / (nobs - k_vars)
    a_inv = np.linalg.inv(xx + pen_weight * s2 * restriction.T @ restriction)
    params = a_inv @ (exog.T @ endog)
    fittedvalues = exog @ params
    resid = endog - fittedvalues
    a_inv_xx = a_inv @ xx
    # trace(S S') = trace(A^{-1} X'X A^{-1} X'X)
    scale = resid @ resid / (nobs - np.trace(a_inv_xx @ a_inv_xx))
    bse = np.sqrt(scale * np.diag(a_inv_xx @ a_inv))
    tvalues = params / bse
    pvalues = 2 * stats.norm.sf(np.abs(tvalues))
    return Holder(
        params=params,
        bse=bse,
        tvalues=tvalues,
        pvalues=pvalues,
        fittedvalues=fittedvalues,
    )


class TestPenalizedGLMGaussianL2Theil(CheckPenalizedGaussian):
    # L2 penalty on redundant exog

    @classmethod
    def _initialize(cls):
        y, x = cls.y, cls.x
        # adding 10 to avoid strict rtol at predicted values close to zero
        y = y + 10
        k = x.shape[1]
        cov_type = "HC0"
        restriction = np.eye(k)[2:]
        # pen_weight * s2 = 1000 = 2 * nobs, the same penalty as the default
        # pen_weight = nobs of GLMPenalized
        cls.res2 = _penalized_ls_sandwich(
            y, x, restriction, pen_weight=120.74564413221599 * 1000
        )

        pen = smpen.L2ConstraintsPenalty(restriction=restriction)
        mod = GLMPenalized(y, x, family=family.Gaussian(), penal=pen)
        # use default weight for GLMPenalized
        mod.pen_weight *= 1
        cls.res1 = mod.fit(
            cov_type=cov_type, method="bfgs", maxiter=100, disp=0, trim=False
        )

        cls.k_nonzero = k
        cls.exog_index = slice(None, cls.k_nonzero, None)
        cls.k_params = x.shape[1]
        cls.atol = 1e-5
        cls.rtol = 1e-5

    def test_params_table(self):
        # override inherited because match is not good except for params and predict
        # The cov_type in GLMPenalized and in the reference are not the same
        # both use sandwiches but the reference sandwich is not HC
        # relative difference in bse up to 7%
        res1 = self.res1
        res2 = self.res2
        assert_equal((res1.params != 0).sum(), self.k_params)
        assert_allclose(res1.params, res2.params, rtol=self.rtol, atol=self.atol)

        exog_index = slice(None, None, None)
        assert_allclose(
            res1.bse[exog_index], res2.bse[exog_index], rtol=0.1, atol=self.atol
        )
        assert_allclose(
            res1.tvalues[exog_index], res2.tvalues[exog_index], rtol=0.08, atol=5e-3
        )
        assert_allclose(
            res1.pvalues[exog_index], res2.pvalues[exog_index], rtol=0.1, atol=5e-3
        )
        assert_allclose(res1.predict(), res2.fittedvalues, rtol=1e-5)


def test_loglikeobs_sums_to_loglike():
    # PenalizedMixin.loglikeobs had no test coverage. Per-observation
    # penalized log-likelihoods should sum to the (already tested)
    # aggregate penalized loglike at the same params -- the penalty term is
    # divided by nobs_llf inside loglikeobs specifically so that summing it
    # back up reproduces the un-divided penalty used by loglike.
    rng = np.random.default_rng(87654)
    nobs, k_vars = 60, 3
    x = rng.standard_normal((nobs, k_vars))
    x[:, 0] = 1
    beta = np.array([0.5, 0.3, -0.2])
    y = rng.poisson(np.exp(x @ beta))

    mod = PoissonPenalized(y, x, penal=smpen.SCADSmoothed(0.1, c0=0.0001))
    params = beta + 0.1

    for pen_weight in [None, 0, 5.0]:
        llobs = mod.loglikeobs(params, pen_weight=pen_weight)
        assert llobs.shape == (nobs,)
        assert_allclose(
            llobs.sum(), mod.loglike(params, pen_weight=pen_weight), rtol=1e-10
        )


def test_glm_trim_no_df_resid():
    # trim refits the kept variables with _fit_zeros, which builds its
    # results from a fit of the full model. With more variables than
    # observations that model has no residual degrees of freedom, so it
    # cannot estimate a scale, and the results take the scale of the refit,
    # here the fixed scale of the fit
    rng = np.random.default_rng(12461)
    exog = rng.standard_normal((20, 25))
    endog = 2 * exog[:, 0] + rng.standard_normal(20)
    mod = GLMPenalized(endog, exog, penal=smpen.SCADSmoothed(0.1, c0=0.0001))
    mod.pen_weight *= 1.5
    res = mod.fit(method="bfgs", maxiter=1000, trim=True, scale=2.0, disp=0)
    kept = np.flatnonzero(res.params)
    assert 0 < kept.size < 20
    assert_equal(res.scale, 2.0)
    assert np.all(np.isfinite(res.bse[kept]))
    assert np.all(res.bse[kept] > 0)
    assert mod.scaletype is None


@pytest.mark.parametrize("scale", [None, "X2", "dev", 2.0])
@pytest.mark.parametrize("fam", [family.Gaussian, family.Poisson])
def test_glm_trim_scale(fam, scale):
    # The trimmed results have the scale of the refit: the fixed scale of the
    # fit, or the scale estimated with the residual degrees of freedom of the
    # kept variables. It was estimated with those of the full model, also if
    # the scale was fixed.
    rng = np.random.default_rng(20261224)
    nobs = 50
    exog = rng.standard_normal((nobs, 8))
    linpred = exog[:, 0] + 0.8 * exog[:, 1]
    if fam is family.Gaussian:
        endog = linpred + rng.standard_normal(nobs)
    else:
        endog = rng.poisson(np.exp(0.5 * linpred))
    penal = smpen.SCADSmoothed(0.2, c0=0.01)
    mod = GLMPenalized(endog, exog, family=fam(), penal=penal)
    res = mod.fit(method="bfgs", trim=0.01, scale=scale, disp=0)
    keep = np.flatnonzero(res.params)
    assert 0 < keep.size < 8

    mu = fam().link.inverse(exog @ res.params)
    df_resid = nobs - keep.size
    if scale == 2.0:
        expected = 2.0
    elif scale is None and fam is family.Poisson:
        expected = 1.0
    elif scale == "dev":
        expected = fam().deviance(endog, mu) / df_resid
    else:
        expected = np.sum((endog - mu) ** 2 / fam().variance(mu)) / df_resid
    assert_allclose(res.scale, expected, rtol=1e-10)
    res_keep = res.results_constrained
    assert_allclose(res.bse[keep], res_keep.bse, rtol=1e-10)
    assert_allclose(res.llf, res_keep.llf, rtol=1e-10)
