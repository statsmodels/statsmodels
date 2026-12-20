import numpy as np
from numpy.testing import assert_allclose
import pandas as pd

from statsmodels.genmod import families
from statsmodels.genmod.cov_struct import Independence
from statsmodels.genmod.families import links
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.generalized_linear_model import GLM


class CheckGEEGLM:

    def test_basic(self):
        res1 = self.result1
        res2 = self.result2
        assert_allclose(res1.params.values, res2.params.values, rtol=1e-6, atol=1e-10)

    def test_resid(self):
        res1 = self.result1
        res2 = self.result2
        assert_allclose(res1.resid_response, res2.resid_response, rtol=1e-6, atol=1e-10)
        assert_allclose(res1.resid_pearson, res2.resid_pearson, rtol=1e-6, atol=1e-10)
        assert_allclose(res1.resid_deviance, res2.resid_deviance, rtol=1e-6, atol=1e-10)
        assert_allclose(res1.resid_anscombe, res2.resid_anscombe, rtol=1e-6, atol=1e-10)
        assert_allclose(res1.resid_working, res2.resid_working, rtol=1e-6, atol=1e-10)

    def test_naive_conf_int(self):
        # Under independence the naive covariance is the GLM covariance,
        # with the same scale estimate. rtol: the two fits agree to the
        # convergence tolerance of the GEE fit.
        res1 = self.result1
        res2 = self.result2
        assert_allclose(res1.standard_errors("naive"), res2.bse.values, rtol=1e-6)
        for alpha in [0.05, 0.2]:
            assert_allclose(
                res1.conf_int(alpha=alpha, cov_type="naive"),
                res2.conf_int(alpha=alpha),
                rtol=1e-6,
            )


# def test_compare_logit(self):
class TestCompareLogit(CheckGEEGLM):

    @classmethod
    def setup_class(cls):
        vs = Independence()
        family = families.Binomial()
        rs = np.random.RandomState(987126)
        Y = 1 * (rs.normal(size=100) < 0)
        X1 = rs.normal(size=100)
        X2 = rs.normal(size=100)
        X3 = rs.normal(size=100)
        groups = rs.randint(0, 4, size=100)

        D = pd.DataFrame({"Y": Y, "X1": X1, "X2": X2, "X3": X3})

        mod1 = GEE.from_formula(
            "Y ~ X1 + X2 + X3", groups, D, family=family, cov_struct=vs
        )
        cls.result1 = mod1.fit()

        mod2 = GLM.from_formula("Y ~ X1 + X2 + X3", data=D, family=family)
        cls.result2 = mod2.fit(disp=False)


class TestComparePoisson(CheckGEEGLM):

    @classmethod
    def setup_class(cls):
        vs = Independence()
        family = families.Poisson()
        rs = np.random.RandomState(987126)
        Y = np.exp(1 + rs.normal(size=100))
        X1 = rs.normal(size=100)
        X2 = rs.normal(size=100)
        X3 = rs.normal(size=100)
        groups = rs.randint(0, 4, size=100)

        D = pd.DataFrame({"Y": Y, "X1": X1, "X2": X2, "X3": X3})

        mod1 = GEE.from_formula(
            "Y ~ X1 + X2 + X3", groups, D, family=family, cov_struct=vs
        )
        cls.result1 = mod1.fit()

        mod2 = GLM.from_formula("Y ~ X1 + X2 + X3", data=D, family=family)
        cls.result2 = mod2.fit(disp=False)


class TestCompareGaussian(CheckGEEGLM):

    @classmethod
    def setup_class(cls):

        vs = Independence()
        family = families.Gaussian()
        rs = np.random.RandomState(987126)
        Y = rs.normal(size=100)
        X1 = rs.normal(size=100)
        X2 = rs.normal(size=100)
        X3 = rs.normal(size=100)
        groups = np.kron(np.arange(20), np.ones(5))

        D = pd.DataFrame({"Y": Y, "X1": X1, "X2": X2, "X3": X3})

        md = GEE.from_formula(
            "Y ~ X1 + X2 + X3", groups, D, family=family, cov_struct=vs
        )
        cls.result1 = md.fit()

        cls.result2 = GLM.from_formula("Y ~ X1 + X2 + X3", data=D).fit()


class TestCompareGamma(CheckGEEGLM):

    @classmethod
    def setup_class(cls):
        # adjusted for Gamma, not in test_gee.py
        vs = Independence()
        family = families.Gamma(link=links.Log())
        rs = np.random.RandomState(987126)
        Y = np.exp(0.1 + rs.normal(size=100))  # log-normal
        X1 = rs.normal(size=100)
        X2 = rs.normal(size=100)
        X3 = rs.normal(size=100)
        groups = rs.randint(0, 4, size=100)

        D = pd.DataFrame({"Y": Y, "X1": X1, "X2": X2, "X3": X3})

        mod1 = GEE.from_formula(
            "Y ~ X1 + X2 + X3", groups, D, family=family, cov_struct=vs
        )
        cls.result1 = mod1.fit()

        mod2 = GLM.from_formula("Y ~ X1 + X2 + X3", data=D, family=family)
        cls.result2 = mod2.fit(disp=False)
