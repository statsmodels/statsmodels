"""
Created on Fri Sep 15 13:38:13 2017

Author: Josef Perktold
"""

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pytest

from statsmodels.datasets import cpunish
import statsmodels.discrete._diagnostics_count as dia
from statsmodels.discrete.diagnostic import PoissonDiagnostic
from statsmodels.discrete.discrete_model import Poisson
from statsmodels.tools.tools import add_constant


class TestCountDiagnostic:

    @classmethod
    def setup_class(cls):

        expected_params = [1, 1, 0.5]
        rs = np.random.RandomState(987123)
        nobs = 500
        exog = np.ones((nobs, 2))
        exog[: nobs // 2, 1] = 0
        # offset is used to create misspecification of the model
        # for predicted probabilities conditional moment test
        # offset = 0.5 * np.random.randn(nobs)
        # range_mix = 0.5
        # offset = -range_mix / 2 + range_mix * np.random.rand(nobs)
        offset = 0
        mu_true = np.exp(exog.dot(expected_params[:-1]) + offset)

        endog_poi = rs.poisson(mu_true / 5)
        # endog3 = distr.zigenpoisson.rvs(mu_true, 0,
        #                                2, 0.01, size=mu_true.shape)

        model_poi = Poisson(endog_poi, exog)
        res_poi = model_poi.fit(method="bfgs", maxiter=5000, disp=False)
        cls.exog = exog
        cls.endog = endog_poi
        cls.res = res_poi
        cls.nobs = nobs

    def test_count(self):
        # partially smoke
        tzi1 = dia.test_poisson_zeroinflation_jh(self.res)

        tzi2 = dia.test_poisson_zeroinflation_broek(self.res)
        # compare two implementation in special case
        assert_allclose(tzi1[:2], (tzi2[0] ** 2, tzi2[1]), rtol=1e-5)

        tzi3 = dia.test_poisson_zeroinflation_jh(self.res, self.exog)

        # regression test
        tzi3_1 = (0.79863597832443878, 0.67077736750318928)
        assert_allclose(tzi3, tzi3_1, rtol=5e-4)
        assert_equal(tzi3.df, 2)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_probs(self, close_figures):
        nobs = self.nobs
        probs = self.res.predict_prob()
        freq = np.bincount(self.endog) / nobs

        tzi = dia.test_chisquare_prob(self.res, probs[:, :2])
        # regression numbers
        tzi1 = (0.387770845, 0.5334734738)
        assert_allclose(tzi[:2], tzi1, rtol=5e-5)
        # smoke test for plot
        dia.plot_probs(freq, probs.mean(0))


class TestPoissonDiagnosticClass:

    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(987125643)
        nr = 1
        n_groups = 2
        labels = np.arange(n_groups)
        x = np.repeat(labels, np.array([40, 60]) * nr)
        exog = (x[:, None] == labels).astype(np.float64)
        # reparameterize to explicit constant
        # exog[:, 1] = 1
        beta = np.array([0.1, 0.3], np.float64)

        linpred = exog @ beta
        mean = np.exp(linpred)
        y = rs.poisson(mean)

        cls.endog = y
        cls.exog = exog

    @pytest.mark.parametrize("method", [None, "opg", "OPG"])
    def test_chisquare_prob_method(self, method):
        diag = PoissonDiagnostic(Poisson(self.endog, self.exog).fit(disp=0))
        expected = diag.test_chisquare_prob(bin_edges=np.arange(3))
        # the only available method does not warn
        out = diag.test_chisquare_prob(bin_edges=np.arange(3), method=method)
        assert_allclose(out.statistic, expected.statistic, rtol=1e-12)
        assert_allclose(out.pvalue, expected.pvalue, rtol=1e-12)

    @pytest.mark.parametrize("method", ["wald", 1])
    def test_chisquare_prob_method_ignored(self, method):
        diag = PoissonDiagnostic(Poisson(self.endog, self.exog).fit(disp=0))
        expected = diag.test_chisquare_prob(bin_edges=np.arange(3))
        # any other method is ignored, but warns
        with pytest.warns(FutureWarning, match="method is ignored"):
            out = diag.test_chisquare_prob(bin_edges=np.arange(3), method=method)
        assert_allclose(out.statistic, expected.statistic, rtol=1e-12)
        assert_allclose(out.pvalue, expected.pvalue, rtol=1e-12)

    @pytest.mark.parametrize("method", ["wald", "zeros", 1, None])
    def test_zeroinflation_method_error(self, method):
        diag = PoissonDiagnostic(Poisson(self.endog, self.exog).fit(disp=0))
        with pytest.raises((ValueError, TypeError), match="method must"):
            diag.test_poisson_zeroinflation(method=method)

    def test_zeroinflation_method_case(self):
        diag = PoissonDiagnostic(Poisson(self.endog, self.exog).fit(disp=0))
        for method in ["prob", "broek"]:
            expected = diag.test_poisson_zeroinflation(method=method)
            out = diag.test_poisson_zeroinflation(method=method.upper())
            assert_allclose(out.statistic, expected.statistic, rtol=1e-12)

    def test_spec_tests(self):
        # regression test, numbers similar to Monte Carlo simulation
        res_dispersion = np.array(
            [
                [0.1396096387543, 0.8889684245877],
                [0.1396096387543, 0.8889684245877],
                [0.2977840351238, 0.7658680002106],
                [0.1307899995877, 0.8959414342111],
                [0.2790575446168, 0.7802006638236],
                [0.1357101381056, 0.8920504328246],
                [0.2776587511235, 0.7812743277372],
            ]
        )

        res_zi = np.array(
            [
                [00.1389582826821, 0.7093188241734],
                [-0.3727710861669, 0.7093188241734],
                [-0.2496729648642, 0.8028402670888],
                [00.0601651553909, 0.8062350958880],
            ]
        )

        respoi = Poisson(self.endog, self.exog).fit(disp=0)
        dia = PoissonDiagnostic(respoi)
        t_disp = dia.test_dispersion()
        res_disp = np.column_stack((t_disp.statistic, t_disp.pvalue))
        assert_allclose(res_disp, res_dispersion, rtol=1e-8)

        nobs = self.endog.shape[0]
        t_zi_jh = dia.test_poisson_zeroinflation(
            method="broek", exog_infl=np.ones(nobs)
        )
        t_zib = dia.test_poisson_zeroinflation(method="broek")
        t_zim = dia.test_poisson_zeroinflation(method="prob")
        t_zichi2 = dia.test_chisquare_prob(bin_edges=np.arange(3))

        t_zi = np.vstack([t_zi_jh[:2], t_zib[:2], t_zim[:2], t_zichi2[:2]])
        assert_allclose(t_zi, res_zi, rtol=1e-8)

        # test jansakul and hinde with exog_infl
        t_zi_ex = dia.test_poisson_zeroinflation(method="broek", exog_infl=self.exog)
        res_zi_ex = np.array([3.7813218150779, 0.1509719973257])
        assert_allclose(t_zi_ex[:2], res_zi_ex, rtol=1e-8)


def test_dispersion_cameron_trivedi():
    # Reference values from R 4.6.2, the t values of the auxiliary
    # regressions of Cameron and Trivedi, as in AER::dispersiontest with
    # trafo=2 and trafo=1. The data are statsmodels.datasets.cpunish, read
    # from statsmodels/datasets/cpunish/cpunish.csv:
    # d <- read.csv("cpunish.csv")
    # m <- glm(EXECUTIONS ~ INCOME + PERPOVERTY + PERBLACK + VC100k96 +
    #          SOUTH + DEGREE, family = poisson, data = d)
    # y <- d$EXECUTIONS
    # aux <- ((y - fitted(m))^2 - y) / fitted(m)
    # summary(lm(aux ~ 0 + fitted(m)))$coef[1, 3]  # CT nb2
    # summary(lm(aux ~ 1))$coef[1, 3]  # CT nb1
    # p-values are 2 * pnorm(-abs(t))
    data = cpunish.load_pandas().data
    exog = add_constant(data.iloc[:, 1:])
    # rescaled for the optimizer, this does not change the fitted means
    exog["INCOME"] /= 10000
    exog["VC100k96"] /= 100
    res = Poisson(data["EXECUTIONS"], exog).fit(disp=0)
    t_disp = res.get_diagnostic().test_dispersion()

    assert_equal(t_disp.method[3:5], ["CT nb2", "CT nb1"])
    assert_equal(t_disp.alternative[3:5], ["mu (1 + a mu)", "mu (1 + a)"])
    assert_allclose(
        t_disp.statistic[3:5], [-0.2146602686046, 0.4166157166480], rtol=1e-7
    )
    assert_allclose(t_disp.pvalue[3:5], [0.8300322014860, 0.6769595116348], rtol=1e-7)
