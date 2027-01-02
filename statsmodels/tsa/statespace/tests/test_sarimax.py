"""
Tests for SARIMAX models

Author: Chad Fulton
License: Simplified-BSD
"""
from statsmodels.compat.platform import PLATFORM_WIN

from itertools import product
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_, assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest
from scipy.stats import norm

from statsmodels.datasets import elec_equip, macrodata
import statsmodels.iolib.summary
from statsmodels.iolib.summary import Summary
from statsmodels.tools import add_constant
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    EstimationWarning,
    SpecificationWarning,
    ValueWarning,
)
from statsmodels.tools.testing import warns_or_none
from statsmodels.tools.tools import Bunch
from statsmodels.tsa import arima_process
import statsmodels.tsa.arima.model as arima_model
from statsmodels.tsa.statespace import sarimax, tools

from .results import results_sarimax

current_path = Path(__file__).resolve().parent

realgdp_path = Path("results") / "results_realgdpar_stata.csv"
realgdp_results = pd.read_csv(current_path / realgdp_path)

coverage_path = Path("results") / "results_sarimax_coverage.csv"
coverage_results = pd.read_csv(current_path / coverage_path)


class TestSARIMAXStatsmodels:
    """
    Test ARIMA model using SARIMAX class against statsmodels ARIMA class

    Notes
    -----

    Standard errors are quite good for the OPG case.
    """

    @classmethod
    def setup_class(cls):
        cls.true = results_sarimax.wpi1_stationary
        endog = cls.true["data"]
        # Old results from statsmodels.arima.ARIMA taken before it was removed
        # to let test continue to run. On old statsmodels, can run
        # result_a = arima.ARIMA(endog, order=(1, 1, 1)).fit(disp=-1)
        result_a = Bunch()
        result_a.llf = -135.3513139733829
        result_a.aic = 278.7026279467658
        result_a.bic = 289.9513653682555
        result_a.hqic = 283.27183681851653
        result_a.params = np.array([0.74982449, 0.87421135, -0.41202195])
        result_a.bse = np.array([0.29207409, 0.06377779, 0.12208469])
        cls.result_a = result_a
        cls.model_b = sarimax.SARIMAX(
            endog,
            order=(1, 1, 1),
            trend="c",
            simple_differencing=True,
            hamilton_representation=True,
        )
        cls.result_b = cls.model_b.fit(disp=-1)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_loglike(self):
        assert_allclose(self.result_b.llf, self.result_a.llf)

    def test_aic(self):
        assert_allclose(self.result_b.aic, self.result_a.aic)

    def test_bic(self):
        assert_allclose(self.result_b.bic, self.result_a.bic)

    def test_hqic(self):
        assert_allclose(self.result_b.hqic, self.result_a.hqic)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_mle(self):
        # ARIMA estimates the mean of the process, whereas SARIMAX estimates
        # the intercept. Convert the mean to intercept to compare
        params_a = self.result_a.params.copy()
        params_a[0] = (1 - params_a[1]) * params_a[0]
        assert_allclose(self.result_b.params[:-1], params_a, atol=5e-5)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse(self):
        # Test the complex step approximated BSE values
        cpa = self.result_b._cov_params_approx(approx_complex_step=True)
        bse = cpa.diagonal() ** 0.5
        assert_allclose(bse[1:-1], self.result_a.bse[1:], atol=1e-5)

    def test_t_test(self):
        import statsmodels.tools._testing as smt

        # to trigger failure, un-comment the following:
        #  self.result_b._cache['pvalues'] += 1
        smt.check_ttest_tvalues(self.result_b)
        smt.check_ftest_pvalues(self.result_b)


class TestRealGDPARStata:
    """
    Includes tests of filtered states and standardized forecast errors.

    Notes
    -----
    Could also test the usual things like standard errors, etc. but those are
    well-tested elsewhere.
    """

    @classmethod
    def setup_class(cls):
        dlgdp = np.log(realgdp_results["value"]).diff()[1:].values
        cls.model = sarimax.SARIMAX(
            dlgdp, order=(12, 0, 0), trend="n", hamilton_representation=True
        )
        # Estimated by Stata
        params = [
            0.40725515,
            0.18782621,
            -0.01514009,
            -0.01027267,
            -0.03642297,
            0.11576416,
            0.02573029,
            -0.00766572,
            0.13506498,
            0.08649569,
            0.06942822,
            -0.10685783,
            0.00007999607,
        ]
        cls.results = cls.model.filter(params)

    def test_filtered_state(self):
        for i in range(12):
            assert_allclose(
                realgdp_results.iloc[1:][f"u{i + 1:d}"],
                self.results.filter_results.filtered_state[i],
                atol=1e-6,
            )

    def test_standardized_forecasts_error(self):
        assert_allclose(
            realgdp_results.iloc[1:]["rstd"],
            self.results.filter_results.standardized_forecasts_error[0],
            atol=1e-3,
        )


class SARIMAXStataTests:
    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_loglike(self):
        assert_almost_equal(self.result.llf, self.true["loglike"], 4)

    def test_aic(self):
        assert_almost_equal(self.result.aic, self.true["aic"], 3)

    def test_bic(self):
        assert_almost_equal(self.result.bic, self.true["bic"], 3)

    def test_hqic(self):
        hqic = (
            -2 * self.result.llf
            + 2
            * np.log(np.log(self.result.nobs_effective))
            * self.result.params.shape[0]
        )
        assert_almost_equal(self.result.hqic, hqic, 3)

    def test_standardized_forecasts_error(self):
        cython_sfe = self.result.standardized_forecasts_error
        self.result._standardized_forecasts_error = None
        python_sfe = self.result.standardized_forecasts_error
        assert_allclose(cython_sfe, python_sfe)


class ARIMA(SARIMAXStataTests):
    """
    ARIMA model

    Stata arima documentation, Example 1
    """

    @classmethod
    def setup_class(cls, true, *args, **kwargs):
        cls.true = true
        endog = true["data"]

        kwargs.setdefault("simple_differencing", True)
        kwargs.setdefault("hamilton_representation", True)

        cls.model = sarimax.SARIMAX(endog, *args, order=(1, 1, 1), trend="c", **kwargs)

        # Stata estimates the mean of the process, whereas SARIMAX estimates
        # the intercept of the process. Get the intercept.
        intercept = (1 - true["params_ar"][0]) * true["params_mean"][0]
        params = np.r_[
            intercept, true["params_ar"], true["params_ma"], true["params_variance"]
        ]

        cls.result = cls.model.filter(params)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_mle(self):
        result = self.model.fit(disp=-1)
        assert_allclose(result.params, self.result.params, atol=1e-3)


class TestARIMAStationary(ARIMA):
    """
    Notes
    -----

    Standard errors are very good for the OPG and complex step approximation
    cases.
    """

    @classmethod
    def setup_class(cls):
        super().setup_class(results_sarimax.wpi1_stationary)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse(self):
        # test defaults
        assert_equal(self.result.cov_type, "opg")
        assert_equal(self.result._cov_approx_complex_step, True)
        assert_equal(self.result._cov_approx_centered, False)
        # default covariance type (opg)
        assert_allclose(self.result.bse[1], self.true["se_ar_opg"], atol=1e-7)
        assert_allclose(self.result.bse[2], self.true["se_ma_opg"], atol=1e-7)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse_approx(self):
        # complex step
        bse = self.result._cov_params_approx(approx_complex_step=True).diagonal() ** 0.5
        assert_allclose(bse[1], self.true["se_ar_oim"], atol=1e-7)
        assert_allclose(bse[2], self.true["se_ma_oim"], atol=1e-7)

        # The below tests pass irregularly; they give a sense of the precision
        # available with finite differencing
        # finite difference, non-centered
        # with warnings.catch_warnings():
        #     warnings.simplefilter("ignore")
        #     bse = self.result._cov_params_approx(
        #         approx_complex_step=False).diagonal()**0.5
        #     assert_allclose(bse[1], self.true['se_ar_oim'], atol=1e-2)
        #     assert_allclose(bse[2], self.true['se_ma_oim'], atol=1e-1)

        #     # finite difference, centered
        #     cpa = self.result._cov_params_approx(
        #         approx_complex_step=False, approx_centered=True)
        #     bse = cpa.diagonal()**0.5
        #     assert_allclose(bse[1], self.true['se_ar_oim'], atol=1e-3)
        #     assert_allclose(bse[2], self.true['se_ma_oim'], atol=1e-3)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse_oim(self):
        # OIM covariance type
        oim_bse = self.result.cov_params_oim.diagonal() ** 0.5
        assert_allclose(oim_bse[1], self.true["se_ar_oim"], atol=1e-3)
        assert_allclose(oim_bse[2], self.true["se_ma_oim"], atol=1e-2)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse_robust(self):
        robust_oim_bse = self.result.cov_params_robust_oim.diagonal() ** 0.5
        cpra = self.result.cov_params_robust_approx
        robust_approx_bse = cpra.diagonal() ** 0.5
        true_robust_bse = np.r_[self.true["se_ar_robust"], self.true["se_ma_robust"]]

        assert_allclose(robust_oim_bse[1:3], true_robust_bse, atol=1e-2)
        assert_allclose(robust_approx_bse[1:3], true_robust_bse, atol=1e-3)


class TestARIMADiffuse(ARIMA):
    """
    Notes
    -----

    Standard errors are very good for the OPG and quite good for the complex
    step approximation cases.
    """

    @classmethod
    def setup_class(cls, **kwargs):
        kwargs["initialization"] = "approximate_diffuse"
        kwargs["initial_variance"] = results_sarimax.wpi1_diffuse["initial_variance"]
        super().setup_class(results_sarimax.wpi1_diffuse, **kwargs)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse(self):
        # test defaults
        assert_equal(self.result.cov_type, "opg")
        assert_equal(self.result._cov_approx_complex_step, True)
        assert_equal(self.result._cov_approx_centered, False)
        # default covariance type (opg)
        assert_allclose(self.result.bse[1], self.true["se_ar_opg"], atol=1e-7)
        assert_allclose(self.result.bse[2], self.true["se_ma_opg"], atol=1e-7)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse_approx(self):
        # complex step
        bse = self.result._cov_params_approx(approx_complex_step=True).diagonal() ** 0.5
        assert_allclose(bse[1], self.true["se_ar_oim"], atol=1e-4)
        assert_allclose(bse[2], self.true["se_ma_oim"], atol=1e-4)

        # The below tests do not pass
        # with warnings.catch_warnings():
        #     warnings.simplefilter("ignore")

        #     # finite difference, non-centered : failure
        #     bse = self.result._cov_params_approx(
        #         approx_complex_step=False).diagonal()**0.5
        #     assert_allclose(bse[1], self.true['se_ar_oim'], atol=1e-4)
        #     assert_allclose(bse[2], self.true['se_ma_oim'], atol=1e-4)

        #     # finite difference, centered : failure
        #     cpa = self.result._cov_params_approx(
        #         approx_complex_step=False, approx_centered=True)
        #     bse = cpa.diagonal()**0.5
        #     assert_allclose(bse[1], self.true['se_ar_oim'], atol=1e-4)
        #     assert_allclose(bse[2], self.true['se_ma_oim'], atol=1e-4)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse_oim(self):
        # OIM covariance type
        bse = self.result._cov_params_oim().diagonal() ** 0.5
        assert_allclose(bse[1], self.true["se_ar_oim"], atol=1e-2)
        assert_allclose(bse[2], self.true["se_ma_oim"], atol=1e-1)


class AdditiveSeasonal(SARIMAXStataTests):
    """
    ARIMA model with additive seasonal effects

    Stata arima documentation, Example 2
    """

    @classmethod
    def setup_class(cls, true, *args, **kwargs):
        cls.true = true
        endog = np.log(true["data"])

        kwargs.setdefault("simple_differencing", True)
        kwargs.setdefault("hamilton_representation", True)

        cls.model = sarimax.SARIMAX(
            endog, *args, order=(1, 1, (1, 0, 0, 1)), trend="c", **kwargs
        )

        # Stata estimates the mean of the process, whereas SARIMAX estimates
        # the intercept of the process. Get the intercept.
        intercept = (1 - true["params_ar"][0]) * true["params_mean"][0]
        params = np.r_[
            intercept, true["params_ar"], true["params_ma"], true["params_variance"]
        ]

        cls.result = cls.model.filter(params)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_mle(self):
        result = self.model.fit(disp=-1)
        assert_allclose(result.params, self.result.params, atol=1e-3)


class TestAdditiveSeasonal(AdditiveSeasonal):
    """
    Notes
    -----

    Standard errors are very good for the OPG and quite good for the complex
    step approximation cases.
    """

    @classmethod
    def setup_class(cls):
        super().setup_class(results_sarimax.wpi1_seasonal)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse(self):
        # test defaults
        assert_equal(self.result.cov_type, "opg")
        assert_equal(self.result._cov_approx_complex_step, True)
        assert_equal(self.result._cov_approx_centered, False)
        # default covariance type (opg)
        assert_allclose(self.result.bse[1], self.true["se_ar_opg"], atol=1e-6)
        assert_allclose(self.result.bse[2:4], self.true["se_ma_opg"], atol=1e-5)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse_approx(self):
        # complex step
        bse = self.result._cov_params_approx(approx_complex_step=True).diagonal() ** 0.5
        assert_allclose(bse[1], self.true["se_ar_oim"], atol=1e-4)
        assert_allclose(bse[2:4], self.true["se_ma_oim"], atol=1e-4)

        # The below tests pass irregularly; they give a sense of the precision
        # available with finite differencing
        # with warnings.catch_warnings():
        #     warnings.simplefilter("ignore")

        #     # finite difference, non-centered
        #     bse = self.result._cov_params_approx(
        #         approx_complex_step=False).diagonal()**0.5
        #     assert_allclose(bse[1], self.true['se_ar_oim'], atol=1e-2)
        #     assert_allclose(bse[2:4], self.true['se_ma_oim'], atol=1e-2)

        #     # finite difference, centered
        #     cpa = self.result._cov_params_approx(
        #         approx_complex_step=False, approx_centered=True)
        #     bse = cpa.diagonal()**0.5
        #     assert_allclose(bse[1], self.true['se_ar_oim'], atol=1e-3)
        #     assert_allclose(bse[2:4], self.true['se_ma_oim'], atol=1e-3)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse_oim(self):
        # OIM covariance type
        bse = self.result._cov_params_oim().diagonal() ** 0.5
        assert_allclose(bse[1], self.true["se_ar_oim"], atol=1e-2)
        assert_allclose(bse[2:4], self.true["se_ma_oim"], atol=1e-1)


class Airline(SARIMAXStataTests):
    """
    Multiplicative SARIMA model: "Airline" model

    Stata arima documentation, Example 3
    """

    @classmethod
    def setup_class(cls, true, *args, **kwargs):
        cls.true = true
        endog = np.log(true["data"])

        kwargs.setdefault("simple_differencing", True)
        kwargs.setdefault("hamilton_representation", True)

        cls.model = sarimax.SARIMAX(
            endog,
            *args,
            order=(0, 1, 1),
            seasonal_order=(0, 1, 1, 12),
            trend="n",
            **kwargs,
        )

        params = np.r_[
            true["params_ma"], true["params_seasonal_ma"], true["params_variance"]
        ]

        cls.result = cls.model.filter(params)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_mle(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            result = self.model.fit(disp=-1)
            assert_allclose(result.params, self.result.params, atol=1e-4)


class TestAirlineHamilton(Airline):
    """
    Notes
    -----

    Standard errors are very good for the OPG and complex step approximation
    cases.
    """

    @classmethod
    def setup_class(cls):
        super().setup_class(results_sarimax.air2_stationary)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse(self):
        # test defaults
        assert_equal(self.result.cov_type, "opg")
        assert_equal(self.result._cov_approx_complex_step, True)
        assert_equal(self.result._cov_approx_centered, False)
        # default covariance type (opg)
        assert_allclose(self.result.bse[0], self.true["se_ma_opg"], atol=1e-6)
        assert_allclose(self.result.bse[1], self.true["se_seasonal_ma_opg"], atol=1e-6)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse_approx(self):
        # complex step
        bse = self.result._cov_params_approx(approx_complex_step=True).diagonal() ** 0.5
        assert_allclose(bse[0], self.true["se_ma_oim"], atol=1e-6)
        assert_allclose(bse[1], self.true["se_seasonal_ma_oim"], atol=1e-6)

        # The below tests pass irregularly; they give a sense of the precision
        # available with finite differencing
        # with warnings.catch_warnings():
        #     warnings.simplefilter("ignore")

        #     # finite difference, non-centered
        #     bse = self.result._cov_params_approx(
        #         approx_complex_step=False).diagonal()**0.5
        #     assert_allclose(bse[0], self.true['se_ma_oim'], atol=1e-2)
        #     assert_allclose(bse[1], self.true['se_seasonal_ma_oim'],
        #                     atol=1e-2)

        #     # finite difference, centered
        #     cpa = self.result._cov_params_approx(
        #         approx_complex_step=False, approx_centered=True)
        #     bse = cpa.diagonal()**0.5
        #     assert_allclose(bse[0], self.true['se_ma_oim'], atol=1e-4)
        #     assert_allclose(bse[1], self.true['se_seasonal_ma_oim'],
        #                     atol=1e-4)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse_oim(self):
        # OIM covariance type
        oim_bse = self.result.cov_params_oim.diagonal() ** 0.5
        assert_allclose(oim_bse[0], self.true["se_ma_oim"], atol=1e-1)
        assert_allclose(oim_bse[1], self.true["se_seasonal_ma_oim"], atol=1e-1)


class TestAirlineHarvey(Airline):
    """
    Notes
    -----

    Standard errors are very good for the OPG and complex step approximation
    cases.
    """

    @classmethod
    def setup_class(cls):
        super().setup_class(
            results_sarimax.air2_stationary, hamilton_representation=False
        )

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse(self):
        # test defaults
        assert_equal(self.result.cov_type, "opg")
        assert_equal(self.result._cov_approx_complex_step, True)
        assert_equal(self.result._cov_approx_centered, False)
        # default covariance type (opg)
        assert_allclose(self.result.bse[0], self.true["se_ma_opg"], atol=1e-6)
        assert_allclose(self.result.bse[1], self.true["se_seasonal_ma_opg"], atol=1e-6)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse_approx(self):
        # complex step
        bse = self.result._cov_params_approx(approx_complex_step=True).diagonal() ** 0.5
        assert_allclose(bse[0], self.true["se_ma_oim"], atol=1e-6)
        assert_allclose(bse[1], self.true["se_seasonal_ma_oim"], atol=1e-6)

        # The below tests pass irregularly; they give a sense of the precision
        # available with finite differencing
        # with warnings.catch_warnings():
        #     warnings.simplefilter("ignore")

        #     # finite difference, non-centered
        #     bse = self.result._cov_params_approx(
        #         approx_complex_step=False).diagonal()**0.5
        #     assert_allclose(bse[0], self.true['se_ma_oim'], atol=1e-2)
        #     assert_allclose(bse[1], self.true['se_seasonal_ma_oim'],
        #                     atol=1e-2)

        #     # finite difference, centered
        #     cpa = self.result._cov_params_approx(
        #         approx_complex_step=False, approx_centered=True)
        #     bse = cpa.diagonal()**0.5
        #     assert_allclose(bse[0], self.true['se_ma_oim'], atol=1e-4)
        #     assert_allclose(bse[1], self.true['se_seasonal_ma_oim'],
        #                     atol=1e-4)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse_oim(self):
        # OIM covariance type
        oim_bse = self.result.cov_params_oim.diagonal() ** 0.5
        assert_allclose(oim_bse[0], self.true["se_ma_oim"], atol=1e-1)
        assert_allclose(oim_bse[1], self.true["se_seasonal_ma_oim"], atol=1e-1)


class TestAirlineStateDifferencing(Airline):
    """
    Notes
    -----

    Standard errors are very good for the OPG and quite good for the complex
    step approximation cases.
    """

    @classmethod
    def setup_class(cls):
        super().setup_class(
            results_sarimax.air2_stationary,
            simple_differencing=False,
            hamilton_representation=False,
        )

    def test_bic(self):
        # Due to diffuse component of the state (which technically changes the
        # BIC calculation - see Durbin and Koopman section 7.4), this is the
        # best we can do for BIC
        assert_almost_equal(self.result.bic, self.true["bic"], 0)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_mle(self):
        result = self.model.fit(method="nm", maxiter=1000, disp=0)
        assert_allclose(result.params, self.result.params, atol=1e-3)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse(self):
        # test defaults
        assert_equal(self.result.cov_type, "opg")
        assert_equal(self.result._cov_approx_complex_step, True)
        assert_equal(self.result._cov_approx_centered, False)
        # default covariance type (opg)
        assert_allclose(self.result.bse[0], self.true["se_ma_opg"], atol=1e-6)
        assert_allclose(self.result.bse[1], self.true["se_seasonal_ma_opg"], atol=1e-6)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse_approx(self):
        # complex step
        bse = self.result._cov_params_approx(approx_complex_step=True).diagonal() ** 0.5
        assert_allclose(bse[0], self.true["se_ma_oim"], atol=1e-4)
        assert_allclose(bse[1], self.true["se_seasonal_ma_oim"], atol=1e-4)

        # The below tests do not pass
        # with warnings.catch_warnings():
        #     warnings.simplefilter("ignore")

        #     # finite difference, non-centered : failure with NaNs
        #     bse = self.result._cov_params_approx(
        #         approx_complex_step=False).diagonal()**0.5
        #     assert_allclose(bse[0], self.true['se_ma_oim'], atol=1e-2)
        #     assert_allclose(bse[1], self.true['se_seasonal_ma_oim'],
        #                     atol=1e-2)

        #     # finite difference, centered : failure with NaNs
        #     cpa = self.result._cov_params_approx(
        #         approx_complex_step=False, approx_centered=True)
        #     bse = cpa.diagonal()**0.5
        #     assert_allclose(bse[0], self.true['se_ma_oim'], atol=1e-4)
        #     assert_allclose(bse[1], self.true['se_seasonal_ma_oim'],
        #                     atol=1e-4)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse_oim(self):
        # OIM covariance type
        oim_bse = self.result.cov_params_oim.diagonal() ** 0.5
        assert_allclose(oim_bse[0], self.true["se_ma_oim"], atol=1e-1)
        assert_allclose(oim_bse[1], self.true["se_seasonal_ma_oim"], atol=1e-1)


class Friedman(SARIMAXStataTests):
    """
    ARMAX model: Friedman quantity theory of money

    Stata arima documentation, Example 4
    """

    @classmethod
    def setup_class(cls, true, exog=None, *args, **kwargs):
        cls.true = true
        endog = np.r_[true["data"]["consump"]]
        if exog is None:
            exog = add_constant(true["data"]["m2"])

        kwargs.setdefault("simple_differencing", True)
        kwargs.setdefault("hamilton_representation", True)

        cls.model = sarimax.SARIMAX(endog, *args, exog=exog, order=(1, 0, 1), **kwargs)

        params = np.r_[
            true["params_exog"],
            true["params_ar"],
            true["params_ma"],
            true["params_variance"],
        ]

        cls.result = cls.model.filter(params)


class TestFriedmanMLERegression(Friedman):
    """
    Notes
    -----

    Standard errors are very good for the OPG and complex step approximation
    cases.
    """

    @classmethod
    def setup_class(cls):
        super().setup_class(results_sarimax.friedman2_mle)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_mle(self):
        # Whether the optimizer reports convergence here depends on rounding:
        # it does not on some CI runners (macOS)
        with warns_or_none(ConvergenceWarning, match="Maximum Likelihood"):
            result = self.model.fit(disp=-1)
        # Use ratio to make atol more meaningful parameter scale differs
        ratio = result.params / self.result.params
        assert_allclose(ratio, np.ones(5), atol=1e-2, rtol=1e-3)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse(self):
        # test defaults
        assert_equal(self.result.cov_type, "opg")
        assert_equal(self.result._cov_approx_complex_step, True)
        assert_equal(self.result._cov_approx_centered, False)
        # default covariance type (opg)
        assert_allclose(self.result.bse[0:2], self.true["se_exog_opg"], atol=1e-4)
        assert_allclose(self.result.bse[2], self.true["se_ar_opg"], atol=1e-6)
        assert_allclose(self.result.bse[3], self.true["se_ma_opg"], atol=1e-6)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse_approx(self):
        # complex step
        bse = self.result._cov_params_approx(approx_complex_step=True).diagonal() ** 0.5
        assert_allclose(bse[0:2], self.true["se_exog_oim"], atol=1e-4)
        assert_allclose(bse[2], self.true["se_ar_oim"], atol=1e-6)
        assert_allclose(bse[3], self.true["se_ma_oim"], atol=1e-6)

        # The below tests pass irregularly; they give a sense of the precision
        # available with finite differencing
        # with warnings.catch_warnings():
        #     warnings.simplefilter("ignore")

        #     # finite difference, non-centered
        #     bse = self.result._cov_params_approx(
        #         approx_complex_step=False).diagonal()**0.5
        #     assert_allclose(bse[0], self.true['se_exog_oim'][0], rtol=1)
        #     assert_allclose(bse[1], self.true['se_exog_oim'][1], atol=1e-2)
        #     assert_allclose(bse[2], self.true['se_ar_oim'], atol=1e-2)
        #     assert_allclose(bse[3], self.true['se_ma_oim'], atol=1e-2)

        #     # finite difference, centered
        #     cpa = self.result._cov_params_approx(
        #         approx_complex_step=False, approx_centered=True)
        #     bse = cpa.diagonal()**0.5
        #     assert_allclose(bse[0], self.true['se_exog_oim'][0], rtol=1)
        #     assert_allclose(bse[1], self.true['se_exog_oim'][1], atol=1e-2)
        #     assert_allclose(bse[2], self.true['se_ar_oim'], atol=1e-2)
        #     assert_allclose(bse[3], self.true['se_ma_oim'], atol=1e-2)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse_oim(self):
        # OIM covariance type
        bse = self.result.cov_params_oim.diagonal() ** 0.5
        assert_allclose(bse[0], self.true["se_exog_oim"][0], rtol=1)
        assert_allclose(bse[1], self.true["se_exog_oim"][1], atol=1e-2)
        assert_allclose(bse[2], self.true["se_ar_oim"], atol=1e-2)
        assert_allclose(bse[3], self.true["se_ma_oim"], atol=1e-2)


class TestFriedmanStateRegression(Friedman):
    """
    Notes
    -----

    MLE is not very close and standard errors are not very close for any set of
    parameters.

    This is likely because we're comparing against the model where the
    regression coefficients are also estimated by MLE. So this test should be
    considered just a very basic "sanity" test.
    """

    @classmethod
    def setup_class(cls):
        # Remove the regression coefficients from the parameters, since they
        # will be estimated as part of the state vector
        true = dict(results_sarimax.friedman2_mle)
        exog = add_constant(true["data"]["m2"]) / 10.0

        true["mle_params_exog"] = true["params_exog"][:]
        true["mle_se_exog"] = true["se_exog_opg"][:]

        true["params_exog"] = []
        true["se_exog"] = []

        super().setup_class(true, exog=exog, mle_regression=False)

        cls.true_params = np.r_[
            true["params_exog"],
            true["params_ar"],
            true["params_ma"],
            true["params_variance"],
        ]

        cls.result = cls.model.filter(cls.true_params)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_mle(self):
        # The default fit stops about 0.2 short of the maximum, which
        # MLEModel.fit reports if the optimizer reports convergence. As for
        # TestFriedmanMLERegression, that can depend on rounding.
        with warns_or_none(ConvergenceWarning):
            result = self.model.fit(disp=-1)
        assert_allclose(result.params, self.result.params, atol=1e-1, rtol=2e-1)

    def test_regression_parameters(self):
        # The regression effects are integrated into the state vector as
        # the last two states (thus the index [-2:]). The filtered
        # estimates of the state vector produced by the Kalman filter and
        # stored in `filtered_state` for these state elements give the
        # recursive least squares estimates of the regression coefficients
        # at each time period. To get the estimates conditional on the
        # entire dataset, use the filtered states from the last time
        # period (thus the index [-1]).
        assert_almost_equal(
            self.result.filter_results.filtered_state[-2:, -1] / 10.0,
            self.true["mle_params_exog"],
            1,
        )

    # Loglikelihood (and so aic, bic) is slightly different when states are
    # integrated into the state vector
    def test_loglike(self):
        pass

    def test_aic(self):
        pass

    def test_bic(self):
        pass

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse(self):
        # test defaults
        assert_equal(self.result.cov_type, "opg")
        assert_equal(self.result._cov_approx_complex_step, True)
        assert_equal(self.result._cov_approx_centered, False)
        # default covariance type (opg)
        assert_allclose(self.result.bse[0], self.true["se_ar_opg"], atol=1e-2)
        assert_allclose(self.result.bse[1], self.true["se_ma_opg"], atol=1e-2)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse_approx(self):
        # complex step
        bse = self.result._cov_params_approx(approx_complex_step=True).diagonal() ** 0.5
        assert_allclose(bse[0], self.true["se_ar_oim"], atol=1e-1)
        assert_allclose(bse[1], self.true["se_ma_oim"], atol=1e-1)

        # The below tests do not pass
        # with warnings.catch_warnings():
        #     warnings.simplefilter("ignore")

        #     # finite difference, non-centered :
        #     #  failure (catastrophic cancellation)
        #     bse = self.result._cov_params_approx(
        #         approx_complex_step=False).diagonal()**0.5
        #     assert_allclose(bse[0], self.true['se_ar_oim'], atol=1e-3)
        #     assert_allclose(bse[1], self.true['se_ma_oim'], atol=1e-2)

        #     # finite difference, centered : failure (nan)
        #     cpa = self.result._cov_params_approx(
        #         approx_complex_step=False, approx_centered=True)
        #     bse = cpa.diagonal()**0.5
        #     assert_allclose(bse[0], self.true['se_ar_oim'], atol=1e-3)
        #     assert_allclose(bse[1], self.true['se_ma_oim'], atol=1e-3)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_bse_oim(self):
        # OIM covariance type
        bse = self.result._cov_params_oim().diagonal() ** 0.5
        assert_allclose(bse[0], self.true["se_ar_oim"], atol=1e-1)
        assert_allclose(bse[1], self.true["se_ma_oim"], atol=1e-1)


class TestFriedmanPredict(Friedman):
    """
    ARMAX model: Friedman quantity theory of money, prediction

    Stata arima postestimation documentation, Example 1 - Dynamic forecasts

    This follows the given Stata example, although it is not truly forecasting
    because it compares using the actual data (which is available in the
    example but just not used in the parameter MLE estimation) against dynamic
    prediction of that data. Here `test_predict` matches the first case, and
    `test_dynamic_predict` matches the second.
    """

    @classmethod
    def setup_class(cls):
        super().setup_class(results_sarimax.friedman2_predict)

    # loglike, aic, bic are not the point of this test (they could pass, but we
    # would have to modify the data so that they were calculated to
    # exclude the last 15 observations)
    def test_loglike(self):
        pass

    def test_aic(self):
        pass

    def test_bic(self):
        pass

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_predict(self):
        assert_almost_equal(self.result.predict(), self.true["predict"], 3)

    def test_dynamic_predict(self):
        dynamic = len(self.true["data"]["consump"]) - 15 - 1
        assert_almost_equal(
            self.result.predict(dynamic=dynamic), self.true["dynamic_predict"], 3
        )


class TestFriedmanForecast(Friedman):
    """
    ARMAX model: Friedman quantity theory of money, forecasts

    Variation on:
    Stata arima postestimation documentation, Example 1 - Dynamic forecasts

    This is a variation of the Stata example, in which the endogenous data is
    actually made to be missing so that the predict command must forecast.

    As another unit test, we also compare against the case in State when
    predict is used against missing data (so forecasting) with the dynamic
    option also included. Note, however, that forecasting in State space models
    amounts to running the Kalman filter against missing datapoints, so it is
    not clear whether "dynamic" forecasting (where instead of missing
    datapoints for lags, we plug in previous forecasted endog values) is
    meaningful.
    """

    @classmethod
    def setup_class(cls):
        true = dict(results_sarimax.friedman2_predict)

        true["forecast_data"] = {
            "consump": true["data"]["consump"][-15:],
            "m2": true["data"]["m2"][-15:],
        }
        true["data"] = {
            "consump": true["data"]["consump"][:-15],
            "m2": true["data"]["m2"][:-15],
        }

        super().setup_class(true)

        cls.result = cls.model.filter(cls.result.params)

    # loglike, aic, bic are not the point of this test (they could pass, but we
    # would have to modify the data so that they were calculated to
    # exclude the last 15 observations)
    def test_loglike(self):
        pass

    def test_aic(self):
        pass

    def test_bic(self):
        pass

    def test_forecast(self):
        end = len(self.true["data"]["consump"]) + 15 - 1
        exog = add_constant(self.true["forecast_data"]["m2"])
        assert_almost_equal(
            self.result.predict(end=end, exog=exog), self.true["forecast"], 3
        )

    def test_dynamic_forecast(self):
        end = len(self.true["data"]["consump"]) + 15 - 1
        dynamic = len(self.true["data"]["consump"]) - 1
        exog = add_constant(self.true["forecast_data"]["m2"])
        assert_almost_equal(
            self.result.predict(end=end, dynamic=dynamic, exog=exog),
            self.true["dynamic_forecast"],
            3,
        )


class SARIMAXCoverageTest:
    @classmethod
    def setup_class(cls, i, decimal=4, endog=None, *args, **kwargs):
        # Dataset
        if endog is None:
            endog = results_sarimax.wpi1_data

        # Loglikelihood, parameters
        cls.true_loglike = coverage_results.loc[i]["llf"]
        cls.true_params = np.array(
            [float(x) for x in coverage_results.loc[i]["parameters"].split(",")]
        )
        # Stata reports the standard deviation; make it the variance
        cls.true_params[-1] = cls.true_params[-1] ** 2

        # Test parameters
        cls.decimal = decimal

        # Compare using the Hamilton representation and simple differencing
        kwargs.setdefault("simple_differencing", True)
        kwargs.setdefault("hamilton_representation", True)

        cls.model = sarimax.SARIMAX(endog, *args, **kwargs)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_loglike(self):
        self.result = self.model.filter(self.true_params)

        assert_allclose(
            self.result.llf, self.true_loglike, atol=0.7 * 10 ** (-self.decimal)
        )

    def test_start_params(self):
        # just a quick test that start_params is not throwing an exception
        # (other than related to invertibility)
        stat = self.model.enforce_stationarity
        inv = self.model.enforce_invertibility
        self.model.enforce_stationarity = False
        self.model.enforce_invertibility = False
        assert isinstance(self.model.start_params, np.ndarray)
        self.model.enforce_stationarity = stat
        self.model.enforce_invertibility = inv

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_transform_untransform(self):
        model = self.model
        stat, inv = model.enforce_stationarity, model.enforce_invertibility
        true_constrained = self.true_params

        # Sometimes the parameters given by Stata are not stationary and / or
        # invertible, so we need to skip those transformations for those
        # parameter sets
        model.update(self.true_params)

        par = model.polynomial_ar
        psar = model.polynomial_seasonal_ar
        contracted_psar = psar[psar.nonzero()]
        model.enforce_stationarity = (
            model.k_ar == 0 or tools.is_invertible(np.r_[1, -par[1:]])
        ) and (
            len(contracted_psar) <= 1
            or tools.is_invertible(np.r_[1, -contracted_psar[1:]])
        )

        pma = model.polynomial_ma
        psma = model.polynomial_seasonal_ma
        contracted_psma = psma[psma.nonzero()]
        model.enforce_invertibility = (
            model.k_ma == 0 or tools.is_invertible(np.r_[1, pma[1:]])
        ) and (
            len(contracted_psma) <= 1
            or tools.is_invertible(np.r_[1, contracted_psma[1:]])
        )

        unconstrained = model.untransform_params(true_constrained)
        constrained = model.transform_params(unconstrained)

        assert_almost_equal(constrained, true_constrained, 4)
        model.enforce_stationarity = stat
        model.enforce_invertibility = inv

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_results(self):
        self.result = self.model.filter(self.true_params)

        # Just make sure that no exceptions are thrown during summary
        self.result.summary()

        # Make sure no expections are thrown calculating any of the
        # covariance matrix types
        assert isinstance(self.result.cov_params_default, np.ndarray)
        assert isinstance(self.result.cov_params_approx, np.ndarray)
        assert isinstance(self.result.cov_params_oim, np.ndarray)
        assert isinstance(self.result.cov_params_opg, np.ndarray)
        assert isinstance(self.result.cov_params_robust_oim, np.ndarray)
        assert isinstance(self.result.cov_params_robust_approx, np.ndarray)

    @pytest.mark.matplotlib
    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_plot_diagnostics(self, close_figures):
        # Make sure that no exceptions are thrown during plot_diagnostics
        self.result = self.model.filter(self.true_params)
        self.result.plot_diagnostics()

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_predict(self):
        result = self.model.filter(self.true_params)
        # Test predict does not throw exceptions, and produces the right shaped
        # output
        predict = result.predict()
        assert_equal(predict.shape, (self.model.nobs,))

        predict = result.predict(start=10, end=20)
        assert_equal(predict.shape, (11,))

        predict = result.predict(start=10, end=20, dynamic=10)
        assert_equal(predict.shape, (11,))

        # Test forecasts
        if self.model.k_exog == 0:
            predict = result.predict(
                start=self.model.nobs, end=self.model.nobs + 10, dynamic=-10
            )
            assert_equal(predict.shape, (11,))

            predict = result.predict(
                start=self.model.nobs, end=self.model.nobs + 10, dynamic=-10
            )

            forecast = result.forecast()
            assert_equal(forecast.shape, (1,))

            forecast = result.forecast(10)
            assert_equal(forecast.shape, (10,))
        else:
            k_exog = self.model.k_exog
            exog = np.r_[[0] * k_exog * 11].reshape(11, k_exog)

            predict = result.predict(
                start=self.model.nobs, end=self.model.nobs + 10, dynamic=-10, exog=exog
            )
            assert_equal(predict.shape, (11,))

            predict = result.predict(
                start=self.model.nobs, end=self.model.nobs + 10, dynamic=-10, exog=exog
            )

            exog = np.r_[[0] * k_exog].reshape(1, k_exog)
            forecast = result.forecast(exog=exog)
            assert_equal(forecast.shape, (1,))

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_init_keys_replicate(self):
        mod1 = self.model

        kwargs = self.model._get_init_kwds()
        endog = mod1.data.orig_endog
        exog = mod1.data.orig_exog

        model2 = sarimax.SARIMAX(endog, exog, **kwargs)
        kwargs2 = model2._get_init_kwds()
        assert sorted(kwargs.items()) == sorted(kwargs2.items())
        model3 = sarimax.SARIMAX(endog, exog, **kwargs)
        res2 = model2.filter(self.true_params)
        res3 = model3.filter(self.true_params)
        rtol = 1e-6 if PLATFORM_WIN else 1e-13
        assert_allclose(res2.llf, res3.llf, rtol=rtol)


class Test_ar(SARIMAXCoverageTest):
    # // AR: (p, 0, 0) x (0, 0, 0, 0)
    # arima wpi, arima(3, 0, 0) noconstant vce(oim)
    # save_results 1
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 0, 0)
        super().setup_class(0, *args, **kwargs)


class Test_ar_as_polynomial(SARIMAXCoverageTest):
    # // AR: (p, 0, 0) x (0, 0, 0, 0)
    # arima wpi, arima(3, 0, 0) noconstant vce(oim)
    # save_results 1
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = ([1, 1, 1], 0, 0)
        super().setup_class(0, *args, **kwargs)


class Test_ar_trend_c(SARIMAXCoverageTest):
    # // 'c'
    # arima wpi c, arima(3, 0, 0) noconstant vce(oim)
    # save_results 2
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 0, 0)
        kwargs["trend"] = "c"
        super().setup_class(1, *args, **kwargs)

        # Modify true params to convert from mean to intercept form
        tps = cls.true_params
        cls.true_params[0] = (1 - tps[1:4].sum()) * tps[0]


class Test_ar_trend_ct(SARIMAXCoverageTest):
    # // 'ct'
    # arima wpi c t, arima(3, 0, 0) noconstant vce(oim)
    # save_results 3
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 0, 0)
        kwargs["trend"] = "ct"
        super().setup_class(2, *args, **kwargs)

        # Modify true params to convert from mean to intercept form
        tps = cls.true_params
        cls.true_params[:2] = (1 - tps[2:5].sum()) * tps[:2]


class Test_ar_trend_polynomial(SARIMAXCoverageTest):
    # // polynomial [1, 0, 0, 1]
    # arima wpi c t3, arima(3, 0, 0) noconstant vce(oim)
    # save_results 4
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 0, 0)
        kwargs["trend"] = [1, 0, 0, 1]
        super().setup_class(3, *args, **kwargs)

        # Modify true params to convert from mean to intercept form
        tps = cls.true_params
        cls.true_params[:2] = (1 - tps[2:5].sum()) * tps[:2]


class Test_ar_diff(SARIMAXCoverageTest):
    # // AR and I(d): (p, d, 0) x (0, 0, 0, 0)
    # arima wpi, arima(3, 2, 0) noconstant vce(oim)
    # save_results 5
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 2, 0)
        super().setup_class(4, *args, **kwargs)


class Test_ar_seasonal_diff(SARIMAXCoverageTest):
    # // AR and I(D): (p, 0, 0) x (0, D, 0, s)
    # arima wpi, arima(3, 0, 0) sarima(0, 2, 0, 4) noconstant vce(oim)
    # save_results 6
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 0, 0)
        kwargs["seasonal_order"] = (0, 2, 0, 4)
        super().setup_class(5, *args, **kwargs)


class Test_ar_diffuse(SARIMAXCoverageTest):
    # // AR and diffuse initialization
    # arima wpi, arima(3, 0, 0) noconstant vce(oim) diffuse
    # save_results 7
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 0, 0)
        kwargs["initialization"] = "approximate_diffuse"
        kwargs["initial_variance"] = 1e9
        super().setup_class(6, *args, **kwargs)


class Test_ar_no_enforce(SARIMAXCoverageTest):
    # // AR: (p, 0, 0) x (0, 0, 0, 0)
    # arima wpi, arima(3, 0, 0) noconstant vce(oim)
    # save_results 1
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 0, 0)
        kwargs["enforce_stationarity"] = False
        kwargs["enforce_invertibility"] = False
        kwargs["initial_variance"] = 1e9
        kwargs["loglikelihood_burn"] = 0
        super().setup_class(6, *args, **kwargs)
        # Reset loglikelihood burn, which gets automatically set to the number
        # of states if enforce_stationarity = False
        cls.model.ssm.loglikelihood_burn = 0

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_init_keys_replicate(self):
        mod1 = self.model

        kwargs = self.model._get_init_kwds()
        endog = mod1.data.orig_endog
        exog = mod1.data.orig_exog

        model2 = sarimax.SARIMAX(endog, exog, **kwargs)
        # Fixes needed for edge case model
        model2.ssm.initialization = mod1.ssm.initialization

        res1 = self.model.filter(self.true_params)
        res2 = model2.filter(self.true_params)
        rtol = 1e-6 if PLATFORM_WIN else 1e-13
        assert_allclose(res2.llf, res1.llf, rtol=rtol)


class Test_ar_exogenous(SARIMAXCoverageTest):
    # // ARX
    # arima wpi x, arima(3, 0, 0) noconstant vce(oim)
    # save_results 8
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 0, 0)
        endog = results_sarimax.wpi1_data
        kwargs["exog"] = (endog - np.floor(endog)) ** 2
        super().setup_class(7, *args, **kwargs)


class Test_ar_exogenous_in_state(SARIMAXCoverageTest):
    # // ARX
    # arima wpi x, arima(3, 0, 0) noconstant vce(oim)
    # save_results 8
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 0, 0)
        endog = results_sarimax.wpi1_data
        kwargs["exog"] = (endog - np.floor(endog)) ** 2
        kwargs["mle_regression"] = False
        super().setup_class(7, *args, **kwargs)
        cls.true_regression_coefficient = cls.true_params[0]
        cls.true_params = cls.true_params[1:]

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_loglike(self):
        # Regression in the state vector gives a different loglikelihood, so
        # just check that it's approximately the same
        self.result = self.model.filter(self.true_params)

        assert_allclose(self.result.llf, self.true_loglike, atol=2)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_regression_coefficient(self):
        # Test that the regression coefficient (estimated as the last filtered
        # state estimate for the regression state) is the same as the Stata
        # MLE state
        self.result = self.model.filter(self.true_params)

        assert_allclose(
            self.result.filter_results.filtered_state[3][-1],
            self.true_regression_coefficient,
            self.decimal,
        )


class Test_ma(SARIMAXCoverageTest):
    # // MA: (0, 0, q) x (0, 0, 0, 0)
    # arima wpi, arima(0, 0, 3) noconstant vce(oim)
    # save_results 9
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 3)
        super().setup_class(8, *args, **kwargs)


class Test_ma_as_polynomial(SARIMAXCoverageTest):
    # // MA: (0, 0, q) x (0, 0, 0, 0)
    # arima wpi, arima(0, 0, 3) noconstant vce(oim)
    # save_results 9
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, [1, 1, 1])
        super().setup_class(8, *args, **kwargs)


class Test_ma_trend_c(SARIMAXCoverageTest):
    # // 'c'
    # arima wpi c, arima(0, 0, 3) noconstant vce(oim)
    # save_results 10
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 3)
        kwargs["trend"] = "c"
        super().setup_class(9, *args, **kwargs)


class Test_ma_trend_ct(SARIMAXCoverageTest):
    # // 'ct'
    # arima wpi c t, arima(0, 0, 3) noconstant vce(oim)
    # save_results 11
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 3)
        kwargs["trend"] = "ct"
        super().setup_class(10, *args, **kwargs)


class Test_ma_trend_polynomial(SARIMAXCoverageTest):
    # // polynomial [1, 0, 0, 1]
    # arima wpi c t3, arima(0, 0, 3) noconstant vce(oim)
    # save_results 12
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 3)
        kwargs["trend"] = [1, 0, 0, 1]
        super().setup_class(11, *args, **kwargs)


class Test_ma_diff(SARIMAXCoverageTest):
    # // MA and I(d): (0, d, q) x (0, 0, 0, 0)
    # arima wpi, arima(0, 2, 3) noconstant vce(oim)
    # save_results 13
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 2, 3)
        super().setup_class(12, *args, **kwargs)


class Test_ma_seasonal_diff(SARIMAXCoverageTest):
    # // MA and I(D): (p, 0, 0) x (0, D, 0, s)
    # arima wpi, arima(0, 0, 3) sarima(0, 2, 0, 4) noconstant vce(oim)
    # save_results 14
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 3)
        kwargs["seasonal_order"] = (0, 2, 0, 4)
        super().setup_class(13, *args, **kwargs)


class Test_ma_diffuse(SARIMAXCoverageTest):
    # // MA and diffuse initialization
    # arima wpi, arima(0, 0, 3) noconstant vce(oim) diffuse
    # save_results 15
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 3)
        kwargs["initialization"] = "approximate_diffuse"
        kwargs["initial_variance"] = 1e9
        super().setup_class(14, *args, **kwargs)


class Test_ma_exogenous(SARIMAXCoverageTest):
    # // MAX
    # arima wpi x, arima(0, 0, 3) noconstant vce(oim)
    # save_results 16
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 3)
        endog = results_sarimax.wpi1_data
        kwargs["exog"] = (endog - np.floor(endog)) ** 2
        super().setup_class(15, *args, **kwargs)


class Test_arma(SARIMAXCoverageTest):
    # // ARMA: (p, 0, q) x (0, 0, 0, 0)
    # arima wpi, arima(3, 0, 3) noconstant vce(oim)
    # save_results 17
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 0, 3)
        super().setup_class(16, *args, **kwargs)


class Test_arma_trend_c(SARIMAXCoverageTest):
    # // 'c'
    # arima wpi c, arima(3, 0, 2) noconstant vce(oim)
    # save_results 18
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 0, 2)
        kwargs["trend"] = "c"
        super().setup_class(17, *args, **kwargs)

        # Modify true params to convert from mean to intercept form
        tps = cls.true_params
        cls.true_params[:1] = (1 - tps[1:4].sum()) * tps[:1]


class Test_arma_trend_ct(SARIMAXCoverageTest):
    # // 'ct'
    # arima wpi c t, arima(3, 0, 2) noconstant vce(oim)
    # save_results 19
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 0, 2)
        kwargs["trend"] = "ct"
        super().setup_class(18, *args, **kwargs)

        # Modify true params to convert from mean to intercept form
        tps = cls.true_params
        cls.true_params[:2] = (1 - tps[2:5].sum()) * tps[:2]


class Test_arma_trend_polynomial(SARIMAXCoverageTest):
    # // polynomial [1, 0, 0, 1]
    # arima wpi c t3, arima(3, 0, 2) noconstant vce(oim)
    # save_results 20
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 0, 2)
        kwargs["trend"] = [1, 0, 0, 1]
        super().setup_class(19, *args, **kwargs)

        # Modify true params to convert from mean to intercept form
        tps = cls.true_params
        cls.true_params[:2] = (1 - tps[2:5].sum()) * tps[:2]


class Test_arma_diff(SARIMAXCoverageTest):
    # // ARMA and I(d): (p, d, q) x (0, 0, 0, 0)
    # arima wpi, arima(3, 2, 2) noconstant vce(oim)
    # save_results 21
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 2, 2)
        super().setup_class(20, *args, **kwargs)


class Test_arma_seasonal_diff(SARIMAXCoverageTest):
    # // ARMA and I(D): (p, 0, q) x (0, D, 0, s)
    # arima wpi, arima(3, 0, 2) sarima(0, 2, 0, 4) noconstant vce(oim)
    # save_results 22
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 0, 2)
        kwargs["seasonal_order"] = (0, 2, 0, 4)
        super().setup_class(21, *args, **kwargs)


class Test_arma_diff_seasonal_diff(SARIMAXCoverageTest):
    # // ARMA and I(d) and I(D): (p, d, q) x (0, D, 0, s)
    # arima wpi, arima(3, 2, 2) sarima(0, 2, 0, 4) noconstant vce(oim)
    # save_results 23
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 2, 2)
        kwargs["seasonal_order"] = (0, 2, 0, 4)
        super().setup_class(22, *args, **kwargs)


class Test_arma_diffuse(SARIMAXCoverageTest):
    # // ARMA and diffuse initialization
    # arima wpi, arima(3, 0, 2) noconstant vce(oim) diffuse
    # save_results 24
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 0, 2)
        kwargs["initialization"] = "approximate_diffuse"
        kwargs["initial_variance"] = 1e9
        super().setup_class(23, *args, **kwargs)


class Test_arma_exogenous(SARIMAXCoverageTest):
    # // ARMAX
    # arima wpi x, arima(3, 0, 2) noconstant vce(oim)
    # save_results 25
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 0, 2)
        endog = results_sarimax.wpi1_data
        kwargs["exog"] = (endog - np.floor(endog)) ** 2
        super().setup_class(24, *args, **kwargs)


class Test_seasonal_ar(SARIMAXCoverageTest):
    # // SAR: (0, 0, 0) x (P, 0, 0, s)
    # arima wpi, sarima(3, 0, 0, 4) noconstant vce(oim)
    # save_results 26
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (3, 0, 0, 4)
        super().setup_class(25, *args, **kwargs)


class Test_seasonal_ar_as_polynomial(SARIMAXCoverageTest):
    # // SAR: (0, 0, 0) x (P, 0, 0, s)
    # arima wpi, sarima(3, 0, 0, 4) noconstant vce(oim)
    # save_results 26
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = ([1, 1, 1], 0, 0, 4)
        super().setup_class(25, *args, **kwargs)


class Test_seasonal_ar_trend_c(SARIMAXCoverageTest):
    # // 'c'
    # arima wpi c, sarima(3, 0, 0, 4) noconstant vce(oim)
    # save_results 27
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (3, 0, 0, 4)
        kwargs["trend"] = "c"
        super().setup_class(26, *args, **kwargs)

        # Modify true params to convert from mean to intercept form
        tps = cls.true_params
        cls.true_params[:1] = (1 - tps[1:4].sum()) * tps[:1]


class Test_seasonal_ar_trend_ct(SARIMAXCoverageTest):
    # // 'ct'
    # arima wpi c t, sarima(3, 0, 0, 4) noconstant vce(oim)
    # save_results 28
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (3, 0, 0, 4)
        kwargs["trend"] = "ct"
        super().setup_class(27, *args, **kwargs)
        # Modify true params to convert from mean to intercept form
        tps = cls.true_params
        cls.true_params[:2] = (1 - tps[2:5].sum()) * tps[:2]


class Test_seasonal_ar_trend_polynomial(SARIMAXCoverageTest):
    # // polynomial [1, 0, 0, 1]
    # arima wpi c t3, sarima(3, 0, 0, 4) noconstant vce(oim)
    # save_results 29
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (3, 0, 0, 4)
        kwargs["trend"] = [1, 0, 0, 1]
        super().setup_class(28, *args, **kwargs)

        # Modify true params to convert from mean to intercept form
        tps = cls.true_params
        cls.true_params[:2] = (1 - tps[2:5].sum()) * tps[:2]


class Test_seasonal_ar_diff(SARIMAXCoverageTest):
    # // SAR and I(d): (0, d, 0) x (P, 0, 0, s)
    # arima wpi, arima(0, 2, 0) sarima(3, 0, 0, 4) noconstant vce(oim)
    # save_results 30
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 2, 0)
        kwargs["seasonal_order"] = (3, 0, 0, 4)
        super().setup_class(29, *args, **kwargs)


class Test_seasonal_ar_seasonal_diff(SARIMAXCoverageTest):
    # // SAR and I(D): (0, 0, 0) x (P, D, 0, s)
    # arima wpi, sarima(3, 2, 0, 4) noconstant vce(oim)
    # save_results 31
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (3, 2, 0, 4)
        super().setup_class(30, *args, **kwargs)


class Test_seasonal_ar_diffuse(SARIMAXCoverageTest):
    # // SAR and diffuse initialization
    # arima wpi, sarima(3, 0, 0, 4) noconstant vce(oim) diffuse
    # save_results 32
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (3, 0, 0, 4)
        kwargs["initialization"] = "approximate_diffuse"
        kwargs["initial_variance"] = 1e9
        super().setup_class(31, *args, **kwargs)


class Test_seasonal_ar_exogenous(SARIMAXCoverageTest):
    # // SARX
    # arima wpi x, sarima(3, 0, 0, 4) noconstant vce(oim)
    # save_results 33
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (3, 0, 0, 4)
        endog = results_sarimax.wpi1_data
        kwargs["exog"] = (endog - np.floor(endog)) ** 2
        super().setup_class(32, *args, **kwargs)


class Test_seasonal_ma(SARIMAXCoverageTest):
    # // SMA
    # arima wpi, sarima(0, 0, 3, 4) noconstant vce(oim)
    # save_results 34
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (0, 0, 3, 4)
        super().setup_class(33, *args, **kwargs)


class Test_seasonal_ma_as_polynomial(SARIMAXCoverageTest):
    # // SMA
    # arima wpi, sarima(0, 0, 3, 4) noconstant vce(oim)
    # save_results 34
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (0, 0, [1, 1, 1], 4)
        super().setup_class(33, *args, **kwargs)


class Test_seasonal_ma_trend_c(SARIMAXCoverageTest):
    # // 'c'
    # arima wpi c, sarima(0, 0, 3, 4) noconstant vce(oim)
    # save_results 35
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (0, 0, 3, 4)
        kwargs["trend"] = "c"
        kwargs["decimal"] = 3
        super().setup_class(34, *args, **kwargs)


class Test_seasonal_ma_trend_ct(SARIMAXCoverageTest):
    # // 'ct'
    # arima wpi c t, sarima(0, 0, 3, 4) noconstant vce(oim)
    # save_results 36
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (0, 0, 3, 4)
        kwargs["trend"] = "ct"
        super().setup_class(35, *args, **kwargs)


class Test_seasonal_ma_trend_polynomial(SARIMAXCoverageTest):
    # // polynomial [1, 0, 0, 1]
    # arima wpi c t3, sarima(0, 0, 3, 4) noconstant vce(oim)
    # save_results 37
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (0, 0, 3, 4)
        kwargs["trend"] = [1, 0, 0, 1]
        kwargs["decimal"] = 3
        super().setup_class(36, *args, **kwargs)


class Test_seasonal_ma_diff(SARIMAXCoverageTest):
    # // SMA and I(d): (0, d, 0) x (0, 0, Q, s)
    # arima wpi, arima(0, 2, 0) sarima(0, 0, 3, 4) noconstant vce(oim)
    # save_results 38
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 2, 0)
        kwargs["seasonal_order"] = (0, 0, 3, 4)
        super().setup_class(37, *args, **kwargs)


class Test_seasonal_ma_seasonal_diff(SARIMAXCoverageTest):
    # // SMA and I(D): (0, 0, 0) x (0, D, Q, s)
    # arima wpi, sarima(0, 2, 3, 4) noconstant vce(oim)
    # save_results 39
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (0, 2, 3, 4)
        super().setup_class(38, *args, **kwargs)


class Test_seasonal_ma_diffuse(SARIMAXCoverageTest):
    # // SMA and diffuse initialization
    # arima wpi, sarima(0, 0, 3, 4) noconstant vce(oim) diffuse
    # save_results 40
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (0, 0, 3, 4)
        kwargs["initialization"] = "approximate_diffuse"
        kwargs["initial_variance"] = 1e9
        super().setup_class(39, *args, **kwargs)


class Test_seasonal_ma_exogenous(SARIMAXCoverageTest):
    # // SMAX
    # arima wpi x, sarima(0, 0, 3, 4) noconstant vce(oim)
    # save_results 41
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (0, 0, 3, 4)
        endog = results_sarimax.wpi1_data
        kwargs["exog"] = (endog - np.floor(endog)) ** 2
        super().setup_class(40, *args, **kwargs)


class Test_seasonal_arma(SARIMAXCoverageTest):
    # // SARMA: (0, 0, 0) x (P, 0, Q, s)
    # arima wpi, sarima(3, 0, 2, 4) noconstant vce(oim)
    # save_results 42
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (3, 0, 2, 4)
        super().setup_class(41, *args, **kwargs)


class Test_seasonal_arma_trend_c(SARIMAXCoverageTest):
    # // 'c'
    # arima wpi c, sarima(3, 0, 2, 4) noconstant vce(oim)
    # save_results 43
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (3, 0, 2, 4)
        kwargs["trend"] = "c"
        super().setup_class(42, *args, **kwargs)

        # Modify true params to convert from mean to intercept form
        tps = cls.true_params
        cls.true_params[:1] = (1 - tps[1:4].sum()) * tps[:1]


class Test_seasonal_arma_trend_ct(SARIMAXCoverageTest):
    # // 'ct'
    # arima wpi c t, sarima(3, 0, 2, 4) noconstant vce(oim)
    # save_results 44
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (3, 0, 2, 4)
        kwargs["trend"] = "ct"
        super().setup_class(43, *args, **kwargs)

        # Modify true params to convert from mean to intercept form
        tps = cls.true_params
        cls.true_params[:2] = (1 - tps[2:5].sum()) * tps[:2]


class Test_seasonal_arma_trend_polynomial(SARIMAXCoverageTest):
    # // polynomial [1, 0, 0, 1]
    # arima wpi c t3, sarima(3, 0, 2, 4) noconstant vce(oim)
    # save_results 45
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (3, 0, 2, 4)
        kwargs["trend"] = [1, 0, 0, 1]
        kwargs["decimal"] = 3
        super().setup_class(44, *args, **kwargs)

        # Modify true params to convert from mean to intercept form
        tps = cls.true_params
        cls.true_params[:2] = (1 - tps[2:5].sum()) * tps[:2]

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_results(self):
        self.result = self.model.filter(self.true_params)

        # Just make sure that no exceptions are thrown during summary
        self.result.summary()

        # Make sure no expections are thrown calculating any of the
        # covariance matrix types
        assert isinstance(self.result.cov_params_default, np.ndarray)
        # Known failure due to the complex step inducing non-stationary
        # parameters, causing a failure in the solve_discrete_lyapunov call
        # self.result.cov_params_approx
        assert isinstance(self.result.cov_params_oim, np.ndarray)
        assert isinstance(self.result.cov_params_opg, np.ndarray)


class Test_seasonal_arma_diff(SARIMAXCoverageTest):
    # // SARMA and I(d): (0, d, 0) x (P, 0, Q, s)
    # arima wpi, arima(0, 2, 0) sarima(3, 0, 2, 4) noconstant vce(oim)
    # save_results 46
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 2, 0)
        kwargs["seasonal_order"] = (3, 0, 2, 4)
        super().setup_class(45, *args, **kwargs)


class Test_seasonal_arma_seasonal_diff(SARIMAXCoverageTest):
    # // SARMA and I(D): (0, 0, 0) x (P, D, Q, s)
    # arima wpi, sarima(3, 2, 2, 4) noconstant vce(oim)
    # save_results 47
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (3, 2, 2, 4)
        super().setup_class(46, *args, **kwargs)


class Test_seasonal_arma_diff_seasonal_diff(SARIMAXCoverageTest):
    # // SARMA and I(d) and I(D): (0, d, 0) x (P, D, Q, s)
    # arima wpi, arima(0, 2, 0) sarima(3, 2, 2, 4) noconstant vce(oim)
    # save_results 48
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 2, 0)
        kwargs["seasonal_order"] = (3, 2, 2, 4)
        super().setup_class(47, *args, **kwargs)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_results(self):
        self.result = self.model.filter(self.true_params)

        # Just make sure that no exceptions are thrown during summary
        self.result.summary()

        # Make sure no expections are thrown calculating any of the
        # covariance matrix types
        assert isinstance(self.result.cov_params_default, np.ndarray)
        # Known failure due to the complex step inducing non-stationary
        # parameters, causing a failure in the solve_discrete_lyapunov call
        # self.result.cov_params_approx
        assert isinstance(self.result.cov_params_oim, np.ndarray)
        assert isinstance(self.result.cov_params_opg, np.ndarray)


@pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
@pytest.mark.parametrize(
    "cls", [Test_seasonal_arma_trend_ct, Test_seasonal_arma_diff_seasonal_diff]
)
def test_loglike_explosive_stata_estimates(cls):
    # Stata's estimates of these models have a seasonal AR root outside the
    # unit circle. The filter computes the loglikelihood from the Lyapunov
    # solution, which is not a covariance matrix there, and reproduces
    # Stata's (-277.6305 and -166.3303, see test_loglike of the classes),
    # but MLEModel.loglike is -inf, so that a fit does not end there.
    test = cls()
    test.setup_class()
    params = dict(zip(test.model.param_names, test.true_params, strict=True))
    # The eigenvalues of the transition matrix of the AR states are the roots
    # of z**12 - phi_4 z**8 - phi_8 z**4 - phi_12
    polynomial = np.zeros(13)
    polynomial[0] = 1
    polynomial[[4, 8, 12]] = [-params[f"ar.S.L{lag}"] for lag in (4, 8, 12)]
    assert np.max(np.abs(np.roots(polynomial))) > 1.005

    llf = test.model.filter(test.true_params).llf
    assert_allclose(llf, test.true_loglike, atol=0.7 * 10 ** (-test.decimal))
    assert test.model.loglike(test.true_params) == -np.inf


class TestSeasonalARMADiffuse(SARIMAXCoverageTest):
    # // SARMA and diffuse initialization
    # arima wpi, sarima(3, 0, 2, 4) noconstant vce(oim) diffuse
    # save_results 49
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (3, 0, 2, 4)
        kwargs["decimal"] = 3
        kwargs["initialization"] = "approximate_diffuse"
        kwargs["initial_variance"] = 1e9
        super().setup_class(48, *args, **kwargs)


class Test_seasonal_arma_exogenous(SARIMAXCoverageTest):
    # // SARMAX
    # arima wpi x, sarima(3, 0, 2, 4) noconstant vce(oim)
    # save_results 50
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (0, 0, 0)
        kwargs["seasonal_order"] = (3, 0, 2, 4)
        endog = results_sarimax.wpi1_data
        kwargs["exog"] = (endog - np.floor(endog)) ** 2
        super().setup_class(49, *args, **kwargs)


class Test_sarimax_exogenous(SARIMAXCoverageTest):
    # // SARIMAX and exogenous
    # arima wpi x, arima(3, 2, 2) sarima(3, 2, 2, 4) noconstant vce(oim)
    # save_results 51
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 2, 2)
        kwargs["seasonal_order"] = (3, 2, 2, 4)
        endog = results_sarimax.wpi1_data
        kwargs["exog"] = (endog - np.floor(endog)) ** 2
        super().setup_class(50, *args, **kwargs)

    @pytest.mark.thread_unsafe(reason="statespace cython is not thread safe")
    def test_results_params(self):
        result = self.model.filter(self.true_params)
        assert_allclose(self.true_params[1:4], result.arparams)
        assert_allclose(self.true_params[4:6], result.maparams)
        assert_allclose(self.true_params[6:9], result.seasonalarparams)
        assert_allclose(self.true_params[9:11], result.seasonalmaparams)


class Test_sarimax_exogenous_not_hamilton(SARIMAXCoverageTest):
    # // SARIMAX and exogenous
    # arima wpi x, arima(3, 2, 2) sarima(3, 2, 2, 4) noconstant vce(oim)
    # save_results 51
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 2, 2)
        kwargs["seasonal_order"] = (3, 2, 2, 4)
        endog = results_sarimax.wpi1_data
        kwargs["exog"] = (endog - np.floor(endog)) ** 2
        kwargs["hamilton_representation"] = False
        kwargs["simple_differencing"] = False
        super().setup_class(50, *args, **kwargs)


class Test_sarimax_exogenous_diffuse(SARIMAXCoverageTest):
    # // SARIMAX and exogenous diffuse
    # arima wpi x, arima(3, 2, 2) sarima(3, 2, 2, 4) noconstant vce(oim)
    # diffuse
    # save_results 52
    @classmethod
    def setup_class(cls, *args, **kwargs):
        kwargs["order"] = (3, 2, 2)
        kwargs["seasonal_order"] = (3, 2, 2, 4)
        endog = results_sarimax.wpi1_data
        kwargs["exog"] = (endog - np.floor(endog)) ** 2
        kwargs["decimal"] = 2
        kwargs["initialization"] = "approximate_diffuse"
        kwargs["initial_variance"] = 1e9
        super().setup_class(51, *args, **kwargs)


class Test_arma_exog_trend_polynomial_missing(SARIMAXCoverageTest):
    # // ARMA and exogenous and trend polynomial and missing
    # gen wpi2 = wpi
    # replace wpi2 = . in 10/19
    # arima wpi2 x c t3, arima(3, 0, 2) noconstant vce(oim)
    # save_results 53
    @classmethod
    def setup_class(cls, *args, **kwargs):
        endog = np.r_[results_sarimax.wpi1_data]
        # Note we're using the non-missing exog data
        kwargs["exog"] = ((endog - np.floor(endog)) ** 2)[1:]
        endog[9:19] = np.nan
        endog = endog[1:] - endog[:-1]
        endog[9] = np.nan
        kwargs["order"] = (3, 0, 2)
        kwargs["trend"] = [0, 0, 0, 1]
        kwargs["decimal"] = 1
        super().setup_class(52, *args, endog=endog, **kwargs)

        # Modify true params to convert from mean to intercept form
        tps = cls.true_params
        cls.true_params[0] = (1 - tps[2:5].sum()) * tps[0]


# Miscellaneous coverage tests
def test_simple_time_varying():
    # This tests time-varying parameters regression when in fact the parameters
    # are not time-varying, and in fact the regression fit is perfect
    endog = np.arange(100) * 1.0
    exog = 2 * endog
    mod = sarimax.SARIMAX(
        endog,
        exog=exog,
        order=(0, 0, 0),
        time_varying_regression=True,
        mle_regression=False,
    )

    # Ignore the warning that MLE does not converge
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = mod.fit(disp=-1)

    # Test that the estimated variances of the errors are essentially zero
    # 5 digits necessary to accommodate 32-bit numpy/scipy with OpenBLAS 0.2.18
    assert_almost_equal(res.params, [0, 0], 5)

    # Test that the time-varying coefficients are all 0.5 (except the first
    # one)
    assert_almost_equal(res.filter_results.filtered_state[0][1:], [0.5] * 99, 9)


def test_invalid_time_varying():
    with pytest.raises(ValueError):
        sarimax.SARIMAX(
            endog=[1, 2, 3], mle_regression=True, time_varying_regression=True
        )


def test_time_varying_regression_differencing():
    # GH 8725: with time-varying regression and differencing integrated in
    # the state vector, the design matrix was missing the differencing-state
    # columns and the differencing states were incorrectly coupled into the
    # regression state. The model keeps its white noise state (sigma2), which
    # the differencing state integrates. Before 0.16.0 it was replaced by a
    # measurement error, so the differencing state never had a shock and the
    # model was a constant level plus noise, not ARIMA(0, 1, 0).
    nobs = 100
    rng = np.random.default_rng(1234)
    exog = rng.normal(size=nobs)
    endog = 0.7 * exog + rng.normal(size=nobs)

    mod = sarimax.SARIMAX(
        endog,
        exog=exog,
        order=(0, 1, 0),
        time_varying_regression=True,
        mle_regression=False,
    )
    assert_equal(mod.param_names, ["var.x1", "sigma2"])
    assert_equal(len(mod.start_params), 2)

    # The design matrix must contain the differencing state and white noise
    # state columns along with the time-varying exogenous column
    design = mod.ssm["design"]
    assert_equal(design.shape, (1, 3, nobs))
    assert_almost_equal(design[0, 0], np.ones(nobs))
    assert_almost_equal(design[0, 1], np.ones(nobs))
    assert_almost_equal(design[0, 2], exog)

    # The differencing state integrates the white noise state and does not
    # feed into the regression state
    assert_almost_equal(
        mod.ssm["transition"], [[1, 1, 0], [0, 0, 0], [0, 0, 1]]
    )
    assert_almost_equal(mod.ssm["selection"], [[0, 0], [1, 0], [0, 1]])

    # The model can now be fit, and the time-varying coefficient should
    # estimate the static regression slope of the differenced data
    d_endog = np.diff(endog)
    d_exog = np.diff(exog)
    slope = np.dot(d_exog, d_endog) / np.dot(d_exog, d_exog)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = mod.fit(disp=-1)
    assert_allclose(res.smoothed_state[2].mean(), slope, atol=0.2)


def test_time_varying_regression_seasonal_differencing():
    # GH 8725: same failure mode as test_time_varying_regression_differencing
    # but with seasonal differencing states. As there, the model keeps its
    # white noise state (sigma2) since 0.16.0.
    nobs = 80
    rng = np.random.default_rng(1234)
    exog = rng.normal(size=nobs)
    endog = 0.5 * exog + rng.normal(size=nobs)

    mod = sarimax.SARIMAX(
        endog,
        exog=exog,
        order=(0, 0, 0),
        seasonal_order=(0, 1, 0, 4),
        time_varying_regression=True,
        mle_regression=False,
    )
    assert_equal(mod.param_names, ["var.x1", "sigma2"])

    design = mod.ssm["design"]
    assert_equal(design.shape, (1, 6, nobs))
    assert_almost_equal(design[0, 4], np.ones(nobs))
    assert_almost_equal(design[0, -1], exog)

    # The seasonal differencing states integrate the white noise state and
    # do not feed into the regression state
    transition = mod.ssm["transition"]
    assert_almost_equal(transition[0], [0, 0, 0, 1, 1, 0])
    assert_almost_equal(transition[-1], [0, 0, 0, 0, 0, 1])
    assert_(np.all(transition[:5, 5] == 0))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod.fit(disp=-1)


def test_manual_stationary_initialization():
    endog = results_sarimax.wpi1_data

    # Create the first model to compare against
    mod1 = sarimax.SARIMAX(endog, order=(3, 0, 0))
    res1 = mod1.filter([0.5, 0.2, 0.1, 1])

    # Create a second model with "known" initialization
    mod2 = sarimax.SARIMAX(endog, order=(3, 0, 0))
    mod2.ssm.initialize_known(
        res1.filter_results.initial_state, res1.filter_results.initial_state_cov
    )
    res2 = mod2.filter([0.5, 0.2, 0.1, 1])

    # Create a third model with "known" initialization, but specified in kwargs
    mod3 = sarimax.SARIMAX(
        endog,
        order=(3, 0, 0),
        initialization="known",
        initial_state=res1.filter_results.initial_state,
        initial_state_cov=res1.filter_results.initial_state_cov,
    )
    res3 = mod3.filter([0.5, 0.2, 0.1, 1])

    # Create the forth model with stationary initialization specified in kwargs
    mod4 = sarimax.SARIMAX(endog, order=(3, 0, 0), initialization="stationary")
    res4 = mod4.filter([0.5, 0.2, 0.1, 1])

    # Just test a couple of things to make sure the results are the same
    assert_almost_equal(res1.llf, res2.llf)
    assert_almost_equal(
        res1.filter_results.filtered_state, res2.filter_results.filtered_state
    )

    assert_almost_equal(res1.llf, res3.llf)
    assert_almost_equal(
        res1.filter_results.filtered_state, res3.filter_results.filtered_state
    )

    assert_almost_equal(res1.llf, res4.llf)
    assert_almost_equal(
        res1.filter_results.filtered_state, res4.filter_results.filtered_state
    )


def test_manual_approximate_diffuse_initialization():
    endog = results_sarimax.wpi1_data

    # Create the first model to compare against
    mod1 = sarimax.SARIMAX(endog, order=(3, 0, 0))
    mod1.ssm.initialize_approximate_diffuse(1e9)
    res1 = mod1.filter([0.5, 0.2, 0.1, 1])

    # Create a second model with "known" initialization
    mod2 = sarimax.SARIMAX(endog, order=(3, 0, 0))
    mod2.ssm.initialize_known(
        res1.filter_results.initial_state, res1.filter_results.initial_state_cov
    )
    res2 = mod2.filter([0.5, 0.2, 0.1, 1])

    # Create a third model with "known" initialization, but specified in kwargs
    mod3 = sarimax.SARIMAX(
        endog,
        order=(3, 0, 0),
        initialization="known",
        initial_state=res1.filter_results.initial_state,
        initial_state_cov=res1.filter_results.initial_state_cov,
    )
    res3 = mod3.filter([0.5, 0.2, 0.1, 1])

    # Create the forth model with approximate diffuse initialization specified
    # in kwargs
    mod4 = sarimax.SARIMAX(
        endog,
        order=(3, 0, 0),
        initialization="approximate_diffuse",
        initial_variance=1e9,
    )
    res4 = mod4.filter([0.5, 0.2, 0.1, 1])

    # Just test a couple of things to make sure the results are the same
    assert_almost_equal(res1.llf, res2.llf)
    assert_almost_equal(
        res1.filter_results.filtered_state, res2.filter_results.filtered_state
    )

    assert_almost_equal(res1.llf, res3.llf)
    assert_almost_equal(
        res1.filter_results.filtered_state, res3.filter_results.filtered_state
    )

    assert_almost_equal(res1.llf, res4.llf)
    assert_almost_equal(
        res1.filter_results.filtered_state, res4.filter_results.filtered_state
    )


def test_results():
    endog = results_sarimax.wpi1_data

    mod = sarimax.SARIMAX(endog, order=(1, 0, 1))
    res = mod.filter([0.5, -0.5, 1], cov_type="oim")

    assert_almost_equal(res.arroots, 2.0)
    assert_almost_equal(res.maroots, 2.0)

    assert_almost_equal(res.arfreq, np.arctan2(0, 2) / (2 * np.pi))
    assert_almost_equal(res.mafreq, np.arctan2(0, 2) / (2 * np.pi))

    assert_almost_equal(res.arparams, [0.5])
    assert_almost_equal(res.maparams, [-0.5])


def test_misc_exog():
    # Tests for missing data
    nobs = 20
    k_endog = 1
    rs = np.random.RandomState(1208)
    endog = rs.normal(size=(nobs, k_endog))
    endog[:4, 0] = np.nan
    exog1 = rs.normal(size=(nobs, 1))
    exog2 = rs.normal(size=(nobs, 2))

    index = pd.date_range("1970-01-01", freq="QS", periods=nobs)
    endog_pd = pd.DataFrame(endog, index=index)
    exog1_pd = pd.Series(exog1.squeeze(), index=index)
    exog2_pd = pd.DataFrame(exog2, index=index)

    models = [
        sarimax.SARIMAX(endog, exog=exog1, order=(1, 1, 0)),
        sarimax.SARIMAX(endog, exog=exog2, order=(1, 1, 0)),
        sarimax.SARIMAX(endog, exog=exog2, order=(1, 1, 0), simple_differencing=False),
        sarimax.SARIMAX(endog_pd, exog=exog1_pd, order=(1, 1, 0)),
        sarimax.SARIMAX(endog_pd, exog=exog2_pd, order=(1, 1, 0)),
        sarimax.SARIMAX(
            endog_pd, exog=exog2_pd, order=(1, 1, 0), simple_differencing=False
        ),
    ]

    for mod in models:
        # Smoke tests
        assert isinstance(mod.start_params, np.ndarray)
        res = mod.fit(disp=False)
        assert isinstance(res.summary(), statsmodels.iolib.summary.Summary)
        typ = (
            pd.Series if isinstance(res.model.orig_endog, pd.DataFrame) else np.ndarray
        )
        assert isinstance(res.predict(), typ)
        assert isinstance(res.predict(dynamic=True), typ)
        assert isinstance(res.get_prediction().predicted_mean, typ)

        oos_exog = rs.normal(size=(1, mod.k_exog))
        assert isinstance(res.forecast(steps=1, exog=oos_exog), typ)
        assert isinstance(res.get_forecast(steps=1, exog=oos_exog).predicted_mean, typ)

        # Smoke tests for invalid exog
        oos_exog = rs.normal(size=(2, mod.k_exog))
        with pytest.raises(ValueError):
            res.forecast(steps=1, exog=oos_exog)

        oos_exog = rs.normal(size=(1, mod.k_exog + 1))
        with pytest.raises(ValueError):
            res.forecast(steps=1, exog=oos_exog)

    # Test invalid model specifications
    with pytest.raises(ValueError):
        sarimax.SARIMAX(endog, exog=np.zeros((10, 4)), order=(1, 1, 0))


@pytest.mark.smoke
def test_datasets():
    # Test that some unusual types of datasets work

    rs = np.random.RandomState(232849)
    endog = rs.binomial(1, 0.5, size=100)
    exog = rs.binomial(1, 0.5, size=100)
    mod = sarimax.SARIMAX(endog, exog=exog, order=(1, 0, 0))
    mod.fit(disp=-1)


def test_predict_custom_index():
    rs = np.random.RandomState(328423)
    endog = pd.DataFrame(rs.normal(size=50))
    mod = sarimax.SARIMAX(endog, order=(1, 0, 0))
    res = mod.smooth(mod.start_params)
    out = res.predict(start=1, end=1, index=["a"])
    assert_equal(out.index.equals(pd.Index(["a"])), True)


def test_arima000():
    # Test an ARIMA(0, 0, 0) with measurement error model (i.e., just estimating
    # a variance term)
    rs = np.random.RandomState(328423)
    nobs = 50
    endog = pd.DataFrame(rs.normal(size=nobs))
    mod = sarimax.SARIMAX(endog, order=(0, 0, 0), measurement_error=False)
    res = mod.smooth(mod.start_params)
    assert_allclose(res.smoothed_state, endog.T)

    # ARIMA(0, 1, 0)
    mod = sarimax.SARIMAX(endog, order=(0, 1, 0), measurement_error=False)
    res = mod.smooth(mod.start_params)
    assert_allclose(res.smoothed_state[1:, 1:], endog.diff()[1:].T)

    # Exogenous variables
    error = rs.normal(size=nobs)
    endog = np.ones(nobs) * 10 + error
    exog = np.ones(nobs)

    # OLS
    mod = sarimax.SARIMAX(endog, order=(0, 0, 0), exog=exog)
    mod.ssm.filter_univariate = True
    res = mod.smooth([10.0, 1.0])
    assert_allclose(res.smoothed_state[0], error, atol=1e-10)

    # RLS
    mod = sarimax.SARIMAX(endog, order=(0, 0, 0), exog=exog, mle_regression=False)
    mod.ssm.filter_univariate = True
    mod.initialize_known([0.0, 10.0], np.diag([1.0, 0.0]))
    res = mod.smooth([1.0])
    assert_allclose(res.smoothed_state[0], error, atol=1e-10)
    assert_allclose(res.smoothed_state[1], 10, atol=1e-10)

    # RLS + TVP
    mod = sarimax.SARIMAX(
        endog,
        order=(0, 0, 0),
        exog=exog,
        mle_regression=False,
        time_varying_regression=True,
    )
    mod.ssm.filter_univariate = True
    mod.initialize_known([10.0], np.diag([0.0]))
    res = mod.smooth([0.0, 1.0])
    assert_allclose(res.smoothed_state[0], 10, atol=1e-10)


def check_concentrated_scale(filter_univariate=False):
    # Test that concentrating the scale out of the likelihood function works
    endog = np.diff(results_sarimax.wpi1_data)

    orders = [(1, 0, 0), (2, 2, 2)]
    seasonal_orders = [(0, 0, 0, 0), (1, 1, 1, 4)]

    simple_differencings = [True, False]
    exogs = [None, np.ones_like(endog)]
    trends = [None, "t"]
    # Disabled, see discussion below in setting k_snr for details
    time_varying_regressions = [True, False]
    measurement_errors = [True, False]

    import itertools

    names = [
        "exog",
        "order",
        "seasonal_order",
        "trend",
        "measurement_error",
        "time_varying_regression",
        "simple_differencing",
    ]
    for element in itertools.product(
        exogs,
        orders,
        seasonal_orders,
        trends,
        measurement_errors,
        time_varying_regressions,
        simple_differencings,
    ):
        kwargs = dict(zip(names, element, strict=True))
        if kwargs["time_varying_regression"] and kwargs["exog"] is None:
            # Without exog, time_varying_regression has no effect (and warns)
            continue
        if kwargs.get("time_varying_regression", False):
            kwargs["mle_regression"] = False

        # Sometimes we can have slight differences if the Kalman filters
        # converge at different observations, so disable convergence.
        kwargs["tolerance"] = 0

        # The approximate diffuse variance, which is relative to the scale in
        # the concentrated model, has to be the same in both models
        kwargs["initial_variance"] = 1e10 if "mle_regression" in kwargs else 1e6

        mod_orig = sarimax.SARIMAX(endog, **kwargs)
        mod_conc = sarimax.SARIMAX(endog, concentrate_scale=True, **kwargs)

        mod_orig.ssm.filter_univariate = filter_univariate
        mod_conc.ssm.filter_univariate = filter_univariate

        # The base parameters are the starting parameters from the concentrated
        # model
        conc_params = mod_conc.start_params
        res_conc = mod_conc.smooth(conc_params)

        # We need to map the concentrated parameters to the non-concentrated
        # model
        # The first thing is to add an additional parameter for the scale
        # (here set to 1 because we will multiply by res_conc.scale below, but
        # because the scale is factored out of the entire obs_cov and state_cov
        # matrices we may need to multiply more parameters by res_conc.scale
        # also)
        orig_params = np.r_[conc_params, 1]
        k_snr = 1

        # If we have time-varying regressions, then in the concentrated model
        # we actually are computing signal-to-noise ratios, and we
        # need to multiply it by the scale to get the variances
        # the non-concentrated model will expect as parameters
        if kwargs["time_varying_regression"] and kwargs["exog"] is not None:
            k_snr += 1
        # Note: the log-likelihood is not exactly the same between concentrated
        # and non-concentrated models with time-varying regression, so this
        # combinations raises NotImplementedError.

        # If we have measurement error, then in the concentrated model
        # we actually are computing the signal-to-noise ratio, and we
        # need to multiply it by the scale to get the measurement error
        # variance that the non-concentrated model will expect as a
        # parameter
        if kwargs["measurement_error"]:
            k_snr += 1

        atol = 1e-5
        if kwargs["measurement_error"] or kwargs["time_varying_regression"]:
            atol = 1e-3

        orig_params = np.r_[orig_params[:-k_snr], res_conc.scale * orig_params[-k_snr:]]
        res_orig = mod_orig.smooth(orig_params)

        # Test loglike
        # Need to reduce the tolerance when we have measurement error.
        assert_allclose(res_conc.llf, res_orig.llf, atol=atol)

        # Test state space representation matrices
        for name in mod_conc.ssm.shapes:
            if name == "obs":
                continue
            assert_allclose(
                getattr(res_conc.filter_results, name),
                getattr(res_orig.filter_results, name),
            )

        # Test filter / smoother output
        d = res_conc.loglikelihood_burn

        filter_attr = [
            "predicted_state",
            "filtered_state",
            "forecasts",
            "forecasts_error",
            "kalman_gain",
        ]

        for name in filter_attr:
            actual = getattr(res_conc.filter_results, name)
            desired = getattr(res_orig.filter_results, name)
            assert_allclose(actual, desired, atol=atol)

        # Note: do not want to compare the elements from any diffuse
        # initialization for things like covariances, so only compare for
        # periods past the loglikelihood_burn period
        filter_attr_burn = [
            "llf_obs",
            "standardized_forecasts_error",
            "predicted_state_cov",
            "filtered_state_cov",
            "tmp1",
            "tmp2",
            "tmp3",
            "tmp4",
        ]
        # Also need to ignore covariances of states with diffuse initialization
        # when time_varying_regression is True
        diffuse_mask = (
            res_orig.filter_results.initial_state_cov.diagonal()
            == mod_orig.ssm.initial_variance
        )
        ix = np.s_[~diffuse_mask, ~diffuse_mask, :]

        for name in filter_attr_burn:
            actual = getattr(res_conc.filter_results, name)[..., d:]
            desired = getattr(res_orig.filter_results, name)[..., d:]
            # Note: Cannot compare predicted or filtered cov for the time
            # varying regression state due to effects of approximate diffuse
            # initialization
            if (
                name in ["predicted_state_cov", "filtered_state_cov"]
                and kwargs["time_varying_regression"]
            ):
                assert_allclose(actual[ix], desired[ix], atol=atol)
            else:
                assert_allclose(actual, desired, atol=atol)

        smoothed_attr = [
            "smoothed_state",
            "smoothed_state_cov",
            "smoothed_state_autocov",
            "smoothed_state_disturbance",
            "smoothed_state_disturbance_cov",
            "smoothed_measurement_disturbance",
            "smoothed_measurement_disturbance_cov",
            "scaled_smoothed_estimator",
            "scaled_smoothed_estimator_cov",
            "smoothing_error",
            "smoothed_forecasts",
            "smoothed_forecasts_error",
            "smoothed_forecasts_error_cov",
        ]

        for name in smoothed_attr:
            actual = getattr(res_conc.filter_results, name)[..., d:]
            desired = getattr(res_orig.filter_results, name)[..., d:]
            if (
                name in ["smoothed_state_cov", "smoothed_state_autocov"]
                and kwargs["time_varying_regression"]
            ):
                assert_allclose(actual[ix], desired[ix], atol=atol)
            else:
                assert_allclose(actual, desired, atol=atol)

        # Test non-covariance-matrix MLEResults output
        output = ["aic", "bic", "hqic", "loglikelihood_burn"]
        for name in output:
            actual = getattr(res_conc, name)
            desired = getattr(res_orig, name)
            assert_allclose(actual, desired, atol=atol)

        # Test diagnostic output
        actual = res_conc.test_normality(method="jarquebera")
        desired = res_orig.test_normality(method="jarquebera")
        assert_allclose(actual, desired, rtol=1e-5, atol=atol)

        actual = res_conc.test_heteroskedasticity(method="breakvar")
        desired = res_orig.test_heteroskedasticity(method="breakvar")
        assert_allclose(actual, desired, rtol=1e-5, atol=atol)

        actual = res_conc.test_serial_correlation(method="ljungbox")
        desired = res_orig.test_serial_correlation(method="ljungbox")
        assert_allclose(actual, desired, rtol=1e-5, atol=atol)

        # Test predict
        exog = None
        if kwargs["exog"] is not None:
            exog = np.ones((130 - mod_conc.nobs + 1, 1))
        actual = res_conc.get_prediction(start=100, end=130, dynamic=10, exog=exog)
        desired = res_orig.get_prediction(start=100, end=130, dynamic=10, exog=exog)
        assert_allclose(actual.predicted_mean, desired.predicted_mean, atol=atol)
        assert_allclose(actual.se_mean, desired.se_mean, atol=atol)

        # Test simulate
        # Simulate is currently broken for time-varying models, so do not try
        # to test it here
        rs = np.random.RandomState(13847)
        if mod_conc.ssm.time_invariant:
            measurement_shocks = rs.normal(size=10)
            state_shocks = rs.normal(size=10)
            initial_state = rs.normal(size=(mod_conc.k_states, 1))
            actual = res_conc.simulate(
                10, measurement_shocks, state_shocks, initial_state
            )
            desired = res_orig.simulate(
                10, measurement_shocks, state_shocks, initial_state
            )
            assert_allclose(actual, desired, atol=atol)

        # Test impulse responses
        if mod_conc.ssm.time_invariant:
            actual = res_conc.impulse_responses(10)
            desired = res_orig.impulse_responses(10)
            assert_allclose(actual, desired, atol=atol)


@pytest.mark.slow
def test_concentrated_scale():
    check_concentrated_scale(filter_univariate=False)
    check_concentrated_scale(filter_univariate=True)


def test_forecast_exog():
    # Test forecasting with various shapes of `exog`
    nobs = 100
    endog = np.ones(nobs) * 2.0
    exog = np.ones(nobs)

    mod = sarimax.SARIMAX(endog, exog=exog, order=(1, 0, 0))
    res = mod.smooth([2.0, 0.0, 1.0])

    # 1-step-ahead, valid
    exog_fcast_scalar = 1.0
    exog_fcast_1dim = np.ones(1)
    exog_fcast_2dim = np.ones((1, 1))

    assert_allclose(res.forecast(1, exog=exog_fcast_scalar), 2.0)
    assert_allclose(res.forecast(1, exog=exog_fcast_1dim), 2.0)
    assert_allclose(res.forecast(1, exog=exog_fcast_2dim), 2.0)

    # h-steps-ahead, valid
    h = 10
    exog_fcast_1dim = np.ones(h)
    exog_fcast_2dim = np.ones((h, 1))

    assert_allclose(res.forecast(h, exog=exog_fcast_1dim), 2.0)
    assert_allclose(res.forecast(h, exog=exog_fcast_2dim), 2.0)

    # h-steps-ahead, invalid
    with pytest.raises(ValueError):
        res.forecast(h, exog=1.0)
    with pytest.raises(ValueError):
        res.forecast(h, exog=[1, 2])
    with pytest.raises(ValueError):
        res.forecast(h, exog=np.ones((h, 2)))


def check_equivalent_models(mod, mod2):
    attrs = [
        "measurement_error",
        "state_error",
        "mle_regression",
        "state_regression",
        "time_varying_regression",
        "simple_differencing",
        "enforce_stationarity",
        "enforce_invertibility",
        "hamilton_representation",
        "trend",
        "polynomial_ar",
        "polynomial_ma",
        "polynomial_seasonal_ar",
        "polynomial_seasonal_ma",
        "polynomial_trend",
        "k_ar",
        "k_ar_params",
        "k_diff",
        "k_ma",
        "k_ma_params",
        "seasonal_periods",
        "k_seasonal_ar",
        "k_seasonal_ar_params",
        "k_seasonal_diff",
        "k_seasonal_ma",
        "k_seasonal_ma_params",
        "k_trend",
        "k_exog",
    ]

    ssm_attrs = [
        "nobs",
        "k_endog",
        "k_states",
        "k_posdef",
        "obs_intercept",
        "design",
        "obs_cov",
        "state_intercept",
        "transition",
        "selection",
        "state_cov",
    ]

    for attr in attrs:
        print(attr)
        assert_equal(getattr(mod2, attr), getattr(mod, attr))

    for attr in ssm_attrs:
        assert_equal(getattr(mod2.ssm, attr), getattr(mod.ssm, attr))

    assert_equal(mod2._get_init_kwds(), mod._get_init_kwds())


def test_recreate_model():
    nobs = 100
    endog = np.ones(nobs) * 2.0
    exog = np.ones(nobs)

    orders = [(1, 0, 0), (2, 2, 2)]
    seasonal_orders = [(0, 0, 0, 0), (1, 1, 1, 4)]

    simple_differencings = [True, False]
    exogs = [None, np.ones_like(endog)]
    trends = [None, "t"]
    # Disabled, see discussion below in setting k_snr for details
    time_varying_regressions = [True, False]
    measurement_errors = [True, False]

    import itertools

    names = [
        "exog",
        "order",
        "seasonal_order",
        "trend",
        "measurement_error",
        "time_varying_regression",
        "simple_differencing",
    ]
    for element in itertools.product(
        exogs,
        orders,
        seasonal_orders,
        trends,
        measurement_errors,
        time_varying_regressions,
        simple_differencings,
    ):
        kwargs = dict(zip(names, element, strict=True))
        if kwargs["time_varying_regression"] and kwargs["exog"] is None:
            # Without exog, time_varying_regression has no effect (and warns)
            continue
        if kwargs.get("time_varying_regression", False):
            kwargs["mle_regression"] = False
        exog = kwargs.pop("exog", None)

        mod = sarimax.SARIMAX(endog, exog=exog, **kwargs)
        mod2 = sarimax.SARIMAX(endog, exog=exog, **mod._get_init_kwds())

        check_equivalent_models(mod, mod2)


def test_append_results():
    endog = np.arange(100)
    exog = np.ones_like(endog)
    params = [1.0, 1.0, 0.1, 1.0]

    mod1 = sarimax.SARIMAX(endog, exog=exog, order=(1, 0, 0), trend="t")
    res1 = mod1.smooth(params)

    mod2 = sarimax.SARIMAX(endog[:50], exog=exog[:50], order=(1, 0, 0), trend="t")
    res2 = mod2.smooth(params)
    res3 = res2.append(endog[50:], exog=exog[50:])

    assert_equal(res1.specification, res3.specification)

    assert_allclose(res3.cov_params_default, res2.cov_params_default)
    for attr in ["nobs", "llf", "llf_obs", "loglikelihood_burn"]:
        assert_equal(getattr(res3, attr), getattr(res1, attr))

    for attr in [
        "filtered_state",
        "filtered_state_cov",
        "predicted_state",
        "predicted_state_cov",
        "forecasts",
        "forecasts_error",
        "forecasts_error_cov",
        "standardized_forecasts_error",
        "forecasts_error_diffuse_cov",
        "predicted_diffuse_state_cov",
        "scaled_smoothed_estimator",
        "scaled_smoothed_estimator_cov",
        "smoothing_error",
        "smoothed_state",
        "smoothed_state_cov",
        "smoothed_state_autocov",
        "smoothed_measurement_disturbance",
        "smoothed_state_disturbance",
        "smoothed_measurement_disturbance_cov",
        "smoothed_state_disturbance_cov",
    ]:
        assert_equal(getattr(res3, attr), getattr(res1, attr))

    assert_allclose(
        res3.forecast(10, exog=np.ones(10)), res1.forecast(10, exog=np.ones(10))
    )

    # Check that we get an error if we try to append without exog
    with pytest.raises(ValueError, match="Cloning a model with an exogenous"):
        res2.append(endog[50:])


def test_extend_results():
    endog = np.arange(100)
    exog = np.ones_like(endog)
    params = [1.0, 1.0, 0.1, 1.0]

    mod1 = sarimax.SARIMAX(endog, exog=exog, order=(1, 0, 0), trend="t")
    res1 = mod1.smooth(params)

    mod2 = sarimax.SARIMAX(endog[:50], exog=exog[:50], order=(1, 0, 0), trend="t")
    res2 = mod2.smooth(params)

    res3 = res2.extend(endog[50:], exog=exog[50:])

    assert_allclose(res3.llf_obs, res1.llf_obs[50:])

    for attr in [
        "filtered_state",
        "filtered_state_cov",
        "predicted_state",
        "predicted_state_cov",
        "forecasts",
        "forecasts_error",
        "forecasts_error_cov",
        "standardized_forecasts_error",
        "forecasts_error_diffuse_cov",
        "predicted_diffuse_state_cov",
        "scaled_smoothed_estimator",
        "scaled_smoothed_estimator_cov",
        "smoothing_error",
        "smoothed_state",
        "smoothed_state_cov",
        "smoothed_state_autocov",
        "smoothed_measurement_disturbance",
        "smoothed_state_disturbance",
        "smoothed_measurement_disturbance_cov",
        "smoothed_state_disturbance_cov",
    ]:
        desired = getattr(res1, attr)
        if desired is not None:
            desired = desired[..., 50:]
        assert_equal(getattr(res3, attr), desired)

    assert_allclose(
        res3.forecast(10, exog=np.ones(10)), res1.forecast(10, exog=np.ones(10))
    )

    # Check that we get an error if we try to extend without exog
    with pytest.raises(ValueError, match="Cloning a model with an exogenous"):
        res2.extend(endog[50:])


@pytest.mark.parametrize(
    "d, D, s, q, extend_kwargs",
    [
        (1, 0, 0, 0, {}),
        (0, 1, 4, 0, {}),
        (2, 2, 4, 0, {}),
        (1, 0, 0, 0, {"seasonal_order": None}),
        (1, 0, 0, 0, {"order": (1.0, 1.0, 0.0)}),
        (1, 0, 0, 1, {}),
    ],
)
@pytest.mark.parametrize("use_exog", [False, True])
@pytest.mark.parametrize("index_type", ["array", "date", "integer"])
def test_extend_simple_differencing(d, D, s, q, extend_kwargs, use_exog, index_type):
    rng = np.random.default_rng(382)
    endog = rng.normal(size=32)
    exog = rng.normal(size=(32, 2)) if use_exog else None
    if index_type != "array":
        if index_type == "date":
            index = pd.date_range("2000-01-01", periods=len(endog), freq="D")
        else:
            index = pd.Index(np.arange(len(endog)))
        endog = pd.Series(endog, index=index, name="response")
        if use_exog:
            exog = pd.DataFrame(exog, index=index, columns=["a", "b"])

    # Disable steady-state approximation so both filters update every covariance.
    spec = dict(order=(1, d, q), seasonal_order=(0, D, 0, s),
                simple_differencing=True, tolerance=0)
    model_params = [0.6, -0.3, 1.0] if q else [0.6, 1.0]
    params = [0.4, -0.2, *model_params] if use_exog else model_params
    res = sarimax.SARIMAX(
        endog[:20], exog=exog[:20] if use_exog else None, **spec
    ).filter(params)
    for start, stop in [(20, 21), (21, 25)]:
        x = exog[start:stop] if use_exog else None
        res = res.extend(endog[start:stop], exog=x, **extend_kwargs)
        # Reference: filter all raw observations to date at the same parameters.
        ref = sarimax.SARIMAX(
            endog[:stop], exog=exog[:stop] if use_exog else None, **spec
        ).filter(params)
        n = stop - start
        assert res.nobs == n
        assert_allclose(res.model.endog, ref.model.endog[-n:])
        if use_exog:
            assert_allclose(res.model.exog, ref.model.exog[-n:])
        assert_allclose(res.filtered_state, ref.filtered_state[:, -n:])
        assert_allclose(res.llf_obs, ref.llf_obs[-n:])
        future = exog[stop:stop + 2] if use_exog else None
        predicted = res.forecast(2, exog=future)
        expected = ref.forecast(2, exog=future)
        assert_allclose(predicted, expected, rtol=1e-12)
        if index_type != "array":
            assert res.fittedvalues.index.equals(index[start:stop])
            assert predicted.index.equals(expected.index)
            assert res.model.endog_names == ref.model.endog_names

    # Appending to the last extension re-filters that window from its initial state.
    x = exog[25:27] if use_exog else None
    appended = res.append(endog[25:27], exog=x, copy_initialization=True)
    ref = sarimax.SARIMAX(
        endog[:27], exog=exog[:27] if use_exog else None, **spec
    ).filter(params)
    assert_allclose(appended.filtered_state, ref.filtered_state[:, -appended.nobs:])
    x = exog[27:29] if use_exog else None
    actual, expected = appended.forecast(2, exog=x), ref.forecast(2, exog=x)
    assert_allclose(actual, expected, rtol=1e-12)
    if index_type != "array":
        assert actual.index.equals(expected.index)


def test_append_simple_differencing_dates():
    index = pd.date_range("2000-01-01", periods=12, freq="D")
    endog = pd.Series([1, 3, 7, 12, 8, 17, 14, 21, 22, 19, 28, 13],
                      index=index, name="response")
    spec = dict(order=(1, 1, 0), simple_differencing=True)
    params = [0.6, 1.0]
    res = sarimax.SARIMAX(endog[:8], **spec).filter(params).append(endog[8:])
    # Reference: filter the complete, unsplit sample with the same AR coefficient.
    ref = sarimax.SARIMAX(endog, **spec).filter(params)
    pd.testing.assert_series_equal(res.fittedvalues, ref.fittedvalues)
    pd.testing.assert_series_equal(res.forecast(), ref.forecast())


def test_extend_by_one():
    endog = np.arange(100)
    exog = np.ones_like(endog)
    params = [1.0, 1.0, 0.1, 1.0]

    mod1 = sarimax.SARIMAX(endog, exog=exog, order=(1, 0, 0), trend="t")
    res1 = mod1.smooth(params)

    mod2 = sarimax.SARIMAX(endog[:-1], exog=exog[:-1], order=(1, 0, 0), trend="t")
    res2 = mod2.smooth(params)

    res3 = res2.extend(endog[-1:], exog=exog[-1:])

    assert_allclose(res3.llf_obs, res1.llf_obs[-1:])

    for attr in [
        "filtered_state",
        "filtered_state_cov",
        "predicted_state",
        "predicted_state_cov",
        "forecasts",
        "forecasts_error",
        "forecasts_error_cov",
        "standardized_forecasts_error",
        "forecasts_error_diffuse_cov",
        "predicted_diffuse_state_cov",
        "scaled_smoothed_estimator",
        "scaled_smoothed_estimator_cov",
        "smoothing_error",
        "smoothed_state",
        "smoothed_state_cov",
        "smoothed_state_autocov",
        "smoothed_measurement_disturbance",
        "smoothed_state_disturbance",
        "smoothed_measurement_disturbance_cov",
        "smoothed_state_disturbance_cov",
    ]:
        desired = getattr(res1, attr)
        if desired is not None:
            desired = desired[..., 99:]
        assert_equal(getattr(res3, attr), desired)

    assert_allclose(
        res3.forecast(10, exog=np.ones(10) * 2), res1.forecast(10, exog=np.ones(10) * 2)
    )

    # Check that we get an error if we try to extend without exog
    with pytest.raises(ValueError, match="Cloning a model with an exogenous"):
        res2.extend(endog[-1:])


def test_extend_constant_exog_with_trend():
    # GH 8991: `exog` that happens to be constant over the extension window, but
    # not over the full sample, must not be mistaken for a constant column
    # colliding with the constant trend.
    endog = np.arange(100.0)
    exog = np.r_[np.arange(50.0), np.ones(50) * 7.0]
    params = [1.0, 1.0, 0.1, 1.0]

    mod1 = sarimax.SARIMAX(endog, exog=exog, order=(1, 0, 0), trend="c")
    res1 = mod1.smooth(params)

    mod2 = sarimax.SARIMAX(endog[:50], exog=exog[:50], order=(1, 0, 0), trend="c")
    res2 = mod2.smooth(params)

    # Raised ValueError before GH 8991 was fixed
    res3 = res2.extend(endog[50:], exog=exog[50:])

    assert_allclose(res3.llf_obs, res1.llf_obs[50:])
    for attr in ["filtered_state", "predicted_state", "forecasts", "smoothed_state"]:
        assert_allclose(getattr(res3, attr), getattr(res1, attr)[..., 50:])

    fcast_exog = np.ones(10) * 7.0
    assert_allclose(
        res3.forecast(10, exog=fcast_exog), res1.forecast(10, exog=fcast_exog)
    )

    # The trend offset must still be applied to the extended model
    assert_equal(res3.model.trend_offset, res2.nobs + 1)

    # The exog check remains available to callers that explicitly ask for it
    with pytest.raises(ValueError, match="already contains a column of constants"):
        res2.extend(endog[50:], exog=exog[50:], validate_exog=True)


@pytest.mark.parametrize("trend", ["t", "ct", [1, 1, 0, 1]])
@pytest.mark.parametrize("trend_offset", [1, 0, 50])
@pytest.mark.parametrize("use_exog", [False, True])
def test_extend_twice_with_time_trend(trend, trend_offset, use_exog):
    # The time trend of an extended model continues from the end of the
    # previous sample, also when the results were already extended. Before,
    # the second extension restarted the trend at its own nobs + 1 and
    # ignored trend_offset.
    endog = 10 + 0.5 * np.arange(100.0) + np.sin(np.arange(100.0))
    exog = np.cos(np.arange(100.0)) if use_exog else None
    k_trend = 3 if isinstance(trend, list) else len(trend)
    params = [1.0] + [0.1] * (k_trend - 1) + [0.5] * use_exog + [0.5, 1.0]

    def model(start, end):
        return sarimax.SARIMAX(
            endog[start:end],
            exog=None if exog is None else exog[start:end],
            order=(1, 0, 0),
            trend=trend,
            trend_offset=trend_offset,
        )

    res_full = model(0, 100).filter(params)
    res = model(0, 50).filter(params)
    for start, end in [(50, 70), (70, 71), (71, 100)]:
        res = res.extend(
            endog[start:end], exog=None if exog is None else exog[start:end]
        )
        assert_equal(res.model.trend_offset, trend_offset + start)
        assert_allclose(res.llf_obs, res_full.llf_obs[start:end])
        assert_allclose(res.fittedvalues, res_full.fittedvalues[start:end])

    fcast_exog = np.ones(5) if use_exog else None
    desired = res_full.get_forecast(5, exog=fcast_exog)
    actual = res.get_forecast(5, exog=fcast_exog)
    assert_allclose(actual.predicted_mean, desired.predicted_mean)
    assert_allclose(actual.conf_int(), desired.conf_int())


def test_extend_rolling_forecasts_with_time_trend():
    # Rolling one-step forecasts with extend, as in the cross-validation
    # example of the forecasting docs, match re-filtering each sample
    endog = 10 + 0.5 * np.arange(110.0) + np.sin(np.arange(110.0))
    params = [1.0, 0.1, 0.5, 1.0]

    res = sarimax.SARIMAX(endog[:100], order=(1, 0, 0), trend="ct").filter(params)
    for t in range(100, 110):
        mod_t = sarimax.SARIMAX(endog[:t], order=(1, 0, 0), trend="ct")
        assert_allclose(res.forecast(1), mod_t.filter(params).forecast(1))
        res = res.extend(endog[t : t + 1])


def test_apply_results():
    endog = np.arange(100)
    exog = np.ones_like(endog)
    params = [1.0, 1.0, 0.1, 1.0]

    mod1 = sarimax.SARIMAX(endog[:50], exog=exog[:50], order=(1, 0, 0), trend="t")
    res1 = mod1.smooth(params)

    mod2 = sarimax.SARIMAX(endog[50:], exog=exog[50:], order=(1, 0, 0), trend="t")
    res2 = mod2.smooth(params)

    res3 = res2.apply(endog[:50], exog=exog[:50])

    assert_equal(res1.specification, res3.specification)

    assert_allclose(res3.cov_params_default, res2.cov_params_default)
    for attr in ["nobs", "llf", "llf_obs", "loglikelihood_burn"]:
        assert_equal(getattr(res3, attr), getattr(res1, attr))

    for attr in [
        "filtered_state",
        "filtered_state_cov",
        "predicted_state",
        "predicted_state_cov",
        "forecasts",
        "forecasts_error",
        "forecasts_error_cov",
        "standardized_forecasts_error",
        "forecasts_error_diffuse_cov",
        "predicted_diffuse_state_cov",
        "scaled_smoothed_estimator",
        "scaled_smoothed_estimator_cov",
        "smoothing_error",
        "smoothed_state",
        "smoothed_state_cov",
        "smoothed_state_autocov",
        "smoothed_measurement_disturbance",
        "smoothed_state_disturbance",
        "smoothed_measurement_disturbance_cov",
        "smoothed_state_disturbance_cov",
    ]:
        assert_equal(getattr(res3, attr), getattr(res1, attr))

    assert_allclose(
        res3.forecast(10, exog=np.ones(10)), res1.forecast(10, exog=np.ones(10))
    )

    # Check that we get an error if we try to apply without exog
    with pytest.raises(ValueError, match="Cloning a model with an exogenous"):
        res2.apply(endog[50:])


def test_start_params_small_nobs():
    # Test that starting parameters work even when nobs is very small, but
    # issues a warning.
    endog = np.log(realgdp_results["value"]).diff()[1:].values

    # Regular ARMA
    mod = sarimax.SARIMAX(endog[:4], order=(4, 0, 0))
    match = "Too few observations to estimate starting parameters for ARMA and trend."
    with pytest.warns(UserWarning, match=match):
        start_params = mod.start_params
    assert_allclose(start_params, [0, 0, 0, 0, np.var(endog[:4])])

    # Seasonal ARMA
    mod = sarimax.SARIMAX(endog[:4], order=(0, 0, 0), seasonal_order=(1, 0, 0, 4))
    match = "Too few observations to estimate starting parameters for seasonal ARMA."
    with pytest.warns(UserWarning, match=match):
        start_params = mod.start_params
    assert_allclose(start_params, [0, np.var(endog[:4])])


def test_simple_differencing_int64index():
    values = np.log(realgdp_results["value"]).values
    endog = pd.Series(values, index=pd.Index(range(len(values))))
    mod = sarimax.SARIMAX(endog, order=(1, 1, 0), simple_differencing=True)

    assert_(mod._index.equals(endog.index[1:]))


def test_simple_differencing_rangeindex():
    values = np.log(realgdp_results["value"]).values
    endog = pd.Series(values, index=pd.RangeIndex(start=0, stop=len(values)))
    mod = sarimax.SARIMAX(endog, order=(1, 1, 0), simple_differencing=True)

    assert_(mod._index.equals(endog.index[1:]))


def test_simple_differencing_dateindex():
    values = np.log(realgdp_results["value"]).values
    endog = pd.Series(
        values, index=pd.period_range(start="2000", periods=len(values), freq="M")
    )
    mod = sarimax.SARIMAX(endog, order=(1, 1, 0), simple_differencing=True)

    assert_(mod._index.equals(endog.index[1:]))


def test_simple_differencing_strindex():
    values = np.log(realgdp_results["value"]).values
    index = pd.Index(range(len(values))).map(str)
    endog = pd.Series(values, index=index)
    # statsmodels warns for the unsupported index with all versions of pandas
    unsupported = "An unsupported index was provided"
    # pandas also warns that it cannot infer the format of the date strings
    pandas_warns = pytest.warns(UserWarning, match="Could not infer forma")
    with pytest.warns(ValueWarning, match=unsupported), pandas_warns:
        mod = sarimax.SARIMAX(endog, order=(1, 1, 0), simple_differencing=True)

    assert_(mod._index.equals(pd.RangeIndex(start=0, stop=len(values) - 1)))
    assert_(mod.data.row_labels.equals(index[1:]))


def test_invalid_order():
    endog = np.zeros(10)
    with pytest.raises(ValueError):
        sarimax.SARIMAX(endog, order=(1,))
    with pytest.raises(ValueError):
        sarimax.SARIMAX(endog, order=(1, 2, 3, 4))


def test_invalid_seasonal_order():
    endog = np.zeros(10)
    with pytest.raises(ValueError):
        sarimax.SARIMAX(endog, seasonal_order=(1,))
    with pytest.raises(ValueError):
        sarimax.SARIMAX(endog, seasonal_order=(1, 2, 3, 4, 5))
    with pytest.raises(ValueError):
        sarimax.SARIMAX(endog, seasonal_order=(1, 0, 0, 0))
    with pytest.raises(ValueError):
        sarimax.SARIMAX(endog, seasonal_order=(0, 0, 1, 0))
    with pytest.raises(ValueError):
        sarimax.SARIMAX(endog, seasonal_order=(1, 0, 1, 0))
    with pytest.raises(ValueError):
        sarimax.SARIMAX(endog, seasonal_order=(0, 0, 0, 1))


def test_dynamic_str():
    data = results_sarimax.wpi1_stationary["data"]
    index = pd.date_range("1980-1-1", freq="MS", periods=len(data))
    series = pd.Series(data, index=index)
    mod = sarimax.SARIMAX(series, order=(1, 1, 0), trend="c")
    res = mod.fit()
    dynamic = index[-12]
    desired = res.get_prediction(index[-24], dynamic=12)
    actual = res.get_prediction(index[-24], dynamic=dynamic)
    assert_allclose(actual.predicted_mean, desired.predicted_mean)
    actual = res.get_prediction(index[-24], dynamic=dynamic.to_pydatetime())
    assert_allclose(actual.predicted_mean, desired.predicted_mean)
    actual = res.get_prediction(index[-24], dynamic=dynamic.strftime("%Y-%m-%d"))
    assert_allclose(actual.predicted_mean, desired.predicted_mean)


@pytest.mark.matplotlib
@pytest.mark.thread_unsafe("matplotlib is not thread safe")
def test_plot_too_few_obs(close_figures):
    # GH 6173
    # SO https://stackoverflow.com/questions/55930880/
    #    arima-models-plot-diagnostics-share-error/58051895#58051895
    rs = np.random.RandomState(758213)
    mod = sarimax.SARIMAX(
        rs.normal(size=10), order=(10, 0, 0), enforce_stationarity=False
    )
    # The information matrix divides by nobs - loglikelihood_burn, which is 0
    with (
        pytest.warns(UserWarning, match="Too few"),
        warns_or_none(RuntimeWarning, match="invalid value encountered"),
    ):
        results = mod.fit()
    with pytest.raises(ValueError, match="Length of endogenous"):
        results.plot_diagnostics(figsize=(15, 5))
    y = rs.standard_normal(9)
    mod = sarimax.SARIMAX(
        y,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 0, 12),
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    # The variance of the empty differenced data is not defined
    with (
        pytest.warns(UserWarning, match="Too few"),
        pytest.warns(RuntimeWarning, match="Degrees of freedom <= 0"),
        warns_or_none(RuntimeWarning, match="invalid value encountered"),
    ):
        results = mod.fit()
    with pytest.raises(ValueError, match="Length of endogenous"):
        results.plot_diagnostics(figsize=(30, 15))


def test_sarimax_starting_values_few_obsevations():
    # GH 6396, 6801
    rs = np.random.RandomState(758217)
    y = rs.standard_normal(17)

    # The conditional sum of squares estimate of the AR parameter is not stationary
    with pytest.warns(EstimationWarning, match="Non-stationary starting"):
        sarimax_model = sarimax.SARIMAX(
            endog=y, order=(1, 1, 1), seasonal_order=(0, 1, 0, 12), trend="n"
        ).fit(disp=False)

    assert np.all(np.isfinite(sarimax_model.predict(start=len(y), end=len(y) + 11)))


def test_sarimax_starting_values_few_obsevations_long_ma():
    # GH 8232
    y = [
        3066.3,
        3260.2,
        3573.7,
        3423.6,
        3598.5,
        3802.8,
        3353.4,
        4026.1,
        4684.0,
        4099.1,
        3883.1,
        3801.5,
        3104.0,
        3574.0,
        3397.2,
        3092.9,
        3083.8,
        3106.7,
        2939.6,
    ]

    # The conditional sum of squares estimates of the MA parameters are not
    # invertible (ill-conditioned with so few observations)
    with pytest.warns(EstimationWarning, match="Non-invertible starting MA"):
        # The optimizer started from zeros may fail to converge, depending on the
        # platform
        with warns_or_none(ConvergenceWarning, match="Maximum Likelihood optimization"):
            sarimax_model = sarimax.SARIMAX(endog=y, order=(0, 1, 5), trend="n").fit(
                disp=False
            )

    assert np.all(np.isfinite(sarimax_model.predict(start=len(y), end=len(y) + 11)))


def test_sarimax_forecast_exog_trend():
    # Test that an error is not raised that the given `exog` for the forecast
    # period is a constant when forecating with an intercept
    # GH 7019
    y = np.zeros(10)
    x = np.zeros(10)

    mod = sarimax.SARIMAX(endog=y, exog=x, order=(1, 0, 0), trend="c")
    res = mod.smooth([0.2, 0.4, 0.5, 1.0])

    # Test for h=1
    assert_allclose(res.forecast(1, exog=1), 0.2 + 0.4)

    # Test for h=2
    assert_allclose(res.forecast(2, exog=[1.0, 1.0]), 0.2 + 0.4, 0.2 + 0.4 + 0.5)


def test_summary_after_remove_data():
    # summary() must still work after remove_data() has been called
    true = results_sarimax.wpi1_stationary
    endog = true["data"]
    mod = sarimax.SARIMAX(
        endog,
        order=(1, 1, 1),
        trend="c",
        simple_differencing=True,
        hamilton_representation=True,
    )
    res = mod.fit(disp=-1)

    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


@pytest.mark.parametrize(
    "order, seasonal_order, expected",
    [
        ((1, 0, 1), (1, 0, 2, 4), "SARIMAX(1, 0, 1)x(1, 0, 2, 4)"),
        ((1, 0, 0), (0, 0, 1, 4), "SARIMAX(1, 0, 0)x(0, 0, 1, 4)"),
        ((0, 0, 2), (2, 0, 1, 12), "SARIMAX(0, 0, 2)x(2, 0, 1, 12)"),
        ((1, 0, 1), (1, 0, [2], 4), "SARIMAX(1, 0, 1)x(1, 0, [2], 4)"),
    ],
)
def test_summary_seasonal_ma_order(order, seasonal_order, expected):
    # GH 9490: the seasonal MA order was compared against the number of
    # non-seasonal MA parameters, so whenever q != Q the summary printed Q
    # as the list of seasonal MA lags, e.g. "x(1, 0, [1, 2], 4)".
    endog = np.arange(40, dtype=float) % 4
    mod = sarimax.SARIMAX(endog, order=order, seasonal_order=seasonal_order)
    params = np.zeros(mod.k_params)
    params[-1] = 1.0
    res = mod.filter(params)

    assert expected in res.summary().tables[0].as_text()


def test_model_latex_names_matches_model_names_structure():
    rs = np.random.RandomState(19)
    endog = rs.standard_normal(60).cumsum()
    mod = sarimax.SARIMAX(endog, order=(1, 0, 1), trend="ct")

    names = mod.model_names
    latex_names = mod.model_latex_names

    assert set(names.keys()) == set(latex_names.keys())
    for key in names:
        if names[key] is None:
            assert latex_names[key] is None
        else:
            assert len(names[key]) == len(latex_names[key])
            assert len(set(latex_names[key])) == len(latex_names[key])

    # ar/ma coefficients get a distinct latex (greek) rendering; the
    # "intercept"/"drift" trend labels are shared verbatim between the two
    assert names["trend"] == ["intercept", "drift"]
    assert latex_names["trend"] == ["intercept", "drift"]
    assert names["ar"] == ["ar.L1"]
    assert latex_names["ar"] == [r"$\phi_1$"]
    assert names["ma"] == ["ma.L1"]
    assert latex_names["ma"] == [r"$\theta_1$"]
    assert names["variance"] == ["sigma2"]
    assert latex_names["variance"] == [r"$\sigma_\zeta^2$"]


# - Options and results of SARIMAX --------------------------------------------


def test_hamilton_representation_differencing_raises():
    # The Hamilton representation cannot integrate differencing into the state
    # vector; with simple differencing an AR(1) of the differences has a
    # single state and the first observation is dropped
    endog = np.arange(20.0) ** 1.5
    with pytest.raises(ValueError, match="Hamilton representation is only"):
        sarimax.SARIMAX(endog, order=(1, 1, 0), hamilton_representation=True)
    mod = sarimax.SARIMAX(
        endog,
        order=(1, 1, 0),
        hamilton_representation=True,
        simple_differencing=True,
    )
    assert_equal(mod.k_states, 1)
    assert_equal(mod.nobs, 19)


@pytest.mark.parametrize("index_type", ["int64", "range"])
def test_simple_differencing_integer_index(index_type):
    # Simple differencing drops the first observation, and the differenced
    # data keep the labels of the remaining observations, so the forecasts
    # continue at nobs. They are the forecasts of the AR(1) of the
    # differences: phi**h times the last difference.
    nobs = 20
    if index_type == "int64":
        index = pd.Index(np.arange(nobs, dtype=np.int64))
    else:
        index = pd.RangeIndex(nobs)
    rng = np.random.default_rng(20261123)
    endog = pd.Series(rng.standard_normal(nobs).cumsum(), index=index)
    mod = sarimax.SARIMAX(endog, order=(1, 1, 0), simple_differencing=True)
    res = mod.smooth([0.5, 1.0])
    assert_equal(res.fittedvalues.index.to_numpy(), np.arange(1, nobs))
    fcast = res.forecast(2)
    assert_equal(fcast.index.to_numpy(), np.array([nobs, nobs + 1]))
    last_diff = endog.iloc[-1] - endog.iloc[-2]
    assert_allclose(fcast, last_diff * np.array([0.5, 0.25]), rtol=1e-12)


@pytest.mark.parametrize(
    "order, seasonal_order",
    [((1, 1, 0), (0, 0, 0, 0)), ((1, 0, 0), (0, 1, 0, 4)), ((1, 2, 0), (0, 1, 0, 4))],
)
def test_simple_differencing_int64_index_labels(order, seasonal_order):
    # An integer index 0, ..., nobs - 1 gives the labels of a RangeIndex: the
    # differenced data keep the labels of their observations and forecasts
    # continue after the last one, whatever the number of differences
    nobs = 24
    rng = np.random.default_rng(20261221)
    values = rng.standard_normal(nobs + 3).cumsum()
    x = rng.standard_normal((nobs + 5, 1))
    spec = dict(order=order, seasonal_order=seasonal_order, simple_differencing=True)
    params = [0.3, 0.5, 1.0]
    out = {}
    for name, index in [
        ("int64", pd.Index(np.arange(nobs + 3, dtype=np.int64), name="t")),
        ("range", pd.RangeIndex(nobs + 3, name="t")),
    ]:
        endog = pd.Series(values, index=index, name="y")
        exog = pd.DataFrame(x[: nobs + 3], index=index, columns=["x"])
        mod = sarimax.SARIMAX(endog.iloc[:nobs], exog=exog.iloc[:nobs], **spec)
        res = mod.filter(params)
        new = x[nobs : nobs + 2]
        out[name] = {
            "index": mod._index,
            "fitted": res.fittedvalues,
            "predict": res.predict(start=0, end=mod.nobs + 1, exog=new),
            "forecast": res.get_forecast(2, exog=new).summary_frame(),
            "simulate": res.simulate(
                2, anchor="end", exog=new, rng=np.random.default_rng(0)
            ),
            "append": res.append(endog.iloc[nobs:], exog=exog.iloc[nobs:]).forecast(
                2, exog=x[nobs + 3 :]
            ),
            "extend": res.extend(endog.iloc[nobs:], exog=exog.iloc[nobs:]).forecast(
                2, exog=x[nobs + 3 :]
            ),
        }
    k = nobs - out["range"]["fitted"].shape[0]
    pd.testing.assert_index_equal(
        out["int64"]["index"], pd.RangeIndex(k, nobs, name="t")
    )
    pd.testing.assert_index_equal(
        out["range"]["index"], pd.RangeIndex(k, nobs, name="t")
    )
    assert_equal(out["int64"]["forecast"].index.to_numpy(), [nobs, nobs + 1])
    assert_equal(out["int64"]["append"].index.to_numpy(), [nobs + 3, nobs + 4])
    for key in ["fitted", "predict", "simulate", "append", "extend"]:
        pd.testing.assert_series_equal(out["int64"][key], out["range"][key])
    pd.testing.assert_frame_equal(out["int64"]["forecast"], out["range"]["forecast"])


def test_initialize_default_approximate_diffuse_variance():
    # ARIMA(0, 1, 0) has a diffuse differencing state and a white noise
    # state, so the first observation has mean 0 and variance v + sigma2,
    # where v is the given approximate diffuse variance
    rng = np.random.default_rng(20261124)
    endog = rng.standard_normal(10).cumsum() + 1.0
    mod = sarimax.SARIMAX(endog, order=(0, 1, 0), loglikelihood_burn=0)
    mod.initialize_default(approximate_diffuse_variance=10.0)
    llf_obs = mod.loglikeobs([2.0])
    assert_allclose(llf_obs[0], norm.logpdf(endog[0], scale=np.sqrt(12.0)), rtol=1e-12)
    # The differencing state is known after the first observation
    assert_allclose(
        llf_obs[1], norm.logpdf(endog[1] - endog[0], scale=np.sqrt(2.0)), rtol=1e-10
    )


@pytest.mark.parametrize(
    "seasonal_order, match",
    [
        ((1, 0, 0, 4), "Non-stationary starting seasonal autoregressive"),
        ((0, 0, 1, 4), "Non-invertible starting seasonal moving average"),
    ],
    ids=["seasonal_ar", "seasonal_ma"],
)
def test_start_params_invalid_seasonal(seasonal_order, match):
    # A seasonal pattern that grows by 10% each year: the conditional sum of
    # squares estimate of the seasonal AR coefficient is about 1.1 and the
    # seasonal MA root is inside the unit circle, so they are replaced by zero
    rng = np.random.default_rng(20261125)
    endog = np.zeros(40)
    endog[:4] = [1.0, 2.0, -1.0, 0.5]
    for t in range(4, 40):
        endog[t] = 1.1 * endog[t - 4] + 0.01 * rng.standard_normal()
    mod = sarimax.SARIMAX(endog, order=(0, 0, 0), seasonal_order=seasonal_order)
    with pytest.warns(EstimationWarning, match=match):
        start_params = mod.start_params
    # atol: the coefficient is set to exactly zero, which rtol cannot compare
    assert_allclose(start_params[0], 0.0, atol=1e-15)
    assert start_params[1] > 0


@pytest.mark.parametrize("concentrate_scale", [False, True])
def test_time_varying_regression_variance_names(concentrate_scale):
    # The variances of time-varying coefficients are named var.x, or snr.x
    # (relative to the scale) if the scale is concentrated out
    rng = np.random.default_rng(20261126)
    endog = rng.standard_normal(30)
    exog = pd.DataFrame(rng.standard_normal((30, 2)), columns=["x1", "x2"])
    mod = sarimax.SARIMAX(
        endog,
        exog=exog,
        order=(1, 0, 0),
        time_varying_regression=True,
        mle_regression=False,
        concentrate_scale=concentrate_scale,
    )
    if concentrate_scale:
        names = ["ar.L1", "snr.x1", "snr.x2"]
        latex = r"$\sigma_\text{x1}^2 / \sigma_\zeta^2$"
    else:
        names = ["ar.L1", "var.x1", "var.x2", "sigma2"]
        latex = r"$\sigma_\text{x1}^2$"
    assert_equal(mod.param_names, names)
    assert_equal(mod.model_latex_names["exog_variance"][0], latex)


def test_time_varying_regression_concentrated_scale():
    # snr.x is relative to the scale: the concentrated likelihood at
    # (phi, q1, q2) is the likelihood at (phi, q1 * s2, q2 * s2, s2), where s2
    # is the concentrated scale. The approximate diffuse prior of the
    # coefficients (variance 1e10) is not scaled, which changes the
    # loglikelihood by about 1e-6.
    rng = np.random.default_rng(20261127)
    exog = rng.standard_normal((60, 2))
    beta = 0.1 * rng.standard_normal((60, 2)).cumsum(axis=0)
    endog = (exog * beta).sum(axis=1) + rng.standard_normal(60)
    kwargs = dict(
        exog=exog, order=(1, 0, 0), time_varying_regression=True, mle_regression=False
    )
    res_c = sarimax.SARIMAX(endog, concentrate_scale=True, **kwargs).smooth(
        [0.5, 0.1, 0.2]
    )
    s2 = res_c.scale
    res = sarimax.SARIMAX(endog, **kwargs).smooth([0.5, 0.1 * s2, 0.2 * s2, s2])
    assert_allclose(res_c.llf, res.llf, rtol=1e-6)


def test_forecast_extend_kwargs_trend_offset():
    # Drift only: y_t = c_{t-1} + e_t with the state intercept
    # c_t = drift * (trend_offset + t), so the in-sample intercept gives the
    # first forecast and the following ones continue the time trend from
    # trend_offset = nobs + 1 (the default for the extended model), or from
    # the trend_offset given in extend_kwargs
    nobs = 10
    endog = np.arange(nobs, dtype=float)
    res = sarimax.SARIMAX(endog, order=(0, 0, 0), trend="t").smooth([2.0, 1.0])
    expected = 2.0 * np.arange(nobs, nobs + 4)
    assert_allclose(res.forecast(4), expected, rtol=1e-12)
    fcast = res.forecast(4, extend_kwargs={"trend_offset": nobs + 1})
    assert_allclose(fcast, expected, rtol=1e-12)
    fcast = res.forecast(4, extend_kwargs={"trend_offset": nobs + 6})
    assert_allclose(fcast, expected + 2.0 * np.r_[0, 5, 5, 5], rtol=1e-12)


@pytest.mark.parametrize(
    "order, params, arroots, maroots",
    [
        ((1, 0, 0), [0.5, 1.0], [2.0], []),
        ((0, 0, 1), [0.5, 1.0], [], [-2.0]),
        ((0, 0, 0), [1.0], [], []),
    ],
    ids=["ar", "ma", "white_noise"],
)
def test_arfreq_mafreq(order, params, arroots, maroots):
    # The root of 1 - 0.5 L is 2 (frequency 0) and the root of 1 + 0.5 L is -2
    # (frequency 0.5); without roots the frequencies are None
    res = sarimax.SARIMAX(np.arange(10.0), order=order).smooth(params)
    assert_allclose(res.arroots, arroots, rtol=1e-12)
    assert_allclose(res.maroots, maroots, rtol=1e-12)
    if arroots:
        # atol: the frequency of a positive real root is 0
        assert_allclose(res.arfreq, [0.0], atol=1e-15)
    else:
        assert res.arfreq is None
    if maroots:
        assert_allclose(res.mafreq, [0.5], rtol=1e-12)
    else:
        assert res.mafreq is None


def test_summary_model_name_lag_lists():
    # Orders given as lists of lags are shown as those lists in the model
    # name of the summary (the seasonal lags are in units of the period)
    rng = np.random.default_rng(20261128)
    mod = sarimax.SARIMAX(
        rng.standard_normal(60),
        order=([1, 3], 0, [2]),
        seasonal_order=([2], 0, [1, 3], 4),
    )
    assert_equal(
        mod.param_names,
        ["ar.L1", "ar.L3", "ma.L2", "ar.S.L8", "ma.S.L4", "ma.S.L12", "sigma2"],
    )
    res = mod.smooth(np.r_[[0.1] * 6, 1.0])
    model_name = "SARIMAX([1, 3], 0, [2])x([2], 0, [1, 3], 4)"
    assert model_name in str(res.summary().tables[0])


def test_start_params_0d_endog():
    # GH 9237: with fewer observations than differencing terms, endog can
    # have a single element at the start_params stage, and the previous
    # bare endog.squeeze() turned it into a 0-dimensional array which
    # cannot be indexed in _conditional_sum_squares
    endog = np.array([111., 222., 333.])
    mod = sarimax.SARIMAX(endog, order=(1, 2, 1))
    # There are too few observations to estimate the starting parameters
    with pytest.warns(EstimationWarning, match="Too few observations"):
        start_params = mod.start_params
    assert np.all(np.isfinite(start_params))

    # Also covers the case with a single observation and no differencing
    mod = sarimax.SARIMAX(np.array([111.]), order=(1, 0, 1))
    with pytest.warns(EstimationWarning, match="Too few observations"):
        start_params = mod.start_params
    assert np.all(np.isfinite(start_params))


def test_predict_dynamic_key_covers_several_dates():
    # A dynamic date key that covers several dates (all of April 2001 in daily
    # data) gives a slice of locations, which raised a TypeError. Dynamic
    # prediction begins at the first date of the key.
    rng = np.random.default_rng(20261121)
    index = pd.date_range("2000-01-01", periods=500, freq="D")
    y = pd.Series(rng.standard_normal(500).cumsum(), index=index)
    res = sarimax.SARIMAX(y, order=(1, 0, 0)).smooth([0.9, 1.0])
    loc = 366 + 31 + 28 + 31
    assert index[loc] == pd.Timestamp("2001-04-01")
    pred = res.get_prediction(start=10, dynamic="2001-04")
    expected = res.get_prediction(start=10, dynamic=loc - 10)
    assert_allclose(pred.predicted_mean, expected.predicted_mean, rtol=1e-12)
    assert_allclose(pred.var_pred_mean, expected.var_pred_mean, rtol=1e-12)
    pd.testing.assert_index_equal(pred.predicted_mean.index, index[10:])


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(order=(0, 1, 0)),
        dict(order=(0, 0, 0), seasonal_order=(0, 1, 0, 4)),
        dict(order=(0, 1, 0), measurement_error=True),
        dict(order=(0, 0, 0)),
        dict(order=(1, 0, 0)),
    ],
    ids=["random-walk", "seasonal-random-walk", "measurement-error", "white-noise", "ar"],
)
def test_time_varying_regression_without_exog(kwargs):
    # Without exog there are no coefficients to vary, so the model is the one
    # without time_varying_regression, with a warning. Without AR or MA terms
    # the model had no error term (no parameters and a log-likelihood of 0
    # for the random walk, or only the measurement error), or it raised.
    rng = np.random.default_rng(20261204)
    endog = rng.standard_normal(40)
    # Without the flag there is no warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mod = sarimax.SARIMAX(endog, **kwargs)
    with pytest.warns(SpecificationWarning, match="has no effect without exog") as w:
        mod_tvr = sarimax.SARIMAX(
            endog, time_varying_regression=True, mle_regression=False, **kwargs
        )
    # The warning points at the line that creates the model
    assert_equal(Path(w[0].filename).name, Path(__file__).name)
    assert mod_tvr.time_varying_regression is False
    assert_equal(mod_tvr.param_names, mod.param_names)
    assert_allclose(mod_tvr.start_params, mod.start_params, rtol=1e-12)
    params = np.r_[np.full(len(mod.param_names) - 1, 0.5), 2.0]
    res_tvr = mod_tvr.smooth(params)
    res = mod.smooth(params)
    assert_allclose(res_tvr.llf, res.llf, rtol=1e-12)
    assert_allclose(res_tvr.forecast(4), res.forecast(4), rtol=1e-12)
    if kwargs == dict(order=(0, 1, 0)):
        # The random walk: the differences are N(0, 2) (the first observation
        # is the burn-in of the diffuse state; rtol: the approximate diffuse
        # variance 1e6 leaves a rounding error of about 1e-10 in the variance
        # of the second observation)
        expected = norm.logpdf(np.diff(endog), scale=np.sqrt(2.0)).sum()
        assert_allclose(res_tvr.llf, expected, rtol=1e-10)


@pytest.mark.parametrize(
    "tz,freq,seasonal_order",
    [
        ("Europe/London", "h", (1, 0, 0, 24)),
        ("America/New_York", "h", (0, 1, 0, 24)),
        ("Australia/Sydney", "30min", (0, 0, 1, 48)),
    ],
    ids=["london-hourly-sar", "ny-hourly-sdiff", "sydney-30min-sma"],
)
def test_sarimax_tz_aware_subdaily_dst_warns(tz, freq, seasonal_order):
    # GH#6667: seasonal SARIMAX with a sub-daily DatetimeIndex in a DST
    # timezone warns that seasonal lags count fixed observations rather than
    # local clock time.
    rng = np.random.default_rng(20261218)
    index = pd.date_range("2020-01-01", periods=100, freq=freq, tz=tz)
    y = pd.Series(rng.standard_normal(len(index)), index=index)
    with pytest.warns(ValueWarning, match="daylight saving time") as w:
        sarimax.SARIMAX(y, order=(1, 0, 0), seasonal_order=seasonal_order)
    assert_equal(Path(w[0].filename).name, Path(__file__).name)


@pytest.mark.parametrize(
    "tz,freq,seasonal_order",
    [
        ("Europe/London", "h", (0, 0, 0, 0)),
        ("Europe/London", "h", (0, 0, 0, 24)),
        ("UTC", "h", (1, 0, 0, 24)),
        ("Asia/Singapore", "h", (1, 0, 0, 24)),
        ("Etc/GMT+5", "h", (1, 0, 0, 24)),
        ("Europe/London", "D", (1, 0, 0, 7)),
        (None, "h", (1, 0, 0, 24)),
    ],
    ids=[
        "non-seasonal",
        "zero-seasonal-orders",
        "utc-no-dst",
        "singapore-no-dst",
        "fixed-offset-no-dst",
        "daily-freq",
        "tz-naive",
    ],
)
def test_sarimax_tz_aware_no_dst_warning(tz, freq, seasonal_order):
    rng = np.random.default_rng(20261218)
    index = pd.date_range("2020-01-01", periods=100, freq=freq, tz=tz)
    y = pd.Series(rng.standard_normal(len(index)), index=index)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sarimax.SARIMAX(y, order=(1, 0, 0), seasonal_order=seasonal_order)


def test_sarimax_tz_aware_subdaily_offset_change_warns():
    # Cover the endpoint UTC-offset check in _has_dst_transitions when
    # Jan 1 and Jul 1 share the same offset (Europe/Moscow shifted from
    # UTC+4 to UTC+3 on 2014-10-26).
    rng = np.random.default_rng(20261218)
    index = pd.date_range("2014-10-20", periods=300, freq="h", tz="Europe/Moscow")
    assert index[0].utcoffset() != index[-1].utcoffset()
    y = pd.Series(rng.standard_normal(len(index)), index=index)
    with pytest.warns(ValueWarning, match="daylight saving time") as w:
        sarimax.SARIMAX(y, order=(1, 0, 0), seasonal_order=(1, 0, 0, 24))
    assert_equal(Path(w[0].filename).name, Path(__file__).name)


def _dst_warnings(record):
    return [w for w in record if "daylight saving time" in str(w.message)]


def test_sarimax_tz_aware_subdaily_dst_warns_arima():
    # ARIMA creates the model one frame deeper inside statsmodels than
    # SARIMAX does, and the warning still points at the caller.
    rng = np.random.default_rng(20261218)
    index = pd.date_range("2020-01-01", periods=100, freq="h", tz="Europe/London")
    y = pd.Series(rng.standard_normal(len(index)), index=index)
    with pytest.warns(ValueWarning, match="daylight saving time") as record:
        arima_model.ARIMA(y, order=(1, 0, 0), seasonal_order=(1, 0, 0, 24))
    dst = _dst_warnings(record)
    assert len(dst) == 1
    assert_equal(Path(dst[0].filename).name, Path(__file__).name)


def test_sarimax_tz_aware_subdaily_dst_warns_append():
    # append creates a new model from the results, many frames deeper inside
    # statsmodels than creating the model directly.
    rng = np.random.default_rng(20261218)
    index = pd.date_range("2020-01-01", periods=100, freq="h", tz="Europe/London")
    y = pd.Series(rng.standard_normal(len(index)), index=index)
    with pytest.warns(ValueWarning, match="daylight saving time"):
        mod = sarimax.SARIMAX(y, order=(1, 0, 0), seasonal_order=(1, 0, 0, 24))
    res = mod.smooth([0.3, 0.3, 1.0])
    new_index = pd.date_range(index[-1] + pd.Timedelta(hours=1), periods=10, freq="h")
    y_new = pd.Series(rng.standard_normal(len(new_index)), index=new_index)
    with pytest.warns(ValueWarning, match="daylight saving time") as record:
        res.append(y_new)
    dst = _dst_warnings(record)
    assert len(dst) == 1
    assert_equal(Path(dst[0].filename).name, Path(__file__).name)


def _time_varying_regression_trend_data():
    rng = np.random.default_rng(20261221)
    nobs = 60
    exog = rng.standard_normal((nobs, 1))
    beta = 0.5 + 0.1 * rng.standard_normal(nobs).cumsum()
    endog = 1.0 + exog[:, 0] * beta + rng.standard_normal(nobs)
    return endog, exog


@pytest.mark.parametrize("hamilton_representation", [False, True])
def test_time_varying_regression_trend_start_params(hamilton_representation):
    # Time-varying regression without ARMA terms replaces the error of the
    # transition equation by a measurement error, but a trend is the
    # intercept of the transition equation, so with a trend the model keeps
    # that error (sigma2). start_params had a fourth value for the three
    # parameters 'intercept', 'var.x1' and 'var.measurement_error', which made
    # the fitted params longer than param_names: summary and pandas input
    # raised.
    endog, exog = _time_varying_regression_trend_data()
    kwargs = dict(
        order=(0, 0, 0),
        trend="c",
        mle_regression=False,
        time_varying_regression=True,
        hamilton_representation=hamilton_representation,
    )
    mod = sarimax.SARIMAX(endog, exog=exog, **kwargs)
    names = ["intercept", "var.x1", "sigma2"]
    assert_equal(mod.param_names, names)
    assert_equal(len(mod.start_params), len(names))
    res = mod.fit(disp=False)
    assert_equal(len(res.params), len(names))
    params_table = str(res.summary().tables[1])
    for name in names:
        assert name in params_table

    index = pd.date_range("2000-01-01", periods=len(endog), freq="MS")
    mod_pd = sarimax.SARIMAX(
        pd.Series(endog, index=index),
        exog=pd.DataFrame(exog, index=index, columns=["x1"]),
        **kwargs,
    )
    res_pd = mod_pd.fit(disp=False)
    assert_equal(list(res_pd.params.index), names)
    # The same model as with arrays. The estimates can differ: var.x1 is at its
    # bound of 0, where rounding decides at which point the optimizer stops
    assert_allclose(mod_pd.loglike(res.params), res.llf, rtol=1e-12)
    assert_allclose(res_pd.llf, res.llf, rtol=1e-10)


@pytest.mark.parametrize("hamilton_representation", [False, True])
def test_time_varying_regression_trend_loglike(hamilton_representation):
    # Without ARMA terms the model with intercept mu is the model without a
    # trend for endog - mu. In the default representation the trend was the
    # state intercept of the regression coefficient, so a drift of the
    # coefficient instead of an intercept (loglikelihood -433.50 instead of
    # -91.18 below), and the fitted intercept was 0.016.
    # The two models write the error differently: with the trend it is a
    # state with variance sigma2, without it a measurement error. They are
    # compared under the exact diffuse initialization because the default
    # approximate diffuse variance of 1e10 leaves about 6 significant digits
    # in the first update of the state variance, so the two forms need not
    # agree beyond about 8 significant digits (3e-8 apart on Windows on ARM).
    endog, exog = _time_varying_regression_trend_data()
    kwargs = dict(
        order=(0, 0, 0),
        mle_regression=False,
        time_varying_regression=True,
        hamilton_representation=hamilton_representation,
    )
    mod_exact = sarimax.SARIMAX(
        endog, exog=exog, trend="c", use_exact_diffuse=True, **kwargs
    )
    mod_demeaned = sarimax.SARIMAX(
        endog - 0.8, exog=exog, use_exact_diffuse=True, **kwargs
    )
    assert_allclose(
        mod_exact.loglike([0.8, 0.05, 1.1]),
        mod_demeaned.loglike([0.05, 1.1]),
        rtol=1e-10,
    )

    # The variance of the coefficient is estimated near zero, so the
    # intercept is that of the regression with a fixed coefficient (0.866,
    # standard error 0.134; the true value is 1). rtol: the coefficient
    # variance is not exactly zero.
    mod = sarimax.SARIMAX(endog, exog=exog, trend="c", **kwargs)
    res = mod.fit(disp=False)
    const = np.ones((len(endog), 1))
    params_ols = np.linalg.lstsq(np.c_[const, exog], endog, rcond=None)[0]
    assert_allclose(res.params[0], params_ols[0], rtol=1e-2)


@pytest.mark.parametrize(
    "trend, params_trend", [("c", [0.8]), ("t", [0.02]), ("ct", [0.8, 0.02])]
)
@pytest.mark.parametrize(
    "order, seasonal_order, params_arma, hamilton_representation",
    [
        ((0, 0, 0), (0, 0, 0, 0), [], False),
        ((0, 0, 0), (0, 0, 0, 0), [], True),
        ((0, 1, 0), (0, 0, 0, 0), [], False),
        ((0, 2, 0), (0, 0, 0, 0), [], False),
        ((0, 0, 0), (0, 1, 0, 4), [], False),
        ((1, 1, 0), (0, 0, 0, 0), [0.3], False),
    ],
    ids=["harvey", "hamilton", "harvey-d1", "harvey-d2", "harvey-sd1", "ar1-d1"],
)
def test_time_varying_regression_trend_fixed_coefficient(
    order, seasonal_order, params_arma, hamilton_representation, trend, params_trend
):
    # With a zero variance of the coefficient, time-varying regression is
    # the regression with a fixed coefficient in the state vector, also with
    # a trend: the trend is the intercept of the transition equation, which
    # with differencing is that of the differenced series.
    endog, exog = _time_varying_regression_trend_data()
    # Compared under the exact diffuse initialization: with the approximate
    # one (a large initial variance of the diffuse states), equivalent
    # computations of the filter give loglikelihoods that differ by up to
    # 4e-7 relative, so that the result depends on the platform's BLAS
    kwargs = dict(
        order=order,
        seasonal_order=seasonal_order,
        trend=trend,
        mle_regression=False,
        hamilton_representation=hamilton_representation,
        use_exact_diffuse=True,
    )
    mod = sarimax.SARIMAX(
        endog, exog=exog, time_varying_regression=True, **kwargs
    )
    mod_fixed = sarimax.SARIMAX(endog, exog=exog, **kwargs)
    assert_allclose(
        mod.loglike(np.r_[params_trend, params_arma, 0.0, 1.1]),
        mod_fixed.loglike(np.r_[params_trend, params_arma, 1.1]),
        rtol=1e-10,
    )


@pytest.mark.parametrize(
    "order, seasonal_order, params_arma",
    [
        ((0, 1, 0), (0, 0, 0, 0), []),
        ((0, 2, 0), (0, 0, 0, 0), []),
        ((0, 0, 0), (0, 1, 0, 4), []),
        ((0, 1, 0), (0, 1, 0, 4), []),
        ((1, 1, 0), (0, 0, 0, 0), [0.3]),
        ((0, 1, 1), (0, 0, 0, 0), [0.3]),
        ((1, 2, 1), (0, 0, 0, 0), [0.3, 0.2]),
        ((1, 0, 0), (0, 1, 0, 4), [0.3]),
    ],
    ids=["d1", "d2", "sd1", "d1-sd1", "ar1-d1", "ma1-d1", "arma11-d2", "ar1-sd1"],
)
def test_time_varying_regression_differencing_fixed_coefficient(
    order, seasonal_order, params_arma
):
    # With a zero variance of the coefficient, time-varying regression with
    # differencing in the state vector is the regression with a fixed
    # coefficient in the state vector. Without ARMA terms the white noise
    # state was replaced by a measurement error, which the differencing
    # states do not integrate, and with ARMA terms the state error went into
    # the first differencing state instead of the first ARMA state.
    endog, exog = _time_varying_regression_trend_data()
    # Compared under the exact diffuse initialization: with the approximate
    # one (a large initial variance of the diffuse states), equivalent
    # computations of the filter give loglikelihoods that differ by up to
    # 1e-6 relative, so that the result depends on the platform's BLAS
    kwargs = dict(
        order=order,
        seasonal_order=seasonal_order,
        mle_regression=False,
        use_exact_diffuse=True,
    )
    mod = sarimax.SARIMAX(
        endog, exog=exog, time_varying_regression=True, **kwargs
    )
    mod_fixed = sarimax.SARIMAX(endog, exog=exog, **kwargs)
    assert_equal(mod.param_names[-2:], ["var.x1", "sigma2"])
    with warnings.catch_warnings():
        # The conditional sum of squares start values of the MA term of the
        # ARIMA(1, 2, 1) case are not invertible for these data
        warnings.simplefilter("ignore", EstimationWarning)
        start_params = mod.start_params
    assert_equal(len(start_params), len(mod.param_names))
    assert_allclose(
        mod.loglike(np.r_[params_arma, 0.0, 1.1]),
        mod_fixed.loglike(np.r_[params_arma, 1.1]),
        rtol=1e-10,
    )


@pytest.mark.parametrize("time_varying_regression", [False, True])
@pytest.mark.parametrize(
    "order, seasonal_order, params_arma",
    [
        ((0, 0, 2), (0, 0, 0, 0), [0.3, 0.2]),
        ((1, 0, 3), (0, 0, 0, 0), [0.4, 0.3, 0.2, -0.1]),
        ((0, 0, 1), (0, 0, 1, 4), [0.3, 0.25]),
    ],
    ids=["ma2", "arma13", "seasonal-ma"],
)
def test_hamilton_representation_state_regression_ma(
    order, seasonal_order, params_arma, time_varying_regression
):
    # With state regression the design matrix holds the exogenous data and
    # is time-varying, and setting the MA coefficients in it raised for more
    # than one MA lag. The Hamilton and Harvey representations are the same
    # model, with the same loglikelihood and forecasts.
    rng = np.random.default_rng(20261222)
    nobs = 60
    exog = rng.standard_normal((nobs, 2))
    endog = 1.0 + exog @ [0.5, -0.3] + rng.standard_normal(nobs)
    # Compared under the exact diffuse initialization: with the approximate
    # one (a large initial variance of the diffuse states), equivalent
    # computations of the filter give loglikelihoods that differ by up to
    # 2e-8 relative, so that the result depends on the platform's BLAS
    kwargs = dict(
        order=order,
        seasonal_order=seasonal_order,
        trend="c",
        mle_regression=False,
        time_varying_regression=time_varying_regression,
        use_exact_diffuse=True,
    )
    mod = sarimax.SARIMAX(endog, exog=exog, hamilton_representation=True, **kwargs)
    mod_harvey = sarimax.SARIMAX(endog, exog=exog, **kwargs)
    params = np.r_[0.3, params_arma, [0.05, 0.1] * time_varying_regression, 1.2]
    assert_equal(len(params), len(mod.param_names))
    res = mod.smooth(params)
    res_harvey = mod_harvey.smooth(params)
    assert_allclose(res.llf, res_harvey.llf, rtol=1e-10)
    # The one-step forecast has a time-invariant design, the longer one a
    # time-varying design
    for steps in (1, 3):
        new_exog = rng.standard_normal((steps, 2))
        assert_allclose(
            res.forecast(steps, exog=new_exog),
            res_harvey.forecast(steps, exog=new_exog),
            rtol=1e-10,
        )


@pytest.mark.parametrize(
    "order, seasonal_order",
    [
        ((0, 0, 0), (0, 0, 0, 0)),
        ((1, 0, 0), (0, 0, 0, 0)),
        ((0, 0, 1), (0, 0, 0, 0)),
        ((1, 1, 1), (0, 0, 0, 0)),
        ((0, 1, 0), (0, 0, 0, 0)),
        ((0, 2, 0), (0, 0, 0, 0)),
        ((0, 0, 0), (0, 1, 0, 4)),
        ((0, 0, 0), (1, 0, 0, 4)),
    ],
)
def test_time_varying_regression_k_params(order, seasonal_order):
    # k_params left out the variances of the time-varying coefficients and
    # counted sigma2 also without a state error. Concentrating the scale
    # removes exactly one parameter.
    rng = np.random.default_rng(20261224)
    nobs = 40
    endog = rng.standard_normal(nobs).cumsum()
    exog = rng.standard_normal((nobs, 2))
    for trend, k_exog, measurement_error, simple_differencing in product(
        ["n", "c", "ct"], [1, 2], [False, True], [False, True]
    ):
        k_params = {}
        for concentrate_scale in [False, True]:
            mod = sarimax.SARIMAX(
                endog,
                exog=exog[:, :k_exog],
                order=order,
                seasonal_order=seasonal_order,
                trend=trend,
                measurement_error=measurement_error,
                simple_differencing=simple_differencing,
                concentrate_scale=concentrate_scale,
                mle_regression=False,
                time_varying_regression=True,
            )
            with warnings.catch_warnings():
                # Start values of the AR and MA terms may be rejected
                warnings.simplefilter("ignore", EstimationWarning)
                start_params = mod.start_params
            assert_equal(mod.k_params, len(mod.param_names))
            assert_equal(len(start_params), len(mod.param_names))
            k_params[concentrate_scale] = mod.k_params
        assert_equal(k_params[True], k_params[False] - 1)


def _time_varying_regression_scale_data():
    rng = np.random.default_rng(20261223)
    nobs = 120
    exog = rng.standard_normal((nobs, 1))
    beta = 0.5 + 0.3 * rng.standard_normal(nobs).cumsum()
    endog = 1.0 + exog[:, 0] * beta + rng.standard_normal(nobs)
    return endog, exog


def test_time_varying_regression_concentrate_scale_profile():
    # Without a state error (no ARMA terms, trend or differencing) the
    # concentrated scale is the measurement error variance, and the only
    # parameter is the variance ratio of the coefficient. Both variances
    # were ratios to the scale, so the likelihood was flat along their
    # common scaling.
    endog, exog = _time_varying_regression_scale_data()
    kwargs = dict(
        order=(0, 0, 0),
        mle_regression=False,
        time_varying_regression=True,
        use_exact_diffuse=True,
    )
    mod = sarimax.SARIMAX(endog, exog=exog, **kwargs)
    mod_conc = sarimax.SARIMAX(endog, exog=exog, concentrate_scale=True, **kwargs)
    assert_equal(mod.param_names, ["var.x1", "var.measurement_error"])
    assert_equal(mod_conc.param_names, ["snr.x1"])

    snr = 0.05
    res_conc = mod_conc.smooth([snr])
    scale = res_conc.scale
    # The concentrated loglikelihood is that of the unconcentrated model at
    # the variances given by the ratio and the scale
    llf = mod.loglike([snr * scale, scale])
    assert_allclose(res_conc.llf, llf, rtol=1e-12)
    # and is the maximum along the common scaling of the variances
    for factor in [0.5, 0.9, 1.1, 2.0]:
        assert mod.loglike([factor * snr * scale, factor * scale]) < llf - 1e-3


@pytest.mark.parametrize(
    "order, trend",
    [((0, 0, 0), "n"), ((0, 0, 0), "c"), ((1, 0, 0), "n"), ((0, 1, 0), "n")],
    ids=["no-state-error", "trend", "ar1", "d1"],
)
def test_time_varying_regression_concentrate_scale_fit(order, trend):
    # The concentrated fit is the unconcentrated fit. The scale is the
    # measurement error variance without a state error and sigma2 otherwise,
    # the last parameter in both cases.
    endog, exog = _time_varying_regression_scale_data()
    kwargs = dict(
        order=order,
        trend=trend,
        mle_regression=False,
        time_varying_regression=True,
        use_exact_diffuse=True,
    )
    mod = sarimax.SARIMAX(endog, exog=exog, **kwargs)
    mod_conc = sarimax.SARIMAX(endog, exog=exog, concentrate_scale=True, **kwargs)
    assert_equal(len(mod_conc.param_names), len(mod.param_names) - 1)
    fit_kwargs = dict(disp=False, method="bfgs", gtol=1e-8)
    res = mod.fit(**fit_kwargs)
    res_conc = mod_conc.fit(**fit_kwargs)
    params_conc = res_conc.params
    params = np.r_[
        params_conc[:-1], params_conc[-1] * res_conc.scale, res_conc.scale
    ]
    # rtol: where the optimizers stop (both converge)
    assert_allclose(params, res.params, rtol=1e-6)
    assert_allclose(res_conc.llf, res.llf, rtol=1e-10)
    # The concentrated scale counts as a parameter
    assert_allclose(res_conc.aic, res.aic, rtol=1e-10)


@pytest.mark.parametrize("int_type", [np.int8, np.uint8, np.int64])
def test_trend_offset_numpy_int_scalar(int_type):
    # A NumPy integer trend_offset kept its dtype in the time trend. With 300
    # observations int8 and uint8 overflowed
    rng = np.random.default_rng(4)
    endog = 0.05 * np.arange(300) + 0.1 * np.cumsum(rng.standard_normal(300))
    mod = sarimax.SARIMAX(endog, order=(1, 0, 0), trend="ct", trend_offset=3)
    params = mod.start_params
    expected = mod.smooth(params)
    res = sarimax.SARIMAX(
        endog, order=(1, 0, 0), trend="ct", trend_offset=int_type(3)
    ).smooth(params)
    assert_allclose(res.llf, expected.llf, rtol=1e-12)
    assert_allclose(res.forecast(3), expected.forecast(3), rtol=1e-12)
    res = res.append(endog[:5])
    expected = expected.append(endog[:5])
    assert_allclose(res.llf, expected.llf, rtol=1e-12)
    assert_allclose(res.forecast(3), expected.forecast(3), rtol=1e-12)


@pytest.mark.parametrize("freq", [None, "D"])
def test_ndarray_endog_with_dates(freq):
    # GH#8747: the `dates` and `freq` arguments were ignored for ndarray endog
    rng = np.random.default_rng(20261221)
    endog = rng.standard_normal(20).cumsum()
    dates = pd.date_range("2000-01-01", periods=20, freq="D")
    given = dates if freq is None else list(dates)
    mod = sarimax.SARIMAX(endog, order=(1, 0, 0), dates=given, freq=freq)
    assert mod._index.equals(dates)
    assert mod._index_freq == dates.freq
    res = mod.smooth([0.5, 1.0])
    fcast = res.forecast(3)
    expected_index = pd.date_range("2000-01-21", periods=3, freq="D")
    assert isinstance(fcast, pd.Series)
    assert fcast.index.equals(expected_index)

    # Same results as for a Series with the same dates as its index
    mod_pd = sarimax.SARIMAX(pd.Series(endog, index=dates), order=(1, 0, 0))
    res_pd = mod_pd.smooth([0.5, 1.0])
    assert_allclose(res.llf, res_pd.llf)
    fcast_pd = res_pd.forecast(3)
    assert fcast_pd.index.equals(expected_index)
    assert_allclose(fcast.to_numpy(), fcast_pd.to_numpy())


@pytest.mark.parametrize("units", [1e-3, 1, 1e6])
def test_approximate_diffuse_units(units):
    # The variance of the approximate diffuse states was 1e6 in all units of
    # the data, too small for data with large values
    from statsmodels.datasets import macrodata

    endog = units * macrodata.load_pandas().data["realgdp"].to_numpy()
    # R 4.6.2, stats::arima(realgdp, order = c(1, 1, 1), method = "ML")
    params = np.array([0.9345210465, -0.5904886821, 3095.444592])
    mod = sarimax.SARIMAX(endog, order=(1, 1, 1))
    res = mod.smooth(params * [1, 1, units**2])
    llf = res.llf + res.nobs_effective * np.log(units)
    assert_allclose(llf, -1098.876841, rtol=1e-7)
    fcast = res.get_forecast(3)
    desired = [12975.94446, 12962.49059, 12949.91767]
    assert_allclose(fcast.predicted_mean / units, desired, rtol=1e-8)
    desired = [55.63671982, 93.20475787, 131.4303646]
    assert_allclose(fcast.se_mean / units, desired, rtol=1e-6)


def test_approximate_diffuse_variance_given():
    rng = np.random.default_rng(20261231)
    endog = 1e4 * rng.standard_normal(30).cumsum()
    params = [0.5, -0.2, 1e8]

    def initial_variance(mod):
        return mod.smooth(params).filter_results.initial_state_cov[0, 0]

    mod = sarimax.SARIMAX(endog, order=(1, 1, 1))
    assert_allclose(initial_variance(mod), 1e6 * np.mean(np.diff(endog) ** 2))

    # A value that is given is used unchanged
    given = sarimax.SARIMAX(endog, order=(1, 1, 1), initial_variance=123.0)
    assert initial_variance(given) == 123
    assert given.clone(10 * endog).initial_variance == 123
    mod.initialize_default(456.0)
    assert initial_variance(mod) == 456
    mod.ssm.initial_variance = 789.0
    mod.initialize_default()
    assert initial_variance(mod) == 789
    mod.ssm.initialize_approximate_diffuse(12.0)
    assert initial_variance(mod) == 12

    # With a concentrated scale, the variance is relative to the scale
    mod = sarimax.SARIMAX(endog, order=(1, 1, 1), concentrate_scale=True)
    assert mod.initial_variance == 1e6
    # Constant data have no size
    mod = sarimax.SARIMAX(np.full(9, 5.0), order=(0, 1, 1))
    assert mod.initial_variance == 1e6

    # The prior covers the level of data with little noise, up to 1e6
    noise = 0.01 * rng.standard_normal(30)
    mod = sarimax.SARIMAX(1e5 + noise, order=(0, 1, 1))
    assert mod.initial_variance == 1e6
    mod = sarimax.SARIMAX(300 + noise, order=(0, 1, 1))
    assert_allclose(mod.initial_variance, np.mean((300 + noise) ** 2))


def test_approximate_diffuse_variance_new_data():
    rng = np.random.default_rng(20261231)
    endog = 1e5 + 100 * rng.standard_normal(60).cumsum()
    params = [0.5, 1e4]
    mod = sarimax.SARIMAX(endog[:50], order=(1, 1, 0))
    res = mod.smooth(params)

    # Appended data give the model of all the data
    full = sarimax.SARIMAX(endog, order=(1, 1, 0)).smooth(params)
    appended = res.append(endog[50:])
    assert_allclose(appended.llf_obs, full.llf_obs)
    assert_allclose(appended.forecast(3), full.forecast(3))

    # With the parameters of the fitted model, its variance is used: these data
    # are too few, and too close to each other, to compute one
    new = res.apply(np.array([1e5, 1e5 + 1e-3]))
    assert new.model.initial_variance == mod.initial_variance
    assert_allclose(new.forecast(1), 1e5, rtol=1e-5)

    # New estimates, or a new model, use the variance of their own data
    desired = 100 * mod.initial_variance
    assert_allclose(mod.clone(10 * endog[:50]).initial_variance, desired)
    refit = res.apply(10 * endog[:50], refit=True, fit_kwargs={"disp": False})
    assert_allclose(refit.model.initial_variance, desired)


@pytest.mark.parametrize("y_units, x_units", [(1e5, 1), (1, 1e-6), (1, 1e6)])
def test_approximate_diffuse_regression_state(y_units, x_units):
    # With the regression coefficients in the state, their variance depends on
    # the units of endog and of exog
    rng = np.random.default_rng(20261231)
    exog = np.column_stack([np.ones(100), rng.standard_normal(100)])
    endog = y_units * (exog @ [30.0, 4.0] + rng.standard_normal(100))
    exog = exog * [1, x_units]
    desired = np.linalg.lstsq(exog, endog, rcond=None)[0]

    mod = sarimax.SARIMAX(endog, exog=exog, mle_regression=False, order=(0, 0, 0))
    res = mod.smooth([y_units**2])
    assert_allclose(res.filtered_state[-2:, -1], desired, rtol=1e-6)


@pytest.fixture(scope="module")
def arma_with_constant():
    # ARMA(1, 1) errors and a random walk regressor
    rng = np.random.default_rng(1234)
    e = arima_process.ArmaProcess([1, -0.6], [1, 0.3]).generate_sample(
        200, burnin=200, distrvs=lambda size: rng.normal(size=size)
    )
    return e, rng.normal(size=200).cumsum()


@pytest.mark.parametrize("add_exog", [False, True])
@pytest.mark.parametrize("level", [10, 1000, 100000])
def test_fit_constant_level(arma_with_constant, level, add_exog):
    # The model is the same whatever the level of the data, so is the fit. It
    # stopped far below the maximum for a level that is large compared with the
    # standard deviation of the innovations, and reported convergence.
    e, x = arma_with_constant
    exog = x if add_exog else None
    endog = e + 0.5 * x if add_exog else e
    kwargs = {"order": (1, 0, 1), "trend": "c", "exog": exog}
    res0 = sarimax.SARIMAX(endog, **kwargs).fit(disp=False)
    mod = sarimax.SARIMAX(level + endog, **kwargs)
    res = mod.fit(disp=False)

    assert res.mle_retvals["converged"]
    assert_allclose(res.llf, res0.llf, rtol=1e-8)
    assert_allclose(res.params[1:], res0.params[1:], rtol=1e-3)
    mean = res.params / (1 - res.params[-3])
    mean0 = res0.params / (1 - res0.params[-3])
    assert_allclose(mean[0] - level, mean0[0], rtol=1e-3, atol=1e-3)

    # mle_retvals and mlefit use the usual unconstrained parameters
    assert_allclose(mod.transform_params(res.mlefit.params), res.params, rtol=1e-10)


def test_fit_constant_reference():
    # Reference values from stats::arima(method="ML") of R 4.6.2, which has the
    # mean of the series as "intercept"
    rng = np.random.default_rng(0)

    def coefficients():
        pacf = rng.uniform(-0.9, 0.9, 2)
        return np.array([pacf[0] - pacf[1] * pacf[0], pacf[1]])

    ar = coefficients()
    ma = -coefficients()
    endog = 10 + arima_process.ArmaProcess(np.r_[1, -ar], np.r_[1, ma]).generate_sample(
        150, burnin=300, distrvs=lambda size: rng.normal(size=size)
    )

    res = sarimax.SARIMAX(endog, order=(2, 0, 2), trend="c").fit(disp=False)

    assert_allclose(res.llf, -208.418018237, rtol=1e-8)
    assert_allclose(res.params[1:3], [0.212962087, -0.382190638], rtol=1e-3)
    assert_allclose(res.params[3:5], [1.562105187, 0.889677153], rtol=1e-3)
    assert_allclose(res.params[0] / (1 - res.params[1:3].sum()), 10.12127109, rtol=1e-3)
    assert_allclose(res.params[5], 0.906611234, rtol=1e-3)


def test_fit_constant_nile():
    from statsmodels import datasets

    # Reference value from stats::arima(order = c(3, 0, 1), method = "ML") of
    # R 4.6.2 for datasets::Nile
    endog = datasets.nile.load_pandas().data["volume"].to_numpy()

    res = sarimax.SARIMAX(endog, order=(3, 0, 1), trend="c").fit(disp=False)

    assert_allclose(res.llf, -636.108075, rtol=1e-6)


@pytest.mark.parametrize("trend", ["c", "ct"])
def test_start_params_trend_ar(trend):
    # y[t] = a + b t + u[t] with u an AR(1) is y[t] = c + d t + 0.8 y[t-1] + e[t]
    # with c = 0.2 a + 0.8 b and d = 0.2 b
    rng = np.random.default_rng(4321)
    u = arima_process.ArmaProcess([1, -0.8]).generate_sample(
        2000, burnin=200, distrvs=lambda size: rng.normal(size=size)
    )
    slope = 2.0 if trend == "ct" else 0.0
    endog = 5 + slope * np.arange(1, 2001) + u
    mod = sarimax.SARIMAX(endog, order=(1, 0, 0), trend=trend)

    desired = [2.6, 0.4, 0.8, 1.0] if trend == "ct" else [1.0, 0.8, 1.0]
    assert_allclose(mod.start_params, desired, rtol=0.1)


def test_start_params_trend_short():
    # Fewer observations than the seasonal lag
    endog = np.arange(10.0) % 3 + 100
    mod = sarimax.SARIMAX(endog, seasonal_order=(1, 0, 0, 12), trend="c")

    constant, ar = mod.start_params[:2]

    assert_allclose(constant, endog.mean() * (1 - ar), rtol=1e-2)


def test_start_params_trend_exog():
    # Without ARMA parameters the variance starts at the OLS residual variance
    rng = np.random.default_rng(909)
    exog = rng.normal(size=50)
    endog = 100 + 2 * exog + rng.normal(size=50)
    mod = sarimax.SARIMAX(endog, exog=exog, order=(0, 0, 0), trend="c")
    x = add_constant(exog)
    params = np.linalg.lstsq(x, endog, rcond=None)[0]
    resid = endog - x @ params

    assert_allclose(mod.start_params, np.r_[params, resid @ resid / 50], rtol=1e-10)


def test_start_params_trend_rejected_ar():
    from statsmodels import datasets

    # The autoregressive estimates for this series are not stationary. The MA
    # estimate that belongs to them is not used without them.
    endog = datasets.macrodata.load_pandas().data["infl"].to_numpy()
    mod = sarimax.SARIMAX(endog, order=(2, 0, 1), trend="c")

    with pytest.warns(EstimationWarning, match="autoregressive"):
        start_params = mod.start_params

    # atol: the values are 0
    assert_allclose(start_params[1:4], 0, atol=1e-12)
    assert_allclose(start_params[0], endog.mean(), rtol=1e-2)


def test_start_params_trend_collinear_exog():
    # A constant in exog next to trend="c" is not identified. The starting
    # value of the constant of exog takes the level, as before.
    rng = np.random.default_rng(910)
    endog = 100 + rng.normal(size=80)
    mod = sarimax.SARIMAX(
        endog, exog=np.ones(80), order=(0, 0, 0), trend="c", validate_exog=False
    )

    start_params = mod.start_params

    # atol: the value is 0 up to rounding
    assert_allclose(start_params[0], 0, atol=1e-8)
    assert_allclose(start_params[1], endog.mean(), rtol=1e-12)


@pytest.mark.parametrize(
    "name, units, order, desired",
    [
        # The detrended autoregressive estimates are just outside the
        # stationary region. fit raised, stopped far below the maximum, or
        # ended at a unit root with a loglikelihood far above the true one
        ("realdpi", "level", (2, 0, 0), -1139.8311),
        ("cpi", "level", (2, 0, 2), -244.6337),
        # The start values from the detrended data lead to a local maximum,
        # with an MA coefficient of -1
        ("realcons", "log", (2, 1, 1), -197.1600),
    ],
)
def test_fit_trend_stochastic(name, units, order, desired):
    # The desired values are those of statsmodels 0.15.0, and are the
    # loglikelihood at its estimates computed in high precision
    endog = macrodata.load_pandas().data[name].to_numpy()
    if units == "log":
        endog = 100 * np.log(endog)
    mod = sarimax.SARIMAX(endog, order=order, trend="c")

    res = mod.fit(disp=False)

    # atol: the local maxima and the failures differ by several units
    assert_allclose(res.llf, desired, rtol=0, atol=0.01)


def test_start_params_trend_near_unit_root():
    # The autoregressive estimates of the detrended data are just outside the
    # stationary region. They are moved into it, not replaced by zeros
    endog = macrodata.load_pandas().data["realdpi"].to_numpy()
    mod = sarimax.SARIMAX(endog, order=(2, 0, 0), trend="c")

    with warnings.catch_warnings():
        warnings.simplefilter("error", EstimationWarning)
        start_params = mod.start_params

    roots = np.roots(np.r_[1, -start_params[1:3]])
    assert_allclose(np.max(np.abs(roots)), 0.99, rtol=1e-10)
    # With zeros it was -232296
    assert mod.loglike(start_params) > -1500


def test_start_params_trend_fixed():
    endog = macrodata.load_pandas().data["realdpi"].to_numpy()
    mod = sarimax.SARIMAX(endog, order=(2, 0, 0), trend="c")

    with mod.fix_params({"sigma2": 4234.0}):
        res = mod.fit(disp=False)

    assert res.llf > -1139.84

    # Start values are compared with the fixed parameters at their values. With
    # no autoregression, the constant of the moved estimates is far too small
    with mod.fix_params({"ar.L1": 0.0, "ar.L2": 0.0}):
        with pytest.warns(EstimationWarning, match="autoregressive"):
            start_params = mod.start_params

    assert_allclose(start_params[0], endog.mean(), rtol=0.01)


def test_loglike_near_unit_root():
    # The computed covariance of the initial state has positive variances and
    # a negative eigenvalue here. The loglikelihood from it was -26, far above
    # the maximum of -1139.83, and fits could end here. Its value is -7.35e7
    endog = macrodata.load_pandas().data["realdpi"].to_numpy()
    mod = sarimax.SARIMAX(endog, order=(2, 0, 0), trend="c")

    llf = mod.loglike(
        [-2581.752629830018, -2.7938528601723078e-08, 0.9999999720614712,
         3244827.470506901]
    )

    assert llf < -1139.84


def test_fit_constant_restores_parameterization():
    # The parameterization that `fit` uses is not kept, also if it fails
    rng = np.random.default_rng(911)
    mod = sarimax.SARIMAX(1000 + rng.normal(size=80), trend="c")
    unconstrained = mod.untransform_params([1.0, 0.5, 1.0])

    with pytest.raises(ValueError, match="method"):
        mod.fit(method="invalid", disp=False)

    assert_allclose(mod.untransform_params([1.0, 0.5, 1.0]), unconstrained)
    assert_allclose(unconstrained[0], 1.0)


@pytest.mark.parametrize("method", ["nm", "powell"])
def test_fit_constant_derivative_free(method):
    from statsmodels import datasets

    # Methods without derivatives take steps in proportion to the parameters,
    # so that the constant is not measured from the level of the data for them
    endog = datasets.macrodata.load_pandas().data["realint"].to_numpy()
    mod = sarimax.SARIMAX(endog, order=(1, 0, 0), trend="c")

    res = mod.fit(method=method, maxiter=5, disp=False, warn_convergence=False)

    desired = mod.untransform_params(mod.start_params)
    assert_allclose(res.mle_settings["start_params"], desired, rtol=1e-12)


@pytest.mark.parametrize("rounding", [False, True])
@pytest.mark.parametrize("order", [(3, 0, 1), (4, 1, 1), (6, 0, 2)])
def test_start_params_collinear_lags(order, rounding, monkeypatch):
    # The residuals that stand in for the MA terms are those of an AR(2 q)
    # model. All q lags of them are linear combinations of the lags of endog
    # if p >= 3 q. Whether the zero singular values were dropped depended on the
    # rounding, which differs between platforms: the starting parameters were
    # huge on Windows ARM64 and Pyodide, and the AR part was set to zero with a
    # warning.
    p, d, q = order
    rng = np.random.default_rng(20261224)
    if rounding:
        # errors of a few units in the last place, as on another platform
        pinv = np.linalg.pinv

        def pinv_rounding(a, **kwargs):
            ulps = rng.integers(-16, 17, size=a.shape)
            return pinv(a * (1 + ulps * np.finfo(float).eps), **kwargs)

        monkeypatch.setattr(np.linalg, "pinv", pinv_rounding)
    for _ in range(20):
        endog = rng.standard_normal(200)
        if d:
            endog = np.cumsum(endog)
        mod = sarimax.SARIMAX(endog, order=order, enforce_invertibility=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error", EstimationWarning)
            ar, ma = np.split(mod.start_params[:-1], [p])
        # The starting parameters with the smallest norm are orthogonal to the
        # combinations of the columns that are zero
        y = np.diff(endog) if d else endog
        x = np.column_stack([y[2 * q - i : -i] for i in range(1, 2 * q + 1)])
        ar_long = np.linalg.lstsq(x, y[2 * q :], rcond=None)[0]
        for i in range(q):
            combination = np.zeros(p)
            combination[i] = 1
            combination[i + 1 : i + 1 + 2 * q] = -ar_long
            assert_allclose(ma[i], combination @ ar, atol=1e-10)


@pytest.fixture(scope="module")
def r_forecasts():
    # From results/generate_results_sarimax_forecast.R
    path = current_path / "results" / "results_sarimax_forecast_R.csv"
    return pd.read_csv(path).groupby(["case", "name"])["value"].apply(np.asarray)


def _r_forecast_data():
    macro = macrodata.load_pandas().data
    infl_missing = macro["infl"].to_numpy(copy=True)
    infl_missing[[10, 49, 50, 51, 52, 53, 202]] = np.nan
    elec = 100 * np.log(elec_equip.load_pandas().data.iloc[:, 0].to_numpy())
    return macro, infl_missing, elec


def _r_forecast_case(case, desired, **kwargs):
    # Results of stats::arima at its own estimates. arima reports the mean of
    # the process and SARIMAX has the intercept, which is the mean multiplied
    # by the value of the autoregressive polynomial at one.
    macro, infl_missing, elec = _r_forecast_data()
    infl, tbilrate = macro["infl"].to_numpy(), macro["tbilrate"].to_numpy()
    coef = desired["coef"]
    forecast_kwds = {}
    if case == "arma_mean":
        endog, spec = infl, {"order": (2, 0, 1), "trend": "c"}
        params = np.r_[coef[3] * (1 - coef[0] - coef[1]), coef[:3]]
    elif case == "arima":
        endog, spec = 100 * np.log(macro["realgdp"].to_numpy()), {"order": (1, 1, 1)}
        params = coef
    elif case == "sarima":
        endog = elec
        spec = {"order": (0, 1, 1), "seasonal_order": (0, 1, 1, 12)}
        params = coef
    elif case == "seasonal_ar":
        endog = infl
        spec = {"order": (1, 0, 0), "seasonal_order": (1, 0, 1, 4), "trend": "c"}
        params = np.r_[coef[3] * (1 - coef[0]) * (1 - coef[1]), coef[:3]]
    elif case == "armax":
        endog = infl[:191]
        spec = {"order": (2, 0, 0), "exog": tbilrate[:191]}
        params = np.r_[coef[2], coef[:2]]
        forecast_kwds["exog"] = tbilrate[191:]
    else:
        endog, spec = infl_missing, {"order": (1, 0, 1), "trend": "c"}
        params = np.r_[coef[2] * (1 - coef[0]), coef[:2]]
    mod = sarimax.SARIMAX(endog, **spec, **kwargs)
    if not kwargs.get("concentrate_scale", False):
        params = np.r_[params, desired["sigma2"]]
    res = mod.smooth(params)
    return res, res.get_forecast(len(desired["pred"]), **forecast_kwds)


@pytest.mark.parametrize("concentrate_scale", [False, True])
@pytest.mark.parametrize(
    "case", ["arma_mean", "arima", "sarima", "seasonal_ar", "armax", "missing"]
)
def test_forecast_se_r_arima(case, concentrate_scale, r_forecasts):
    desired = r_forecasts[case]
    res, forecast = _r_forecast_case(case, desired, concentrate_scale=concentrate_scale)
    # With differencing both have an approximate diffuse prior, but on states
    # that are defined differently
    rtol = 1e-5 if case in ("arima", "sarima") else 1e-10
    if concentrate_scale:
        # The estimate of arima maximizes the concentrated likelihood
        assert_allclose(res.scale, desired["sigma2"][0], rtol=rtol)
    assert_allclose(res.llf, desired["llf"][0], rtol=rtol)
    assert_allclose(res.aic, desired["aic"][0], rtol=rtol)
    if case != "missing":
        # The sample size of R does not include the missing observations
        assert_allclose(res.bic, desired["bic"][0], rtol=rtol)
        assert_allclose(res.hqic, desired["hqic"][0], rtol=rtol)
    assert_allclose(forecast.predicted_mean, desired["pred"], rtol=2e-8)
    assert_allclose(forecast.se_mean, desired["se"], rtol=rtol)
    half_width = norm.ppf(0.9) * desired["se"]
    assert_allclose(
        forecast.conf_int(alpha=0.2),
        np.c_[desired["pred"] - half_width, desired["pred"] + half_width],
        atol=10 * rtol,
    )


def test_aicc_roots_r(r_forecasts):
    # aicc of forecast::Arima, moduli of polyroot
    desired = r_forecasts["arma_mean"]
    res, _ = _r_forecast_case("arma_mean", desired)
    assert_allclose(res.aicc, desired["aicc"][0], rtol=1e-10)
    assert_allclose(np.sort(np.abs(res.arroots)), desired["ar_modulus"], rtol=1e-10)
    assert_allclose(np.abs(res.maroots), desired["ma_modulus"], rtol=1e-10)


@pytest.mark.parametrize("case", ["arma_mean", "seasonal_ar", "armax"])
def test_residual_diagnostics_r(case, r_forecasts):
    desired = r_forecasts[case]
    res, _ = _r_forecast_case(case, desired)
    actual = res.test_serial_correlation("boxpierce", lags=[8], df_adjust=False)
    assert_allclose(actual[0, 0, 0], desired["boxpierce"][0], rtol=1e-10)
    assert_allclose(actual[0, 1, 0], desired["boxpierce_pvalue"][0], rtol=1e-10)
    actual = res.test_serial_correlation("ljungbox", lags=[8])
    assert_allclose(actual[0, 0, 0], desired["ljungbox"][0], rtol=1e-10)
    alternatives = ["increasing", "decreasing", "two-sided"]
    for use_f, key in [(True, "H_pvalue_f"), (False, "H_pvalue_chi2")]:
        for alternative, pvalue in zip(alternatives, desired[key], strict=True):
            stat, actual = res.test_heteroskedasticity(
                "breakvar", alternative=alternative, use_f=use_f
            )[0]
            if alternative == "decreasing":
                # The test uses the inverse ratio, F(m, m) if H is. That of
                # the chi-square approximation is not the same as its lower
                # tail in R, so that p-value is not compared.
                assert_allclose(stat, 1 / desired["H"][0], rtol=1e-10)
                if not use_f:
                    continue
            else:
                assert_allclose(stat, desired["H"][0], rtol=1e-10)
            assert_allclose(actual, pvalue, rtol=1e-9)


@pytest.mark.parametrize(
    "case, params",
    [
        ("measurement_error", [0.6, 0.3, -0.4, 1.5, 2]),
        ("state_regression", [0.5, 0.2, 5]),
        ("time_varying_regression", [0.5, 0.2, 0.01, 0.02, 4]),
        ("seasonal_state_regression", [0.5, 0.3, 5]),
    ],
)
def test_state_space_forms_kfas(case, params, r_forecasts):
    desired = r_forecasts[case]
    macro, endog, _ = _r_forecast_data()
    kwargs = {"order": (1, 0, 1)}
    if case == "measurement_error":
        kwargs = {"order": (2, 0, 1), "measurement_error": True}
    else:
        kwargs["exog"] = macro[["tbilrate", "unemp"]].to_numpy()
        kwargs["mle_regression"] = False
        kwargs["time_varying_regression"] = case == "time_varying_regression"
    if case == "seasonal_state_regression":
        endog = macro["infl"].to_numpy()
        kwargs.update(order=(1, 0, 0), seasonal_order=(1, 0, 0, 4))
    mod = sarimax.SARIMAX(endog, use_exact_diffuse=True, **kwargs)
    res = mod.smooth(params)
    d = res.nobs_diffuse
    assert_equal(d, desired["d"][0])
    # KFAS leaves out the constant of the loglikelihood in the diffuse periods
    llf = res.llf + d * 0.5 * np.log(2 * np.pi)
    assert_allclose(llf, desired["llf"][0], rtol=1e-10)
    if case == "measurement_error":
        return
    # The default approximate diffuse initialization gives the same smoothed
    # coefficients up to its finite prior variance
    mod_approx = sarimax.SARIMAX(endog, **kwargs)
    smoothed_approx = mod_approx.smooth(params).smoothed_state
    i = mod.state_names.index("beta.x1")
    nobs = len(desired["beta1"])
    for j in range(2):
        beta, var = desired[f"beta{j + 1}"], desired[f"beta_var{j + 1}"]
        assert_allclose(res.smoothed_state[i + j, :nobs], beta, rtol=1e-9)
        assert_allclose(res.smoothed_state_cov[i + j, i + j, :nobs], var, rtol=1e-9)
        assert_allclose(smoothed_approx[i + j, :nobs], beta, atol=1e-5)
    cov = res.smoothed_state_cov[i, i + 1, :nobs]
    assert_allclose(cov, desired["beta_cov"], rtol=1e-9)
