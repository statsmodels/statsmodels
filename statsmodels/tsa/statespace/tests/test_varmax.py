"""
Tests for VARMAX models

Author: Chad Fulton
License: Simplified-BSD
"""
from pathlib import Path
import re
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest

import statsmodels.iolib.summary
from statsmodels.iolib.summary import forg
from statsmodels.tools.sm_exceptions import (
    EstimationWarning,
    HessianInversionWarning,
)
from statsmodels.tsa.statespace import sarimax, varmax
from statsmodels.tsa.statespace.kalman_filter import FilterResults

from .results import results_varmax

current_path = Path(__file__).resolve().parent

var_path = Path("results").joinpath("results_var_stata.csv")
var_results = pd.read_csv(Path(current_path).joinpath(var_path))

varmax_path = Path("results").joinpath("results_varmax_stata.csv")
varmax_results = pd.read_csv(Path(current_path).joinpath(varmax_path))


class CheckVARMAX:
    """
    Test Vector Autoregression against Stata's `dfactor` code (Stata's
    `var` function uses OLS and not state space / MLE, so we cannot get
    equivalent log-likelihoods)
    """

    @pytest.mark.thread_unsafe
    def test_mle(self):
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            # Fit with all transformations
            # results = self.model.fit(method='powell', disp=-1)
            results = self.model.fit(maxiter=100, disp=False)
            # Fit now without transformations
            self.model.enforce_stationarity = False
            self.model.enforce_invertibility = False
            results = self.model.fit(
                results.params, method="nm", maxiter=1000, disp=False
            )
            self.model.enforce_stationarity = True
            self.model.enforce_invertibility = True
            assert_allclose(results.llf, self.results.llf, rtol=1e-5)

    @pytest.mark.smoke
    @pytest.mark.thread_unsafe
    def test_params(self):
        # Smoke test to make sure the start_params are well-defined and
        # lead to a well-defined model
        model = self.model

        model.filter(model.start_params)
        # Similarly a smoke test for param_names
        assert len(model.start_params) == len(model.param_names)

        # Finally make sure the transform and untransform do their job
        actual = model.transform_params(model.untransform_params(model.start_params))
        assert_allclose(actual, model.start_params)

        # Also in the case of enforce invertibility and stationarity = False
        model.enforce_stationarity = False
        model.enforce_invertibility = False
        actual = model.transform_params(model.untransform_params(model.start_params))

        model.enforce_stationarity = True
        model.enforce_invertibility = True
        assert_allclose(actual, model.start_params)

    @pytest.mark.smoke
    def test_results(self):
        # Smoke test for creating the summary
        self.results.summary()

        model = self.model
        # Test cofficient matrix creation
        #   (via a different, more direct, method)
        if model.k_ar > 0:
            params_ar = np.array(self.results.params[model._params_ar])
            coefficients = params_ar.reshape(model.k_endog, model.k_endog * model.k_ar)
            coefficient_matrices = np.array(
                [
                    coefficients[
                        : model.k_endog, i * model.k_endog : (i + 1) * model.k_endog
                    ]
                    for i in range(model.k_ar)
                ]
            )
            assert_equal(self.results.coefficient_matrices_var, coefficient_matrices)
        else:
            assert_equal(self.results.coefficient_matrices_var, None)
        if model.k_ma > 0:
            params_ma = np.array(self.results.params[model._params_ma])
            coefficients = params_ma.reshape(model.k_endog, model.k_endog * model.k_ma)

            coefficient_matrices = np.array(
                [
                    coefficients[
                        : model.k_endog, i * model.k_endog : (i + 1) * model.k_endog
                    ]
                    for i in range(model.k_ma)
                ]
            )
            assert_equal(self.results.coefficient_matrices_vma, coefficient_matrices)
        else:
            assert_equal(self.results.coefficient_matrices_vma, None)

    def test_loglike(self):
        assert_allclose(self.results.llf, self.true["loglike"], rtol=1e-6)

    def test_aic(self):
        # We only get 3 digits from Stata
        assert_allclose(self.results.aic, self.true["aic"], atol=3)

    def test_bic(self):
        # We only get 3 digits from Stata
        assert_allclose(self.results.bic, self.true["bic"], atol=3)

    def test_predict(self, end, atol=1e-6, **kwargs):
        # Tests predict + forecast
        assert_allclose(
            self.results.predict(end=end, **kwargs), self.true["predict"], atol=atol
        )

    def test_dynamic_predict(self, end, dynamic, atol=1e-6, **kwargs):
        # Tests predict + dynamic predict + forecast
        assert_allclose(
            self.results.predict(end=end, dynamic=dynamic, **kwargs),
            self.true["dynamic_predict"],
            atol=atol,
        )

    def test_standardized_forecasts_error(self):
        cython_sfe = self.results.standardized_forecasts_error
        self.results._standardized_forecasts_error = None
        python_sfe = self.results.standardized_forecasts_error
        assert_allclose(cython_sfe, python_sfe)


class CheckLutkepohl(CheckVARMAX):
    @classmethod
    def setup_class(
        cls,
        true,
        order,
        trend,
        error_cov_type,
        cov_type="approx",
        included_vars=("dln_inv", "dln_inc", "dln_consump"),
        **kwargs,
    ):
        cls.true = true
        # 1960:Q1 - 1982:Q4
        dta = pd.DataFrame(
            results_varmax.lutkepohl_data,
            columns=["inv", "inc", "consump"],
            index=pd.date_range("1960-01-01", "1982-10-01", freq="QS"),
        )

        dta["dln_inv"] = np.log(dta["inv"]).diff()
        dta["dln_inc"] = np.log(dta["inc"]).diff()
        dta["dln_consump"] = np.log(dta["consump"]).diff()

        endog = dta.loc["1960-04-01":"1978-10-01", list(included_vars)]

        cls.model = varmax.VARMAX(
            endog, order=order, trend=trend, error_cov_type=error_cov_type, **kwargs
        )

        cls.results = cls.model.smooth(true["params"], cov_type=cov_type)

    def test_predict(self, **kwargs):
        super().test_predict(end="1982-10-01", **kwargs)

    def test_dynamic_predict(self, **kwargs):
        super().test_dynamic_predict(end="1982-10-01", dynamic="1961-01-01", **kwargs)


class TestVAR(CheckLutkepohl):
    @classmethod
    def setup_class(cls):
        true = results_varmax.lutkepohl_var1.copy()
        true["predict"] = var_results.iloc[1:][["predict_1", "predict_2", "predict_3"]]
        true["dynamic_predict"] = var_results.iloc[1:][
            ["dyn_predict_1", "dyn_predict_2", "dyn_predict_3"]
        ]
        super().setup_class(
            true, order=(1, 0), trend="n", error_cov_type="unstructured"
        )

    @pytest.mark.thread_unsafe
    def test_bse_approx(self):
        bse = self.results._cov_params_approx().diagonal() ** 0.5
        assert_allclose(bse**2, self.true["var_oim"], atol=1e-4)

    @pytest.mark.thread_unsafe
    def test_bse_oim(self):
        bse = self.results._cov_params_oim().diagonal() ** 0.5
        assert_allclose(bse**2, self.true["var_oim"], atol=1e-2)

    def test_summary(self):
        summary = self.results.summary()
        tables = [str(table) for table in summary.tables]
        params = self.true["params"]

        # Check the model overview table
        assert re.search(r"Model:.*VAR\(1\)", tables[0])

        # For each endogenous variable, check the output
        for i in range(self.model.k_endog):
            offset = i * self.model.k_endog
            table = tables[i + 2]

            # -> Make sure we have the right table / table name
            name = self.model.endog_names[i]
            assert re.search(f"Results for equation {name}", table)

            # -> Make sure it's the right size
            assert len(table.split("\n")) == 8

            # -> Check that we have the right coefficients
            assert re.search(f"L1.dln_inv +{params[offset + 0]:.4f}", table)
            assert re.search(f"L1.dln_inc +{params[offset + 1]:.4f}", table)
            assert re.search(f"L1.dln_consump +{params[offset + 2]:.4f}", table)

        # Test the error covariance matrix table
        table = tables[-1]
        assert re.search("Error covariance matrix", table)
        assert len(table.split("\n")) == 11

        params = params[self.model._params_state_cov]
        names = self.model.param_names[self.model._params_state_cov]
        for i in range(len(names)):
            assert re.search(f"{names[i]} +{params[i]:.4f}", table)


class TestVAR_diagonal(CheckLutkepohl):
    @classmethod
    def setup_class(cls):
        true = results_varmax.lutkepohl_var1_diag.copy()
        true["predict"] = var_results.iloc[1:][
            ["predict_diag1", "predict_diag2", "predict_diag3"]
        ]
        true["dynamic_predict"] = var_results.iloc[1:][
            ["dyn_predict_diag1", "dyn_predict_diag2", "dyn_predict_diag3"]
        ]
        super().setup_class(true, order=(1, 0), trend="n", error_cov_type="diagonal")

    @pytest.mark.thread_unsafe
    def test_bse_approx(self):
        bse = self.results._cov_params_approx().diagonal() ** 0.5
        assert_allclose(bse**2, self.true["var_oim"], atol=1e-5)

    @pytest.mark.thread_unsafe
    def test_bse_oim(self):
        bse = self.results._cov_params_oim().diagonal() ** 0.5
        assert_allclose(bse**2, self.true["var_oim"], atol=1e-2)

    def test_summary(self):
        summary = self.results.summary()
        tables = [str(table) for table in summary.tables]
        params = self.true["params"]

        # Check the model overview table
        assert re.search(r"Model:.*VAR\(1\)", tables[0])

        # For each endogenous variable, check the output
        for i in range(self.model.k_endog):
            offset = i * self.model.k_endog
            table = tables[i + 2]

            # -> Make sure we have the right table / table name
            name = self.model.endog_names[i]
            assert re.search(f"Results for equation {name}", table)

            # -> Make sure it's the right size
            assert len(table.split("\n")) == 8

            # -> Check that we have the right coefficients
            assert re.search(f"L1.dln_inv +{params[offset + 0]:.4f}", table)
            assert re.search(f"L1.dln_inc +{params[offset + 1]:.4f}", table)
            assert re.search(f"L1.dln_consump +{params[offset + 2]:.4f}", table)

        # Test the error covariance matrix table
        table = tables[-1]
        assert re.search("Error covariance matrix", table)
        assert len(table.split("\n")) == 8

        params = params[self.model._params_state_cov]
        names = self.model.param_names[self.model._params_state_cov]
        for i in range(len(names)):
            assert re.search(f"{names[i]} +{params[i]:.4f}", table)


class TestVAR_measurement_error(CheckLutkepohl):
    """
    Notes
    -----
    There does not appear to be a way to get Stata to estimate a VAR with
    measurement errors. Thus this test is mostly a smoke test that measurement
    errors are setup correctly: it uses the same params from TestVAR_diagonal
    and sets the measurement errors variance params to zero to check that the
    loglike and predict are the same.

    It also checks that the state-space representation with positive
    measurement errors is correct.
    """

    @classmethod
    def setup_class(cls):
        true = results_varmax.lutkepohl_var1_diag_meas.copy()
        true["predict"] = var_results.iloc[1:][
            ["predict_diag1", "predict_diag2", "predict_diag3"]
        ]
        true["dynamic_predict"] = var_results.iloc[1:][
            ["dyn_predict_diag1", "dyn_predict_diag2", "dyn_predict_diag3"]
        ]
        # The measurement error variances are zero, on the bound of their
        # range, where the covariance matrix is not positive semidefinite
        with pytest.warns(
            HessianInversionWarning, match="Covariance matrix is not positive"
        ):
            super().setup_class(
                true,
                order=(1, 0),
                trend="n",
                error_cov_type="diagonal",
                measurement_error=True,
            )

        # Create another filter results with positive measurement errors
        cls.true_measurement_error_variances = [1.0, 2.0, 3.0]
        params = np.r_[true["params"][:-3], cls.true_measurement_error_variances]
        cls.results2 = cls.model.smooth(params)

    def test_mle(self):
        # With the additional measurment error parameters, this would not be
        # a meaningful test
        pass

    def test_bse_approx(self):
        # This would just test the same thing
        # as TestVAR_diagonal.test_bse_approx
        pass

    def test_bse_oim(self):
        # This would just test the same thing as TestVAR_diagonal.test_bse_oim
        pass

    def test_aic(self):
        # Since the measurement error is added, the number
        # of parameters, and hence the aic and bic, will be off
        pass

    def test_bic(self):
        # Since the measurement error is added, the number
        # of parameters, and hence the aic and bic, will be off
        pass

    def test_representation(self):
        # Test that the state space representation in the measurement error
        # case is correct
        for name in self.model.ssm.shapes.keys():
            if name == "obs":
                pass
            elif name == "obs_cov":
                actual = self.results2.filter_results.obs_cov
                desired = np.diag(self.true_measurement_error_variances)[
                    :, :, np.newaxis
                ]
                assert_equal(actual, desired)
            else:
                assert_equal(
                    getattr(self.results2.filter_results, name),
                    getattr(self.results.filter_results, name),
                )

    def test_summary(self):
        summary = self.results.summary()
        tables = [str(table) for table in summary.tables]
        params = self.true["params"]

        # Check the model overview table
        assert re.search(r"Model:.*VAR\(1\)", tables[0])

        # For each endogenous variable, check the output
        for i in range(self.model.k_endog):
            offset = i * self.model.k_endog
            table = tables[i + 2]

            # -> Make sure we have the right table / table name
            name = self.model.endog_names[i]
            assert re.search(f"Results for equation {name}", table)

            # -> Make sure it's the right size
            assert len(table.split("\n")) == 9

            # -> Check that we have the right coefficients
            assert re.search(f"L1.dln_inv +{params[offset + 0]:.4f}", table)
            assert re.search(f"L1.dln_inc +{params[offset + 1]:.4f}", table)
            assert re.search(f"L1.dln_consump +{params[offset + 2]:.4f}", table)
            meas_var = params[i - self.model.k_endog]
            assert re.search(f"measurement_variance +{meas_var:.4g}", table)

        # Test the error covariance matrix table
        table = tables[-1]
        assert re.search("Error covariance matrix", table)
        assert len(table.split("\n")) == 8

        params = params[self.model._params_state_cov]
        names = self.model.param_names[self.model._params_state_cov]
        for i in range(len(names)):
            assert re.search(f"{names[i]} +{params[i]:.4f}", table)


class TestVAR_obs_intercept(CheckLutkepohl):
    @classmethod
    def setup_class(cls):
        true = results_varmax.lutkepohl_var1_obs_intercept.copy()
        true["predict"] = var_results.iloc[1:][
            ["predict_int1", "predict_int2", "predict_int3"]
        ]
        true["dynamic_predict"] = var_results.iloc[1:][
            ["dyn_predict_int1", "dyn_predict_int2", "dyn_predict_int3"]
        ]
        super().setup_class(
            true,
            order=(1, 0),
            trend="n",
            error_cov_type="diagonal",
            obs_intercept=true["obs_intercept"],
        )

    @pytest.mark.thread_unsafe
    def test_bse_approx(self):
        bse = self.results._cov_params_approx().diagonal() ** 0.5
        assert_allclose(bse**2, self.true["var_oim"], atol=1e-4)

    @pytest.mark.thread_unsafe
    def test_bse_oim(self):
        bse = self.results._cov_params_oim().diagonal() ** 0.5
        assert_allclose(bse**2, self.true["var_oim"], atol=1e-2)

    def test_aic(self):
        # Since the obs_intercept is added in an ad-hoc way here, the number
        # of parameters, and hence the aic and bic, will be off
        pass

    def test_bic(self):
        # Since the obs_intercept is added in an ad-hoc way here, the number
        # of parameters, and hence the aic and bic, will be off
        pass


class TestVAR_exog(CheckLutkepohl):
    # Note: unlike the other tests in this file, this is against the Stata
    # var function rather than the Stata dfactor function
    @classmethod
    def setup_class(cls):
        true = results_varmax.lutkepohl_var1_exog.copy()
        true["predict"] = var_results.iloc[1:76][
            ["predict_exog1_1", "predict_exog1_2", "predict_exog1_3"]
        ]
        true["predict"].iloc[0, :] = 0
        true["fcast"] = var_results.iloc[76:][
            ["fcast_exog1_dln_inv", "fcast_exog1_dln_inc", "fcast_exog1_dln_consump"]
        ]
        exog = np.arange(75) + 2
        super().setup_class(
            true,
            order=(1, 0),
            trend="n",
            error_cov_type="unstructured",
            exog=exog,
            initialization="approximate_diffuse",
            loglikelihood_burn=1,
        )

    def test_mle(self):
        pass

    def test_aic(self):
        # Stata's var calculates AIC differently
        pass

    def test_bic(self):
        # Stata's var calculates BIC differently
        pass

    @pytest.mark.thread_unsafe
    def test_bse_approx(self):
        # Exclude the covariance cholesky terms
        bse = self.results._cov_params_approx().diagonal() ** 0.5
        assert_allclose(bse[:-6] ** 2, self.true["var_oim"], atol=1e-5)

    @pytest.mark.thread_unsafe
    def test_bse_oim(self):
        # Exclude the covariance cholesky terms
        bse = self.results._cov_params_oim().diagonal() ** 0.5
        assert_allclose(bse[:-6] ** 2, self.true["var_oim"], atol=1e-5)

    def test_predict(self):
        super(CheckLutkepohl, self).test_predict(end="1978-10-01", atol=1e-3)

    def test_dynamic_predict(self):
        # Stata's var cannot subsequently use dynamic
        pass

    @pytest.mark.thread_unsafe
    def test_forecast(self):
        # Tests forecast
        exog = (np.arange(75, 75 + 16) + 2)[:, np.newaxis]

        # Test it through the results class wrapper
        desired = self.results.forecast(steps=16, exog=exog)
        assert_allclose(desired, self.true["fcast"], atol=1e-6)

        # Test it directly (i.e., without the wrapping done in
        # VARMAXResults.get_prediction which converts exog to state_intercept)
        # beta = self.results.params[-9:-6]
        # state_intercept = np.concatenate([
        #     exog*beta[0], exog*beta[1], exog*beta[2]], axis=1).T
        # desired = mlemodel.MLEResults.get_prediction(
        #     self.results._results, start=75, end=75+15,
        #     state_intercept=state_intercept).predicted_mean
        # assert_allclose(desired, self.true['fcast'], atol=1e-6)

    def test_summary(self):
        summary = self.results.summary()
        tables = [str(table) for table in summary.tables]
        params = self.true["params"]

        # Check the model overview table
        assert re.search(r"Model:.*VARX\(1\)", tables[0])

        # For each endogenous variable, check the output
        for i in range(self.model.k_endog):
            offset = i * self.model.k_endog
            table = tables[i + 2]

            # -> Make sure we have the right table / table name
            name = self.model.endog_names[i]
            assert re.search(f"Results for equation {name}", table)

            # -> Make sure it's the right size
            assert len(table.split("\n")) == 9

            # -> Check that we have the right coefficients
            assert re.search(f"L1.dln_inv +{params[offset + 0]:.4f}", table)
            assert re.search(f"L1.dln_inc +{params[offset + 1]:.4f}", table)
            assert re.search(f"L1.dln_consump +{params[offset + 2]:.4f}", table)
            assert re.search(
                "beta.x1 +" + forg(params[self.model._params_regression][i], prec=4),
                table,
            )

        # Test the error covariance matrix table
        table = tables[-1]
        assert re.search("Error covariance matrix", table)
        assert len(table.split("\n")) == 11

        params = params[self.model._params_state_cov]
        names = self.model.param_names[self.model._params_state_cov]
        for i in range(len(names)):
            assert re.search(f"{names[i]} +{params[i]:.4f}", table)


class TestVAR_exog2(CheckLutkepohl):
    # This is a regression test, to make sure that the setup with multiple exog
    # works correctly. The params are from Stata, but the loglike is from
    # this model. Likely the small discrepancy (see the results file) is from
    # the approximate diffuse initialization.
    @classmethod
    def setup_class(cls):
        true = results_varmax.lutkepohl_var1_exog2.copy()
        true["predict"] = var_results.iloc[1:76][
            ["predict_exog2_1", "predict_exog2_2", "predict_exog2_3"]
        ]
        true["predict"].iloc[0, :] = 0
        true["fcast"] = var_results.iloc[76:][
            ["fcast_exog2_dln_inv", "fcast_exog2_dln_inc", "fcast_exog2_dln_consump"]
        ]
        exog = np.c_[np.ones((75, 1)), (np.arange(75) + 2)[:, np.newaxis]]
        super().setup_class(
            true,
            order=(1, 0),
            trend="n",
            error_cov_type="unstructured",
            exog=exog,
            initialization="approximate_diffuse",
            loglikelihood_burn=1,
        )

    def test_mle(self):
        pass

    def test_aic(self):
        pass

    def test_bic(self):
        pass

    def test_bse_approx(self):
        pass

    def test_bse_oim(self):
        pass

    def test_predict(self):
        super(CheckLutkepohl, self).test_predict(end="1978-10-01", atol=1e-3)

    def test_dynamic_predict(self):
        # Stata's var cannot subsequently use dynamic
        pass

    @pytest.mark.thread_unsafe
    def test_forecast(self):
        # Tests forecast
        exog = np.c_[np.ones((16, 1)), (np.arange(75, 75 + 16) + 2)[:, np.newaxis]]

        desired = self.results.forecast(steps=16, exog=exog)
        assert_allclose(desired, self.true["fcast"], atol=1e-6)


class TestVAR2(CheckLutkepohl):
    @classmethod
    def setup_class(cls):
        true = results_varmax.lutkepohl_var2.copy()
        true["predict"] = var_results.iloc[1:][["predict_var2_1", "predict_var2_2"]]
        true["dynamic_predict"] = var_results.iloc[1:][
            ["dyn_predict_var2_1", "dyn_predict_var2_2"]
        ]
        super().setup_class(
            true,
            order=(2, 0),
            trend="n",
            error_cov_type="unstructured",
            included_vars=["dln_inv", "dln_inc"],
        )

    @pytest.mark.thread_unsafe
    def test_bse_approx(self):
        # Exclude the covariance cholesky terms
        bse = self.results._cov_params_approx().diagonal() ** 0.5
        assert_allclose(bse[:-3] ** 2, self.true["var_oim"][:-3], atol=1e-5)

    @pytest.mark.thread_unsafe
    def test_bse_oim(self):
        # Exclude the covariance cholesky terms
        bse = self.results._cov_params_oim().diagonal() ** 0.5
        assert_allclose(bse[:-3] ** 2, self.true["var_oim"][:-3], atol=1e-2)

    def test_summary(self):
        summary = self.results.summary()
        tables = [str(table) for table in summary.tables]
        params = self.true["params"]

        # Check the model overview table
        assert re.search(r"Model:.*VAR\(2\)", tables[0])

        # For each endogenous variable, check the output
        for i in range(self.model.k_endog):
            offset = i * self.model.k_endog * self.model.k_ar
            table = tables[i + 2]

            # -> Make sure we have the right table / table name
            name = self.model.endog_names[i]
            assert re.search(f"Results for equation {name}", table)

            # -> Make sure it's the right size
            assert len(table.split("\n")) == 9

            # -> Check that we have the right coefficients
            assert re.search(f"L1.dln_inv +{params[offset + 0]:.4f}", table)
            assert re.search(f"L1.dln_inc +{params[offset + 1]:.4f}", table)
            assert re.search(f"L2.dln_inv +{params[offset + 2]:.4f}", table)
            assert re.search(f"L2.dln_inc +{params[offset + 3]:.4f}", table)

        # Test the error covariance matrix table
        table = tables[-1]
        assert re.search("Error covariance matrix", table)
        assert len(table.split("\n")) == 8

        params = params[self.model._params_state_cov]
        names = self.model.param_names[self.model._params_state_cov]
        for i in range(len(names)):
            assert re.search(f"{names[i]} +{params[i]:.4f}", table)


class CheckFREDManufacturing(CheckVARMAX):
    @classmethod
    def setup_class(
        cls, true, order, trend, error_cov_type, cov_type="approx", **kwargs
    ):
        cls.true = true
        # 1960:Q1 - 1982:Q4
        path = Path(current_path).joinpath("results", "manufac.dta")
        with Path(path).open("rb") as test_data:
            dta = pd.read_stata(test_data)
        dta.index = pd.DatetimeIndex(dta.month, freq="MS")
        dta["dlncaputil"] = dta["lncaputil"].diff()
        dta["dlnhours"] = dta["lnhours"].diff()

        endog = dta.loc["1972-02-01":, ["dlncaputil", "dlnhours"]]

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            cls.model = varmax.VARMAX(
                endog, order=order, trend=trend, error_cov_type=error_cov_type, **kwargs
            )

        cls.results = cls.model.smooth(true["params"], cov_type=cov_type)


class CheckFREDRestricted(CheckFREDManufacturing):
    # Stata estimates restricted models. cls.model is generic, with zeros in
    # some params, so the tests below fix the zeros.

    @classmethod
    def setup_class(cls, true, order, **kwargs):
        super().setup_class(true, order, **kwargs)
        params = np.asarray(true["params"])
        cls.free = params != 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", EstimationWarning)
            cls.restricted = varmax.VARMAX(
                cls.model.data.orig_endog,
                order=order,
                enforce_stationarity=False,
                enforce_invertibility=False,
                **kwargs,
            )
        names = np.asarray(cls.restricted.param_names)[~cls.free]
        cls.fixed = dict.fromkeys(names, 0.0)
        with cls.restricted.fix_params(cls.fixed):
            cls.res_restricted = cls.restricted.smooth(params[cls.free])
        cls.var_oim = np.asarray(true["var_oim"])[cls.free]

    @pytest.mark.thread_unsafe
    def test_mle(self):
        with self.restricted.fix_params(self.fixed):
            res = self.restricted.fit(method="nm", maxiter=1000, disp=False)
            start_params = np.asarray(res.params)[self.free]
            res = self.restricted.fit(start_params, maxiter=1000, disp=False)
        assert_allclose(res.llf, self.true["loglike"], rtol=1e-7)

    @pytest.mark.thread_unsafe
    def test_bse_approx(self):
        var = np.diag(self.res_restricted._cov_params_approx())[self.free]
        assert_allclose(var, self.var_oim, rtol=1e-3)

    @pytest.mark.thread_unsafe
    def test_bse_oim(self):
        # The information matrix is another estimate of the covariance
        var = np.diag(self.res_restricted._cov_params_oim())[self.free]
        assert_allclose(var, self.var_oim, rtol=0.5)

    def test_aic(self):
        assert_allclose(self.res_restricted.aic, self.true["aic"], atol=1e-3)

    def test_bic(self):
        assert_allclose(self.res_restricted.bic, self.true["bic"], atol=1e-3)


class TestVARMA(CheckFREDRestricted):
    """
    Test against the sspace VARMA example with some params set to zeros.
    """

    @classmethod
    def setup_class(cls):
        true = results_varmax.fred_varma11.copy()
        true["predict"] = varmax_results.iloc[1:][
            ["predict_varma11_1", "predict_varma11_2"]
        ]
        true["dynamic_predict"] = varmax_results.iloc[1:][
            ["dyn_predict_varma11_1", "dyn_predict_varma11_2"]
        ]

        super().setup_class(true, order=(1, 1), trend="n", error_cov_type="diagonal")

    def test_predict(self):
        super().test_predict(end="2009-05-01", atol=1e-4)

    def test_dynamic_predict(self):
        super().test_dynamic_predict(end="2009-05-01", dynamic="2000-01-01")

    def test_summary(self):
        summary = self.results.summary()
        tables = [str(table) for table in summary.tables]
        params = self.true["params"]

        # Check the model overview table
        assert re.search(r"Model:.*VARMA\(1,1\)", tables[0])

        # For each endogenous variable, check the output
        for i in range(self.model.k_endog):
            offset_ar = i * self.model.k_endog
            offset_ma = self.model.k_endog**2 * self.model.k_ar + i * self.model.k_endog
            table = tables[i + 2]

            # -> Make sure we have the right table / table name
            name = self.model.endog_names[i]
            assert re.search(f"Results for equation {name}", table)

            # -> Make sure it's the right size
            assert len(table.split("\n")) == 9

            # -> Check that we have the right coefficients
            assert re.search(
                "L1.dlncaputil +" + forg(params[offset_ar + 0], prec=4), table
            )
            assert re.search(
                "L1.dlnhours +" + forg(params[offset_ar + 1], prec=4), table
            )
            assert re.search(
                r"L1.e\(dlncaputil\) +" + forg(params[offset_ma + 0], prec=4), table
            )
            assert re.search(
                r"L1.e\(dlnhours\) +" + forg(params[offset_ma + 1], prec=4), table
            )

        # Test the error covariance matrix table
        table = tables[-1]
        assert re.search("Error covariance matrix", table)
        assert len(table.split("\n")) == 7

        params = params[self.model._params_state_cov]
        names = self.model.param_names[self.model._params_state_cov]
        for i in range(len(names)):
            assert re.search(f"{names[i]} +{forg(params[i], prec=4)}", table)


class TestVMA1(CheckFREDRestricted):
    """
    Test against the sspace VARMA example with some params set to zeros.
    """

    @classmethod
    def setup_class(cls):
        true = results_varmax.fred_vma1.copy()
        true["predict"] = varmax_results.iloc[1:][["predict_vma1_1", "predict_vma1_2"]]
        true["dynamic_predict"] = varmax_results.iloc[1:][
            ["dyn_predict_vma1_1", "dyn_predict_vma1_2"]
        ]

        super().setup_class(true, order=(0, 1), trend="n", error_cov_type="diagonal")

    def test_predict(self):
        super().test_predict(end="2009-05-01", atol=1e-4)

    def test_dynamic_predict(self):
        super().test_dynamic_predict(end="2009-05-01", dynamic="2000-01-01")


def test_specifications():
    # Tests for model specification and state space creation
    endog = np.arange(20).reshape(10, 2)
    exog = np.arange(10)
    exog2 = pd.Series(exog, index=pd.date_range("2000-01-01", "2009-01-01", freq="YS"))

    # Test successful model creation
    varmax.VARMAX(endog, exog=exog, order=(1, 0))

    # Test successful model creation with pandas exog
    varmax.VARMAX(endog, exog=exog2, order=(1, 0))


def test_misspecifications():
    varmax.__warningregistry__ = {}

    # Tests for model specification and misspecification exceptions
    endog = np.arange(20).reshape(10, 2)

    # Bad trend specification
    with pytest.raises(ValueError):
        varmax.VARMAX(endog, order=(1, 0), trend="")

    # Bad error_cov_type specification
    with pytest.raises(ValueError):
        varmax.VARMAX(endog, order=(1, 0), error_cov_type="")

    # Bad order specification
    with pytest.raises(ValueError):
        varmax.VARMAX(endog, order=(0, 0))

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        varmax.VARMAX(endog, order=(1, 1))

    # Warning with VARMA specification
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")

        varmax.VARMAX(endog, order=(1, 1))

        message = (
            "Estimation of VARMA(p,q) models is not generically robust,"
            " due especially to identification issues."
        )
        assert str(w[0].message) == message

    warnings.resetwarnings()


def test_misc_exog():
    # Tests for missing data
    nobs = 20
    k_endog = 2
    rs = np.random.RandomState(1208)
    endog = rs.normal(size=(nobs, k_endog))
    endog[:4, 0] = np.nan
    endog[2:6, 1] = np.nan
    exog1 = rs.normal(size=(nobs, 1))
    exog2 = rs.normal(size=(nobs, 2))

    index = pd.date_range("1970-01-01", freq="QS", periods=nobs)
    endog_pd = pd.DataFrame(endog, index=index)
    exog1_pd = pd.Series(exog1.squeeze(), index=index)
    exog2_pd = pd.DataFrame(exog2, index=index)

    models = [
        varmax.VARMAX(endog, exog=exog1, order=(1, 0)),
        varmax.VARMAX(endog, exog=exog2, order=(1, 0)),
        varmax.VARMAX(endog_pd, exog=exog1_pd, order=(1, 0)),
        varmax.VARMAX(endog_pd, exog=exog2_pd, order=(1, 0)),
    ]

    for mod in models:
        # Smoke tests
        assert isinstance(mod.start_params, np.ndarray)
        res = mod.fit(disp=False)
        assert isinstance(res.summary(), statsmodels.iolib.summary.Summary)
        typ = (
            pd.DataFrame
            if isinstance(mod.data.orig_endog, pd.DataFrame)
            else np.ndarray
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
        varmax.VARMAX(endog, exog=np.zeros((10, 4)), order=(1, 0))


def test_predict_custom_index():
    rs = np.random.RandomState(328423)
    endog = pd.DataFrame(rs.normal(size=(50, 2)))
    mod = varmax.VARMAX(endog, order=(1, 0))
    res = mod.smooth(mod.start_params)
    out = res.predict(start=1, end=1, index=["a"])
    assert out.index.equals(pd.Index(["a"]))


def test_forecast_exog():
    # Test forecasting with various shapes of `exog`
    nobs = 100
    endog = np.ones((nobs, 2)) * 2.0
    exog = np.ones(nobs)

    mod = varmax.VARMAX(endog, order=(1, 0), exog=exog, trend="n")
    res = mod.smooth(np.r_[[0] * 4, 2.0, 2.0, 1, 0, 1])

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
        "order",
        "trend",
        "error_cov_type",
        "measurement_error",
        "enforce_stationarity",
        "enforce_invertibility",
        "k_params",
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
        assert_equal(getattr(mod2, attr), getattr(mod, attr))

    for attr in ssm_attrs:
        assert_equal(getattr(mod2.ssm, attr), getattr(mod.ssm, attr))

    assert_equal(mod2._get_init_kwds(), mod._get_init_kwds())


def test_recreate_model():
    nobs = 100
    endog = np.ones((nobs, 3)) * 2.0
    exog = np.ones(nobs)

    orders = [(1, 0), (1, 1)]
    trends = ["t", "n"]
    error_cov_types = ["diagonal", "unstructured"]
    measurement_errors = [False, True]
    enforce_stationarities = [False, True]
    enforce_invertibilities = [False, True]

    import itertools

    names = [
        "order",
        "trend",
        "error_cov_type",
        "measurement_error",
        "enforce_stationarity",
        "enforce_invertibility",
    ]
    for element in itertools.product(
        orders,
        trends,
        error_cov_types,
        measurement_errors,
        enforce_stationarities,
        enforce_invertibilities,
    ):
        kwargs = dict(zip(names, element, strict=True))

        with warnings.catch_warnings(record=False):
            warnings.simplefilter("ignore")
            mod = varmax.VARMAX(endog, exog=exog, **kwargs)
            mod2 = varmax.VARMAX(endog, exog=exog, **mod._get_init_kwds())
        check_equivalent_models(mod, mod2)


def test_append_after_extend_trend_offset():
    endog = np.arange(24.0).reshape(12, 2)
    mod = varmax.VARMAX(endog[:6], order=(1, 0), trend="t", error_cov_type="diagonal")
    # With zero AR coefficients, E[y_t | y_{t-1}] = (t, 2t), starting at t=1.
    res = mod.filter([1, 2, 0, 0, 0, 0, 1, 1])
    extended = res.extend(endog[6:9])
    appended = extended.append(endog[9:])
    assert_allclose(appended.forecast(2), [[13, 26], [14, 28]], rtol=1e-12)

    # Applying to the same six periods also starts the trend at t=7.
    applied = extended.apply(endog[6:])
    assert_allclose(applied.forecast(2), [[13, 26], [14, 28]], rtol=1e-12)
    restarted = extended.apply(endog[6:], trend_offset=1)
    assert_allclose(restarted.forecast(2), [[7, 14], [8, 16]], rtol=1e-12)


@pytest.mark.filterwarnings(
    "ignore:Estimation of VARMA:statsmodels.tools.sm_exceptions.EstimationWarning"
)
@pytest.mark.parametrize("trend", ["t", "ct"])
def test_clone_trend_offset_exog_ma(trend):
    # The trend offset must survive append and apply when the model also has
    # an exog regressor and a moving average term. The expected values come
    # from models that are built with the offset directly or that filter the
    # whole sample, all at the same parameters, so clone is not used for them.
    rng = np.random.default_rng(20261128)
    endog = rng.standard_normal((12, 2))
    exog = rng.standard_normal((14, 1))
    values = {
        "intercept.y1": 0.5,
        "drift.y1": 0.4,
        "intercept.y2": -0.3,
        "drift.y2": -0.2,
        "L1.y1.y1": 0.4,
        "L1.y2.y1": 0.1,
        "L1.y1.y2": 0.0,
        "L1.y2.y2": 0.3,
        "L1.e(y1).y1": 0.2,
        "L1.e(y2).y1": 0.0,
        "L1.e(y1).y2": 0.1,
        "L1.e(y2).y2": 0.3,
        "beta.x1.y1": 0.7,
        "beta.x1.y2": -0.4,
        "sigma2.y1": 1.0,
        "sigma2.y2": 0.5,
    }
    kwargs = {"order": (1, 1), "trend": trend, "error_cov_type": "diagonal"}

    def make(stop, start=0, **extra):
        return varmax.VARMAX(
            endog[start:stop], exog=exog[start:stop], **kwargs, **extra
        )

    mod = make(6)
    params = [values[name] for name in mod.param_names]
    future = exog[12:]

    # Filtering the first twelve periods in one go is the benchmark for
    # extend followed by append, which continue from the filtered state.
    expected = make(12).filter(params).forecast(2, exog=future)
    extended = mod.filter(params).extend(endog[6:9], exog=exog[6:9])
    appended = extended.append(endog[9:12], exog=exog[9:12])
    assert appended.model.trend_offset == 7
    assert_allclose(appended.forecast(2, exog=future), expected, rtol=1e-10)

    # apply restarts the filter with the stationary initial state (a clone of
    # extended would otherwise keep its known state), so the benchmark is a
    # model of the last six periods whose trend starts at t=7.
    applied = extended.apply(
        endog[6:12], exog=exog[6:12], initialization="stationary"
    )
    expected = make(12, start=6, trend_offset=7).filter(params)
    assert applied.model.trend_offset == 7
    assert_allclose(
        applied.forecast(2, exog=future),
        expected.forecast(2, exog=future),
        rtol=1e-10,
    )


def test_append_results():
    endog = np.arange(200).reshape(100, 2)
    exog = np.ones(100)
    params = [0.1, 0.2, 0.5, -0.1, 0.0, 0.2, 1.0, 2.0, 1.0, 0.0, 1.0]

    mod1 = varmax.VARMAX(endog, order=(1, 0), trend="t", exog=exog)
    res1 = mod1.smooth(params)

    mod2 = varmax.VARMAX(endog[:50], order=(1, 0), trend="t", exog=exog[:50])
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


@pytest.mark.parametrize("trend", ["n", "c", "ct"])
@pytest.mark.parametrize("forecast", [True, False])
def test_extend_results(trend, forecast):
    endog = np.arange(200).reshape(100, 2)
    trend_params = []
    if trend == "c":
        trend_params = [0.1, 0.2]
    if trend == "ct":
        trend_params = [0.1, 0.2, 1.0, 2.0]
    params = np.r_[trend_params, 0.5, -0.1, 0.0, 0.2, 1.0, 0.0, 1.0]

    mod1 = varmax.VARMAX(endog, order=(1, 0), trend=trend)
    res1 = mod1.smooth(params)
    if forecast:
        # Call `forecast` to trigger the _set_final_exog and
        # _set_final_predicted_state context managers
        res1.forecast()

    mod2 = mod1.clone(endog[:50])
    res2 = mod2.smooth(params)
    if forecast:
        # Call `forecast` to trigger the _set_final_exog and
        # _set_final_predicted_state context managers
        res2.forecast()
    res3 = res2.extend(endog[50:])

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
        assert_allclose(getattr(res3, attr), desired, atol=1e-12)

    assert_allclose(res3.forecast(10), res1.forecast(10))


def test_extend_results_exog():
    endog = np.arange(200).reshape(100, 2)
    exog = np.ones(100)
    params = [0.1, 0.2, 0.5, -0.1, 0.0, 0.2, 1.0, 2.0, 1.0, 0.0, 1.0]

    mod1 = varmax.VARMAX(endog, order=(1, 0), trend="t", exog=exog)
    res1 = mod1.smooth(params)

    mod2 = varmax.VARMAX(endog[:50], order=(1, 0), trend="t", exog=exog[:50])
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


def test_apply_results():
    endog = np.arange(200).reshape(100, 2)
    exog = np.ones(100)
    params = [0.1, 0.2, 0.5, -0.1, 0.0, 0.2, 1.0, 2.0, 1.0, 0.0, 1.0]

    mod1 = varmax.VARMAX(endog[:50], order=(1, 0), trend="t", exog=exog[:50])
    res1 = mod1.smooth(params)

    mod2 = varmax.VARMAX(endog[50:], order=(1, 0), trend="t", exog=exog[50:])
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


def test_vma1_exog():
    # Test the VMAX(1) case against univariate MAX(1) models
    dta = pd.DataFrame(
        results_varmax.lutkepohl_data,
        columns=["inv", "inc", "consump"],
        index=pd.date_range("1960-01-01", "1982-10-01", freq="QS"),
    )
    dta = np.log(dta).diff().iloc[1:]

    endog = dta.iloc[:, :2]
    exog = dta.iloc[:, 2]

    ma_params1 = [-0.01, 1.4, -0.3, 0.002]
    ma_params2 = [0.004, 0.8, -0.5, 0.0001]

    vma_params = [
        ma_params1[0],
        ma_params2[0],
        ma_params1[2],
        0,
        0,
        ma_params2[2],
        ma_params1[1],
        ma_params2[1],
        ma_params1[3],
        ma_params2[3],
    ]

    # Joint VMA model
    mod_vma = varmax.VARMAX(endog, exog=exog, order=(0, 1), error_cov_type="diagonal")
    mod_vma.ssm.initialize_diffuse()
    res_mva = mod_vma.smooth(vma_params)

    # Smoke test that start_params does not raise an error
    sp = mod_vma.start_params
    assert_equal(len(sp), len(mod_vma.param_names))

    # Univariate MA models
    mod_ma1 = sarimax.SARIMAX(endog.iloc[:, 0], exog=exog, order=(0, 0, 1), trend="c")
    mod_ma1.ssm.initialize_diffuse()
    mod_ma2 = sarimax.SARIMAX(endog.iloc[:, 1], exog=exog, order=(0, 0, 1), trend="c")
    mod_ma2.ssm.initialize_diffuse()
    res_ma1 = mod_ma1.smooth(ma_params1)
    res_ma2 = mod_ma2.smooth(ma_params2)

    # Have to ignore first 2 observations due to differences in initialization
    assert_allclose(res_mva.llf_obs[2:], (res_ma1.llf_obs + res_ma2.llf_obs)[2:])


def test_param_names_trend():
    endog = np.zeros((3, 2))
    base_names = [
        "L1.y1.y1",
        "L1.y2.y1",
        "L1.y1.y2",
        "L1.y2.y2",
        "sqrt.var.y1",
        "sqrt.cov.y1.y2",
        "sqrt.var.y2",
    ]
    base_params = [0.5, 0, 0, 0.4, 1.0, 0.0, 1.0]

    # No trend
    mod = varmax.VARMAX(endog, order=(1, 0), trend="n")
    desired = base_names
    assert_equal(mod.param_names, desired)

    # Intercept
    mod = varmax.VARMAX(endog, order=(1, 0), trend=[1])
    desired = ["intercept.y1", "intercept.y2"] + base_names
    assert_equal(mod.param_names, desired)
    mod.update([1.2, -0.5] + base_params)
    assert_allclose(mod["state_intercept"], [1.2, -0.5])

    # Intercept + drift
    mod = varmax.VARMAX(endog, order=(1, 0), trend=[1, 1])
    desired = ["intercept.y1", "drift.y1", "intercept.y2", "drift.y2"] + base_names
    assert_equal(mod.param_names, desired)
    mod.update([1.2, 0, -0.5, 0] + base_params)
    assert_allclose(mod["state_intercept", 0], 1.2)
    assert_allclose(mod["state_intercept", 1], -0.5)
    mod.update([0, 1, 0, 1.1] + base_params)
    assert_allclose(mod["state_intercept", 0], np.arange(2, 5))
    assert_allclose(mod["state_intercept", 1], 1.1 * np.arange(2, 5))
    mod.update([1.2, 1, -0.5, 1.1] + base_params)
    assert_allclose(mod["state_intercept", 0], 1.2 + np.arange(2, 5))
    assert_allclose(mod["state_intercept", 1], -0.5 + 1.1 * np.arange(2, 5))

    # Drift only
    mod = varmax.VARMAX(endog, order=(1, 0), trend=[0, 1])
    desired = ["drift.y1", "drift.y2"] + base_names
    assert_equal(mod.param_names, desired)
    mod.update([1, 1.1] + base_params)
    assert_allclose(mod["state_intercept", 0], np.arange(2, 5))
    assert_allclose(mod["state_intercept", 1], 1.1 * np.arange(2, 5))

    # Intercept + third order
    mod = varmax.VARMAX(endog, order=(1, 0), trend=[1, 0, 1])
    desired = ["intercept.y1", "trend.2.y1", "intercept.y2", "trend.2.y2"] + base_names
    assert_equal(mod.param_names, desired)
    mod.update([1.2, 0, -0.5, 0] + base_params)
    assert_allclose(mod["state_intercept", 0], 1.2)
    assert_allclose(mod["state_intercept", 1], -0.5)
    mod.update([0, 1, 0, 1.1] + base_params)
    assert_allclose(mod["state_intercept", 0], np.arange(2, 5) ** 2)
    assert_allclose(mod["state_intercept", 1], 1.1 * np.arange(2, 5) ** 2)
    mod.update([1.2, 1, -0.5, 1.1] + base_params)
    assert_allclose(mod["state_intercept", 0], 1.2 + np.arange(2, 5) ** 2)
    assert_allclose(mod["state_intercept", 1], -0.5 + 1.1 * np.arange(2, 5) ** 2)


def test_summary_after_remove_data():
    # summary() must still work after remove_data() has been called
    dta = pd.DataFrame(
        results_varmax.lutkepohl_data,
        columns=["inv", "inc", "consump"],
        index=pd.date_range("1960-01-01", "1982-10-01", freq="QS"),
    )
    dta["dln_inv"] = np.log(dta["inv"]).diff()
    dta["dln_inc"] = np.log(dta["inc"]).diff()
    dta["dln_consump"] = np.log(dta["consump"]).diff()
    endog = dta.loc[
        "1960-04-01":"1978-10-01", ["dln_inv", "dln_inc", "dln_consump"]
    ]

    true = results_varmax.lutkepohl_var1.copy()
    model = varmax.VARMAX(
        endog, order=(1, 0), trend="n", error_cov_type="unstructured"
    )
    res = model.smooth(true["params"], cov_type="approx")

    assert isinstance(res.summary(), statsmodels.iolib.summary.Summary)
    res.remove_data()
    assert isinstance(res.summary(), statsmodels.iolib.summary.Summary)


@pytest.mark.parametrize("trend, k_exog", [("c", 0), ("n", 1), ("ct", 1)])
def test_integer_endog(trend, k_exog):
    # GH 9014: start_params failed with integer endog when the model has
    # a trend or exog
    endog = np.diff(results_varmax.lutkepohl_data, axis=0)[:, :2]
    assert endog.dtype.kind == "i"
    exog = np.arange(1, endog.shape[0] + 1) % 4 if k_exog else None

    mod_int = varmax.VARMAX(endog, order=(1, 0), trend=trend, exog=exog)
    mod_float = varmax.VARMAX(endog.astype(float), order=(1, 0), trend=trend, exog=exog)
    assert_allclose(mod_int.start_params, mod_float.start_params)


@pytest.mark.parametrize("k_exog", [0, 1])
def test_simulate_anchor_covers_several_dates(k_exog):
    # A date key that covers several dates ("2000-02" on daily data) anchors
    # the simulation at its first date, as the integer location of that date
    # does; with exog, the simulation runs one period past the sample
    rng = np.random.default_rng(20261123)
    index = pd.date_range("2000-01-01", periods=60, freq="D")
    endog = pd.DataFrame(rng.standard_normal((60, 2)), index=index)
    exog = pd.Series(rng.standard_normal(60), index=index) if k_exog else None
    mod = varmax.VARMAX(endog, exog=exog, order=(1, 0), trend="c")
    params = np.r_[0.1, -0.1, 0.5, 0.1, 0.0, 0.3, [0.2, -0.2] * k_exog]
    res = mod.smooth(np.r_[params, 1.0, 0.1, 1.0])
    loc = index.get_loc(pd.Timestamp("2000-02-01"))
    nsimulations = 60 - loc + 1
    kwargs = dict(
        measurement_shocks=rng.standard_normal((nsimulations, 2)),
        state_shocks=rng.standard_normal((nsimulations, 2)),
        initial_state=rng.standard_normal(2),
        exog=rng.standard_normal((1, 1)) if k_exog else None,
    )
    expected = res.simulate(nsimulations, anchor=loc, **kwargs)
    actual = res.simulate(nsimulations, anchor="2000-02", **kwargs)
    assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize("k_exog", [0, 1])
@pytest.mark.parametrize("trend_offset", [None, 101])
def test_prediction_extend_kwargs(k_exog, trend_offset):
    # extend_kwargs raised "got multiple values for keyword argument
    # 'extend_kwargs'" in get_prediction, get_forecast, forecast and predict.
    # It is passed to the constructor of the model of the forecast periods: a
    # trend_offset there is the trend value of the first of them (the default
    # is the period after the sample).
    rng = np.random.default_rng(20261124)
    nobs = 30
    endog = rng.standard_normal((nobs, 2))
    exog = rng.standard_normal((nobs + 3, 1))
    if not k_exog:
        exog[:] = 0
    c = np.array([0.5, -0.3])
    d = np.array([0.02, 0.01])
    ar = np.array([[0.5, 0.1], [-0.2, 0.3]])
    b = np.array([0.4, -0.6])
    reg = b if k_exog else []
    params = np.r_[c[0], d[0], c[1], d[1], ar.ravel(), reg, 1.0, 2.0]
    mod = varmax.VARMAX(
        endog,
        order=(1, 0),
        trend="ct",
        exog=exog[:nobs] if k_exog else None,
        error_cov_type="diagonal",
    )
    res = mod.smooth(params)

    # y_t = c + d * tau_t + ar @ y_{t-1} + b * x_t with tau_t = t + 1 in the
    # sample (trend_offset is 1); the forecasts after the first one use the
    # trend values of the extended model, trend_offset + 1, trend_offset + 2
    offset = nobs + 1 if trend_offset is None else trend_offset
    taus = [nobs + 1, offset + 1, offset + 2]
    expected = np.empty((3, 2))
    prev = endog[-1]
    for h in range(3):
        prev = c + d * taus[h] + ar @ prev + b * exog[nobs + h, 0]
        expected[h] = prev

    def kwargs():
        extend_kwargs = {}
        if trend_offset is not None:
            extend_kwargs["trend_offset"] = trend_offset
        out = {"extend_kwargs": extend_kwargs}
        if k_exog:
            out["exog"] = exog[nobs:]
        return out

    fcast = res.get_forecast(3, **kwargs())
    assert_allclose(fcast.predicted_mean, expected, rtol=1e-12)
    assert_allclose(res.forecast(3, **kwargs()), expected, rtol=1e-12)
    pred = res.predict(start=nobs, end=nobs + 2, **kwargs())
    assert_allclose(pred, expected, rtol=1e-12)
    pred = res.get_prediction(start=nobs - 1, end=nobs + 2, **kwargs())
    assert_allclose(pred.predicted_mean[1:], expected, rtol=1e-12)


# - Options and results of VARMAX ---------------------------------------------


def var1_ols(endog):
    # OLS VAR(1) without trend, as fitted by VAR: the residuals and their
    # covariance with nobs - 1 - k_endog degrees of freedom
    coef = np.linalg.lstsq(endog[:-1], endog[1:], rcond=None)[0]
    resid = endog[1:] - endog[:-1] @ coef
    return resid, resid.T @ resid / (resid.shape[0] - endog.shape[1])


def test_start_params_nonstationary_ar():
    # Both series grow by 10% each period, so the VAR(1) estimate is not
    # stationary and the autoregressive starting parameters are zero
    rng = np.random.default_rng(20261123)
    endog = np.zeros((40, 2))
    endog[0] = [1.0, -1.0]
    for t in range(1, 40):
        endog[t] = 1.1 * endog[t - 1] + 0.1 * rng.standard_normal(2)
    mod = varmax.VARMAX(endog, order=(1, 0), trend="n")
    with pytest.warns(EstimationWarning, match="Non-stationary starting autoregr"):
        start_params = mod.start_params
    # atol: the parameters are set to exactly zero, which rtol cannot compare
    assert_allclose(start_params[mod._params_ar], 0.0, atol=1e-15)


def test_start_params_noninvertible_ma():
    # With six observations, the VAR(1) fitted to the residuals of the VAR(1)
    # of the data is explosive (largest eigenvalue modulus 2.6), so the moving
    # average starting parameters are zero
    endog = np.random.default_rng(17).standard_normal((6, 2))
    mod = varmax.VARMAX(endog, order=(0, 1), trend="n")
    with pytest.warns(EstimationWarning, match="moving-average parameters"):
        start_params = mod.start_params
    # atol: the parameters are set to exactly zero, which rtol cannot compare
    assert_allclose(start_params[mod._params_ma], 0.0, atol=1e-15)


@pytest.mark.parametrize("order", [(1, 0), (0, 1)], ids=["var", "vma"])
def test_start_params_measurement_error(order):
    # The starting measurement variances are the residual variances of the
    # VAR(1) of the data or, with MA terms, of the VAR(1) of its residuals
    rng = np.random.default_rng(20261124)
    endog = rng.standard_normal((50, 2))
    endog[:, 1] += 0.5 * endog[:, 0]
    mod = varmax.VARMAX(endog, order=order, trend="n", measurement_error=True)
    resid, cov = var1_ols(endog)
    if order[1] > 0:
        _, cov = var1_ols(resid)
    assert_allclose(mod.start_params[-2:], np.diag(cov), rtol=1e-10)


def test_fix_params_ma():
    # With enforce_invertibility, the MA parameters are fixed all or none;
    # fixing all of them gives the likelihood at the full parameter vector,
    # and the summary marks them
    rng = np.random.default_rng(20261125)
    endog = rng.standard_normal((50, 2))
    mod = varmax.VARMAX(endog, order=(0, 1), trend="n")
    params = np.r_[0.2, 0.1, -0.1, 0.3, 1.0, 0.1, 1.0]
    ma_names = mod.param_names[:4]
    assert_equal(ma_names[0], "L1.e(y1).y1")
    with pytest.raises(ValueError, match="Cannot fix individual moving average"):
        with mod.fix_params({ma_names[0]: 0.2}):
            pass
    with mod.fix_params(dict(zip(ma_names, params[:4], strict=True))):
        res_fixed = mod.smooth(params[4:])
    res = mod.smooth(params)
    assert_allclose(res_fixed.llf, res.llf, rtol=1e-12)
    tables = {table.title: str(table) for table in res_fixed.summary().tables[2:]}
    assert "L1.e(y1) (fixed)" in tables["Results for equation y1"]
    assert "L1.e(y2) (fixed)" in tables["Results for equation y2"]
    assert "(fixed)" not in tables["Error covariance matrix"]


def test_model_simulate_exog_wrong_shape():
    rng = np.random.default_rng(20261126)
    endog = rng.standard_normal((30, 2))
    exog = rng.standard_normal((30, 2))
    mod = varmax.VARMAX(endog, exog=exog, order=(1, 0), trend="n")
    params = np.r_[0.5, 0.0, 0.0, 0.3, 0.1, 0.2, 0.3, 0.4, 1.0, 0.0, 1.0]
    with pytest.raises(ValueError, match=r"Required 2, got \(1, 3\)"):
        mod.simulate(params, 3, exog=np.ones((3, 3)))


def test_extend_filter_results():
    # Results of a model whose state space representation gives plain
    # FilterResults (no smoother) are extended by filtering, which continues
    # the filter of the full sample, including the time trend
    rng = np.random.default_rng(20261127)
    endog = rng.standard_normal((50, 2))
    params = np.r_[0.1, 0.01, -0.1, 0.02, 0.5, 0.1, 0.0, 0.3, 1.0, 0.1, 1.0]
    kwargs = dict(order=(1, 0), trend="ct", results_class=FilterResults)
    res_full = varmax.VARMAX(endog, **kwargs).filter(params)
    res = varmax.VARMAX(endog[:40], **kwargs).filter(params)
    assert res.smoother_results is None
    res_ext = res.extend(endog[40:])
    assert res_ext.smoother_results is None
    assert_allclose(res_ext.llf_obs, res_full.llf_obs[40:], rtol=1e-10)
    assert_allclose(
        res_ext.filtered_state, res_full.filtered_state[:, 40:], rtol=1e-10
    )


def test_simulate_anchor():
    # Without shocks, a simulation from the predicted state at an anchor is
    # the dynamic prediction from there (with exog after the sample); a
    # negative anchor counts from the end of the sample
    rng = np.random.default_rng(20261128)
    endog = rng.standard_normal((60, 2))
    exog = rng.standard_normal((60, 1))
    mod = varmax.VARMAX(endog, exog=exog, order=(1, 0), trend="c")
    params = np.r_[0.1, -0.1, 0.5, 0.1, 0.0, 0.3, 0.2, -0.2, 1.0, 0.1, 1.0]
    res = mod.smooth(params)
    exog_oos = rng.standard_normal((2, 1))
    kwargs = dict(
        exog=exog_oos,
        state_shocks=np.zeros((4, 2)),
        measurement_shocks=np.zeros((4, 2)),
        initial_state=res.predicted_state[:, 58],
    )
    expected = res.predict(start=58, end=61, dynamic=True, exog=exog_oos)
    assert_allclose(res.simulate(4, anchor=58, **kwargs), expected, rtol=1e-10)
    assert_allclose(res.simulate(4, anchor=-2, **kwargs), expected, rtol=1e-10)
    with pytest.raises(ValueError, match="after the estimated sample"):
        res.simulate(4, anchor=61, **kwargs)


def test_summary_combined_params():
    # separate_params=False shows a single table of all parameters
    rng = np.random.default_rng(20261129)
    mod = varmax.VARMAX(rng.standard_normal((30, 2)), order=(1, 0), trend="c")
    res = mod.smooth(np.r_[0.1, -0.1, 0.5, 0.1, 0.0, 0.3, 1.0, 0.1, 1.0])
    summary = res.summary(separate_params=False)
    titles = [str(table.title) for table in summary.tables]
    assert not any(title.startswith("Results for equation") for title in titles)
    params_table = str(summary.tables[1])
    for name in mod.param_names:
        assert f"{name} " in params_table


@pytest.mark.parametrize("k_endog", [2, 3])
def test_summary_measurement_variance_equation(k_endog):
    # Each equation table shows the measurement variance of its own equation,
    # the parameter measurement_variance.<name> (the last k_endog parameters).
    # The variances differ and are exact at the four decimals of the table.
    rng = np.random.default_rng(20261201)
    names = ["inv", "inc", "consump"][:k_endog]
    endog = pd.DataFrame(rng.standard_normal((40, k_endog)), columns=names)
    mod = varmax.VARMAX(endog, order=(1, 0), trend="c", measurement_error=True)
    meas = np.array([0.125, 0.25, 0.5])[:k_endog]
    params = np.r_[
        np.zeros(k_endog),
        0.2 * np.eye(k_endog).ravel(),
        np.ones(k_endog * (k_endog + 1) // 2),
        meas,
    ]
    res = mod.smooth(params)
    tables = {str(table.title): table for table in res.summary().tables}
    for name in names:
        table = tables[f"Results for equation {name}"]
        rows = [row for row in table.data if row[0].strip() == "measurement_variance"]
        assert len(rows) == 1
        expected = res.params[f"measurement_variance.{name}"]
        assert_allclose(float(rows[0][1]), expected, rtol=1e-12)
    assert_allclose(res.params.iloc[-k_endog:], meas, rtol=1e-12)


@pytest.mark.parametrize(
    "trend, trend_names",
    [
        ("c", ["intercept"]),
        ("t", ["drift"]),
        ("ct", ["intercept", "drift"]),
        ([1, 0, 1], ["intercept", "trend.2"]),
    ],
    ids=["c", "t", "ct", "polynomial"],
)
def test_summary_trend_equation(trend, trend_names):
    # Each equation table shows the trend terms of its own equation. The
    # trend parameters are ordered by equation (intercept.inv, drift.inv,
    # intercept.inc, ...), and with more than one trend term the tables
    # showed the intercepts of all equations in the first table, the drifts
    # in the second, and so on. The parameter values differ and are exact at
    # the four decimals of the table.
    rng = np.random.default_rng(20261223)
    names = ["inv", "inc", "consump"]
    endog = pd.DataFrame(rng.standard_normal((40, 3)), columns=names)
    mod = varmax.VARMAX(endog, order=(1, 0), trend=trend)
    k_trend = len(trend_names)
    expected_names = [f"{term}.{name}" for name in names for term in trend_names]
    assert_equal(mod.param_names[: 3 * k_trend], expected_names)
    params = np.r_[
        0.0625 * np.arange(1, 3 * k_trend + 1),
        0.25 * np.eye(3).ravel(),
        [1.0, 0.0, 1.0, 0.0, 0.0, 1.0],
    ]
    res = mod.smooth(params)
    tables = {str(table.title): table for table in res.summary().tables}
    for name in names:
        table = tables[f"Results for equation {name}"]
        # The trend and AR parameters of the equation
        eq_names = [
            param_name
            for param_name in mod.param_names[: 3 * k_trend + 9]
            if param_name.endswith(f".{name}")
        ]
        assert_equal(len(eq_names), k_trend + 3)
        rows = table.data[1:]
        labels = [row[0].strip() for row in rows]
        assert_equal(labels, [param_name.rsplit(".", 1)[0] for param_name in eq_names])
        values = [float(row[1]) for row in rows]
        assert_allclose(values, res.params[eq_names].to_numpy(), rtol=1e-12)


def test_univariate():
    # A univariate VAR(1) with a constant is the SARIMAX AR(1) with a constant
    # (the VARMAX parameter is the standard deviation of the error)
    rng = np.random.default_rng(20261130)
    endog = pd.DataFrame({"inv": rng.standard_normal(40)})
    mod = varmax.VARMAX(endog, order=(1, 0), trend="c")
    assert_equal(mod.param_names, ["intercept.inv", "L1.inv.inv", "sqrt.var.inv"])
    res = mod.smooth([0.2, 0.5, 1.5])
    res_sarimax = sarimax.SARIMAX(endog, order=(1, 0, 0), trend="c").smooth(
        [0.2, 0.5, 2.25]
    )
    assert_allclose(res.llf, res_sarimax.llf, rtol=1e-12)
    titles = [table.title for table in res.summary().tables]
    assert "Results for equation inv" in titles


@pytest.mark.parametrize("measurement_error", [False, True])
@pytest.mark.parametrize("spec", ["exog", "ct"])
def test_filtered_timing_exog_trend(spec, measurement_error):
    # VARMAX puts the exog and trend terms of period t + 1 in column t of the
    # state intercept (the transition from period t to t + 1). With the
    # filtered timing (timing_init_filtered), the compiled filter predicted
    # period t with column t: with exog it raised ("array must not contain
    # infs or NaNs", from the NaN last column), and with a time trend it
    # silently used the trend of the next period. Without measurement error,
    # the one-step-ahead predictions and the forecasts are those of the VAR
    # recursion. With it, the results equal those of the model with the
    # predicted timing whose initial state is the initialization pushed
    # through period 0's transition (forecasts with exog also need the
    # predicted state of the period after the sample, set by a model with the
    # predicted timing).
    rng = np.random.default_rng(1729)
    nobs = 30
    endog = rng.standard_normal((nobs, 2))
    exog = rng.standard_normal((nobs + 3, 1))
    ar = np.array([[0.5, 0.1], [-0.2, 0.3]])
    if spec == "exog":
        kwargs = {"exog": exog[:nobs], "trend": "n"}
        beta = np.array([1.0, -0.5])
        params = np.r_[ar.ravel(), beta]
        forecast_kwargs = {"exog": exog[nobs:]}
        # The exog term of each period
        terms = exog * beta
    else:
        kwargs = {"trend": "ct"}
        const, drift = np.array([0.2, -0.1]), np.array([0.05, 0.02])
        params = np.r_[np.c_[const, drift].ravel(), ar.ravel()]
        forecast_kwargs = {}
        # The trend term of each period (the time trend is 1 in period 0)
        terms = const + drift * np.arange(1, nobs + 4)[:, None]
    chol = np.array([[1.0, 0.0], [0.2, 0.8]])
    params = np.r_[params, chol[0, 0], chol[1, 0], chol[1, 1]]
    if measurement_error:
        params = np.r_[params, 0.3, 0.4]

    def model(filtered_timing):
        return varmax.VARMAX(
            endog,
            order=(1, 0),
            measurement_error=measurement_error,
            timing_init_filtered=filtered_timing,
            **kwargs,
        )

    if not measurement_error:
        res = model(True).smooth(params)
        desired = endog[:-1] @ ar.T + terms[1:nobs]
        assert_allclose(res.fittedvalues[1:], desired, rtol=1e-10)
        desired = [ar @ endog[-1] + terms[nobs]]
        for h in range(1, 3):
            desired.append(ar @ desired[-1] + terms[nobs + h])
        assert_allclose(res.forecast(3, **forecast_kwargs), desired, rtol=1e-10)
        return

    initial_state = np.array([0.5, -0.5])
    initial_state_cov = np.array([[2.0, 0.3], [0.3, 1.0]])
    mod = model(True)
    mod.ssm.initialize_known(initial_state, initial_state_cov)
    res = mod.smooth(params)
    mod = model(False)
    mod.ssm.initialize_known(
        ar @ initial_state + terms[1],
        ar @ initial_state_cov @ ar.T + chol @ chol.T,
    )
    desired = mod.smooth(params)
    assert_allclose(res.llf, desired.llf, rtol=1e-10)
    assert_allclose(res.fittedvalues, desired.fittedvalues, rtol=1e-10)
    assert_allclose(res.smoothed_state, desired.smoothed_state, rtol=1e-10)
    assert_allclose(res.smoothed_state_cov, desired.smoothed_state_cov, rtol=1e-10)
    fcast = res.get_forecast(3, **forecast_kwargs)
    desired = desired.get_forecast(3, **forecast_kwargs)
    assert_allclose(fcast.predicted_mean, desired.predicted_mean, rtol=1e-10)
    assert_allclose(fcast.var_pred_mean, desired.var_pred_mean, rtol=1e-10)


@pytest.mark.parametrize("use_pandas", [True, False])
def test_start_params_variable_without_observations(use_pandas):
    # Without an observed value of a variable, the starting parameters cannot
    # be computed: a clear error, instead of the error of the VAR fitted to no
    # observations ("maxlags must be smaller than the number of observations")
    endog = np.random.default_rng(20261221).standard_normal((40, 3))
    endog[:, 1] = np.nan
    name = "y2"
    if use_pandas:
        endog = pd.DataFrame(endog, columns=["a", "b", "c"])
        name = "b"
    mod = varmax.VARMAX(endog, order=(1, 0))
    match = rf"the variable\(s\) \['{name}'\] have no observed values"
    with pytest.raises(ValueError, match=match):
        _ = mod.start_params
    with pytest.raises(ValueError, match=match):
        mod.fit(disp=False)


def test_variable_without_observations_given_params():
    # With given parameters, a model with a variable without observations
    # still filters and smooths. When the variable's error is uncorrelated
    # with the others and it does not enter their equations, the model of the
    # observed variables is the VAR of those variables alone
    rng = np.random.default_rng(20261222)
    data = rng.standard_normal((40, 3))
    data[1:] += 0.5 * data[:-1]
    data[:, 1] = np.nan
    # A missing value of an observed variable, which the filter predicts
    data[10, 0] = np.nan
    endog = pd.DataFrame(data, columns=["a", "b", "c"])
    mod = varmax.VARMAX(endog, order=(1, 0))
    mod_ac = varmax.VARMAX(endog[["a", "c"]], order=(1, 0))
    params_ac = pd.Series(
        [0.1, -0.2, 0.5, 0.1, -0.2, 0.4, 1.2, 0.3, 0.9], index=mod_ac.param_names
    )
    params = pd.Series(0.0, index=mod.param_names)
    params[params_ac.index] = params_ac
    params[["intercept.b", "L1.b.b", "sqrt.var.b"]] = [0.3, 0.6, 1.5]

    res = mod.smooth(params.to_numpy())
    res_ac = mod_ac.smooth(params_ac.to_numpy())
    assert np.isfinite(res_ac.llf)
    assert_allclose(res.llf, res_ac.llf, rtol=1e-12)
    assert_allclose(res.filtered_state[[0, 2]], res_ac.filtered_state, rtol=1e-10)
    assert_allclose(res.smoothed_state[[0, 2]], res_ac.smoothed_state, rtol=1e-10)
    # The smoothed missing variable is its unconditional mean, 0.3 / (1 - 0.6)
    assert_allclose(res.smoothed_state[1], 0.75, rtol=1e-10)


def test_start_params_partially_missing():
    # Missing values of a variable with observed values are interpolated
    # (linearly inside the sample, the nearest observed value at either end),
    # so the starting parameters are those of the filled data
    rng = np.random.default_rng(20261223)
    filled = rng.standard_normal((40, 2))
    filled[1:] += 0.5 * filled[:-1]
    endog = filled.copy()
    endog[:3, 0] = endog[-2:, 0] = endog[20:22, 1] = np.nan
    filled[:3, 0] = filled[3, 0]
    filled[-2:, 0] = filled[-3, 0]
    step = (filled[22, 1] - filled[19, 1]) / 3
    filled[20:22, 1] = filled[19, 1] + step * np.array([1.0, 2.0])
    start_params = varmax.VARMAX(endog, order=(1, 0)).start_params
    desired = varmax.VARMAX(filled, order=(1, 0)).start_params
    assert_allclose(start_params, desired, rtol=1e-12)
