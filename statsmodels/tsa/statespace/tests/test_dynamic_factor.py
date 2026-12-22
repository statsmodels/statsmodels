"""
Tests for VARMAX models

Author: Chad Fulton
License: Simplified-BSD
"""
from pathlib import Path
import pickle
import re
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest

from statsmodels.iolib.summary import Summary, forg
from statsmodels.multivariate.pca import PCA
from statsmodels.tools.sm_exceptions import HessianInversionWarning
from statsmodels.tsa.statespace import dynamic_factor, varmax

from .results import results_dynamic_factor, results_varmax

current_path = Path(__file__).resolve().parent

output_path = Path("results").joinpath("results_dynamic_factor_stata.csv")
output_results = pd.read_csv(Path(current_path).joinpath(output_path))


class CheckDynamicFactor:

    def setup_model(
        self,
        true,
        k_factors,
        factor_order,
        cov_type="approx",
        included_vars=("dln_inv", "dln_inc", "dln_consump"),
        demean=False,
        filter=True,
        **kwargs,
    ):
        # Recreates the model and results in each pass to allow for thread-safe testing
        self.true = true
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

        if demean:
            endog -= dta.iloc[1:][included_vars].mean()

        model = dynamic_factor.DynamicFactor(
            endog, k_factors=k_factors, factor_order=factor_order, **kwargs
        )

        if filter:
            results = model.smooth(true["params"], cov_type=cov_type)
        else:
            results = None
        return model, results

    def construct_model(self):
        raise NotImplementedError("subclasses must implement")

    def test_params(self):
        # Smoke test to make sure the start_params are well-defined and
        # lead to a well-defined model
        model, result = self.construct_model()
        model.filter(model.start_params)
        # Similarly a smoke test for param_names
        assert_equal(len(model.start_params), len(model.param_names))
        # Finally make sure the transform and untransform do their job
        actual = model.transform_params(model.untransform_params(model.start_params))
        assert_allclose(actual, model.start_params)
        # Also in the case of enforce stationarity = False
        model.enforce_stationarity = False
        actual = model.transform_params(model.untransform_params(model.start_params))
        model.enforce_stationarity = True
        assert_allclose(actual, model.start_params)

    def test_results(self, close_figures):
        # Smoke test for creating the summary
        model, results = self.construct_model()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results.summary()

        # Test cofficient matrix creation
        #  (via a different, more direct, method)
        if model.factor_order > 0:
            k_factors = model.k_factors
            pft_params = results.params[model._params_factor_transition]
            coefficients = np.array(pft_params).reshape(
                k_factors, k_factors * model.factor_order
            )
            coefficient_matrices = np.array(
                [
                    coefficients[
                        : model.k_factors,
                        i * model.k_factors : (i + 1) * model.k_factors,
                    ]
                    for i in range(model.factor_order)
                ]
            )
            assert_equal(results.coefficient_matrices_var, coefficient_matrices)
        else:
            assert_equal(results.coefficient_matrices_var, None)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_plot_coefficients_of_determination(self, close_figures):
        # Smoke test for plot_coefficients_of_determination
        _, results = self.construct_model()
        results.plot_coefficients_of_determination()

    def test_no_enforce(self):
        return
        # Test that nothing goes wrong when we do not enforce stationarity
        # model, results = self.construct_model()
        # params = model.untransform_params(self.true["params"])
        # params[model._params_transition] = self.true["params"][model._params_transition]
        # model.enforce_stationarity = False
        # results = model.filter(params, transformed=False)
        # model.enforce_stationarity = True
        # assert_allclose(results.llf, self.results.llf, rtol=1e-5)

    def test_mle(self, init_powell=True):
        model, results = self.construct_model()
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            start_params = model.start_params
            if init_powell:
                results = model.fit(method="powell", maxiter=100, disp=False)
                start_params = results.params
            results = model.fit(start_params, maxiter=1000, disp=False)
            results = model.fit(results.params, method="nm", maxiter=1000, disp=False)
            if not results.llf > results.llf:
                assert_allclose(results.llf, results.llf, rtol=1e-5)

    def test_loglike(self):
        model, results = self.construct_model()
        assert_allclose(results.llf, self.true["loglike"], rtol=1e-6)

    def test_aic(self):
        # We only get 3 digits from Stata
        model, results = self.construct_model()
        assert_allclose(results.aic, self.true["aic"], atol=3)

    def test_bic(self):
        # We only get 3 digits from Stata
        model, results = self.construct_model()
        assert_allclose(results.bic, self.true["bic"], atol=3)

    def test_predict(self, **kwargs):
        # Tests predict + forecast
        model, results = self.construct_model()
        results.predict(end="1982-10-01", **kwargs)
        assert_allclose(
            results.predict(end="1982-10-01", **kwargs),
            self.true["predict"],
            atol=1e-6,
        )

    def test_dynamic_predict(self, **kwargs):
        # Tests predict + dynamic predict + forecast
        model, results = self.construct_model()
        assert_allclose(
            results.predict(end="1982-10-01", dynamic="1961-01-01", **kwargs),
            self.true["dynamic_predict"],
            atol=1e-6,
        )


class TestDynamicFactor(CheckDynamicFactor):
    """
    Test for a dynamic factor model with 1 AR(2) factor
    """

    def construct_model(self):
        true = results_dynamic_factor.lutkepohl_dfm.copy()
        true["predict"] = output_results.iloc[1:][
            ["predict_dfm_1", "predict_dfm_2", "predict_dfm_3"]
        ]
        true["dynamic_predict"] = output_results.iloc[1:][
            ["dyn_predict_dfm_1", "dyn_predict_dfm_2", "dyn_predict_dfm_3"]
        ]
        return self.setup_model(true, k_factors=1, factor_order=2)

    def test_bse_approx(self):
        model, results = self.construct_model()
        bse = results._cov_params_approx().diagonal() ** 0.5
        assert_allclose(bse, self.true["bse_oim"], atol=1e-5)


class TestDynamicFactor2(CheckDynamicFactor):
    """
    Test for a dynamic factor model with two VAR(1) factors
    """

    def construct_model(self):
        true = results_dynamic_factor.lutkepohl_dfm2.copy()
        true["predict"] = output_results.iloc[1:][
            ["predict_dfm2_1", "predict_dfm2_2", "predict_dfm2_3"]
        ]
        true["dynamic_predict"] = output_results.iloc[1:][
            ["dyn_predict_dfm2_1", "dyn_predict_dfm2_2", "dyn_predict_dfm2_3"]
        ]
        # Stata's MLE on this model does not converge (see test_mle): the
        # covariance matrix at its parameters is not positive semidefinite
        with pytest.warns(
            HessianInversionWarning, match="Covariance matrix is not positive"
        ):
            return super().setup_model(true, k_factors=2, factor_order=1)

    def test_mle(self):
        # Stata's MLE on this model does not converge, so no reason to check
        pass

    def test_bse(self):
        # Stata's MLE on this model does not converge, and four of their
        # params do not even have bse (possibly they are still at starting
        # values?), so no reason to check this
        pass

    def test_aic(self):
        # Stata uses 9 df (i.e., 9 params) here instead of 13, because since the
        # model did not coverge, 4 of the parameters are not fully estimated
        # (possibly they are still at starting values?) so the AIC is off
        pass

    def test_bic(self):
        # Stata uses 9 df (i.e., 9 params) here instead of 13, because since the
        # model did not coverge, 4 of the parameters are not fully estimated
        # (possibly they are still at starting values?) so the BIC is off
        pass

    def test_summary(self):
        model, results = self.construct_model()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            summary = results.summary()
        tables = [str(table) for table in summary.tables]
        params = self.true["params"]

        # Make sure we have the right number of tables
        assert_equal(len(tables), 2 + model.k_endog + model.k_factors + 1)

        # Check the model overview table
        assert re.search(r"Model:.*DynamicFactor\(factors=2, order=1\)", tables[0])

        # For each endogenous variable, check the output
        for i in range(model.k_endog):
            offset_loading = model.k_factors * i
            table = tables[i + 2]

            # -> Make sure we have the right table / table name
            name = model.endog_names[i]
            assert re.search(f"Results for equation {name}", table)

            # -> Make sure it's the right size
            assert_equal(len(table.split("\n")), 7)

            # -> Check that we have the right coefficients
            assert re.search(
                "loading.f1 +" + forg(params[offset_loading + 0], prec=4), table
            )
            assert re.search(
                "loading.f2 +" + forg(params[offset_loading + 1], prec=4), table
            )

        # For each factor, check the output
        for i in range(model.k_factors):
            offset = model.k_endog * (model.k_factors + 1) + i * model.k_factors
            table = tables[model.k_endog + i + 2]

            # -> Make sure we have the right table / table name
            assert re.search(f"Results for factor equation f{i + 1:d}", table)

            # -> Make sure it's the right size
            assert_equal(len(table.split("\n")), 7)

            # -> Check that we have the right coefficients
            assert re.search("L1.f1 +" + forg(params[offset + 0], prec=4), table)
            assert re.search("L1.f2 +" + forg(params[offset + 1], prec=4), table)

        # Check the Error covariance matrix output
        table = tables[2 + model.k_endog + model.k_factors]

        # -> Make sure we have the right table / table name
        assert re.search("Error covariance matrix", table)

        # -> Make sure it's the right size
        assert_equal(len(table.split("\n")), 8)

        # -> Check that we have the right coefficients
        offset = model.k_endog * model.k_factors
        for i in range(model.k_endog):
            iname = model.endog_names[i]
            iparam = forg(params[offset + i], prec=4)
            assert re.search(f"sigma2.{iname} +{iparam}", table)


class TestDynamicFactor_exog1(CheckDynamicFactor):
    """
    Test for a dynamic factor model with 1 exogenous regressor: a constant
    """

    def construct_model(self):
        true = results_dynamic_factor.lutkepohl_dfm_exog1.copy()
        true["predict"] = output_results.iloc[1:][
            ["predict_dfm_exog1_1", "predict_dfm_exog1_2", "predict_dfm_exog1_3"]
        ]
        true["dynamic_predict"] = output_results.iloc[1:][
            [
                "dyn_predict_dfm_exog1_1",
                "dyn_predict_dfm_exog1_2",
                "dyn_predict_dfm_exog1_3",
            ]
        ]
        exog = np.ones((75, 1))
        return super().setup_model(true, k_factors=1, factor_order=1, exog=exog)

    def test_predict(self):
        exog = np.ones((16, 1))
        super().test_predict(exog=exog)

    def test_dynamic_predict(self):
        exog = np.ones((16, 1))
        super().test_dynamic_predict(exog=exog)

    def test_bse_approx(self):
        model, results = self.construct_model()
        bse = results._cov_params_approx().diagonal() ** 0.5
        # The variances of Stata are accurate to about 2e-4: they differ by
        # that much from variances computed from a Hessian obtained by
        # Richardson extrapolation of differences of complex-step scores
        assert_allclose(bse**2, self.true["var_oim"], rtol=3e-4)


class TestDynamicFactor_exog2(CheckDynamicFactor):
    """
    Test for a dynamic factor model with 2 exogenous regressors: a constant
    and a time-trend
    """

    def construct_model(self):
        true = results_dynamic_factor.lutkepohl_dfm_exog2.copy()
        true["predict"] = output_results.iloc[1:][
            ["predict_dfm_exog2_1", "predict_dfm_exog2_2", "predict_dfm_exog2_3"]
        ]
        true["dynamic_predict"] = output_results.iloc[1:][
            [
                "dyn_predict_dfm_exog2_1",
                "dyn_predict_dfm_exog2_2",
                "dyn_predict_dfm_exog2_3",
            ]
        ]
        exog = np.c_[np.ones((75, 1)), (np.arange(75) + 2)[:, np.newaxis]]
        return super().setup_model(true, k_factors=1, factor_order=1, exog=exog)

    def test_bse_approx(self):
        model, results = self.construct_model()
        bse = results._cov_params_approx().diagonal() ** 0.5
        assert_allclose(bse**2, self.true["var_oim"], atol=1e-5)

    def test_predict(self):
        exog = np.c_[np.ones((16, 1)), (np.arange(75, 75 + 16) + 2)[:, np.newaxis]]
        super().test_predict(exog=exog)

    def test_dynamic_predict(self):
        exog = np.c_[np.ones((16, 1)), (np.arange(75, 75 + 16) + 2)[:, np.newaxis]]
        super().test_dynamic_predict(exog=exog)

    def test_summary(self):
        model, results = self.construct_model()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            summary = results.summary()
        tables = [str(table) for table in summary.tables]
        params = self.true["params"]

        # Make sure we have the right number of tables
        assert_equal(len(tables), 2 + model.k_endog + model.k_factors + 1)

        # Check the model overview table
        assert re.search(r"Model:.*DynamicFactor\(factors=1, order=1\)", tables[0])
        assert_equal(re.search(r".*2 regressors", tables[0]) is None, False)

        # For each endogenous variable, check the output
        for i in range(model.k_endog):
            offset_loading = model.k_factors * i
            offset_exog = model.k_factors * model.k_endog
            table = tables[i + 2]

            # -> Make sure we have the right table / table name
            name = model.endog_names[i]
            assert re.search(f"Results for equation {name}", table)

            # -> Make sure it's the right size
            assert_equal(len(table.split("\n")), 8)

            # -> Check that we have the right coefficients
            assert re.search(
                "loading.f1 +" + forg(params[offset_loading + 0], prec=4), table
            )
            assert re.search(
                "beta.const +" + forg(params[offset_exog + i * 2 + 0], prec=4), table
            )
            assert re.search(
                "beta.x1 +" + forg(params[offset_exog + i * 2 + 1], prec=4), table
            )

        # For each factor, check the output
        for i in range(model.k_factors):
            offset = model.k_endog * (model.k_factors + 3) + i * model.k_factors
            table = tables[model.k_endog + i + 2]

            # -> Make sure we have the right table / table name
            assert re.search(f"Results for factor equation f{i + 1:d}", table)

            # -> Make sure it's the right size
            assert_equal(len(table.split("\n")), 6)

            # -> Check that we have the right coefficients
            assert re.search("L1.f1 +" + forg(params[offset + 0], prec=4), table)

        # Check the Error covariance matrix output
        table = tables[2 + model.k_endog + model.k_factors]

        # -> Make sure we have the right table / table name
        assert re.search("Error covariance matrix", table)

        # -> Make sure it's the right size
        assert_equal(len(table.split("\n")), 8)

        # -> Check that we have the right coefficients
        offset = model.k_endog * (model.k_factors + 2)
        for i in range(model.k_endog):
            iname = model.endog_names[i]
            iparam = forg(params[offset + i], prec=4)
            assert re.search(f"sigma2.{iname} +{iparam}", table)


class TestDynamicFactor_general_errors(CheckDynamicFactor):
    """
    Test for a dynamic factor model where errors are as general as possible,
    meaning:

    - Errors are vector autocorrelated, VAR(1)
    - Innovations are correlated
    """

    def construct_model(self):
        true = results_dynamic_factor.lutkepohl_dfm_gen.copy()
        true["predict"] = output_results.iloc[1:][
            ["predict_dfm_gen_1", "predict_dfm_gen_2", "predict_dfm_gen_3"]
        ]
        true["dynamic_predict"] = output_results.iloc[1:][
            ["dyn_predict_dfm_gen_1", "dyn_predict_dfm_gen_2", "dyn_predict_dfm_gen_3"]
        ]
        return super().setup_model(
            true,
            k_factors=1,
            factor_order=1,
            error_var=True,
            error_order=1,
            error_cov_type="unstructured",
        )

    def test_bse_approx(self):
        model, results = self.construct_model()
        bse = results._cov_params_approx().diagonal()
        assert_allclose(bse[:3], self.true["var_oim"][:3], atol=1e-5)
        assert_allclose(bse[-10:], self.true["var_oim"][-10:], atol=3e-4)

    @pytest.mark.skip(
        "Known failure, no sequence of optimizers has been "
        "found which can achieve the maximum."
    )
    def test_mle(self):
        # The following gets us to llf=546.53, which is still not good enough
        # llf = 300.842477412
        # res = mod.fit(method='lbfgs', maxiter=10000)
        # llf = 460.26576722
        # res = mod.fit(res.params, method='nm', maxiter=10000, maxfev=10000)
        # llf = 542.245718508
        # res = mod.fit(res.params, method='lbfgs', maxiter=10000)
        # llf = 544.035160955
        # res = mod.fit(res.params, method='nm', maxiter=10000, maxfev=10000)
        # llf = 557.442240083
        # res = mod.fit(res.params, method='lbfgs', maxiter=10000)
        # llf = 558.199513262
        # res = mod.fit(res.params, method='nm', maxiter=10000, maxfev=10000)
        # llf = 559.049076604
        # res = mod.fit(res.params, method='nm', maxiter=10000, maxfev=10000)
        # llf = 559.049076604
        # ...
        pass

    def test_summary(self):
        model, results = self.construct_model()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            summary = results.summary()
        tables = [str(table) for table in summary.tables]
        params = self.true["params"]

        # Make sure we have the right number of tables
        assert_equal(
            len(tables),
            2 + model.k_endog + model.k_factors + model.k_endog + 1,
        )

        # Check the model overview table
        assert re.search(r"Model:.*DynamicFactor\(factors=1, order=1\)", tables[0])
        assert re.search(r".*VAR\(1\) errors", tables[0])

        # For each endogenous variable, check the output
        for i in range(model.k_endog):
            offset_loading = model.k_factors * i
            table = tables[i + 2]

            # -> Make sure we have the right table / table name
            name = model.endog_names[i]
            assert re.search(f"Results for equation {name}", table)

            # -> Make sure it's the right size
            assert_equal(len(table.split("\n")), 6)

            # -> Check that we have the right coefficients
            pattern = "loading.f1 +" + forg(params[offset_loading + 0], prec=4)
            assert re.search(pattern, table)

        # For each factor, check the output
        for i in range(model.k_factors):
            offset = model.k_endog * model.k_factors + 6 + i * model.k_factors
            table = tables[2 + model.k_endog + i]

            # -> Make sure we have the right table / table name
            assert re.search(f"Results for factor equation f{i + 1:d}", table)

            # -> Make sure it's the right size
            assert_equal(len(table.split("\n")), 6)

            # -> Check that we have the right coefficients
            assert re.search("L1.f1 +" + forg(params[offset + 0], prec=4), table)

        # For each error equation, check the output
        for i in range(model.k_endog):
            offset = model.k_endog * (model.k_factors + i) + 6 + model.k_factors
            table = tables[2 + model.k_endog + model.k_factors + i]

            # -> Make sure we have the right table / table name
            name = model.endog_names[i]
            assert re.search(fr"Results for error equation e\({name}\)", table)

            # -> Make sure it's the right size
            assert_equal(len(table.split("\n")), 8)

            # -> Check that we have the right coefficients
            for j in range(model.k_endog):
                name = model.endog_names[j]
                pattern = rf"L1.e\({name}\) +{forg(params[offset + j], prec=4)}"
                assert re.search(pattern, table)

        # Check the Error covariance matrix output
        table = tables[2 + model.k_endog + model.k_factors + model.k_endog]

        # -> Make sure we have the right table / table name
        assert re.search("Error covariance matrix", table)

        # -> Make sure it's the right size
        assert_equal(len(table.split("\n")), 11)

        # -> Check that we have the right coefficients
        offset = model.k_endog * model.k_factors
        assert re.search(r"cov.chol\[1,1\] +" + forg(params[offset + 0], prec=4), table)
        assert re.search(r"cov.chol\[2,1\] +" + forg(params[offset + 1], prec=4), table)
        assert re.search(r"cov.chol\[2,2\] +" + forg(params[offset + 2], prec=4), table)
        assert re.search(r"cov.chol\[3,1\] +" + forg(params[offset + 3], prec=4), table)
        assert re.search(r"cov.chol\[3,2\] +" + forg(params[offset + 4], prec=4), table)
        assert re.search(r"cov.chol\[3,3\] +" + forg(params[offset + 5], prec=4), table)


class TestDynamicFactor_ar2_errors(CheckDynamicFactor):
    """
    Test for a dynamic factor model where errors are as general as possible,
    meaning:

    - Errors are vector autocorrelated, VAR(1)
    - Innovations are correlated
    """

    def construct_model(self):
        true = results_dynamic_factor.lutkepohl_dfm_ar2.copy()
        true["predict"] = output_results.iloc[1:][
            ["predict_dfm_ar2_1", "predict_dfm_ar2_2", "predict_dfm_ar2_3"]
        ]
        true["dynamic_predict"] = output_results.iloc[1:][
            ["dyn_predict_dfm_ar2_1", "dyn_predict_dfm_ar2_2", "dyn_predict_dfm_ar2_3"]
        ]
        return super().setup_model(true, k_factors=1, factor_order=1, error_order=2)

    def test_bse_approx(self):
        model, results = self.construct_model()
        bse = results._cov_params_approx().diagonal()
        assert_allclose(bse, self.true["var_oim"], atol=1e-5)

    @pytest.mark.slow
    def test_mle(self):
        with warnings.catch_warnings(record=True):
            # Depending on the system, this test can reach a greater precision,
            # but for cross-platform results keep it at 1e-2
            mod, results = self.construct_model()
            res1 = mod.fit(maxiter=100, optim_score="approx", disp=False)
            res = mod.fit(
                res1.params,
                method="nm",
                maxiter=10000,
                optim_score="approx",
                disp=False,
            )
            # Added rtol to catch spurious failures on some platforms
            model, results = self.construct_model()
            assert_allclose(res.llf, results.llf, atol=1e-2, rtol=1e-3)


class TestDynamicFactor_scalar_error(CheckDynamicFactor):
    """
    Test for a dynamic factor model where innovations are uncorrelated and
    are forced to have the same variance.
    """

    def construct_model(self):
        true = results_dynamic_factor.lutkepohl_dfm_scalar.copy()
        true["predict"] = output_results.iloc[1:][
            ["predict_dfm_scalar_1", "predict_dfm_scalar_2", "predict_dfm_scalar_3"]
        ]
        true["dynamic_predict"] = output_results.iloc[1:][
            [
                "dyn_predict_dfm_scalar_1",
                "dyn_predict_dfm_scalar_2",
                "dyn_predict_dfm_scalar_3",
            ]
        ]
        exog = np.ones((75, 1))
        return super().setup_model(
            true, k_factors=1, factor_order=1, exog=exog, error_cov_type="scalar"
        )

    def test_bse_approx(self):
        model, results = self.construct_model()
        bse = results._cov_params_approx().diagonal()
        assert_allclose(bse, self.true["var_oim"], atol=1e-5)

    def test_predict(self):
        exog = np.ones((16, 1))
        super().test_predict(exog=exog)

    def test_dynamic_predict(self):
        exog = np.ones((16, 1))
        super().test_dynamic_predict(exog=exog)


class TestStaticFactor(CheckDynamicFactor):
    """
    Test for a static factor model (i.e., factors are not autocorrelated).
    """

    def construct_model(self):
        true = results_dynamic_factor.lutkepohl_sfm.copy()
        true["predict"] = output_results.iloc[1:][
            ["predict_sfm_1", "predict_sfm_2", "predict_sfm_3"]
        ]
        true["dynamic_predict"] = output_results.iloc[1:][
            ["dyn_predict_sfm_1", "dyn_predict_sfm_2", "dyn_predict_sfm_3"]
        ]
        return super().setup_model(true, k_factors=1, factor_order=0)

    def test_bse_approx(self):
        model, results = self.construct_model()
        bse = results._cov_params_approx().diagonal()
        assert_allclose(bse, self.true["var_oim"], atol=1e-5)

    def test_bic(self):
        # Stata uses 5 df (i.e., 5 params) here instead of 6, because one param
        # is basically zero.
        pass


class TestSUR(CheckDynamicFactor):
    """
    Test for a seemingly unrelated regression model (i.e., no factors) with
    errors cross-sectionally, but not auto-, correlated
    """

    def construct_model(self):
        true = results_dynamic_factor.lutkepohl_sur.copy()
        true["predict"] = output_results.iloc[1:][
            ["predict_sur_1", "predict_sur_2", "predict_sur_3"]
        ]
        true["dynamic_predict"] = output_results.iloc[1:][
            ["dyn_predict_sur_1", "dyn_predict_sur_2", "dyn_predict_sur_3"]
        ]
        exog = np.c_[np.ones((75, 1)), (np.arange(75) + 2)[:, np.newaxis]]
        return super().setup_model(
            true, k_factors=0, factor_order=0, exog=exog, error_cov_type="unstructured"
        )

    def test_bse_approx(self):
        model, results = self.construct_model()
        bse = results._cov_params_approx().diagonal()
        assert_allclose(bse[:6], self.true["var_oim"][:6], atol=1e-5)

    def test_predict(self):
        exog = np.c_[np.ones((16, 1)), (np.arange(75, 75 + 16) + 2)[:, np.newaxis]]
        super().test_predict(exog=exog)

    def test_dynamic_predict(self):
        exog = np.c_[np.ones((16, 1)), (np.arange(75, 75 + 16) + 2)[:, np.newaxis]]
        super().test_dynamic_predict(exog=exog)


class TestSUR_autocorrelated_errors(CheckDynamicFactor):
    """
    Test for a seemingly unrelated regression model (i.e., no factors) where
    the errors are vector autocorrelated, but innovations are uncorrelated.
    """

    def construct_model(self):
        true = results_dynamic_factor.lutkepohl_sur_auto.copy()
        true["predict"] = output_results.iloc[1:][
            ["predict_sur_auto_1", "predict_sur_auto_2"]
        ]
        true["dynamic_predict"] = output_results.iloc[1:][
            ["dyn_predict_sur_auto_1", "dyn_predict_sur_auto_2"]
        ]
        exog = np.c_[np.ones((75, 1)), (np.arange(75) + 2)[:, np.newaxis]]
        return super().setup_model(
            true,
            k_factors=0,
            factor_order=0,
            exog=exog,
            error_order=1,
            error_var=True,
            error_cov_type="diagonal",
            included_vars=["dln_inv", "dln_inc"],
        )

    def test_bse_approx(self):
        model, results = self.construct_model()
        bse = results._cov_params_approx().diagonal()
        assert_allclose(bse, self.true["var_oim"], atol=1e-5)

    def test_predict(self):
        exog = np.c_[np.ones((16, 1)), (np.arange(75, 75 + 16) + 2)[:, np.newaxis]]
        super().test_predict(exog=exog)

    def test_dynamic_predict(self):
        exog = np.c_[np.ones((16, 1)), (np.arange(75, 75 + 16) + 2)[:, np.newaxis]]
        super().test_dynamic_predict(exog=exog)

    def test_mle(self):
        super().test_mle(init_powell=False)


def test_misspecification():
    # Tests for model specification and misspecification exceptions
    endog = np.arange(20).reshape(10, 2)

    # Too few endog
    with pytest.raises(ValueError):
        dynamic_factor.DynamicFactor(endog[:, 0], k_factors=0, factor_order=0)

    # Too many factors
    with pytest.raises(ValueError):
        dynamic_factor.DynamicFactor(endog, k_factors=2, factor_order=1)

    # Bad error_cov_type specification
    with pytest.raises(ValueError):
        dynamic_factor.DynamicFactor(
            endog, k_factors=1, factor_order=1, order=(1, 0), error_cov_type=""
        )


def test_miscellaneous():
    # Initialization with 1-dimensional exog array
    exog = np.arange(75)
    mod = CheckDynamicFactor()
    mod.setup_model(true=None, k_factors=1, factor_order=1, exog=exog, filter=False)
    exog = pd.Series(
        np.arange(75),
        index=pd.date_range(start="1960-04-01", end="1978-10-01", freq="QS"),
    )
    mod = CheckDynamicFactor()
    mod.setup_model(true=None, k_factors=1, factor_order=1, exog=exog, filter=False)


def test_predict_custom_index():
    rs = np.random.RandomState(328423)
    endog = pd.DataFrame(rs.normal(size=(50, 2)))
    mod = dynamic_factor.DynamicFactor(endog, k_factors=1, factor_order=1)
    res = mod.smooth(mod.start_params)
    out = res.predict(start=1, end=1, index=["a"])
    assert_equal(out.index.equals(pd.Index(["a"])), True)


def test_forecast_exog():
    # Test forecasting with various shapes of `exog`
    nobs = 100
    endog = np.ones((nobs, 2)) * 2.0
    exog = np.ones(nobs)

    mod = dynamic_factor.DynamicFactor(endog, exog=exog, k_factors=1, factor_order=1)
    res = mod.smooth(np.r_[[0] * 2, 2.0, 2.0, 1, 1.0, 0.0])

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
        "k_factors",
        "factor_order",
        "error_order",
        "error_var",
        "error_cov_type",
        "enforce_stationarity",
        "mle_regression",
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

    k_factors = [0, 1, 2]
    factor_orders = [0, 1, 2]
    error_orders = [0, 1]
    error_vars = [False, True]
    error_cov_types = ["diagonal", "scalar"]

    import itertools

    names = ["k_factors", "factor_order", "error_order", "error_var", "error_cov_type"]
    for element in itertools.product(
        k_factors, factor_orders, error_orders, error_vars, error_cov_types
    ):
        kwargs = dict(zip(names, element, strict=True))

        mod = dynamic_factor.DynamicFactor(endog, exog=exog, **kwargs)
        mod2 = dynamic_factor.DynamicFactor(endog, exog=exog, **mod._get_init_kwds())
        check_equivalent_models(mod, mod2)


def test_append_results():
    endog = np.arange(200).reshape(100, 2)
    exog = np.ones(100)
    params = [0.1, -0.2, 1.0, 2.0, 1.0, 1.0, 0.5, 0.1]

    mod1 = dynamic_factor.DynamicFactor(endog, k_factors=1, factor_order=2, exog=exog)
    res1 = mod1.smooth(params)

    mod2 = dynamic_factor.DynamicFactor(
        endog[:50], k_factors=1, factor_order=2, exog=exog[:50]
    )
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


def test_extend_results():
    endog = np.arange(200).reshape(100, 2)
    exog = np.ones(100)
    params = [0.1, -0.2, 1.0, 2.0, 1.0, 1.0, 0.5, 0.1]

    mod1 = dynamic_factor.DynamicFactor(endog, k_factors=1, factor_order=2, exog=exog)
    res1 = mod1.smooth(params)

    mod2 = dynamic_factor.DynamicFactor(
        endog[:50], k_factors=1, factor_order=2, exog=exog[:50]
    )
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
    params = [0.1, -0.2, 1.0, 2.0, 1.0, 1.0, 0.5, 0.1]

    mod1 = dynamic_factor.DynamicFactor(
        endog[:50], k_factors=1, factor_order=2, exog=exog[:50]
    )
    res1 = mod1.smooth(params)

    mod2 = dynamic_factor.DynamicFactor(
        endog[50:], k_factors=1, factor_order=2, exog=exog[50:]
    )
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


def test_start_params_nans():
    ix = pd.date_range("1960-01-01", "1982-10-01", freq="QS")
    dta = (
        np.log(
            pd.DataFrame(
                results_varmax.lutkepohl_data,
                columns=["inv", "inc", "consump"],
                index=ix,
            )
        )
        .diff()
        .iloc[1:]
    )

    endog1 = dta.iloc[:-1]
    mod1 = dynamic_factor.DynamicFactor(endog1, k_factors=1, factor_order=1)
    endog2 = dta.copy()
    endog2.iloc[-1:] = np.nan
    mod2 = dynamic_factor.DynamicFactor(endog2, k_factors=1, factor_order=1)

    assert_allclose(mod2.start_params, mod1.start_params)


def test_start_params_loadings_exog_ols():
    # The starting loadings are the OLS coefficients of each series on the
    # principal components, and the starting exog coefficients those of the
    # series less the principal component fit on exog, one OLS per series
    from statsmodels.regression.linear_model import OLS

    rng = np.random.default_rng(20261214)
    nobs = 80
    exog = np.column_stack([np.ones(nobs), rng.standard_normal(nobs)])
    factor = np.cumsum(rng.standard_normal(nobs)) / 5
    endog = (
        np.outer(factor, [1.0, 0.5, -0.8])
        + exog @ np.array([[0.2, -0.1, 0.3], [0.5, 0.0, -0.4]])
        + rng.standard_normal((nobs, 3))
    )
    mod = dynamic_factor.DynamicFactor(endog, k_factors=2, factor_order=1, exog=exog)
    start_params = mod.start_params

    res_pca = PCA(endog, ncomp=2)
    loadings = np.array(
        [OLS(endog[:, j], res_pca.factors).fit().params for j in range(3)]
    )
    assert_allclose(start_params[mod._params_loadings], loadings.ravel(),
                    rtol=1e-10)
    resid = endog - res_pca.factors @ res_pca.loadings.T
    beta = np.array([OLS(resid[:, j], exog).fit().params for j in range(3)])
    assert_allclose(start_params[mod._params_exog], beta.ravel(), rtol=1e-10)
    # the error variances are those of the residuals of the exog regressions
    resid_exog = resid - exog @ beta.T
    assert_allclose(start_params[mod._params_error_cov], resid_exog.var(axis=0),
                    rtol=1e-10)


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

    true = results_dynamic_factor.lutkepohl_sfm.copy()
    mod = dynamic_factor.DynamicFactor(endog, k_factors=1, factor_order=0)
    res = mod.smooth(true["params"], cov_type="approx")

    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


# - Options and results of DynamicFactor --------------------------------------


def explosive_endog(nobs=40, k_endog=3):
    # Every series grows by 10% each period
    rng = np.random.default_rng(20261123)
    endog = np.zeros((nobs, k_endog))
    endog[0] = np.arange(1, k_endog + 1)
    for t in range(1, nobs):
        endog[t] = 1.1 * endog[t - 1] + 0.1 * rng.standard_normal(k_endog)
    return endog


@pytest.mark.parametrize("k_factors", [1, 2])
def test_start_params_nonstationary_factors(k_factors):
    # The AR(1) (one factor) or VAR(1) (two factors) fitted to the principal
    # components of growing series is explosive: an error if stationarity is
    # enforced, otherwise the starting parameters
    endog = explosive_endog()
    mod = dynamic_factor.DynamicFactor(endog, k_factors=k_factors, factor_order=1)
    with pytest.raises(ValueError, match="Non-stationary starting autoregressive"):
        _ = mod.start_params
    mod = dynamic_factor.DynamicFactor(
        endog, k_factors=k_factors, factor_order=1, enforce_stationarity=False
    )
    coefficients = mod.start_params[mod._params_factor_transition]
    eigenvalues = np.linalg.eigvals(coefficients.reshape(k_factors, k_factors))
    assert np.max(np.abs(eigenvalues)) > 1


def test_start_params_nonstationary_error_var():
    endog = explosive_endog()
    kwargs = dict(k_factors=0, factor_order=0, error_order=1, error_var=True)
    mod = dynamic_factor.DynamicFactor(endog, **kwargs)
    with pytest.raises(ValueError, match="Non-stationary starting error autoregr"):
        _ = mod.start_params
    mod = dynamic_factor.DynamicFactor(endog, enforce_stationarity=False, **kwargs)
    coefficients = mod.start_params[mod._params_error_transition]
    assert np.max(np.abs(np.linalg.eigvals(coefficients.reshape(3, 3)))) > 1


def test_start_params_error_var_scalar():
    # With VAR errors, the scalar error variance starts at the mean of the
    # diagonal variances, and the other starting parameters are the same
    rng = np.random.default_rng(20261124)
    endog = rng.standard_normal((50, 3))
    kwargs = dict(k_factors=1, factor_order=1, error_order=1, error_var=True)
    mod_scalar = dynamic_factor.DynamicFactor(endog, error_cov_type="scalar", **kwargs)
    mod_diag = dynamic_factor.DynamicFactor(endog, error_cov_type="diagonal", **kwargs)
    scalar = mod_scalar.start_params
    diag = mod_diag.start_params
    assert_allclose(
        scalar[mod_scalar._params_error_cov],
        diag[mod_diag._params_error_cov].mean(),
        rtol=1e-12,
    )
    others = np.r_[0:3, 4:len(scalar)]
    assert_allclose(scalar[others], np.r_[diag[0:3], diag[6:]], rtol=1e-12)


@pytest.mark.parametrize(
    "error_var, error_order, error_params, partial_allowed",
    [
        (True, 1, (0.2 * np.eye(3) + 0.05).ravel(), False),
        (False, 2, [0.2, 0.1, 0.3, -0.1, 0.1, 0.1], False),
        (False, 1, [0.2, 0.3, 0.4], True),
    ],
    ids=["var1", "ar2", "ar1"],
)
def test_fix_params_error_transition(
    error_var, error_order, error_params, partial_allowed
):
    # With enforce_stationarity, the error transition parameters are fixed all
    # or none, unless each error is a separate AR(1); fixing parameters gives
    # the likelihood at the full parameter vector
    rng = np.random.default_rng(20261125)
    endog = rng.standard_normal((50, 3))
    mod = dynamic_factor.DynamicFactor(
        endog,
        k_factors=1,
        factor_order=1,
        error_order=error_order,
        error_var=error_var,
    )
    params = np.r_[0.5, 0.3, 0.2, 1.0, 1.0, 1.0, 0.5, error_params]
    res = mod.smooth(params)
    names = mod.param_names[7:]
    if partial_allowed:
        with mod.fix_params({names[0]: params[7]}):
            res_fixed = mod.smooth(np.r_[params[:7], params[8:]])
        assert_allclose(res_fixed.llf, res.llf, rtol=1e-12)
    else:
        with pytest.raises(ValueError, match="Cannot fix individual error"):
            with mod.fix_params({names[0]: params[7]}):
                pass
    with mod.fix_params(dict(zip(names, params[7:], strict=True))):
        res_fixed = mod.smooth(params[:7])
    assert_allclose(res_fixed.llf, res.llf, rtol=1e-12)


def test_factors():
    # The factors are the first states; they have no smoothed estimates in
    # filter results, and there are none in a model without factors
    rng = np.random.default_rng(20261126)
    endog = rng.standard_normal((50, 3))
    mod = dynamic_factor.DynamicFactor(endog, k_factors=1, factor_order=1)
    params = np.r_[0.5, 0.3, 0.2, 1.0, 1.0, 1.0, 0.5]
    res = mod.filter(params)
    factors = res.factors
    assert factors.smoothed is None
    assert factors.smoothed_cov is None
    assert_allclose(factors.filtered, res.filtered_state[:1], rtol=1e-12)
    res = mod.smooth(params)
    assert_allclose(res.factors.smoothed, res.smoothed_state[:1], rtol=1e-12)
    assert_allclose(
        res.factors.smoothed_cov, res.smoothed_state_cov[:1, :1], rtol=1e-12
    )
    exog = rng.standard_normal((50, 1))
    mod = dynamic_factor.DynamicFactor(endog, k_factors=0, factor_order=0, exog=exog)
    res = mod.smooth(np.r_[0.1, 0.2, 0.3, 1.0, 1.0, 1.0])
    assert res.factors is None


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("endog_labels", [True, False])
def test_plot_coefficients_of_determination(close_figures, endog_labels):
    # The R^2 of the regression of a series on a constant and a factor is the
    # squared correlation of the two; the bars show them, labelled by the
    # series or not
    rng = np.random.default_rng(20261127)
    endog = rng.standard_normal((50, 3))
    endog[:, 1:] += endog[:, :1]
    mod = dynamic_factor.DynamicFactor(endog, k_factors=1, factor_order=1)
    res = mod.smooth(np.r_[0.5, 0.3, 0.2, 1.0, 1.0, 1.0, 0.5])
    factor = res.factors.smoothed[0]
    expected = [np.corrcoef(endog[:, i], factor)[0, 1] ** 2 for i in range(3)]
    assert_allclose(res.coefficients_of_determination[:, 0], expected, rtol=1e-10)
    fig = res.plot_coefficients_of_determination(endog_labels=endog_labels)
    ax = fig.axes[0]
    heights = [patch.get_height() for patch in ax.patches]
    assert_allclose(heights, expected, rtol=1e-10)
    if endog_labels:
        labels = [label.get_text() for label in ax.get_xticklabels()]
        assert_equal(labels, ["y1", "y2", "y3"])
    else:
        assert_equal(ax.get_xlabel(), "Endogenous variables")
        assert_equal(len(ax.get_xticks()), 0)


def test_summary_combined_params():
    # separate_params=False shows a single table of all parameters
    rng = np.random.default_rng(20261128)
    mod = dynamic_factor.DynamicFactor(
        rng.standard_normal((50, 3)), k_factors=1, factor_order=1
    )
    res = mod.smooth(np.r_[0.5, 0.3, 0.2, 1.0, 1.0, 1.0, 0.5])
    summary = res.summary(separate_params=False)
    titles = [str(table.title) for table in summary.tables]
    assert not any(title.startswith("Results for") for title in titles)
    params_table = str(summary.tables[1])
    for name in mod.param_names:
        assert f"{name} " in params_table


def error_var_data():
    rng = np.random.default_rng(20261205)
    endog = rng.standard_normal((60, 3))
    endog[:, 1] += 0.6 * endog[:, 0]
    endog[:, 2] -= 0.4 * endog[:, 1]
    return endog


def var_residual_cov(endog, k_factors, error_order):
    # The residual covariance of a VAR without trend (nobs - lags - k_endog *
    # lags degrees of freedom) fitted to the data, or to the residuals of the
    # principal components with factors
    resid = endog
    if k_factors > 0:
        res_pca = PCA(endog, ncomp=k_factors)
        resid = endog - res_pca.factors @ res_pca.loadings.T
    nobs = resid.shape[0] - error_order
    lags = np.hstack(
        [resid[error_order - j : -j] for j in range(1, error_order + 1)]
    )
    coef = np.linalg.lstsq(lags, resid[error_order:], rcond=None)[0]
    u = resid[error_order:] - lags @ coef
    return u.T @ u / (nobs - 3 * error_order)


@pytest.mark.parametrize("error_cov_start", [None, "scaled_identity", "cholesky"])
@pytest.mark.parametrize(
    "k_factors, error_order",
    [(0, 1), (0, 2), (1, 1)],
    ids=["no-factor-var1", "no-factor-var2", "one-factor-var1"],
)
def test_start_params_error_var_unstructured(
    k_factors, error_order, error_cov_start
):
    # With VAR errors, the unstructured error covariance starts at the
    # identity matrix times the square root of the mean residual variance of
    # the VAR (the default), or at the Cholesky factor of its residual
    # covariance
    endog = error_var_data()
    kwargs = {}
    if error_cov_start is not None:
        kwargs["error_cov_start"] = error_cov_start
    mod = dynamic_factor.DynamicFactor(
        endog,
        k_factors=k_factors,
        factor_order=k_factors,
        error_order=error_order,
        error_var=True,
        error_cov_type="unstructured",
        **kwargs,
    )
    sigma_u = var_residual_cov(endog, k_factors, error_order)
    if error_cov_start == "cholesky":
        cov_factor = np.linalg.cholesky(sigma_u)
    else:
        cov_factor = np.eye(3) * np.diag(sigma_u).mean() ** 0.5
    start_params = mod.start_params
    assert_allclose(
        start_params[mod._params_error_cov],
        cov_factor[np.tril_indices(3)],
        rtol=1e-10,
    )
    assert_equal(mod.error_cov_start, error_cov_start or "scaled_identity")
    # The other starting parameters do not depend on error_cov_start
    other = dynamic_factor.DynamicFactor(
        endog,
        k_factors=k_factors,
        factor_order=k_factors,
        error_order=error_order,
        error_var=True,
        error_cov_type="unstructured",
        error_cov_start="cholesky",
    ).start_params
    mask = np.ones(mod.k_params, dtype=bool)
    mask[mod._params_error_cov] = False
    assert_allclose(start_params[mask], other[mask], rtol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"error_order": 0, "error_cov_type": "unstructured"},
        {"error_order": 1, "error_var": True, "error_cov_type": "diagonal"},
        {"error_order": 1, "error_var": True, "error_cov_type": "scalar"},
    ],
    ids=["white-noise-unstructured", "var-diagonal", "var-scalar"],
)
def test_start_params_error_cov_start_no_effect(kwargs):
    # Without VAR errors or with a diagonal or scalar covariance, the start
    # does not depend on error_cov_start
    endog = error_var_data()
    params = [
        dynamic_factor.DynamicFactor(
            endog, k_factors=1, factor_order=1, error_cov_start=value, **kwargs
        ).start_params
        for value in ["scaled_identity", "cholesky"]
    ]
    assert_allclose(params[0], params[1], rtol=1e-12)


def test_error_cov_start_clone_pickle():
    # The option is kept by clone and pickling
    endog = error_var_data()
    mod = dynamic_factor.DynamicFactor(
        endog,
        k_factors=1,
        factor_order=1,
        error_order=1,
        error_var=True,
        error_cov_type="unstructured",
        error_cov_start="cholesky",
    )
    desired = mod.start_params
    for other in [mod.clone(endog), pickle.loads(pickle.dumps(mod))]:
        assert_equal(other.error_cov_start, "cholesky")
        assert_allclose(other.start_params, desired, rtol=1e-12)
    # It can be changed when cloning
    clone = mod.clone(endog, error_cov_start="scaled_identity")
    assert_equal(clone.error_cov_start, "scaled_identity")


def test_error_cov_start_invalid():
    endog = error_var_data()
    # Only the exact options are accepted (as for error_cov_type)
    for value in ["Cholesky", "identity"]:
        with pytest.raises(ValueError, match="error_cov_start"):
            dynamic_factor.DynamicFactor(
                endog, k_factors=1, factor_order=1, error_cov_start=value
            )
    # It is keyword only: a ninth positional argument raises
    args = [endog, 1, 1, None, 1, True, "unstructured", True, "cholesky"]
    with pytest.raises(TypeError, match="positional argument"):
        dynamic_factor.DynamicFactor(*args)


@pytest.mark.parametrize("error_cov_type", ["scalar", "unstructured"])
@pytest.mark.parametrize(
    "k_factors, error_order", [(0, 1), (1, 1), (1, 2)]
)
def test_start_params_error_ar_cov_type(k_factors, error_order, error_cov_type):
    # With autoregressive errors (error_var=False), the start of the error
    # covariance was the innovation variance of each series' autoregression
    # for every error_cov_type, so with "scalar" and "unstructured" it raised
    # "could not broadcast input array". As in the other cases, it is their
    # mean ("scalar") or the Cholesky factor of their diagonal matrix
    # ("unstructured"); the other starting parameters are those with
    # "diagonal".
    endog = error_var_data()
    kwargs = dict(
        k_factors=k_factors,
        factor_order=k_factors,
        error_order=error_order,
        error_var=False,
    )
    mod = dynamic_factor.DynamicFactor(endog, error_cov_type=error_cov_type, **kwargs)
    diagonal = dynamic_factor.DynamicFactor(
        endog, error_cov_type="diagonal", **kwargs
    )
    start_params = mod.start_params
    desired = diagonal.start_params
    variances = desired[diagonal._params_error_cov]
    if error_cov_type == "scalar":
        error_cov = [variances.mean()]
    else:
        error_cov = np.diag(variances**0.5)[np.tril_indices(3)]
    assert_allclose(start_params[mod._params_error_cov], error_cov, rtol=1e-12)
    other = np.ones(mod.k_params, dtype=bool)
    other[mod._params_error_cov] = False
    other_desired = np.ones(diagonal.k_params, dtype=bool)
    other_desired[diagonal._params_error_cov] = False
    assert_allclose(start_params[other], desired[other_desired], rtol=1e-12)
    if error_cov_type == "unstructured":
        # The same error covariance matrix as the diagonal start
        assert_allclose(
            mod.loglike(start_params), diagonal.loglike(desired), rtol=1e-12
        )


def _error_var_unconstrained(error_cov_type):
    # Unconstrained parameters of a model with one AR(1) factor and VAR(1)
    # errors (loadings, error covariance, factor transition, error
    # transition), with error variances that differ
    rng = np.random.default_rng(20261221)
    error_cov = {
        "scalar": [1.1],
        "diagonal": [0.8, 1.3, 0.6],
        "unstructured": [0.8, 0.3, 1.3, -0.2, 0.4, 0.6],
    }[error_cov_type]
    return np.r_[[0.5, 0.3, -0.2], error_cov, 0.4, 0.5 * rng.standard_normal(9)]


@pytest.mark.parametrize("error_cov_type", ["scalar", "diagonal", "unstructured"])
def test_transform_params_error_var(error_cov_type):
    # With VAR errors, the transformation of the error transition uses the
    # error covariance given by the parameters being transformed, as the
    # transformation of the VAR coefficients of VARMAX does. It used the
    # error covariance of the last update, so it depended on earlier calls,
    # and a model that had not been updated used a zero covariance
    endog = error_var_data()
    kwargs = dict(
        k_factors=1,
        factor_order=1,
        error_order=1,
        error_var=True,
        error_cov_type=error_cov_type,
    )
    mod = dynamic_factor.DynamicFactor(endog, **kwargs)
    unconstrained = _error_var_unconstrained(error_cov_type)
    constrained = mod.transform_params(unconstrained)

    # A VAR(1) with the same coefficients and error covariance (a scalar
    # covariance is a diagonal one with equal variances)
    params_error_cov = unconstrained[mod._params_error_cov]
    if error_cov_type == "scalar":
        params_error_cov = np.repeat(params_error_cov, 3)
    var_cov_type = "unstructured" if error_cov_type == "unstructured" else "diagonal"
    mod_var = varmax.VARMAX(endog, order=(1, 0), trend="n", error_cov_type=var_cov_type)
    unconstrained_var = np.r_[
        unconstrained[mod._params_error_transition], params_error_cov
    ]
    constrained_var = mod_var.transform_params(unconstrained_var)
    assert_allclose(
        constrained[mod._params_error_transition],
        constrained_var[mod_var._params_ar],
        rtol=1e-10,
    )
    # The error transition is stationary
    coefficients = constrained[mod._params_error_transition].reshape(3, 3)
    assert np.max(np.abs(np.linalg.eigvals(coefficients))) < 1

    # The round trip gives the unconstrained parameters back (a scalar or
    # diagonal variance is the square of its unconstrained parameter, which
    # is positive here)
    assert_allclose(mod.untransform_params(constrained), unconstrained, rtol=1e-10)

    # An update with other error variances does not change either transform
    other = constrained.copy()
    other[mod._params_error_cov] = {
        "scalar": [2.5],
        "diagonal": [2.0, 0.3, 1.0],
        "unstructured": [1.5, -0.7, 0.4, 0.9, 0.2, 2.0],
    }[error_cov_type]
    mod.update(other)
    assert_allclose(mod.transform_params(unconstrained), constrained, rtol=1e-12)
    assert_allclose(mod.untransform_params(constrained), unconstrained, rtol=1e-10)


def test_fit_error_var():
    # A model with VAR errors could not be fit unless it had been updated
    # before (the start parameters were untransformed with a zero error
    # covariance, which raised), and the fit then depended on that update
    endog = error_var_data()
    kwargs = dict(
        k_factors=1,
        factor_order=1,
        error_order=1,
        error_var=True,
        error_cov_type="scalar",
    )
    mod = dynamic_factor.DynamicFactor(endog, **kwargs)
    res = mod.fit(disp=False)
    assert res.llf > mod.loglike(mod.start_params)
    mod_updated = dynamic_factor.DynamicFactor(endog, **kwargs)
    params = mod_updated.start_params
    params[mod_updated._params_error_cov] *= 3
    mod_updated.update(params)
    res_updated = mod_updated.fit(disp=False)
    # The two fits start from the same parameters, so they are identical on
    # x86-64 Linux. The optimizer stops when the gradient is small, which
    # leaves the parameters flat to about 1e-5 in relative terms: moving the
    # data by one unit in the last place changes the fitted parameters by up
    # to 2e-5 and the loglikelihood by 3e-11, and the two fits differed by
    # 8e-6 on macOS.
    assert_allclose(res_updated.params, res.params, rtol=1e-3)
    assert_allclose(res_updated.llf, res.llf, rtol=1e-8)
