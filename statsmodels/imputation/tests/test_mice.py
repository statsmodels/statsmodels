from statsmodels.compat.pandas import PD_LT_3, PD_LT_3_1_0

from collections import UserDict
import copy
import itertools
from pathlib import Path
from types import SimpleNamespace
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import stats

import statsmodels.api as sm
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.imputation import mice
from statsmodels.imputation.tests.results import results_barnard_rubin
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.tools.sm_exceptions import ConvergenceWarning, ValueWarning

try:
    import matplotlib.pyplot as plt
except ImportError:
    pass


def gendat():
    """
    Create a data set with missing values.
    """

    gen = np.random.RandomState(34243)

    n = 200
    p = 5

    exog = gen.normal(size=(n, p))
    exog[:, 0] = exog[:, 1] - exog[:, 2] + 2 * exog[:, 4]
    exog[:, 0] += gen.normal(size=n)
    exog[:, 2] = 1 * (exog[:, 2] > 0)

    endog = exog.sum(1) + gen.normal(size=n)

    df = pd.DataFrame(exog)
    df.columns = [f"x{k:d}" for k in range(1, p + 1)]

    df["y"] = endog

    # loc is inclusive of right end, so needed to lower index by 1
    df.loc[0:59, "x1"] = np.nan
    df.loc[0:39, "x2"] = np.nan
    df.loc[10:29:2, "x3"] = np.nan
    df.loc[20:49:3, "x4"] = np.nan
    df.loc[40:44, "x5"] = np.nan
    df.loc[30:99:2, "y"] = np.nan

    return df


class TestMICEData:

    def test_default(self):
        # Test with all defaults.
        rs = np.random.RandomState(821443)
        df = gendat()
        orig = df.copy()
        mx = pd.notna(df)
        imp_data = mice.MICEData(df, rng=rs)
        nrow, ncol = df.shape

        assert_allclose(imp_data.ix_miss["x1"], np.arange(60))
        assert_allclose(imp_data.ix_obs["x1"], np.arange(60, 200))
        assert_allclose(imp_data.ix_miss["x2"], np.arange(40))
        assert_allclose(imp_data.ix_miss["x3"], np.arange(10, 30, 2))
        assert_allclose(
            imp_data.ix_obs["x3"],
            np.concatenate((np.arange(10), np.arange(11, 30, 2), np.arange(30, 200))),
        )
        assert_equal(
            [set(imp_data.data[col]) for col in imp_data.data],
            [set(df[col].dropna()) for col in df],
        )

        for _ in range(3):
            imp_data.update_all()
            assert_equal(imp_data.data.shape[0], nrow)
            assert_equal(imp_data.data.shape[1], ncol)
            assert_allclose(orig[mx], imp_data.data[mx])
            assert_equal(
                [set(imp_data.data[col]) for col in imp_data.data],
                [set(df[col].dropna()) for col in df],
            )

        fml = "x1 ~ x2 + x3 + x4 + x5 + y"
        assert_equal(imp_data.conditional_formula["x1"], fml)

        # Order of 3 and 4 is not deterministic
        # since both have 10 missing
        assert tuple(imp_data._cycle_order) in (
            ("x5", "x3", "x4", "y", "x2", "x1"),
            ("x5", "x4", "x3", "y", "x2", "x1"),
        )

        # Should make a copy
        assert df is not imp_data.data

        endog_obs, exog_obs, exog_miss, predict_obs_kwds, predict_miss_kwds = (
            imp_data.get_split_data("x3")
        )
        assert_equal(len(endog_obs), 190)
        assert_equal(exog_obs.shape, [190, 6])
        assert_equal(exog_miss.shape, [10, 6])

    def test_split_data_predict_kwds_use_missing_rows(self):
        # predict_miss_kwds must be subset to the rows where the variable
        # being imputed is missing, not to the observed rows.
        rs = np.random.RandomState(3927)
        df = gendat()
        imp_data = mice.MICEData(df, rng=rs)
        imp_data.set_imputer(
            "x3",
            formula="x1 + x2 + x4 + x5 + y",
            predict_kwds={"offset": mice.PatsyFormula("x5")},
        )

        ixo = imp_data.ix_obs["x3"]
        ixm = imp_data.ix_miss["x3"]
        x5 = np.asarray(imp_data.data["x5"])

        _, exog_obs, exog_miss, predict_obs_kwds, predict_miss_kwds = (
            imp_data.get_split_data("x3")
        )

        assert_equal(predict_obs_kwds["offset"].shape[0], exog_obs.shape[0])
        assert_equal(predict_miss_kwds["offset"].shape[0], exog_miss.shape[0])
        assert_allclose(predict_obs_kwds["offset"], x5[ixo])
        assert_allclose(predict_miss_kwds["offset"], x5[ixm])

    def test_column_names_not_strings(self):
        df = pd.DataFrame(np.ones((5, 2)))
        df.iloc[0, 0] = np.nan
        with pytest.raises(ValueError, match="column names should be string"):
            mice.MICEData(df)

    def test_variable_without_observed_values(self):
        df = pd.DataFrame(
            {"a": [1.0, 2.0, 3.0, 4.0], "b": [np.nan] * 4, "c": [1.0, np.nan, 2, 3]}
        )
        with pytest.raises(ValueError, match="has no observed values"):
            mice.MICEData(df)

    def test_perturb_gaussian_by_hand(self):
        # The conditional model is fit by OLS to the current data (observed
        # values of x4, current imputed values of the predictors), and the
        # parameters are a draw from the normal approximation of the fit.
        df = gendat()
        imp_data = mice.MICEData(df, rng=np.random.default_rng(5))
        imp_data.update_all()
        rng = copy.deepcopy(imp_data.rng)
        imp_data.perturb_params("x4")

        obs = df["x4"].notna().to_numpy()
        data = imp_data.data
        exog = np.column_stack(
            [np.ones(len(data)), data[["x1", "x2", "x3", "x5", "y"]]]
        )[obs]
        endog = data["x4"].to_numpy()[obs]
        params = np.linalg.lstsq(exog, endog, rcond=None)[0]
        resid = endog - exog @ params
        scale = resid @ resid / (exog.shape[0] - exog.shape[1])
        cov = scale * np.linalg.inv(exog.T @ exog)
        results = imp_data.results["x4"]
        assert_allclose(results.params, params, rtol=1e-8)
        assert_allclose(results.cov_params(), cov, rtol=1e-8)
        draw = rng.multivariate_normal(mean=results.params, cov=results.cov_params())
        assert_allclose(imp_data.params["x4"], draw, rtol=1e-10)

    @pytest.mark.parametrize("rng_type", ["generator", "randomstate"])
    def test_perturb_boot_by_hand(self, rng_type):
        # The bootstrap fit is the OLS fit to a resample (with replacement) of
        # the rows in which x4 is observed.
        if rng_type == "generator":
            rng = np.random.default_rng(6)
        else:
            rng = np.random.RandomState(6)
        df = gendat()
        imp_data = mice.MICEData(df, perturbation_method="boot", rng=rng)
        imp_data.update_all()
        rng = copy.deepcopy(imp_data.rng)
        imp_data.perturb_params("x4")

        obs = df["x4"].notna().to_numpy()
        data = imp_data.data
        exog = np.column_stack(
            [np.ones(len(data)), data[["x1", "x2", "x3", "x5", "y"]]]
        )[obs]
        endog = data["x4"].to_numpy()[obs]
        m = endog.shape[0]
        if rng_type == "generator":
            rix = rng.integers(0, m, size=m)
        else:
            rix = rng.randint(0, m, m)
        params = np.linalg.lstsq(exog[rix], endog[rix], rcond=None)[0]
        assert_allclose(imp_data.params["x4"], params, rtol=1e-8)

    def test_impute_pmm_nearest_neighbor(self):
        # With k_pmm=1, predictive mean matching imputes the observed value
        # whose prediction is closest to the prediction for the missing case.
        df = gendat()
        imp_data = mice.MICEData(df, k_pmm=1, rng=np.random.default_rng(7))
        imp_data.update_all()
        imp_data.perturb_params("x4")
        before = imp_data.data.copy()
        imp_data.impute("x4")

        obs = df["x4"].notna().to_numpy()
        exog = np.column_stack(
            [np.ones(len(before)), before[["x1", "x2", "x3", "x5", "y"]]]
        )
        pred = exog @ imp_data.params["x4"]
        dist = np.abs(pred[~obs][:, None] - pred[obs][None, :])
        expected = before["x4"].to_numpy()[obs][np.argmin(dist, axis=1)]
        assert_allclose(imp_data.data["x4"].to_numpy()[~obs], expected, rtol=1e-12)
        other = [c for c in df.columns if c != "x4"]
        assert_allclose(imp_data.data[other], before[other], rtol=1e-12)
        assert_allclose(imp_data.data["x4"][obs], df["x4"][obs], rtol=1e-12)

    def test_update_complete_variable(self):
        # Updating a variable without missing values refits its model but
        # leaves the data unchanged.
        df = gendat()
        df["z"] = np.arange(df.shape[0]) / 10.0
        imp_data = mice.MICEData(df, rng=np.random.default_rng(8))
        imp_data.update_all()
        assert "z" not in imp_data._cycle_order
        before = imp_data.data.copy()
        imp_data.update("z")
        pd.testing.assert_frame_equal(imp_data.data, before)
        others = [c for c in df.columns if c != "z"]
        exog = np.column_stack([np.ones(len(before)), before[others]])
        params = np.linalg.lstsq(exog, before["z"].to_numpy(), rcond=None)[0]
        assert_allclose(imp_data.results["z"].params, params, rtol=1e-8)

    @pytest.mark.parametrize("method", ["bootstrap", "Boot", "GAUSSIAN", "bogus"])
    def test_unknown_perturbation_method(self, method):
        # An unknown perturbation method raises when it is set; it raised at
        # the first update
        match = "perturbation_method must be one of: 'gaussian', 'boot'"
        with pytest.raises(ValueError, match=match):
            mice.MICEData(gendat(), perturbation_method=method)
        imp_data = mice.MICEData(gendat(), rng=np.random.default_rng(9))
        with pytest.raises(ValueError, match=match):
            imp_data.set_imputer("x1", perturbation_method=method)
        assert imp_data.perturbation_method["x1"] == "gaussian"

    def test_unknown_perturbation_method_not_imputed(self):
        # The method of a variable without missing values is never used
        df = gendat()
        df["x3"] = df["x3"].fillna(0.0)
        expected = mice.MICEData(df, rng=np.random.default_rng(9))
        expected.update_all(2)
        imp_data = mice.MICEData(df, rng=np.random.default_rng(9))
        with pytest.warns(FutureWarning, match="no missing values") as record:
            imp_data.set_imputer("x3", perturbation_method="none")
        assert record[0].filename == __file__
        assert imp_data.perturbation_method["x3"] == "gaussian"
        imp_data.update_all(2)
        pd.testing.assert_frame_equal(imp_data.data, expected.data)

    @pytest.mark.parametrize(
        "default, method",
        [("gaussian", None), ("gaussian", "gaussian"), ("boot", "gaussian")],
    )
    def test_set_imputer_regularized_gaussian(self, default, method):
        # regularized=True needs the boot perturbation method: the gaussian
        # method ignored it and fit the imputation model without
        # regularization.  Nothing is changed.
        imp_data = mice.MICEData(gendat(), perturbation_method=default)
        formula = imp_data.conditional_formula["x1"]
        with pytest.raises(ValueError, match="requires the 'boot' perturbation"):
            imp_data.set_imputer(
                "x1", "x2 + y", perturbation_method=method, regularized=True
            )
        assert imp_data.conditional_formula["x1"] == formula
        assert not imp_data.regularized["x1"]
        assert imp_data.perturbation_method["x1"] == default

    @pytest.mark.parametrize("default, method", [("gaussian", "boot"), ("boot", None)])
    def test_set_imputer_regularized_boot(self, default, method):
        imp_data = mice.MICEData(gendat(), perturbation_method=default)
        imp_data.set_imputer(
            "x1", "x2 + y", perturbation_method=method, regularized=True
        )
        assert imp_data.conditional_formula["x1"] == "x1 ~ x2 + y"
        assert imp_data.regularized["x1"]
        assert imp_data.perturbation_method["x1"] == "boot"

    def test_predict_without_predicted_values(self):
        class ListOLS(sm.OLS):
            def predict(self, params, exog=None, *args, **kwargs):
                return list(super().predict(params, exog, *args, **kwargs))

        imp_data = mice.MICEData(gendat(), rng=np.random.default_rng(10))
        imp_data.set_imputer("x4", model_class=ListOLS)
        with pytest.raises(ValueError, match="cannot obtain predicted values"):
            imp_data.update("x4")

    def test_boot_two_column_init_kwds(self):
        # A PatsyFormula with two columns gives a 2-d keyword argument, whose
        # rows are resampled together with endog and exog in the bootstrap.
        rng = np.random.default_rng(12)
        n, n_groups = 120, 12
        groups = np.repeat(np.arange(n_groups), n // n_groups).astype(float)
        x2 = rng.normal(size=n)
        x3 = rng.normal(size=n)
        slopes = rng.normal(size=(n_groups, 2))[groups.astype(int)]
        x1 = 1 + x2 + x3 + slopes[:, 0] * x2 + slopes[:, 1] * x3
        x1 += 0.5 * rng.normal(size=n)
        df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "g": groups})
        df.loc[:14, "x1"] = np.nan

        imp_data = mice.MICEData(df, rng=np.random.default_rng(3))
        imp_data.set_imputer(
            "x1",
            formula="x2 + x3",
            model_class=sm.MixedLM,
            init_kwds={
                "groups": mice.PatsyFormula("g"),
                "exog_re": mice.PatsyFormula("x2 + x3"),
            },
            perturbation_method="boot",
        )
        rng = copy.deepcopy(imp_data.rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            imp_data.update("x1")

        obs = df["x1"].notna().to_numpy()
        m = obs.sum()
        rix = rng.integers(0, m, size=m)
        model = imp_data.models["x1"]
        x23 = df.loc[obs, ["x2", "x3"]].to_numpy()[rix]
        assert_allclose(model.exog_re, x23)
        assert_allclose(model.exog, np.column_stack([np.ones(m), x23]))
        assert_allclose(model.endog, df.loc[obs, "x1"].to_numpy()[rix])
        assert_equal(model.groups, groups[obs][rix])

    @pytest.mark.skipif(not PD_LT_3_1_0, reason="SettingWithCopyWarning removed in pandas 3.1.0")
    def test_settingwithcopywarning(self):
        """
        Test that MICEData does not throw a
        SettingWithCopyWarning when imputing
        # gh5430
        """
        rs = np.random.RandomState(8214223)
        df = gendat()
        # There need to be some ints in here for the error to be thrown
        df["intcol"] = np.arange(len(df))
        df["intcol"] = df.intcol.astype("int32")

        miceData = mice.MICEData(df, rng=rs)

        with pd.option_context("mode.chained_assignment", "warn"):
            with warnings.catch_warnings(record=True) as ws:
                warnings.simplefilter("always")
                miceData.update_all()
                # Only include pandas warnings. There are many from patsy
                # and sometimes warnings from other packages here
                ws = [w for w in ws if "\\pandas\\" in w.filename]
                assert len(ws) == 0

    def test_next_sample(self):
        rs = np.random.RandomState(82143)
        df = gendat()
        imp_data = mice.MICEData(df, rng=rs)

        all_x = []
        for _ in range(2):
            x = imp_data.next_sample()
            assert isinstance(x, pd.DataFrame)
            assert_equal(df.shape, x.shape)
            all_x.append(x)

        # The returned dataframes are all the same object
        assert all_x[0] is all_x[1]

    def test_pertmeth(self):
        # Test with specified perturbation method.
        rs = np.random.RandomState(80223)
        df = gendat()
        orig = df.copy()
        mx = pd.notna(df)
        nrow, ncol = df.shape

        for pert_meth in "gaussian", "boot":

            imp_data = mice.MICEData(df, perturbation_method=pert_meth, rng=rs)

            for _ in range(2):
                imp_data.update_all()
                assert_equal(imp_data.data.shape[0], nrow)
                assert_equal(imp_data.data.shape[1], ncol)
                assert_allclose(orig[mx], imp_data.data[mx])

        # Order of 3 and 4 is not deterministic
        # since both have 10 missing
        assert tuple(imp_data._cycle_order) in (
            ("x5", "x3", "x4", "y", "x2", "x1"),
            ("x5", "x4", "x3", "y", "x2", "x1"),
        )

    def test_pmm_fewer_observed_than_k_pmm(self):
        # With at most k_pmm observed values, each of them is a donor with
        # equal probability.  The positions of the window of 2 * k_pmm
        # candidates that are outside the observed values were clipped to the
        # first or last of them, so the observed values with the smallest and
        # largest predictions were imputed far too often.
        rng = np.random.default_rng(21)
        n = 40
        df = pd.DataFrame({"x": rng.normal(size=n), "y": rng.normal(size=n)})
        df.loc[10:, "x"] = np.nan
        imp_data = mice.MICEData(df, rng=np.random.default_rng(22))
        assert imp_data.k_pmm == 20
        imp_data.perturb_params("x")
        before = imp_data.data.copy()
        rng = np.random.default_rng()
        rng.bit_generator.state = imp_data.rng.bit_generator.state
        imp_data.impute("x")

        # The imputed value is the ir-th closest observed value in terms of
        # the predictions, with ir drawn uniformly from the 10 observed values
        obs = df["x"].notna().to_numpy()
        pred = np.column_stack([np.ones(n), before["y"]]) @ imp_data.params["x"]
        dist = np.abs(pred[~obs][:, None] - pred[obs][None, :])
        ir = rng.integers(0, 10, (~obs).sum())
        closest = np.argsort(dist, axis=1)[np.arange(dist.shape[0]), ir]
        expected = before["x"].to_numpy()[obs][closest]
        assert_allclose(imp_data.data["x"].to_numpy()[~obs], expected, rtol=1e-12)

    def test_phreg(self):

        gen = np.random.RandomState(8742)
        n = 300
        x1 = gen.normal(size=n)
        x2 = gen.normal(size=n)
        event_time = gen.exponential(size=n) * np.exp(x1)
        obs_time = gen.exponential(size=n)
        time = np.where(event_time < obs_time, event_time, obs_time)
        status = np.where(time == event_time, 1, 0)
        df = pd.DataFrame({"time": time, "status": status, "x1": x1, "x2": x2})
        df.loc[10:40, "time"] = np.nan
        df.loc[10:40, "status"] = np.nan
        df.loc[30:50, "x1"] = np.nan
        df.loc[40:60, "x2"] = np.nan

        from statsmodels.duration.hazard_regression import PHReg

        # Save the dataset size at each iteration.
        hist = []

        def cb(imp):
            hist.append(imp.data.shape)

        for pm in "gaussian", "boot":
            # row 40 is missing in all variables
            with pytest.warns(ValueWarning, match="1 of the 300 rows"):
                idata = mice.MICEData(
                    df, perturbation_method=pm, history_callback=cb, rng=gen
                )
            idata.set_imputer(
                "time",
                "0 + x1 + x2",
                model_class=PHReg,
                init_kwds={"status": mice.PatsyFormula("status")},
                predict_kwds={"pred_type": "hr"},
                perturbation_method=pm,
            )

            x = idata.next_sample()
            assert isinstance(x, pd.DataFrame)

        assert all(val == (299, 4) for val in hist)

    def test_set_imputer(self):
        # Test with specified perturbation method.
        rs = np.random.RandomState(82144123)
        from statsmodels.genmod.generalized_linear_model import (
            GLMResultsWrapper,
        )
        from statsmodels.regression.linear_model import (
            RegressionResultsWrapper,
        )

        df = gendat()
        orig = df.copy()
        mx = pd.notna(df)
        nrow, ncol = df.shape

        imp_data = mice.MICEData(df, rng=rs)
        imp_data.set_imputer("x1", "x3 + x4 + x3*x4")
        imp_data.set_imputer("x2", "x4 + I(x5**2)")
        imp_data.set_imputer(
            "x3", model_class=sm.GLM, init_kwds={"family": sm.families.Binomial()}
        )

        imp_data.update_all()
        assert_equal(imp_data.data.shape[0], nrow)
        assert_equal(imp_data.data.shape[1], ncol)
        assert_allclose(orig[mx], imp_data.data[mx])
        for j in range(1, 6):
            if j == 3:
                assert_equal(isinstance(imp_data.models["x3"], sm.GLM), True)
                assert_equal(
                    isinstance(imp_data.models["x3"].family, sm.families.Binomial), True
                )
                assert_equal(
                    isinstance(imp_data.results["x3"], GLMResultsWrapper), True
                )
            else:
                assert_equal(isinstance(imp_data.models[f"x{j:d}"], sm.OLS), True)
                assert_equal(
                    isinstance(imp_data.results[f"x{j:d}"], RegressionResultsWrapper),
                    True,
                )

        fml = "x1 ~ x3 + x4 + x3*x4"
        assert_equal(imp_data.conditional_formula["x1"], fml)

        fml = "x4 ~ x1 + x2 + x3 + x5 + y"
        assert_equal(imp_data.conditional_formula["x4"], fml)

        # Order of 3 and 4 is not deterministic
        # since both have 10 missing
        assert tuple(imp_data._cycle_order) in (
            ("x5", "x3", "x4", "y", "x2", "x1"),
            ("x5", "x4", "x3", "y", "x2", "x1"),
        )

    def test_set_imputer_k_pmm(self):
        # set_imputer set k_pmm for all variables, and its default of 20
        # replaced the k_pmm of MICEData whenever it was called.
        df = gendat()
        imp_data = mice.MICEData(df, k_pmm=1, rng=np.random.default_rng(23))
        imp_data.set_imputer("x1", formula="x2 + x3")
        imp_data.set_imputer("x2", k_pmm=3)
        imp_data.set_imputer("x2", formula="x1 + x4")
        assert imp_data.k_pmm == 1
        imp_data.update_all()

        def check(vname, others, k_pmm):
            imp_data.perturb_params(vname)
            before = imp_data.data.copy()
            rng = np.random.default_rng()
            rng.bit_generator.state = imp_data.rng.bit_generator.state
            imp_data.impute(vname)
            # The imputed value is the ir-th closest observed value in terms
            # of the predictions, with ir drawn uniformly from k_pmm donors
            obs = df[vname].notna().to_numpy()
            exog = np.column_stack([np.ones(len(before)), before[others]])
            pred = exog @ imp_data.params[vname]
            dist = np.abs(pred[~obs][:, None] - pred[obs][None, :])
            ir = rng.integers(0, k_pmm, (~obs).sum())
            closest = np.argsort(dist, axis=1)[np.arange(dist.shape[0]), ir]
            expected = before[vname].to_numpy()[obs][closest]
            imputed = imp_data.data[vname].to_numpy()[~obs]
            assert_allclose(imputed, expected, rtol=1e-12)

        check("x4", ["x1", "x2", "x3", "x5", "y"], 1)
        check("x1", ["x2", "x3"], 1)
        check("x2", ["x1", "x4"], 3)

    def test_set_imputer_k_pmm_float(self):
        imp_data = mice.MICEData(gendat(), rng=np.random.default_rng(24))
        with pytest.raises(TypeError, match="k_pmm must be integer_like"):
            imp_data.set_imputer("x1", k_pmm=2.5)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_plot_missing_pattern(self, close_figures):
        rs = np.random.RandomState(410223)
        df = gendat()
        imp_data = mice.MICEData(df, rng=rs)

        for row_order in "pattern", "raw":
            for hide_complete_rows in False, True:
                for color_row_patterns in False, True:
                    plt.clf()
                    imp_data.plot_missing_pattern(
                        row_order=row_order,
                        hide_complete_rows=hide_complete_rows,
                        color_row_patterns=color_row_patterns,
                    )
                    close_figures()

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_plot_bivariate(self, close_figures):
        rs = np.random.RandomState(810223)
        df = gendat()
        imp_data = mice.MICEData(df, rng=rs)
        imp_data.update_all()

        plt.clf()
        for plot_points in False, True:
            fig = imp_data.plot_bivariate("x2", "x4", plot_points=plot_points)
            fig.get_axes()[0].set_title("plot_bivariate")
            close_figures()

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_fit_obs(self, close_figures):
        rs = np.random.RandomState(82144123)
        df = gendat()
        imp_data = mice.MICEData(df, rng=rs)
        imp_data.update_all()

        plt.clf()
        for plot_points in False, True:
            fig = imp_data.plot_fit_obs("x4", plot_points=plot_points)
            fig.get_axes()[0].set_title("plot_fit_scatterplot")
            close_figures()

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize("jitter", [0.3, (0.1, 0.4)])
    @pytest.mark.parametrize("cols", [("k", "x4"), ("x4", "k")])
    def test_plot_jitter(self, close_figures, jitter, cols):
        # The jitter was added in place to the imputed data without
        # copy-on-write, and the plots raised with an integer variable or,
        # for plot_fit_obs, with copy-on-write.
        df = gendat()
        df["k"] = np.arange(df.shape[0]) % 5
        jx, jy = (jitter, jitter) if np.isscalar(jitter) else jitter
        n = df.shape[0]
        obs = df["x4"].notna().to_numpy()

        def copy_rng(rng):
            out = np.random.default_rng()
            out.bit_generator.state = rng.bit_generator.state
            return out

        def check():
            imp_data = mice.MICEData(df, rng=np.random.default_rng(16))
            imp_data.update_all()
            before = imp_data.data.copy()

            rng = copy_rng(imp_data.rng)
            fig = imp_data.plot_bivariate(*cols, jitter=jitter, lowess_min_n=n + 1)
            x = before[cols[0]].to_numpy(dtype=float) + jx * rng.normal(size=n)
            y = before[cols[1]].to_numpy(dtype=float) + jy * rng.normal(size=n)
            expected = np.column_stack([x[obs], y[obs]])
            assert_allclose(fig.axes[0].lines[0].get_xydata(), expected, rtol=1e-12)
            pd.testing.assert_frame_equal(imp_data.data, before)

            rng = copy_rng(imp_data.rng)
            fig = imp_data.plot_fit_obs("x4", jitter=jitter, lowess_min_n=n + 1)
            others = ["x1", "x2", "x3", "x5", "y", "k"]
            exog = np.column_stack([np.ones(n), before[others]])
            fitted = exog @ imp_data.results["x4"].params
            x = before["x4"].to_numpy() + jx * rng.normal(size=n)
            y = fitted + jy * rng.normal(size=n)
            expected = np.column_stack([x[obs], y[obs]])
            assert_allclose(fig.axes[0].lines[0].get_xydata(), expected, rtol=1e-10)
            pd.testing.assert_frame_equal(imp_data.data, before)

        if PD_LT_3:
            # The data were changed in place only without copy-on-write
            with pd.option_context("mode.copy_on_write", False):
                check()
        else:
            check()

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_plot_imputed_hist(self, close_figures):
        rs = np.random.RandomState(821423)
        df = gendat()
        imp_data = mice.MICEData(df, rng=rs)
        imp_data.update_all()

        plt.clf()
        for _ in False, True:
            fig = imp_data.plot_imputed_hist("x4")
            fig.get_axes()[0].set_title("plot_imputed_hist")
            close_figures()

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize("row_order", ["pattern", "proportion", "raw"])
    @pytest.mark.parametrize("column_order", ["pattern", "proportion", "raw"])
    def test_plot_missing_pattern_order(self, close_figures, row_order, column_order):
        df = gendat()
        df["z"] = 1.0
        imp_data = mice.MICEData(df, rng=np.random.default_rng(11))
        miss = df.isna().to_numpy().astype(float)

        fig, ax = plt.subplots()
        out = imp_data.plot_missing_pattern(
            ax=ax,
            row_order=row_order,
            column_order=column_order,
            hide_complete_columns=True,
            color_row_patterns=False,
        )
        assert out is fig
        img = np.asarray(ax.images[0].get_array())
        labels = [t.get_text() for t in ax.get_xticklabels()]

        # The complete column z is hidden, the others are drawn once each,
        # and the rows of the image are the rows of the missing indicators.
        assert sorted(labels) == sorted(c for c in df.columns if c != "z")
        cols = [list(df.columns).index(c) for c in labels]
        assert sorted(map(tuple, img)) == sorted(map(tuple, miss[:, cols]))

        if column_order == "raw":
            assert cols == sorted(cols)
        elif column_order == "proportion":
            assert np.all(np.diff(miss.mean(0)[cols]) >= 0)
        else:
            assert np.all(np.diff(np.cov(miss.T)[cols, 0]) >= 0)
        if row_order == "raw":
            assert_equal(img, miss[:, cols])
        elif row_order == "proportion":
            assert np.all(np.diff(img.mean(1)) >= 0)
        else:
            assert np.all(np.diff(img @ 2 ** np.arange(img.shape[1])) >= 0)

        # Colored row patterns: same cells, one color per pattern
        fig, ax = plt.subplots()
        imp_data.plot_missing_pattern(
            ax=ax,
            row_order=row_order,
            column_order=column_order,
            hide_complete_columns=True,
        )
        img2 = np.asarray(ax.images[0].get_array())
        assert_equal(img2 > 0, img > 0)
        patterns = [tuple(r) for r in img]
        colors = img2.max(1)
        assert len(set(zip(patterns, colors, strict=True))) == len(set(patterns))
        assert len(set(colors)) == len(set(patterns))

    @pytest.mark.parametrize("arg", ["row_order", "column_order"])
    def test_plot_missing_pattern_invalid_order(self, arg):
        imp_data = mice.MICEData(gendat(), rng=np.random.default_rng(11))
        with pytest.raises(ValueError, match="is not an allowed value"):
            imp_data.plot_missing_pattern(**{arg: "random"})

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_plot_bivariate_lowess(self, close_figures):
        df = gendat()
        imp_data = mice.MICEData(df, rng=np.random.default_rng(13))
        imp_data.update_all()

        fig, ax = plt.subplots()
        out = imp_data.plot_bivariate(
            "x2", "x4", lowess_args={"io": {"frac": 0.5}}, lowess_min_n=5, ax=ax
        )
        assert out is fig
        x = imp_data.data["x2"].to_numpy()
        y = imp_data.data["x4"].to_numpy()
        obs2 = df["x2"].notna().to_numpy()
        obs4 = df["x4"].notna().to_numpy()
        keys = ["oo", "io", "oi", "ii"]
        groups = {
            "oo": obs2 & obs4,
            "io": ~obs2 & obs4,
            "oi": obs2 & ~obs4,
            "ii": ~obs2 & ~obs4,
        }
        for line, key in zip(ax.lines[:4], keys, strict=True):
            ix = groups[key]
            assert_allclose(line.get_xydata(), np.column_stack([x[ix], y[ix]]))
        # Only groups with at least lowess_min_n points get a lowess curve
        # (3 rows have x2 observed and x4 missing).
        lowess_keys = [k for k in keys if groups[k].sum() >= 5]
        assert lowess_keys == ["oo", "io", "ii"]
        assert len(ax.lines) == 4 + len(lowess_keys)
        for line, key in zip(ax.lines[4:], lowess_keys, strict=True):
            ix = groups[key]
            kwds = {"frac": 0.5} if key == "io" else {}
            assert_allclose(line.get_xydata(), lowess(y[ix], x[ix], **kwds))
        assert ax.get_xlabel() == "x2"
        assert ax.get_ylabel() == "x4"

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_plot_fit_obs_lowess(self, close_figures):
        df = gendat()
        imp_data = mice.MICEData(df, rng=np.random.default_rng(14))
        imp_data.update_all()

        fig, ax = plt.subplots()
        out = imp_data.plot_fit_obs(
            "x4", lowess_args={"i": {"frac": 0.8}}, lowess_min_n=5, ax=ax
        )
        assert out is fig
        data = imp_data.data
        exog = np.column_stack(
            [np.ones(len(data)), data[["x1", "x2", "x3", "x5", "y"]]]
        )
        fitted = exog @ imp_data.results["x4"].params
        value = data["x4"].to_numpy()
        obs = df["x4"].notna().to_numpy()
        groups = [obs, ~obs]
        for line, ix in zip(ax.lines[:2], groups, strict=True):
            expected = np.column_stack([value[ix], fitted[ix]])
            assert_allclose(line.get_xydata(), expected, rtol=1e-10)
        assert len(ax.lines) == 4
        for line, ix, kwds in zip(ax.lines[2:], groups, [{}, {"frac": 0.8}], strict=True):
            expected = lowess(fitted[ix], value[ix], **kwds)
            assert_allclose(line.get_xydata(), expected, rtol=1e-10)
        assert ax.get_xlabel() == "x4 observed or imputed"

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize("col", ["x1", "z"])
    def test_plot_imputed_hist_counts(self, close_figures, col):
        df = gendat()
        df["z"] = np.arange(df.shape[0]) / 10.0
        imp_data = mice.MICEData(df, rng=np.random.default_rng(15))
        imp_data.update_all()

        fig, ax = plt.subplots()
        out = imp_data.plot_imputed_hist(
            col,
            ax=ax,
            imp_hist_args={"histtype": "bar", "bins": 4},
            obs_hist_args={"histtype": "bar", "bins": 5},
            all_hist_args={"histtype": "bar", "bins": 6},
        )
        assert out is fig
        value = imp_data.data[col].to_numpy()
        obs = df[col].notna().to_numpy()
        expected = [(value[obs], 5), (value, 6)]
        labels = ["Obs", "All"]
        if col == "x1":
            expected.insert(0, (value[~obs], 4))
            labels.insert(0, "Imp")
        assert len(ax.containers) == len(expected)
        for container, (vals, bins) in zip(ax.containers, expected, strict=True):
            heights = [patch.get_height() for patch in container]
            assert_equal(heights, np.histogram(vals, bins=bins)[0])
        assert [t.get_text() for t in fig.legends[0].get_texts()] == labels

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_plot_imputed_hist_args_not_modified(self, close_figures):
        # The histograms are steps by default, and the caller's dicts do not
        # get the histtype
        from matplotlib.patches import Polygon

        imp_data = mice.MICEData(gendat(), rng=np.random.default_rng(15))
        imp_data.update_all()
        args = [{"bins": 4}, {"bins": 5}, {"bins": 6}]
        fig, ax = plt.subplots()
        imp_data.plot_imputed_hist(
            "x1",
            ax=ax,
            imp_hist_args=args[0],
            obs_hist_args=args[1],
            all_hist_args=args[2],
        )
        assert args == [{"bins": 4}, {"bins": 5}, {"bins": 6}]
        assert len(ax.patches) == 3
        for patch, bins in zip(ax.patches, [4, 5, 6], strict=True):
            assert isinstance(patch, Polygon)
            assert len(np.unique(patch.get_xy()[:, 0])) == bins + 1

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    @pytest.mark.parametrize(
        "name", ["imp_hist_args", "obs_hist_args", "all_hist_args"]
    )
    def test_plot_imputed_hist_args_mapping_deprecated(self, name, close_figures):
        imp_data = mice.MICEData(gendat(), rng=np.random.default_rng(15))
        imp_data.update_all()
        position = ["imp_hist_args", "obs_hist_args", "all_hist_args"].index(name)
        args = UserDict(bins=7)
        fig, ax = plt.subplots()
        with pytest.warns(FutureWarning, match=f"{name} that is a Mapping") as rec:
            imp_data.plot_imputed_hist("x1", ax=ax, **{name: args})
        assert rec[0].filename == __file__
        assert dict(args) == {"bins": 7}
        _, ax2 = plt.subplots()
        imp_data.plot_imputed_hist("x1", ax=ax2, **{name: {"bins": 7}})
        patch, expected = ax.patches[position], ax2.patches[position]
        assert_allclose(patch.get_xy(), expected.get_xy(), rtol=1e-12)

    def test_plot_imputed_hist_args_invalid(self):
        imp_data = mice.MICEData(gendat(), rng=np.random.default_rng(15))
        with pytest.raises(TypeError, match="obs_hist_args must be a dict"):
            imp_data.plot_imputed_hist("x1", obs_hist_args=[("bins", 4)])


def _pooled_ols(datasets, use_t, complete_df=True):
    # MICE results of the OLS fits to fixed imputed data sets; without
    # complete_df, the fits have no df_resid
    fits = [sm.OLS.from_formula("y ~ x1 + x2", d).fit() for d in datasets]
    if not complete_df:

        def without_df_resid(fit):
            cov = fit.cov_params().to_numpy()
            return SimpleNamespace(
                params=fit.params.to_numpy(), cov_params=lambda: cov, scale=fit.scale
            )

        fits = [without_df_resid(fit) for fit in fits]
    mi = mice.MICE("y ~ x1 + x2", sm.OLS, None)
    mi.results_list = fits
    mi.endog_names = "y"
    mi.exog_names = ["Intercept", "x1", "x2"]
    return mi.combine(use_t=use_t)


class TestMICE:

    def test_MICE(self):
        rs = np.random.RandomState(82141)
        df = gendat()
        imp_data = mice.MICEData(df, rng=rs)
        mi = mice.MICE("y ~ x1 + x2 + x1:x2", sm.OLS, imp_data)
        result = mi.fit(1, 3, use_t=False)

        assert issubclass(result.__class__, mice.MICEResults)

        # Smoke test for results
        result.summary()

    @pytest.mark.parametrize("wrapped", [True, False])
    def test_MICE_PHReg(self, wrapped):
        # MICE.combine must pool wrapped results and results of models that do
        # not wrap them.
        from statsmodels.duration.hazard_regression import PHReg

        class UnwrappedPHReg(PHReg):
            def fit(self, *args, **kwargs):
                return super().fit(*args, **kwargs)._results

        rng = np.random.default_rng(4431)
        n = 80
        x = rng.normal(size=n)
        z = rng.normal(size=n)
        t = rng.exponential(size=n) * np.exp(0.5 * x)
        d = (rng.uniform(size=n) < 0.8).astype(float)
        df = pd.DataFrame({"t": t, "d": d, "x": x, "z": z})
        df.loc[rng.choice(n, 10, replace=False), "x"] = np.nan
        df.loc[rng.choice(n, 10, replace=False), "z"] = np.nan

        imp_data = mice.MICEData(df, rng=rng)
        mi = mice.MICE(
            "t ~ x + z",
            PHReg if wrapped else UnwrappedPHReg,
            imp_data,
            n_skip=1,
            init_kwds={"status": "d", "ties": "efron"},
        )
        m = 3
        result = mi.fit(1, m, use_t=False)

        assert issubclass(result.__class__, mice.MICEResults)
        assert len(mi.results_list) == m
        assert hasattr(mi.results_list[0], "_results") == wrapped

        # Compare with Rubin's rules computed directly from the results
        params = np.array([r.params for r in mi.results_list])
        within = np.mean([r.cov_params() for r in mi.results_list], axis=0)
        between = np.cov(params.T)
        total = within + (1 + 1 / m) * between
        assert_allclose(result.params, params.mean(0))
        assert_allclose(result.cov_params(), total)
        assert_allclose(result.bse, np.sqrt(np.diag(total)))
        fmi = (1 + 1 / m) * np.diag(between) / np.diag(total)
        assert_allclose(result.frac_miss_info, fmi)

        # Smoke test for results
        result.summary()

    def test_MICE_combine_unwrapped(self):
        # combine only needs params, cov_params() and scale from each result

        class FakeModel:
            endog_names = "y"
            exog_names = ["a", "b"]

        class FakeResults:
            model = FakeModel()

            def __init__(self, params, cov, scale):
                self.params = np.asarray(params)
                self._cov = np.asarray(cov)
                self.scale = scale

            def cov_params(self):
                return self._cov

        res = [
            FakeResults([1.0, 2.0], [[1.0, 0.2], [0.2, 2.0]], 1.0),
            FakeResults([2.0, 1.0], [[2.0, 0.0], [0.0, 1.0]], 2.0),
            FakeResults([3.0, 6.0], [[3.0, 0.1], [0.1, 3.0]], 3.0),
        ]
        mi = mice.MICE("y ~ a + b", sm.OLS, None)
        mi.results_list = res
        mi.endog_names = FakeModel.endog_names
        mi.exog_names = FakeModel.exog_names
        out = mi.combine(use_t=False)

        params = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 6.0]])
        within = np.mean([r.cov_params() for r in res], axis=0)
        total = within + (4 / 3) * np.cov(params.T)
        assert_allclose(out.params, [2.0, 3.0])
        assert_allclose(out.scale, 2.0)
        assert_allclose(out.cov_params(), total)

    @pytest.mark.parametrize(
        "use_t, complete_df", [(True, True), (True, False), (False, True), (None, True)]
    )
    def test_MICE_combine_barnard_rubin(self, use_t, complete_df):
        # Pooling the OLS fits to five imputed data sets with use_t=True
        # matches mice::pool, with the df_resid of OLS (57) or, if the
        # results have none, the large-sample degrees of freedom.  use_t=False
        # and the default (with a FutureWarning) use the normal distribution.
        res = results_barnard_rubin
        fits = [
            sm.OLS.from_formula("y ~ x1 + x2", d).fit()
            for d in res.imputed_datasets()
        ]
        if not complete_df:

            def without_df_resid(fit):
                cov = fit.cov_params().to_numpy()
                return SimpleNamespace(
                    params=fit.params.to_numpy(), cov_params=lambda: cov, scale=fit.scale
                )

            fits = [without_df_resid(fit) for fit in fits]
        mi = mice.MICE("y ~ x1 + x2", sm.OLS, None)
        mi.results_list = fits
        mi.endog_names = "y"
        mi.exog_names = ["Intercept", "x1", "x2"]
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            r = mi.combine(use_t=use_t)
        if use_t is None:
            assert len(record) == 1
            assert record[0].category is FutureWarning
            assert "MICE.combine uses the normal" in str(record[0].message)
            assert record[0].filename == __file__
        else:
            assert len(record) == 0

        assert r.use_t is bool(use_t)
        assert_allclose(r.params, res.params, rtol=1e-10)
        assert_allclose(r.bse, res.bse, rtol=1e-10)
        assert_allclose(r.lambda_, res.lam, rtol=1e-10)
        if use_t:
            expected = res.dfcom_57 if complete_df else res.dfcom_inf
            assert_allclose(r.df_resid, expected["dfcom"], rtol=1e-15)
            assert_allclose(r.df_resid_inference, expected["df"], rtol=1e-10)
            assert_allclose(r.frac_miss_info, expected["fmi"], rtol=1e-10)
            assert_allclose(r.pvalues, expected["pvalues"], rtol=1e-10)
            assert_allclose(r.conf_int(), expected["conf_int_95"], rtol=1e-10)
            assert_allclose(r.conf_int(0.1), expected["conf_int_90"], rtol=1e-10)
        else:
            assert not hasattr(r, "df_resid_inference")
            assert_allclose(r.frac_miss_info, res.lam, rtol=1e-10)
            z = np.asarray(res.params) / np.asarray(res.bse)
            pvalues = 2 * stats.norm.sf(np.abs(z))
            assert_allclose(r.pvalues, pvalues, rtol=1e-9)

    @pytest.mark.parametrize("use_t", [True, False, None])
    def test_MICE_fit_use_t(self, use_t):
        # fit pools with the use_t option and warns once for the default
        imp_data = mice.MICEData(gendat(), rng=np.random.default_rng(5310))
        mi = mice.MICE("y ~ x1 + x2", sm.OLS, imp_data)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            r = mi.fit(1, 4, use_t=use_t)
        future = [w for w in record if w.category is FutureWarning]
        if use_t is None:
            assert len(future) == 1
            assert "MICE.fit uses the normal" in str(future[0].message)
            assert future[0].filename == __file__
        else:
            assert len(future) == 0
        assert r.use_t is bool(use_t)

        # Rubin's rules and the Barnard-Rubin degrees of freedom by hand,
        # with the complete-data degrees of freedom 200 - 3 of OLS
        m = 4
        params = np.array([fit.params for fit in mi.results_list])
        within = np.diag(np.mean([fit.cov_params() for fit in mi.results_list], 0))
        between = (1 + 1 / m) * np.diag(np.cov(params.T))
        lam = between / (within + between)
        assert_allclose(r.lambda_, lam, rtol=1e-10)
        tvalues = params.mean(0) / np.sqrt(within + between)
        if use_t:
            df_old = (m - 1) / lam**2
            df_obs = 198 / 200 * 197 * (1 - lam)
            df = df_old * df_obs / (df_old + df_obs)
            riv = between / within
            fmi = (riv + 2 / (df + 3)) / (riv + 1)
            assert_allclose(r.df_resid_inference, df, rtol=1e-10)
            assert_allclose(r.frac_miss_info, fmi, rtol=1e-10)
            pvalues = 2 * stats.t.sf(np.abs(tvalues), df)
        else:
            assert_allclose(r.frac_miss_info, lam, rtol=1e-10)
            pvalues = 2 * stats.norm.sf(np.abs(tvalues))
        assert_allclose(r.pvalues, pvalues, rtol=1e-10)

    @pytest.mark.parametrize("method", ["fit", "combine"])
    def test_MICE_use_t_invalid(self, method):
        mi = mice.MICE("y ~ x1 + x2", sm.OLS, mice.MICEData(gendat(), rng=0))
        with pytest.raises(TypeError, match="use_t must be a bool"):
            getattr(mi, method)(use_t="yes")

    @pytest.mark.parametrize("complete_df", [True, False])
    @pytest.mark.parametrize("hypothesis", list(results_barnard_rubin.contrasts))
    def test_MICE_t_test_rubin(self, hypothesis, complete_df):
        # A t test of one restriction pools its estimates in the fits by
        # Rubin's rules, with their Barnard-Rubin degrees of freedom
        # (mice::pool.scalar); the F test of the restriction is the same test
        expected = results_barnard_rubin.contrasts[hypothesis]
        dfcom = "57" if complete_df else "inf"
        datasets = results_barnard_rubin.imputed_datasets()
        r = _pooled_ols(datasets, use_t=True, complete_df=complete_df)
        t = r.t_test(hypothesis, future_shape=True)
        assert t.distribution == "t"
        assert_allclose(t.effect, [expected["effect"]], rtol=1e-10)
        assert_allclose(t.sd, [expected["sd"]], rtol=1e-10)
        assert_allclose(t.tvalue, [expected["tvalue"]], rtol=1e-10)
        assert_allclose(t.df_denom, [expected[f"df_{dfcom}"]], rtol=1e-10)
        assert_allclose(t.pvalue, expected[f"pvalue_{dfcom}"], rtol=1e-9)
        assert_allclose(t.conf_int(), [expected[f"conf_int_{dfcom}"]], rtol=1e-10)
        for use_t in (True, False):
            r = _pooled_ols(datasets, use_t=use_t, complete_df=complete_df)
            for f in (r.f_test(hypothesis), r.wald_test(hypothesis, use_f=True)):
                assert f.distribution == "F"
                assert_allclose(f.fvalue, expected["tvalue"] ** 2, rtol=1e-10)
                assert f.df_num == 1
                assert_allclose(f.df_denom, expected[f"df_{dfcom}"], rtol=1e-10)
                assert_allclose(f.pvalue, expected[f"pvalue_{dfcom}"], rtol=1e-9)

    def test_MICE_t_test_rows(self):
        # Each row of a t test has its own degrees of freedom: those of the
        # parameters are df_resid_inference
        res = results_barnard_rubin
        r = _pooled_ols(res.imputed_datasets(), use_t=True)
        t = r.t_test(np.eye(3))
        assert_allclose(t.effect, res.params, rtol=1e-10)
        assert_allclose(t.sd, res.bse, rtol=1e-10)
        assert_allclose(t.df_denom, res.dfcom_57["df"], rtol=1e-10)
        assert_allclose(t.pvalue, res.dfcom_57["pvalues"], rtol=1e-9)
        assert_allclose(t.conf_int(), res.dfcom_57["conf_int_95"], rtol=1e-10)
        expected = list(res.contrasts.values())
        t = r.t_test(", ".join(res.contrasts))
        assert_allclose(t.tvalue, [e["tvalue"] for e in expected], rtol=1e-10)
        assert_allclose(t.df_denom, [e["df_57"] for e in expected], rtol=1e-10)
        assert_allclose(t.pvalue, [e["pvalue_57"] for e in expected], rtol=1e-9)

    @pytest.mark.parametrize("use_t", [True, False])
    @pytest.mark.parametrize("complete_df", [True, False])
    @pytest.mark.parametrize("hypothesis", list(results_barnard_rubin.d1))
    def test_MICE_f_test_d1(self, hypothesis, complete_df, use_t):
        # An F test of two or more restrictions is D1 with the degrees of
        # freedom of Reiter (2007), or without df_resid of Li, Raghunathan
        # and Rubin (1991), as mice::D1; f_test does not depend on use_t
        expected = results_barnard_rubin.d1[hypothesis]
        dfcom = "57" if complete_df else "inf"
        datasets = results_barnard_rubin.imputed_datasets()
        r = _pooled_ols(datasets, use_t=use_t, complete_df=complete_df)
        tests = [r.f_test(hypothesis), r.wald_test(hypothesis, use_f=True)]
        if use_t:
            tests.append(r.wald_test(hypothesis))
        for f in tests:
            assert f.distribution == "F"
            assert_allclose(f.fvalue, expected["F"], rtol=1e-10)
            assert f.df_num == expected["df_num"]
            assert_allclose(f.df_denom, expected[f"df_{dfcom}"], rtol=1e-10)
            assert_allclose(f.pvalue, expected[f"pvalue_{dfcom}"], rtol=1e-9)

    @pytest.mark.parametrize("complete_df", [True, False])
    @pytest.mark.parametrize("m", [2, 3])
    def test_MICE_f_test_few_imputations(self, m, complete_df):
        # With k (m - 1) <= 4, where the formula of Reiter (2007) is not
        # defined (mice::D1 gives the degrees of freedom NaN for m = 2 and 4
        # for m = 3), the degrees of freedom are those of Li, Raghunathan and
        # Rubin (1991) for few imputations, as mitml::testModels without
        # df.com, but at most the complete-data df_resid 57: 377.63 is capped
        # at 57 for m = 2, and 41.61 is kept for m = 3.  Without df_resid,
        # there is no cap.
        expected = results_barnard_rubin.d1_few[m]
        dfcom = "57" if complete_df else "inf"
        datasets = results_barnard_rubin.imputed_datasets()[:m]
        r = _pooled_ols(datasets, use_t=True, complete_df=complete_df)
        for f in (r.f_test("x1 = 0, x2 = 0"), r.wald_test("x1 = 0, x2 = 0")):
            assert f.distribution == "F"
            assert_allclose(f.fvalue, expected["F"], rtol=1e-10)
            assert f.df_num == 2
            assert_allclose(f.df_denom, expected[f"df_{dfcom}"], rtol=1e-10)
            assert_allclose(f.pvalue, expected[f"pvalue_{dfcom}"], rtol=1e-9)

    def test_MICE_tests_normal(self):
        # With use_t=False, t_test and wald_test use the pooled covariance
        # with the normal and the chi-square distribution, as use_t=False
        # and use_f=False do with use_t=True
        res = results_barnard_rubin
        expected = res.contrasts["Intercept - x1 = 1"]
        r = _pooled_ols(res.imputed_datasets(), use_t=False)
        r_t = _pooled_ols(res.imputed_datasets(), use_t=True)
        t = r.t_test(np.eye(3))
        assert t.distribution == "norm"
        assert_allclose(t.sd, res.bse, rtol=1e-10)
        assert_allclose(t.pvalue, r.pvalues, rtol=1e-12)
        z = expected["tvalue"]
        for t in (
            r.t_test("Intercept - x1 = 1", future_shape=True),
            r_t.t_test("Intercept - x1 = 1", use_t=False, future_shape=True),
        ):
            assert t.distribution == "norm"
            assert_allclose(t.effect, [expected["effect"]], rtol=1e-10)
            assert_allclose(t.sd, [expected["sd"]], rtol=1e-10)
            assert_allclose(t.tvalue, [z], rtol=1e-10)
            assert_allclose(t.pvalue, 2 * stats.norm.sf(abs(z)), rtol=1e-9)

        # The Wald statistic of x1 = 0, x2 = 0 with the pooled covariance
        b = np.asarray(res.params)[1:]
        cov = np.asarray(r.cov_params())[1:, 1:]
        stat = b @ np.linalg.solve(cov, b)
        for w in (
            r.wald_test("x1 = 0, x2 = 0"),
            r_t.wald_test("x1 = 0, x2 = 0", use_f=False),
        ):
            assert w.distribution == "chi2"
            assert_allclose(w.statistic, stat, rtol=1e-10)
            assert w.df_denom == 2
            assert_allclose(w.pvalue, stats.chi2.sf(stat, 2), rtol=1e-9)

    @pytest.mark.parametrize("use_t", [True, False])
    def test_MICE_tests_flat(self, use_t):
        # the shapes of 0.15 by default, with a warning
        datasets = results_barnard_rubin.imputed_datasets()
        r = _pooled_ols(datasets, use_t=use_t)
        with pytest.warns(FutureWarning, match="t_test with a single") as record:
            old = r.t_test("x1 = 0")
        assert record[0].filename == __file__
        new = r.t_test("x1 = 0", future_shape=True)
        assert old.sd.shape == old.tvalue.shape == (1, 1)
        assert new.sd.shape == new.tvalue.shape == (1,)
        assert old.pvalue.shape == ()
        assert new.pvalue.shape == (1,)
        assert_allclose(old.pvalue, new.pvalue[0], rtol=1e-12)
        with pytest.warns(FutureWarning, match="wald_test with scalar=False"):
            old = r.wald_test("x1 = 0", scalar=False)
        new = r.wald_test("x1 = 0", scalar=False, future_shape=True)
        assert old.statistic.shape == (1, 1)
        assert new.statistic.shape == (1,)
        assert old.pvalue.shape == ()
        assert_allclose(old.statistic, [new.statistic], rtol=1e-12)

    def test_MICE_wald_test_options(self):
        # cov_p, invcov, df_constraints and scalar with the chi-square
        # distribution, cov_p of t_test with the normal distribution
        res = results_barnard_rubin
        r = _pooled_ols(res.imputed_datasets(), use_t=False)
        r_matrix = np.eye(3)[1:]
        b = np.asarray(res.params)[1:]
        cov = np.asarray(r.cov_params())
        stat = b @ np.linalg.solve(cov[1:, 1:], b)
        w = r.wald_test(r_matrix, cov_p=2 * cov)
        assert_allclose(w.statistic, stat / 2, rtol=1e-10)
        w = r.wald_test(r_matrix, invcov=np.eye(2))
        assert_allclose(w.statistic, b @ b, rtol=1e-10)
        w = r.wald_test(r_matrix, df_constraints=3)
        assert w.df_denom == 3
        assert_allclose(w.pvalue, stats.chi2.sf(stat, 3), rtol=1e-9)
        assert isinstance(r.wald_test(r_matrix).statistic, float)
        assert isinstance(r.wald_test(r_matrix, use_f=True).fvalue, float)
        w = r.wald_test(r_matrix, scalar=False, future_shape=True)
        assert w.statistic.shape == w.pvalue.shape == (1,)
        assert_allclose(w.statistic, [stat], rtol=1e-10)
        w = r.wald_test(r_matrix, use_f=True, scalar=False, future_shape=True)
        assert w.fvalue.shape == w.pvalue.shape == (1,)
        assert_allclose(w.fvalue, [res.d1["x1 = 0, x2 = 0"]["F"]], rtol=1e-10)
        t = r.t_test(r_matrix, cov_p=2 * cov)
        assert_allclose(t.sd, np.sqrt(2) * np.asarray(res.bse)[1:], rtol=1e-10)

    @pytest.mark.parametrize("use_f", [True, False])
    def test_MICE_wald_test_redundant(self, use_f):
        # A redundant restriction is dropped with a warning
        r = _pooled_ols(results_barnard_rubin.imputed_datasets(), use_t=True)
        expected = r.wald_test("x1 = 0, x2 = 0", use_f=use_f)
        with pytest.warns(ValueWarning, match="rank is 2"):
            w = r.wald_test("x1 = 0, x2 = 0, x1 + x2 = 0", use_f=use_f)
        assert w.distribution == expected.distribution
        assert_allclose(w.statistic, expected.statistic, rtol=1e-10)
        assert_allclose(w.pvalue, expected.pvalue, rtol=1e-10)
        assert_allclose(w.dist_args, expected.dist_args, rtol=1e-10)

    @pytest.mark.parametrize(
        "method, kwargs",
        [
            ("t_test", {"cov_p": np.eye(3)}),
            ("f_test", {"cov_p": np.eye(3)}),
            ("f_test", {"invcov": np.eye(2)}),
            ("wald_test", {"df_constraints": 2, "use_f": True}),
        ],
    )
    def test_MICE_tests_mi_df_options(self, method, kwargs):
        # The t and F tests use the fits to the imputed data sets, so they
        # cannot use another covariance
        r = _pooled_ols(results_barnard_rubin.imputed_datasets(), use_t=True)
        with pytest.raises(ValueError, match="cannot be used with the"):
            getattr(r, method)("x1 = 0, x2 = 0", **kwargs)

    @pytest.mark.parametrize("use_t", [True, False])
    def test_MICE_fit_tests(self, use_t):
        # t_test, f_test and wald_test of the results of MICE.fit raised an
        # AttributeError
        imp_data = mice.MICEData(gendat(), rng=np.random.default_rng(5310))
        mi = mice.MICE("y ~ x1 + x2", sm.OLS, imp_data)
        r = mi.fit(1, 4, use_t=use_t)
        t = r.t_test("x1 = 0, x2 = 0")
        assert_allclose(t.tvalue, r.tvalues[1:], rtol=1e-12)
        assert_allclose(t.pvalue, r.pvalues[1:], rtol=1e-12)

        # The Barnard-Rubin df of x2 by hand, with the df_resid 200 - 3 of OLS
        m = 4
        params = np.array([fit.params.iloc[2] for fit in mi.results_list])
        within = np.mean([fit.bse.iloc[2] ** 2 for fit in mi.results_list])
        between = (1 + 1 / m) * np.var(params, ddof=1)
        lam = between / (within + between)
        df_old = (m - 1) / lam**2
        df_obs = 198 / 200 * 197 * (1 - lam)
        df = df_old * df_obs / (df_old + df_obs)
        pvalue = 2 * stats.t.sf(abs(r.tvalues[2]), df)
        t = r.t_test("x2 = 0", use_t=True, future_shape=True)
        assert_allclose(t.df_denom, [df], rtol=1e-10)
        assert_allclose(t.pvalue, pvalue, rtol=1e-10)
        f = r.f_test("x2 = 0")
        assert_allclose(f.fvalue, r.tvalues[2] ** 2, rtol=1e-12)
        assert_allclose(f.pvalue, pvalue, rtol=1e-10)

        b = r.params[1:]
        stat = b @ np.linalg.solve(r.cov_params()[1:, 1:], b)
        w = r.wald_test("x1 = 0, x2 = 0", use_f=False)
        assert_allclose(w.statistic, stat, rtol=1e-10)
        assert_allclose(w.pvalue, stats.chi2.sf(stat, 2), rtol=1e-9)

    def test_MICE_fit_kwds(self):
        # fit_kwds is not modified, its start_params is used for the first
        # fit and the previous estimates are used for the following fits.
        seen = []

        class GLM(sm.GLM):
            def fit(self, **kwargs):
                seen.append(kwargs.get("start_params"))
                return super().fit(**kwargs)

        rs = np.random.RandomState(52983)
        imp_data = mice.MICEData(gendat(), rng=rs)
        start_params = np.array([0.1, 0.2, 0.3])
        fit_kwds = {"start_params": start_params, "maxiter": 50}
        mi = mice.MICE("y ~ x1 + x2", GLM, imp_data, fit_kwds=fit_kwds)
        mi.fit(n_burnin=0, n_imputations=2, use_t=False)

        assert list(fit_kwds) == ["start_params", "maxiter"]
        assert fit_kwds["start_params"] is start_params
        assert_equal(seen[0], start_params)
        assert_allclose(seen[1], mi.results_list[0].params)

    def test_MICE1(self):
        rs = np.random.RandomState(821223)
        df = gendat()
        imp_data = mice.MICEData(df, rng=rs)
        mi = mice.MICE("y ~ x1 + x2 + x1:x2", sm.OLS, imp_data)

        from statsmodels.regression.linear_model import (
            RegressionResultsWrapper,
        )

        for _ in range(3):
            x = mi.next_sample()
            assert issubclass(x.__class__, RegressionResultsWrapper)

    def test_MICE1_regularized(self):
        rs = np.random.RandomState(48476783)
        df = gendat()
        imp = mice.MICEData(df, perturbation_method="boot", rng=rs)
        imp.set_imputer(
            "x1", "x2 + y", fit_kwds={"alpha": 1, "L1_wt": 0}, regularized=True
        )
        imp.update_all()

    def test_MICE2(self):

        from statsmodels.genmod.generalized_linear_model import (
            GLMResultsWrapper,
        )

        rs = np.random.RandomState(48476781)
        df = gendat()
        imp_data = mice.MICEData(df, rng=rs)
        mi = mice.MICE(
            "x3 ~ x1 + x2",
            sm.GLM,
            imp_data,
            init_kwds={"family": sm.families.Binomial()},
        )

        for _ in range(3):
            x = mi.next_sample()
            assert isinstance(x, GLMResultsWrapper)
            assert isinstance(x.family, sm.families.Binomial)


def test_micedata_miss1():
    # test for #4375
    gen = np.random.RandomState(3897)
    data = pd.DataFrame(gen.rand(50, 4))
    data.columns = ["var1", "var2", "var3", "var4"]
    # one column with a single missing value
    data.iloc[1, 1] = np.nan
    data.iloc[[1, 3], 2] = np.nan

    data_imp = mice.MICEData(data, rng=gen)
    data_imp.update_all()

    assert_equal(data_imp.data.isna().values.sum(), 0)

    ix_miss = {
        "var1": np.array([], dtype=np.int64),
        "var2": np.array([1], dtype=np.int64),
        "var3": np.array([1, 3], dtype=np.int64),
        "var4": np.array([], dtype=np.int64),
    }

    for key, val in ix_miss.items():
        assert_equal(data_imp.ix_miss[key], val)


@pytest.mark.parametrize("p", [5, 101, 102, 500])
def test_micedata_many_variables(p):
    # gh-4369: the default formula joined all other variables with "+", and
    # the patsy formula parser raised a RecursionError for a few hundred
    # variables.  Long sums are grouped in parentheses, with the same model.
    rng = np.random.default_rng(4369)
    n = p + 50
    df = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"v{i}" for i in range(p)])
    df.iloc[:20, 0] = np.nan
    imp_data = mice.MICEData(df, rng=np.random.default_rng(1))
    imp_data.update_all()
    # At most 100 terms are joined without parentheses
    fml = imp_data.conditional_formula["v0"]
    assert ("(" in fml) == (p - 1 > 100)

    obs = df.iloc[20:]
    model = imp_data.models["v0"]
    assert_allclose(model.exog, np.column_stack([np.ones(n - 20), obs.iloc[:, 1:]]))
    assert_allclose(model.endog, obs["v0"])
    assert np.isin(imp_data.data["v0"].iloc[:20], obs["v0"]).all()
    pd.testing.assert_frame_equal(imp_data.data.iloc[:, 1:], df.iloc[:, 1:])


def test_mice_data_iterable():
    # gh-7110: iterating over MICEData should yield successive
    # imputed datasets, one update cycle per step.
    rs = np.random.RandomState(986431)
    df = gendat()
    imp_data = mice.MICEData(df, rng=rs)

    it = iter(imp_data)
    assert iter(imp_data) is imp_data

    first = next(it)
    assert isinstance(first, pd.DataFrame)
    assert first.shape == df.shape
    assert not first.isna().any().any()

    datasets = list(itertools.islice(it, 3))
    assert len(datasets) == 3
    assert all(isinstance(d, pd.DataFrame) for d in datasets)


def test_micedata_preserves_index():
    # gh-6532: MICEData silently reset the user's index to 0..n-1, so
    # imputed values could no longer be related back to the original
    # data (all-missing rows are still dropped, but the surviving rows
    # must keep their original labels).
    gen = np.random.RandomState(45902)
    df = pd.DataFrame(gen.normal(size=(25, 3)), index=range(100, 125))
    df.columns = ["x1", "x2", "x3"]
    df.iloc[[2, 7, 13], 1] = np.nan
    df.iloc[5, 2] = np.nan
    df_orig = df.copy()
    observed = df.notna()

    mid = mice.MICEData(df, rng=np.random.RandomState(0))
    assert_equal(mid.data.index.values, np.arange(100, 125))

    mid.update_all(2)
    assert not mid.data.isna().any().any()
    assert_equal(mid.data.index.values, np.arange(100, 125))
    # observed values are untouched, and matched by label
    assert list(mid.data.columns) == list(df.columns)
    assert_allclose(mid.data.where(observed), df_orig)

    # next_sample returns the data with the same index
    sample = mid.next_sample()
    assert_equal(sample.index.values, np.arange(100, 125))
    assert_allclose(sample.where(observed), df_orig)

    # an all-missing row is still dropped, but the other labels survive
    df.iloc[9, :] = np.nan
    df_orig = df.copy()
    with pytest.warns(ValueWarning, match="1 of the 25 rows"):
        mid2 = mice.MICEData(df, rng=np.random.RandomState(0))
    assert mid2.data.shape[0] == 24
    expected = np.array([x for x in range(100, 125) if x != 109])
    assert_equal(mid2.data.index.values, expected)
    mid2.update_all(1)
    assert_equal(mid2.data.index.values, expected)
    assert not mid2.data.isna().any().any()

    # the user's frame is never modified in place
    pd.testing.assert_frame_equal(df, df_orig)


def test_micedata_all_missing_rows_warn():
    # gh-6532: rows in which all variables are missing were dropped silently
    gen = np.random.RandomState(4567)
    df = pd.DataFrame(gen.normal(size=(20, 3)), columns=["a", "b", "c"])
    df.iloc[[4, 11], :] = np.nan
    df.iloc[7, 1] = np.nan
    with pytest.warns(ValueWarning, match="2 of the 20 rows") as rec:
        mid = mice.MICEData(df, rng=np.random.RandomState(0))
    assert_equal(mid.data.index.values, np.delete(np.arange(20), [4, 11]))
    # the warning points at the call of MICEData, not at statsmodels
    value_warnings = [w for w in rec if w.category is ValueWarning]
    assert len(value_warnings) == 1
    assert Path(value_warnings[0].filename).samefile(__file__)

    # no warning if no row is dropped
    df = df.dropna(how="all")
    with warnings.catch_warnings():
        warnings.simplefilter("error", ValueWarning)
        mid = mice.MICEData(df, rng=np.random.RandomState(0))
    assert_equal(mid.data.shape[0], 18)


@pytest.mark.parametrize(
    "rows, message",
    [
        (
            [4],
            (
                "1 of the 20 rows has missing values in all variables and is "
                "dropped. It is not in MICEData.data."
            ),
        ),
        (
            [4, 11],
            (
                "2 of the 20 rows have missing values in all variables and are "
                "dropped. They are not in MICEData.data."
            ),
        ),
    ],
    ids=["one_row", "two_rows"],
)
def test_micedata_all_missing_rows_warning_message(rows, message):
    gen = np.random.RandomState(4567)
    df = pd.DataFrame(gen.normal(size=(20, 3)), columns=["a", "b", "c"])
    df.iloc[rows, :] = np.nan
    with pytest.warns(ValueWarning) as rec:
        mice.MICEData(df, rng=np.random.RandomState(0))
    messages = [str(w.message) for w in rec if w.category is ValueWarning]
    assert messages == [message]


def test_micedata_duplicate_index():
    # the initial imputation must not rely on unique index labels
    # (gh-6532: the index is no longer reset, so duplicates survive)
    gen = np.random.RandomState(777)
    df = pd.DataFrame(gen.normal(size=(20, 3)))
    df.columns = ["a", "b", "c"]
    df.index = [i // 2 for i in range(20)]
    df.iloc[3, 1] = np.nan
    df.iloc[10, 2] = np.nan
    df_orig = df.copy()
    observed = df.notna()

    mid = mice.MICEData(df, rng=np.random.RandomState(0))
    mid.update_all(1)
    assert_equal(len(mid.data), 20)
    assert not mid.data.isna().any().any()
    assert_equal(mid.data.index.values, df_orig.index.values)
    assert_allclose(mid.data.where(observed), df_orig)
    pd.testing.assert_frame_equal(df, df_orig)


def test_mice_keeps_index():
    # MICE fits the analysis model to MICEData.data, which keeps the index
    gen = np.random.RandomState(1234)
    df = pd.DataFrame(gen.normal(size=(60, 3)), columns=["y", "x1", "x2"])
    df["y"] = df["y"] + df["x1"]
    df.iloc[[3, 10, 20], 1] = np.nan
    df.iloc[[5, 30], 2] = np.nan
    df.index = [i // 2 + 10 for i in range(60)]

    mid = mice.MICEData(df, rng=np.random.RandomState(0))
    imp = mice.MICE("y ~ x1 + x2", sm.OLS, mid)
    result = imp.fit(2, 2, use_t=False)
    assert result.params.shape[0] == 3
    assert_equal(mid.data.index.values, df.index.values)
    assert mid.data.index.has_duplicates


@pytest.mark.parametrize("int_type", [np.int8, np.uint8, np.int64])
def test_k_pmm_numpy_int_scalar(int_type):
    # A NumPy integer k_pmm kept its dtype in the donor arithmetic. uint8
    # wrapped around in -k_pmm, so that other donors were drawn
    rng = np.random.default_rng(8)
    x1 = rng.standard_normal(200)
    df = pd.DataFrame({"x1": x1, "x2": x1 + rng.standard_normal(200)})
    df.loc[rng.uniform(size=200) < 0.2, "x2"] = np.nan
    expected = mice.MICEData(df, k_pmm=5, rng=np.random.default_rng(11))
    expected.update_all(2)
    imp = mice.MICEData(df, k_pmm=int_type(5), rng=np.random.default_rng(11))
    imp.update_all(2)
    assert_allclose(imp.data, expected.data, rtol=1e-12)


@pytest.fixture(scope="module")
def r_imputation():
    # Written by results/generate_results_imputation.R
    path = Path(__file__).parent / "results"
    res = pd.read_csv(path / "imputation_r.csv")
    res = {name: g["value"].to_numpy() for name, g in res.groupby("name")}
    return pd.read_csv(path / "imputation_data.csv"), res


class FixedDraws:
    """
    A random generator without randomness

    The parameters are not perturbed, or are fit to the given rows, and the
    donor at the given position is used.
    """

    def __init__(self, donor=0, rows=None):
        self.donor = donor
        self.rows = rows

    def multivariate_normal(self, mean, cov):
        return np.asarray(mean)

    def integers(self, low, high, size=None):
        if self.rows is not None:
            return self.rows
        return np.full(size, self.donor)


def _donor_pools(imp_data, vname, k_pmm):
    # The sorted donors of each missing value, one column for each value
    imp_data.rng = FixedDraws()
    imp_data.perturb_params(vname)
    before = imp_data.data.copy()
    donors = []
    for donor in range(k_pmm):
        imp_data.rng = FixedDraws(donor=donor)
        imp_data.impute(vname)
        donors.append(imp_data.data[vname].to_numpy()[imp_data.ix_miss[vname]])
        imp_data.data = before.copy()
    return np.sort(donors, axis=0)


def test_pmm_ols_r(r_imputation):
    # R mice: the imputation model, and the donors that matchindex draws from
    data, res = r_imputation
    data = data[["y", "x1", "x2", "b", "time", "status"]]
    imp_data = mice.MICEData(data, k_pmm=5)
    donors = _donor_pools(imp_data, "x1", 5)
    fit = imp_data.results["x1"]
    assert_allclose(fit.params, res["ols_params"], rtol=1e-10)
    assert_allclose(np.ravel(fit.cov_params()), res["ols_cov"], rtol=1e-10)
    assert_allclose(donors.ravel(order="F"), res["ols_donors"], rtol=1e-12)

    imp_data = mice.MICEData(data, k_pmm=1)
    donors = _donor_pools(imp_data, "x1", 1)
    assert_allclose(donors[0], res["ols_match"], rtol=1e-12)


def test_perturb_gaussian_norm_draw_r(r_imputation):
    # mice::norm.draw also draws the residual variance, from its scaled inverse
    # chi-square posterior with mean s2 * df / (df - 2). statsmodels keeps it at
    # s2, so that its covariance is smaller by this factor. The R moments are
    # from 1e5 draws, with a standard error of about 0.003 for the mean, in
    # standard deviations, and 0.0045 for the scaled covariances.
    data, res = r_imputation
    imp_data = mice.MICEData(data[["y", "x1", "x2", "b", "time", "status"]])
    imp_data.perturb_params("x1")
    fit = imp_data.results["x1"]
    draw_cov = res["draw_cov"].reshape(6, 6)
    sd = np.sqrt(np.diag(draw_cov))
    assert_allclose((fit.params - res["draw_mean"]) / sd, np.zeros(6), atol=0.015)
    factor = fit.df_resid / (fit.df_resid - 2)
    scale = np.outer(sd, sd)
    cov = np.asarray(fit.cov_params())
    assert_allclose(cov * factor / scale, draw_cov / scale, rtol=0, atol=0.015)


@pytest.mark.parametrize("regularized", [False, True])
def test_perturb_boot_r(r_imputation, regularized):
    # The fit to the same resample of the observed rows by the estimator that
    # mice.impute.norm.boot uses, and by glmnet, which does not penalize the
    # intercept
    data, res = r_imputation
    data = data[["y", "x1", "x2", "b", "time", "status"]]
    imp_data = mice.MICEData(data, perturbation_method="boot")
    if regularized:
        kwds = {"alpha": np.r_[0, np.full(5, 0.1)], "L1_wt": 1, "maxiter": 1000}
        imp_data.set_imputer("x1", regularized=True, fit_kwds=kwds)
    nobs = data["x1"].notna().sum()
    imp_data.rng = FixedDraws(rows=7 * np.arange(nobs) // 2 % nobs)
    imp_data.perturb_params("x1")
    expected = res["lasso_params" if regularized else "boot_params"]
    assert_allclose(imp_data.params["x1"], expected, rtol=1e-8, atol=1e-12)


def test_pmm_glm_r(r_imputation):
    # R glm for the model, and matching on its predicted probabilities. The
    # donors are zeros and ones, so the number of ones is compared.
    data, res = r_imputation
    imp_data = mice.MICEData(data[["y", "x1", "x2", "bmis"]])
    imp_data.set_imputer(
        "bmis",
        model_class=sm.GLM,
        init_kwds={"family": sm.families.Binomial()},
        fit_kwds={"tol": 1e-14},
        k_pmm=5,
    )
    donors = _donor_pools(imp_data, "bmis", 5)
    fit = imp_data.results["bmis"]
    assert_allclose(fit.params, res["glm_params"], rtol=1e-8)
    assert_allclose(np.ravel(fit.cov_params()), res["glm_cov"], rtol=1e-8)
    assert_allclose(donors.sum(0), res["glm_ones"], rtol=1e-12)


def test_pmm_phreg_r(r_imputation):
    # R survival::coxph for the model, and matching on its log hazard ratios
    data, res = r_imputation
    imp_data = mice.MICEData(data[["y", "x1", "x2", "tmis", "status"]])
    imp_data.set_imputer(
        "tmis",
        formula="0 + y + x1 + x2",
        model_class=PHReg,
        init_kwds={"status": mice.PatsyFormula("status")},
        k_pmm=5,
    )
    donors = _donor_pools(imp_data, "tmis", 5)
    fit = imp_data.results["tmis"]
    assert_allclose(fit.params, res["ph_params"], rtol=1e-8)
    assert_allclose(np.ravel(fit.cov_params()), res["ph_cov"], rtol=1e-8)
    assert_allclose(donors.ravel(order="F"), res["ph_donors"], rtol=1e-12)


@pytest.mark.parametrize("model", ["glm", "ph"])
def test_combine_glm_phreg_r(r_imputation, model):
    # mice::pool of the fits to the data of results_barnard_rubin. The degrees
    # of freedom with complete data are n - p for both models; mice uses the
    # number of events less p for coxph unless dfcom is given, as it was here.
    _, res = r_imputation
    fits = []
    for data in results_barnard_rubin.imputed_datasets():
        exog = data[["x1", "x2"]].to_numpy()
        endog = data["y"].to_numpy()
        if model == "glm":
            family = sm.families.Binomial()
            mod = sm.GLM((endog > 1) * 1.0, sm.add_constant(exog), family=family)
            fits.append(mod.fit(tol=1e-14))
        else:
            status = np.arange(1, len(endog) + 1) % 4 != 0
            fits.append(PHReg(np.exp(endog), exog, status=status * 1.0).fit())
    mi = mice.MICE("y ~ x1 + x2", None, None)
    mi.results_list = fits
    mi.endog_names = "y"
    mi.exog_names = [f"p{i}" for i in range(len(fits[0].params))]
    r = mi.combine(use_t=True)
    pooled = [r.params, r.bse, r.tvalues, r.df_resid_inference, r.pvalues]
    pooled = np.vstack([*pooled, r.conf_int().T])
    expected = res[f"pool_{model}"].reshape(pooled.shape)
    # The precision is that of the IRLS iterations of the GLM fits
    assert_allclose(pooled, expected, rtol=1e-6, atol=1e-8)


@pytest.mark.slow
def test_mice_end_to_end_r(r_imputation):
    # mice(method="pmm", donors=20, matchtype=2) with 2000 imputations. The
    # tolerances are about four standard errors of the simulation. mice also
    # draws the residual variance, which has a small effect in 150 rows.
    data, res = r_imputation
    data = data[["y", "x1", "x2", "b", "time", "status"]]
    imp_data = mice.MICEData(data, rng=np.random.default_rng(7123))
    mi = mice.MICE("y ~ x1 + x2", sm.OLS, imp_data, n_skip=1)
    n_imp = 100
    r = mi.fit(5, n_imp, use_t=False)
    between = res["mi_between_ols"]
    within = res["mi_within_ols"]
    zvalue = (r.params - res["mi_estimate_ols"]) / np.sqrt(between / n_imp)
    assert_allclose(zvalue, np.zeros(3), atol=5)
    assert_allclose(r.bse, np.sqrt(within + between), rtol=0.05)
    lambda_ = (1 + 1 / n_imp) * between / (within + between)
    assert_allclose(r.lambda_, lambda_, rtol=0, atol=0.1)
