"""
unit test for GAM

Author: Josef Perktold

"""
from statsmodels.compat.scipy import BASINHOPPING_RNG

from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy import optimize

from statsmodels.base._penalized import PenalizedMixin
import statsmodels.base._penalties as smpen
from statsmodels.discrete.discrete_model import Logit, Poisson, Probit
from statsmodels.formula._manager import FormulaManager
from statsmodels.gam.gam_cross_validation.cross_validators import KFold
from statsmodels.gam.generalized_additive_model import (
    GLMGam,
    GLMGamResults,
    GLMGamResultsWrapper,
    LogitGam,
)
from statsmodels.gam.smooth_basis import (
    BSplines,
    CyclicCubicSplines,
    GenericSmoothers,
    UnivariateGenericSmoother,
)
from statsmodels.genmod.families import family
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.tools.linalg import matrix_sqrt, transf_constraints

from .results import results_mpg_bs, results_mpg_bs_poisson, results_pls


class PoissonPenalized(PenalizedMixin, Poisson):
    pass


class LogitPenalized(PenalizedMixin, Logit):
    pass


class ProbitPenalized(PenalizedMixin, Probit):
    pass


class GLMPenalized(PenalizedMixin, GLM):
    pass


cur_dir = Path(__file__).resolve().parent

file_path = Path(cur_dir).joinpath("results", "motorcycle.csv")
data_mcycle = pd.read_csv(file_path)

file_path = Path(cur_dir).joinpath("results", "autos.csv")
df_autos_ = pd.read_csv(file_path)
df_autos = df_autos_[["city_mpg", "fuel", "drive", "weight", "hp"]].dropna()


class CheckGAMMixin:

    @classmethod
    def _init(cls):
        # TODO: CyclicCubicSplines raises when using pandas
        cc_h = CyclicCubicSplines(np.asarray(data_mcycle["times"]), df=[6])

        constraints = np.atleast_2d(cc_h.basis.mean(0))
        transf = transf_constraints(constraints)

        exog = cc_h.basis.dot(transf)
        penalty_matrix = transf.T.dot(cc_h.penalty_matrices[0]).dot(transf)
        restriction = matrix_sqrt(penalty_matrix)
        return exog, penalty_matrix, restriction

    def test_params(self):
        res1 = self.res1
        res2 = self.res2
        assert_allclose(res1.params, res2.params, rtol=1e-5)
        assert_allclose(
            np.asarray(res1.cov_params()),
            res2.Vp * self.covp_corrfact,
            rtol=1e-6,
            atol=1e-9,
        )

        assert_allclose(res1.scale, res2.scale * self.covp_corrfact, rtol=1e-8)

        assert_allclose(
            np.asarray(res1.bse),
            res2.se * np.sqrt(self.covp_corrfact),
            rtol=1e-6,
            atol=1e-9,
        )

    def test_fitted(self):
        res1 = self.res1
        res2 = self.res2
        assert_allclose(res1.fittedvalues, res2.fitted_values, rtol=self.rtol_fitted)

    @pytest.mark.smoke
    def test_null_smoke(self):
        assert isinstance(self.res1.llnull, float)


class TestGLMPenalizedPLS5(CheckGAMMixin):

    cov_type = "nonrobust"

    @classmethod
    def setup_class(cls):
        exog, penalty_matrix, restriction = cls._init()
        endog = data_mcycle["accel"]
        pen = smpen.L2ConstraintsPenalty(restriction=restriction)
        mod = GLMPenalized(endog, exog, family=family.Gaussian(), penal=pen)
        # scaling of penweight in R mgcv
        s_scale_r = 0.02630734
        # set pen_weight to correspond to R mgcv example
        cls.pw = mod.pen_weight = 1 / s_scale_r / 2
        cls.res1 = mod.fit(
            cov_type=cls.cov_type,
            method="bfgs",
            maxiter=100,
            disp=0,
            trim=False,
            scale="x2",
        )
        cls.res2 = results_pls.pls5

        cls.rtol_fitted = 1e-5
        # edf is currently not available with PenalizedMixin
        # need correction for difference in scale denominator
        cls.covp_corrfact = 1.0025464444310588


class TestGAM5Pirls(CheckGAMMixin):

    cov_type = "nonrobust"

    @classmethod
    def setup_class(cls):
        s_scale = 0.0263073404164214

        x = data_mcycle["times"].values
        endog = data_mcycle["accel"]
        cc = CyclicCubicSplines(x, df=[6], constraints="center")
        gam_cc = GLMGam(endog, smoother=cc, alpha=1 / s_scale / 2)
        cls.res1 = gam_cc.fit()
        cls.res2 = results_pls.pls5

        cls.rtol_fitted = 1e-12
        # cls.covp_corrfact = 1.0025464444310588  # without edf
        # edf is implemented
        cls.covp_corrfact = 1

    def test_gcv(self):
        # GCV score of mgcv, n * SSR / (n - edf)**2. Before, gcv was
        # n / (n - edf) times larger, 1509.99.
        assert_allclose(self.res1.gcv, self.res2.gcv_ubre, rtol=1e-10)


class TestGAM5Bfgs(CheckGAMMixin):

    cov_type = "nonrobust"

    @classmethod
    def setup_class(cls):
        s_scale = 0.0263073404164214

        x = data_mcycle["times"].values
        endog = data_mcycle["accel"]
        cc = CyclicCubicSplines(x, df=[6], constraints="center")
        gam_cc = GLMGam(endog, smoother=cc, alpha=1 / s_scale / 2)
        cls.res1 = gam_cc.fit(method="bfgs")
        cls.res2 = results_pls.pls5

        cls.rtol_fitted = 1e-5
        # cls.covp_corrfact = 1.0025464444310588  # without edf
        # edf is implemented
        cls.covp_corrfact = 1

    def test_predict(self):
        res1 = self.res1
        res2 = self.res2
        predicted = res1.predict(None, res1.model.smoother.x[2:4])
        assert_allclose(predicted, res1.fittedvalues[2:4], rtol=1e-13)
        assert_allclose(predicted, res2.fitted_values[2:4], rtol=self.rtol_fitted)


class TestGAM6Pirls:

    @classmethod
    def setup_class(cls):
        s_scale = 0.0263073404164214

        cc = CyclicCubicSplines(data_mcycle["times"].values, df=[6])
        gam_cc = GLMGam(data_mcycle["accel"], smoother=cc, alpha=1 / s_scale / 2)
        cls.res1 = gam_cc.fit()

    def test_fitted(self):
        res1 = self.res1
        pred = res1.get_prediction()
        self.rtol_fitted = 1e-7
        pls6_fittedvalues = np.array(
            [
                2.45008146537851,
                3.14145063965465,
                5.24130119353225,
                6.63476330674223,
                7.99704341866374,
                13.9351103077006,
                14.5508371638833,
                14.785647621276,
                15.1176070735895,
                14.8053514054347,
                13.790412967255,
                13.790412967255,
                11.2997845518655,
                9.51681958051473,
                8.4811626302547,
            ]
        )
        assert_allclose(
            res1.fittedvalues[:15], pls6_fittedvalues, rtol=self.rtol_fitted
        )
        assert_allclose(
            pred.predicted_mean[:15], pls6_fittedvalues, rtol=self.rtol_fitted
        )

        predicted = res1.predict(None, res1.model.smoother.x[2:4])
        assert_allclose(predicted, pls6_fittedvalues[2:4], rtol=self.rtol_fitted)


class TestGAM6Bfgs:

    @classmethod
    def setup_class(cls):
        s_scale = 0.0263073404164214

        cc = CyclicCubicSplines(data_mcycle["times"].values, df=[6])
        gam_cc = GLMGam(data_mcycle["accel"], smoother=cc, alpha=1 / s_scale / 2)
        cls.res1 = gam_cc.fit(method="bfgs")

    def test_fitted(self):
        res1 = self.res1
        pred = res1.get_prediction()
        self.rtol_fitted = 1e-5
        pls6_fittedvalues = np.array(
            [
                2.45008146537851,
                3.14145063965465,
                5.24130119353225,
                6.63476330674223,
                7.99704341866374,
                13.9351103077006,
                14.5508371638833,
                14.785647621276,
                15.1176070735895,
                14.8053514054347,
                13.790412967255,
                13.790412967255,
                11.2997845518655,
                9.51681958051473,
                8.4811626302547,
            ]
        )
        assert_allclose(
            res1.fittedvalues[:15], pls6_fittedvalues, rtol=self.rtol_fitted
        )
        assert_allclose(
            pred.predicted_mean[:15], pls6_fittedvalues, rtol=self.rtol_fitted
        )


class TestGAM6Bfgs0:

    @classmethod
    def setup_class(cls):
        s_scale = 0.0263073404164214  # noqa: F841

        cc = CyclicCubicSplines(data_mcycle["times"].values, df=[6])
        gam_cc = GLMGam(data_mcycle["accel"], smoother=cc, alpha=0)
        cls.res1 = gam_cc.fit(method="bfgs")

    def test_fitted(self):
        res1 = self.res1
        pred = res1.get_prediction()
        self.rtol_fitted = 1e-5
        pls6_fittedvalues = np.array(
            [
                2.63203377595747,
                3.41285892739456,
                5.78168657308338,
                7.35344779586831,
                8.89178704316853,
                15.7035642157176,
                16.4510219628328,
                16.7474993878412,
                17.3397025587698,
                17.1062522298643,
                16.1786066072489,
                16.1786066072489,
                13.7402485937614,
                11.9531909618517,
                10.9073964111009,
            ]
        )
        assert_allclose(
            res1.fittedvalues[:15], pls6_fittedvalues, rtol=self.rtol_fitted
        )
        assert_allclose(
            pred.predicted_mean[:15], pls6_fittedvalues, rtol=self.rtol_fitted
        )


pls6_fittedvalues = np.array(
    [
        2.45008146537851,
        3.14145063965465,
        5.24130119353225,
        6.63476330674223,
        7.99704341866374,
        13.9351103077006,
        14.5508371638833,
        14.785647621276,
        15.1176070735895,
        14.8053514054347,
        13.790412967255,
        13.790412967255,
        11.2997845518655,
        9.51681958051473,
        8.4811626302547,
    ]
)

pls6_exog = np.array(
    [
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
        -0.334312615555276,
        -0.302733562622373,
        -0.200049479196403,
        -0.12607681525989,
        -0.0487229716135211,
        0.397628373646056,
        0.475396222437879,
        0.51311526571058,
        0.685638355361239,
        0.745083051531164,
        -0.633518318499726,
        -0.634362488928233,
        -0.635472088268483,
        -0.634802453890957,
        -0.632796625534419,
        -0.589886140629009,
        -0.574834708734556,
        -0.566315983948608,
        -0.51289784236512,
        -0.486061743835595,
        -0.353449234316442,
        -0.348107090921062,
        -0.328814083307981,
        -0.313617048982477,
        -0.296913301955505,
        -0.191949693921079,
        -0.173001127145111,
        -0.163813487426548,
        -0.12229019995063,
        -0.108463798212062,
        -0.33613551740577,
        -0.327911471033406,
        -0.303620832999443,
        -0.287786799373968,
        -0.272279566127816,
        -0.194325957984873,
        -0.18175817334823,
        -0.175688807660186,
        -0.147654475500976,
        -0.137597948224942,
        -0.406564043706154,
        -0.409594429953082,
        -0.412391645561287,
        -0.409453786864986,
        -0.403086590828732,
        -0.322579243114146,
        -0.302545882788086,
        -0.29221622484174,
        -0.239207291311699,
        -0.218194346676734,
    ]
).reshape(10, 6, order="F")


class TestGAM6ExogBfgs:

    @classmethod
    def setup_class(cls):
        s_scale = 0.0263073404164214
        nobs = data_mcycle["times"].shape[0]
        cc = CyclicCubicSplines(
            data_mcycle["times"].values, df=[6], constraints="center"
        )
        gam_cc = GLMGam(
            data_mcycle["accel"], np.ones(nobs), smoother=cc, alpha=1 / s_scale / 2
        )
        cls.res1 = gam_cc.fit(method="bfgs")

    def test_fitted(self):
        res1 = self.res1
        pred = res1.get_prediction()
        self.rtol_fitted = 1e-5

        assert_allclose(
            res1.fittedvalues[:15], pls6_fittedvalues, rtol=self.rtol_fitted
        )
        assert_allclose(
            pred.predicted_mean[:15], pls6_fittedvalues, rtol=self.rtol_fitted
        )

    def test_exog(self):
        exog = self.res1.model.exog
        assert_allclose(exog[:10], pls6_exog, rtol=1e-13)


class TestGAM6ExogPirls:

    @classmethod
    def setup_class(cls):
        s_scale = 0.0263073404164214
        nobs = data_mcycle["times"].shape[0]
        cc = CyclicCubicSplines(
            data_mcycle["times"].values, df=[6], constraints="center"
        )
        gam_cc = GLMGam(
            data_mcycle["accel"], np.ones((nobs, 1)), smoother=cc, alpha=1 / s_scale / 2
        )
        cls.res1 = gam_cc.fit(method="pirls")

    def test_fitted(self):
        res1 = self.res1
        pred = res1.get_prediction()
        self.rtol_fitted = 1e-5

        assert_allclose(
            res1.fittedvalues[:15], pls6_fittedvalues, rtol=self.rtol_fitted
        )
        assert_allclose(
            pred.predicted_mean[:15], pls6_fittedvalues, rtol=self.rtol_fitted
        )

    def test_exog(self):
        exog = self.res1.model.exog
        assert_allclose(exog[:10], pls6_exog, rtol=1e-13)


class TestGAMMPG:

    @classmethod
    def setup_class(cls):

        sp = np.array([6.46225497484073, 0.81532465890585])
        s_scale = np.array([2.95973613706629e-07, 0.000126203730141359])

        x_spline = df_autos[["weight", "hp"]].values
        mgr = FormulaManager()
        exog = mgr.get_matrices(
            "fuel + drive", data=df_autos, pandas=mgr.engine == "formulaic"
        )
        cc = CyclicCubicSplines(x_spline, df=[6, 5], constraints="center")
        # TODO alpha needs to be list
        gam_cc = GLMGam(
            df_autos["city_mpg"],
            exog=exog,
            smoother=cc,
            alpha=(1 / s_scale * sp / 2).tolist(),
        )
        cls.res1a = gam_cc.fit()
        gam_cc = GLMGam(
            df_autos["city_mpg"],
            exog=exog,
            smoother=cc,
            alpha=(1 / s_scale * sp / 2).tolist(),
        )
        cls.res1b = gam_cc.fit(method="newton")

    def test_exog(self):
        file_path = Path(cur_dir).joinpath("results", "autos_exog.csv")
        df_exog = pd.read_csv(file_path)
        res2_exog = df_exog.values
        for res1 in [self.res1a, self.res1b]:
            exog = res1.model.exog
            # exog contains zeros
            assert_allclose(exog, res2_exog, atol=1e-14)

    def test_fitted(self):
        file_path = Path(cur_dir).joinpath("results", "autos_predict.csv")
        df_pred = pd.read_csv(file_path, index_col="Row.names")
        df_pred.index = df_pred.index - 1
        res2_fittedvalues = df_pred["fit"].values
        res2_se_mean = df_pred["se_fit"].values
        for res1 in [self.res1a, self.res1b]:
            pred = res1.get_prediction()
            self.rtol_fitted = 1e-5

            assert_allclose(res1.fittedvalues, res2_fittedvalues, rtol=1e-10)
            assert_allclose(pred.predicted_mean, res2_fittedvalues, rtol=1e-10)

            # TODO: no edf, edf corrected df_resid
            # scale estimate differs
            # corr_fact = np.sqrt(191.669417019567 / 190)  # without edf
            # edf is implemented
            corr_fact = 1
            assert_allclose(pred.se_mean, res2_se_mean * corr_fact, rtol=1e-10)


class TestGAMMPGBS(CheckGAMMixin):
    # This has matching results from mgcv

    @classmethod
    def setup_class(cls):

        sp = np.array([0.830689464223685, 425.361212061649])
        cls.s_scale = s_scale = np.array([2.443955e-06, 0.007945455])

        x_spline = df_autos[["weight", "hp"]].values
        # We need asarray to remove the formula's custom class
        # If model_spec is attached,
        #     then exog_linear will also be transformed in predict.
        mgr = FormulaManager()
        cls.exog = np.asarray(mgr.get_matrices("fuel + drive", data=df_autos))
        cls.bs = BSplines(
            x_spline,
            df=[12, 10],
            degree=[3, 3],
            variable_names=["weight", "hp"],
            constraints="center",
            include_intercept=True,
        )
        # TODO alpha needs to be list
        cls.alpha0 = 1 / s_scale * sp / 2
        gam_bs = GLMGam(
            df_autos["city_mpg"],
            exog=cls.exog,
            smoother=cls.bs,
            alpha=(cls.alpha0).tolist(),
        )
        cls.res1a = gam_bs.fit(use_t=True)

        cls.res1b = gam_bs.fit(method="newton", use_t=True)
        cls.res1 = cls.res1a._results
        cls.res2 = results_mpg_bs.mpg_bs

        cls.rtol_fitted = 1e-8
        cls.covp_corrfact = 1  # not needed

        # for checking that alpha model attribute is unchanged, same as alpha0
        cls.alpha = [169947.78222669504, 26767.58046340008]

    def setup_model(self):
        return GLMGam(
            df_autos["city_mpg"],
            exog=self.exog,
            smoother=self.bs,
            alpha=(self.alpha0).tolist(),
        ).fit(use_t=True)

    def test_edf(self):
        res1 = self.res1
        res2 = self.res2
        assert_allclose(res1.edf, res2.edf_all, rtol=1e-6)
        hat = res1.get_hat_matrix_diag()
        assert_allclose(hat, res2.hat, rtol=1e-6)

    def test_gcv(self):
        # GCV score of mgcv, n * SSR / (n - edf)**2. Before, gcv was
        # n / (n - edf) times larger, 5.6608.
        assert_allclose(self.res1.gcv, self.res2.gcv_ubre, rtol=1e-8)

    def test_smooth(self):
        res1 = self.res1
        res2 = self.res2
        smoothers = res1.model.smoother.smoothers
        pen_matrix0 = smoothers[0].cov_der2
        assert_allclose(pen_matrix0, res2.smooth0.S * res2.smooth0.S_scale, rtol=1e-6)

    def test_predict(self):
        res1 = self.res1
        res2 = self.res2
        predicted = res1.predict(self.exog[2:4], res1.model.smoother.x[2:4])
        assert_allclose(predicted, res1.fittedvalues[2:4], rtol=1e-13)
        assert_allclose(predicted, res2.fitted_values[2:4], rtol=self.rtol_fitted)

    def test_predict_single_smooth_row(self):
        exog = self.exog[2:3]
        smooth = self.bs.x[2]
        expected = self.res2.fitted_values[2:3]
        predicted = self.res1a.predict(exog=exog, exog_smooth=smooth)
        pred = self.res1a.get_prediction(exog=exog, exog_smooth=smooth)
        assert predicted.shape == pred.predicted_mean.shape == (1,)
        assert_allclose(predicted, expected, rtol=self.rtol_fitted)
        assert_allclose(pred.predicted_mean, expected, rtol=self.rtol_fitted)
        expected_se = self.res1a.get_prediction().se_mean[2:3]
        assert_allclose(pred.se_mean, expected_se, rtol=1e-12)

    @pytest.mark.parametrize("smooth", [[2500.0], [2500.0, 100.0, 5.0]])
    def test_predict_wrong_smooth_width(self, smooth):
        msg = rf"one value per smooth variable \(2\).*got {len(smooth)}"
        with pytest.raises(ValueError, match=msg):
            self.res1a.predict(exog=self.exog[2:3], exog_smooth=smooth)

    @pytest.mark.thread_unsafe(reason="Replaces basinhopping in scipy.optimize")
    def test_select_penweight_rng_keywords(self, monkeypatch):
        # seed and rng are translated to the keyword of the installed SciPy,
        # and the default is the global random state
        calls = []

        def record(fun, start_params, **kwargs):
            # like basinhopping, evaluate fun and return its value
            calls.append(kwargs)
            x = np.asarray(start_params)
            return SimpleNamespace(x=x, fun=fun(x))

        monkeypatch.setattr(optimize, "basinhopping", record)
        mod = self.setup_model().model

        def select(**options):
            mod.select_penweight(**options)
            assert {"seed", "rng"} & set(calls[-1]) == {BASINHOPPING_RNG}
            return calls[-1][BASINHOPPING_RNG]

        assert select() is np.random.mtrand._rand
        assert isinstance(select(seed=48932091), np.random.RandomState)
        assert isinstance(select(rng=48932091), np.random.Generator)
        state = np.random.RandomState(48932091)
        assert select(rng=state) is state
        with pytest.raises(ValueError, match="seed and rng cannot both be given"):
            mod.select_penweight(seed=1, rng=1)

    @pytest.mark.slow
    def test_crossval(self):
        # includes some checks that penalization in the model is unchanged
        rs = np.random.RandomState(9832311)
        mod = self.res1.model
        assert_equal(mod.alpha, self.alpha)  # assert unchanged
        assert_allclose(self.res1.scale, 4.7064821354391118, rtol=1e-13)

        # Require a local model to avoid thread saftey issues
        mod = self.setup_model().model
        alpha_aic = mod.select_penweight(**{BASINHOPPING_RNG: rs})[0]
        # regression number, but in the right ball park
        assert_allclose(alpha_aic, [112487.81362014, 129.89155677], rtol=1e-3)
        assert_equal(mod.alpha, self.alpha)  # assert unchanged
        assert_equal(mod.penal.start_idx, 4)
        pm = mod.penal.penalty_matrix()
        assert_equal(pm[:, :4], 0)
        assert_equal(pm[:4, :], 0)
        assert_allclose(self.res1.scale, 4.7064821354391118, rtol=1e-13)

        rs = np.random.RandomState(987125)
        alpha_cv, _ = mod.select_penweight_kfold(k_folds=3, k_grid=6, rng=rs)
        # regression number, but in the right ball park. The minimum of the
        # penalized least squares fits on the folds of the first split
        assert_allclose(alpha_cv, [10000000.0, 15848.931924611], rtol=1e-5)
        assert_equal(mod.alpha, self.alpha)  # assert unchanged
        assert_equal(mod.penal.start_idx, 4)
        pm = mod.penal.penalty_matrix()
        assert_equal(pm[:, :4], 0)
        assert_equal(pm[:4, :], 0)
        assert_allclose(self.res1.scale, 4.7064821354391118, rtol=1e-13)


# Comparison with mgcv at given penalty weights, with the reference values from
# results/generate_results_gam_mgcv.R
GAM_LINEAR = np.column_stack(
    [
        np.ones(len(df_autos)),
        df_autos["fuel"] == "gas",
        df_autos["drive"] == "fwd",
        df_autos["drive"] == "rwd",
    ]
).astype(float)
GAM_WEIGHTS = np.resize([1.0, 2.0, 3.0], len(df_autos))
GAM_ALPHA = np.array([1e6, 1e4])
GAM_CASES = {
    "gaussian": (family.Gaussian(), [1e5, 1e4], {}),
    "poisson": (family.Poisson(), GAM_ALPHA * 100, {}),
    "binomial": (family.Binomial(), GAM_ALPHA, {}),
    "binomial_counts": (family.Binomial(), GAM_ALPHA * 100, {}),
    "gamma_log": (family.Gamma(family.L.Log()), GAM_ALPHA * 1000, {}),
    "gamma_inverse": (family.Gamma(family.L.InversePower()), GAM_ALPHA * 1e5, {}),
    "inverse_gaussian_log": (
        family.InverseGaussian(family.L.Log()), GAM_ALPHA * 100, {}
    ),
    "negbin": (family.NegativeBinomial(alpha=0.1), GAM_ALPHA * 100, {}),
    "tweedie": (
        family.Tweedie(var_power=1.5, link=family.L.Log()), GAM_ALPHA * 100, {}
    ),
    "gaussian_var_weights": (
        family.Gaussian(), [1e5, 1e4], {"var_weights": GAM_WEIGHTS}
    ),
    "poisson_offset": (
        family.Poisson(),
        GAM_ALPHA * 100,
        {"offset": np.log(df_autos_.loc[df_autos.index, "wb"].to_numpy() / 100)},
    ),
    "gaussian_freq_weights": (
        family.Gaussian(), [1e5, 1e4], {"freq_weights": GAM_WEIGHTS}
    ),
    "poisson_freq_weights": (
        family.Poisson(), GAM_ALPHA * 100, {"freq_weights": GAM_WEIGHTS}
    ),
}


@pytest.fixture(scope="module")
def res_mgcv():
    table = pd.read_csv(cur_dir / "results" / "results_gam_mgcv.csv")
    return table.groupby(["case", "stat"])["value"].apply(np.asarray)


def _autos_smoother():
    return BSplines(
        df_autos[["weight", "hp"]].to_numpy(dtype=float),
        df=[12, 10],
        degree=[3, 3],
        constraints="center",
        include_intercept=True,
    )


def _gam_case(case):
    fam, alpha, kwds = GAM_CASES[case]
    endog = df_autos["city_mpg"].to_numpy(dtype=float)
    exog = GAM_LINEAR
    if case == "binomial":
        endog = (df_autos_.loc[df_autos.index, "hw_mpg"] > 30).to_numpy(dtype=float)
        exog = GAM_LINEAR[:, :1]
    elif case == "binomial_counts":
        endog = np.column_stack([endog, 60 - endog])
    return GLMGam(
        endog, exog, smoother=_autos_smoother(), alpha=list(alpha), family=fam, **kwds
    )


def _information_criteria_mgcv(res, estimated_scale):
    # mgcv counts an estimated scale as a parameter, GLM does not by default
    dk_params = 1 if estimated_scale else 0
    return [res.info_criteria(c, dk_params=dk_params) for c in ("aic", "bic")]


@pytest.mark.filterwarnings("ignore:The InversePower link:")
@pytest.mark.parametrize(
    "case",
    ["gaussian", "poisson", "binomial", "binomial_counts", "gamma_inverse",
     "gaussian_var_weights", "poisson_offset"],
)
def test_mgcv_canonical(res_mgcv, case):
    res2 = res_mgcv[case]
    mod = _gam_case(case)
    # PIRLS does not use the number of trials, newton does
    method = "newton" if case == "binomial_counts" else "pirls"
    res = mod.fit(method=method, tol=1e-12)
    for name in ["params", "bse", "edf", "scale", "deviance", "gcv", "cv"]:
        assert_allclose(getattr(res, name), res2[name], rtol=1e-8, err_msg=name)
    assert_allclose(res.hat_matrix_diag[:5], res2["hat"], rtol=1e-8)
    criteria = _information_criteria_mgcv(res, res2["scale_estimated"][0])
    assert_allclose(criteria, [res2["aic"][0], res2["bic"][0]], rtol=1e-10)
    for i in range(2):
        # The Wald statistic of all coefficients of the smooth. The test in
        # summary.gam has a statistic and reference distribution of lower rank.
        wald = res.test_significance(i)
        assert_allclose(wald.statistic, res2[f"wald{i}"], rtol=1e-8)
        assert_allclose(wald.df_denom, res2[f"s_table{i}"][0], rtol=1e-8)
        if f"term{i}" not in res2:
            continue
        # predict.gam with type="terms", and with the intercept added
        values, se = res.partial_values(i, include_constant=False)
        assert_allclose(values[:5], res2[f"term{i}"], rtol=1e-8)
        assert_allclose(se[:5], res2[f"term_se{i}"], rtol=1e-8)
        values, se = res.partial_values(i, include_constant=True)
        assert_allclose(values[:5], res2[f"term_const{i}"], rtol=1e-8)
        assert_allclose(se[:5], res2[f"term_const_se{i}"], rtol=1e-8)


@pytest.mark.parametrize(
    "case", ["gamma_log", "inverse_gaussian_log", "negbin", "tweedie"]
)
def test_mgcv_noncanonical(res_mgcv, case):
    res2 = res_mgcv[case]
    res = _gam_case(case).fit(tol=1e-12)
    assert_allclose(res.params, res2["params"], rtol=1e-8)
    assert_allclose(res.deviance, res2["deviance"], rtol=1e-10)
    # mgcv uses the expected information in the hat matrix
    hat = res.get_hat_matrix_diag(observed=False)
    assert_allclose(hat[:5], res2["hat"], rtol=1e-8)
    edf = hat.sum()
    assert_allclose(edf, res2["edf"].sum(), rtol=1e-8)
    # The estimated scale depends on edf. Use the scale for this edf.
    nobs = len(hat)
    scale = 1.0
    if res2["scale_estimated"][0]:
        scale = np.sum(res.resid_pearson**2) / (nobs - edf)
    assert_allclose(scale, res2["scale"], rtol=1e-8)
    assert_allclose(res.bse * np.sqrt(scale / res.scale), res2["bse"], rtol=1e-8)


@pytest.mark.parametrize("case", ["gaussian_freq_weights", "poisson_freq_weights"])
def test_mgcv_freq_weights(res_mgcv, case):
    # mgcv with replicated rows. The centering of the bases differs, and so do
    # the parameters, but not the fit.
    res2 = res_mgcv[case]
    res = _gam_case(case).fit(tol=1e-12)
    pred = res.get_prediction(which="linear")
    assert_allclose(pred.predicted[:5], res2["linpred"], rtol=1e-8)
    assert_allclose(pred.se[:5], res2["linpred_se"], rtol=1e-8)
    assert_allclose(res.edf.sum(), res2["edf"].sum(), rtol=1e-8)
    for name in ["scale", "deviance", "gcv"]:
        assert_allclose(getattr(res, name), res2[name], rtol=1e-8, err_msg=name)
    criteria = _information_criteria_mgcv(res, res2["scale_estimated"][0])
    assert_allclose(criteria, [res2["aic"][0], res2["bic"][0]], rtol=1e-10)


@pytest.mark.filterwarnings("ignore:The InversePower link:")
def test_mgcv_scale_deviance(res_mgcv):
    res2 = res_mgcv["gamma_inverse"]
    res = _gam_case("gamma_inverse").fit(scale="dev", tol=1e-12)
    assert_allclose(res.scale, res2["scale_dev"], rtol=1e-8)
    assert_allclose(res.bse, res2["bse_dev"], rtol=1e-8)


@pytest.mark.filterwarnings("ignore:The InversePower link:")
@pytest.mark.parametrize("case", ["gaussian", "poisson", "binomial", "gamma_inverse"])
def test_mgcv_hc0(res_mgcv, case):
    mod = _gam_case(case)
    res = mod.fit(cov_type="HC0", tol=1e-12)
    # score_obs subtracts grad / nobs, with the gradient of the penalty, from
    # the score of each observation. At the estimate this centers the scores.
    # mgcv uses the scores without the penalty, which adds grad grad' / nobs
    # to the inner matrix of the sandwich.
    grad = mod.pen_weight * mod.penal.deriv(np.asarray(res.params))
    diff = res.normalized_cov_params @ grad
    bse = np.sqrt(res.bse**2 + diff**2 / len(mod.endog))
    assert_allclose(bse, res_mgcv[case]["bse_hc0"], rtol=1e-7)


def test_logitgam_mgcv(res_mgcv):
    res2 = res_mgcv["logitgam"]
    x = df_autos["hp"].to_numpy(dtype=float)
    smoother = BSplines(x, df=[10], degree=[3], include_intercept=True)
    endog = (df_autos_.loc[df_autos.index, "hw_mpg"] > 30).to_numpy(dtype=float)
    res = LogitGam(endog, smoother, alpha=1e3).fit(method="newton", disp=0)
    assert_allclose(res.params, res2["params"], rtol=1e-7)
    assert_allclose(res.bse, res2["bse"], rtol=1e-7)
    assert_allclose(res.predict()[:5], res2["fitted"], rtol=1e-7)
    # llf is the penalized log-likelihood
    penalty = 1e3 * res.params @ smoother.smoothers[0].cov_der2 @ res.params
    assert_allclose(res.llf + penalty, res2["llf"], rtol=1e-8)


@pytest.mark.parametrize(
    "fam, criterion",
    [("gaussian", crit) for crit in ("aic", "gcv", "cv")]
    + [("poisson", crit) for crit in ("aic", "bic", "gcv", "cv")],
)
def test_select_penweight_mgcv(res_mgcv, fam, criterion):
    # reference: minimum over alpha of the criterion computed from mgcv fits
    # (for gcv equal to the smoothing parameter that mgcv selects)
    data = df_autos_.loc[df_autos.index].dropna(subset=["price"])
    endog = np.round(data["price"].to_numpy() / 1000)
    knots = _autos_smoother().smoothers[1].knots
    smoother = BSplines(
        data["hp"].to_numpy(dtype=float),
        df=[10],
        degree=[3],
        constraints="center",
        include_intercept=True,
        knot_kwds=[{"all_knots": knots}],
    )
    fam_class = {"gaussian": family.Gaussian, "poisson": family.Poisson}[fam]
    mod = GLMGam(
        endog, np.ones((len(endog), 1)), smoother=smoother, family=fam_class()
    )
    alpha2, value2 = res_mgcv[f"select_{fam}"][criterion]
    # bic has a second, local minimum with a larger bic at alpha=1.3e5, start
    # on the side of the global minimum
    start_params = np.array([1e7]) if criterion == "bic" else None
    alpha, _, history = mod.select_penweight(
        criterion, method="nm", start_params=start_params, disp=0
    )
    value = min(history["criterion"])
    if fam == "gaussian" and criterion == "aic":
        value += 2  # mgcv counts the scale
    assert_allclose(value, value2, rtol=1e-10)
    # the criterion is flat at the minimum
    assert_allclose(alpha, alpha2, rtol=5e-4)


@pytest.mark.parametrize("fam", ["gaussian", "poisson"])
def test_kfold_mgcv(res_mgcv, fam):
    from statsmodels.gam.gam_cross_validation.gam_cross_validation import (
        MultivariateGAMCVPath,
    )

    # reference: mgcv fits without each fold, with the same knots
    res2 = res_mgcv[f"kfold_{fam}"]
    fam_class = {"gaussian": family.Gaussian, "poisson": family.Poisson}[fam]
    scale = {"gaussian": 1, "poisson": 1000}[fam]
    alphas = [np.array([1e5, 1e7]) * scale, np.array([1e2, 1e4, 1e6]) * scale]

    def cost(endog, predicted):
        return np.linalg.norm(endog - predicted) / len(endog)

    path = MultivariateGAMCVPath(
        _autos_smoother(),
        alphas,
        partial(GLMGam, family=fam_class()),
        cost,
        df_autos["city_mpg"].to_numpy(dtype=float),
        GAM_LINEAR,
        KFold(4),
    ).fit(tol=1e-12)
    assert_allclose(path.cv_error, res2["cv_error"], rtol=1e-8)
    assert_allclose(path.cv_std, res2["cv_std"], rtol=1e-8)
    assert path.alpha_cv == path.alphas_grid[np.argmin(res2["cv_error"])]
    if fam == "gaussian":
        # select_penweight_kfold does not pass the family to the fits
        mod = GLMGam(
            df_autos["city_mpg"], GAM_LINEAR, smoother=_autos_smoother()
        )
        alpha, res = mod.select_penweight_kfold(alphas=alphas, cv_iterator=KFold(4))
        assert_allclose(res.cv_error, res2["cv_error"], rtol=1e-8)
        assert alpha == path.alpha_cv


class TestGAMMPGBSPoisson(CheckGAMMixin):
    # This has matching results from mgcv

    @classmethod
    def setup_class(cls):

        sp = np.array([40491.3940640059, 232455.530262537])
        # s_scale is same as before
        cls.s_scale = s_scale = np.array([2.443955e-06, 0.007945455])

        x_spline = df_autos[["weight", "hp"]].values
        mgr = FormulaManager()
        cls.exog = mgr.get_matrices(
            "fuel + drive", data=df_autos, pandas=mgr.engine == "formulaic"
        )
        bs = BSplines(
            x_spline,
            df=[12, 10],
            degree=[3, 3],
            variable_names=["weight", "hp"],
            constraints="center",
            include_intercept=True,
        )
        # TODO alpha needs to be list
        alpha0 = 1 / s_scale * sp / 2
        gam_bs = GLMGam(
            df_autos["city_mpg"],
            exog=cls.exog,
            smoother=bs,
            family=family.Poisson(),
            alpha=alpha0,
        )

        xnames = mgr.get_column_names(cls.exog) + gam_bs.smoother.col_names
        gam_bs.exog_names[:] = xnames
        cls.res1a = gam_bs.fit(use_t=False)

        cls.res1b = gam_bs.fit(method="newton", use_t=True)
        cls.res1 = cls.res1a._results
        cls.res2 = results_mpg_bs_poisson.mpg_bs_poisson

        cls.rtol_fitted = 1e-8
        cls.covp_corrfact = 1  # not needed

    def test_edf(self):
        res1 = self.res1
        res2 = self.res2
        assert_allclose(res1.edf, res2.edf_all, rtol=1e-6)
        hat = res1.get_hat_matrix_diag()
        assert_allclose(hat, res2.hat, rtol=1e-6)
        assert_allclose(res1.aic, res2.aic, rtol=1e-8)
        assert_allclose(res1.deviance, res2.deviance, rtol=1e-8)
        assert_allclose(res1.df_resid, res2.residual_df, rtol=1e-8)

    def test_gcv(self):
        # GCV score of the deviance, n * deviance / (n - edf)**2, from mgcv
        # 1.9.4 with the same knots and smoothing parameters sp,
        # gam(city.mpg ~ fuel + drive + s(weight, bs="bs", k=12)
        #     + s(hp, bs="bs", k=10), family=quasipoisson, sp=sp),
        # and the same with family=poisson, scale=-1, method="GCV.Cp".
        # Before, gcv was 1 / (1 - edf / n) = 1.0423, without the residuals.
        assert_allclose(self.res1.gcv, 0.201072354646362, rtol=1e-7)

    def test_smooth(self):
        res1 = self.res1
        res2 = self.res2

        smoothers = res1.model.smoother.smoothers
        pen_matrix0 = smoothers[0].cov_der2
        assert_allclose(pen_matrix0, res2.smooth0.S * res2.smooth0.S_scale, rtol=1e-6)

    def test_predict(self):
        res1 = self.res1
        res2 = self.res2
        # this uses transform also for exog_linear
        # predicted = res1.predict(self.exog[2:4], res1.model.smoother.x[2:4])
        predicted = res1.predict(df_autos.iloc[2:4], res1.model.smoother.x[2:4])
        assert_allclose(predicted, res1.fittedvalues[2:4], rtol=1e-13)
        assert_allclose(predicted, res2.fitted_values[2:4], rtol=self.rtol_fitted)

        # linpred = res1.predict(self.exog[2:4], res1.model.smoother.x[2:4],
        #                        linear=True)
        xp = pd.DataFrame(res1.model.smoother.x[2:4])
        linpred = res1.predict(df_autos.iloc[2:4], xp, which="linear")
        assert_allclose(linpred, res2.linear_predictors[2:4], rtol=self.rtol_fitted)

        assert_equal(predicted.index.values, [2, 3])
        assert_equal(linpred.index.values, [2, 3])

    def test_wald(self):
        res1 = self.res1
        res2 = self.res2
        wtt = res1.wald_test_terms(
            skip_single=True,
            combine_terms=["fuel", "drive", "weight", "hp"],
            scalar=True,
        )
        # mgcv has term test for linear part
        assert_allclose(wtt.statistic[:2], res2.pTerms_chi_sq, rtol=1e-7)
        assert_allclose(wtt.pvalues[:2], res2.pTerms_pv, rtol=1e-6)
        assert_equal(wtt.df_constraints[:2], res2.pTerms_df)

    @pytest.mark.slow
    @pytest.mark.thread_unsafe("Some results classes are mutable that affect run")
    def test_select_alpha(self):
        res1 = self.res1
        alpha_mgcv = res1.model.alpha
        rs = np.random.RandomState(48932091)
        res_s = res1.model.select_penweight(**{BASINHOPPING_RNG: rs})
        assert_allclose(res_s[0], alpha_mgcv, rtol=5e-5)


class TestGAMMPGBSPoissonFormula(TestGAMMPGBSPoisson):
    # This is the same as the previous but with from_formula

    @classmethod
    def setup_class(cls):

        sp = np.array([40491.3940640059, 232455.530262537])
        # s_scale is same as before
        cls.s_scale = s_scale = np.array([2.443955e-06, 0.007945455])

        mgr = FormulaManager()
        cls.exog = mgr.get_matrices(
            "fuel + drive", data=df_autos, pandas=mgr.engine == "formulaic"
        )

        x_spline = df_autos[["weight", "hp"]].values
        bs = BSplines(
            x_spline,
            df=[12, 10],
            degree=[3, 3],
            variable_names=["weight", "hp"],
            constraints="center",
            include_intercept=True,
        )

        alpha0 = 1 / s_scale * sp / 2
        gam_bs = GLMGam.from_formula(
            "city_mpg ~ fuel + drive",
            df_autos,
            smoother=bs,
            family=family.Poisson(),
            alpha=alpha0,
        )

        cls.res1a = gam_bs.fit(use_t=False)

        cls.res1b = gam_bs.fit(method="newton", use_t=True)
        cls.res1 = cls.res1a._results
        cls.res2 = results_mpg_bs_poisson.mpg_bs_poisson

        cls.rtol_fitted = 1e-8
        cls.covp_corrfact = 1  # not needed

    def test_names_wrapper(self):
        res1a = self.res1a
        xnames = [
            "Intercept",
            "fuel[T.gas]",
            "drive[T.fwd]",
            "drive[T.rwd]",
            "weight_s0",
            "weight_s1",
            "weight_s2",
            "weight_s3",
            "weight_s4",
            "weight_s5",
            "weight_s6",
            "weight_s7",
            "weight_s8",
            "weight_s9",
            "weight_s10",
            "hp_s0",
            "hp_s1",
            "hp_s2",
            "hp_s3",
            "hp_s4",
            "hp_s5",
            "hp_s6",
            "hp_s7",
            "hp_s8",
        ]

        assert_equal(res1a.model.exog_names, xnames)
        assert_equal(res1a.model.model_spec_linear.column_names, xnames[:4])

        assert_equal(res1a.fittedvalues.iloc[2:4].index.values, [2, 3])
        assert_equal(np.asarray(res1a.params.index), xnames)
        assert isinstance(res1a.params, pd.Series)

        assert isinstance(res1a, GLMGamResultsWrapper)
        assert isinstance(res1a._results, GLMGamResults)


@pytest.mark.parametrize(
    "family_name, data",
    [
        ("poisson", "offset"),
        ("poisson", "exposure"),
        ("binomial", "counts"),
        ("poisson", "var_weights"),
        ("poisson", "freq_weights"),
    ],
)
def test_select_penweight_kfold_model_data(family_name, data):
    # The models of the folds have the family, weights, offset and exposure of
    # the model. They were unweighted Gaussian models without an offset.
    rng = np.random.default_rng(20261231)
    nobs = 90
    x = rng.uniform(0, 1, nobs)
    z = rng.uniform(1, 4, nobs)
    fam = {"poisson": family.Poisson(), "binomial": family.Binomial()}[family_name]
    weights = rng.integers(1, 6, nobs).astype(float)
    kwds, fold_kwds = {}, {}
    if data == "counts":
        successes = rng.binomial(weights.astype(int), x)
        endog = np.column_stack([successes, weights - successes])
        y, fold_kwds["var_weights"] = successes / weights, weights
    else:
        endog = y = rng.poisson(z * np.exp(np.sin(6 * x)))
        value = {"offset": np.log(z), "exposure": z}.get(data, weights)
        kwds[data] = fold_kwds[data] = value
    smoother = BSplines(x, df=[8], degree=[3], include_intercept=True)
    model = GLMGam(endog, smoother=smoother, family=fam, **kwds)
    alphas = [np.array([1e-4, 1e-2, 1.0])]
    alpha, res = model.select_penweight_kfold(alphas=alphas, cv_iterator=KFold(3))

    errors = np.empty((3, 3))
    for i, alpha_i in enumerate(alphas[0]):
        for j, (train, test) in enumerate(KFold(3).split(x)):
            train_kwds = {k: v[train] for k, v in fold_kwds.items()}
            smoother_train = GenericSmoothers(
                x[train],
                [
                    UnivariateGenericSmoother(
                        x[train],
                        smoother.basis[train],
                        None,
                        None,
                        smoother.smoothers[0].cov_der2,
                        "x",
                    )
                ],
            )
            res_fold = GLMGam(
                y[train],
                smoother=smoother_train,
                alpha=alpha_i,
                family=fam,
                **train_kwds,
            ).fit()
            linpred = smoother.basis[test] @ res_fold.params
            if data in ["offset", "exposure"]:
                linpred += np.log(z[test])
            mu = fam.link.inverse(linpred)
            errors[i, j] = np.linalg.norm(y[test] - mu) / test.sum()

    assert_allclose(res.cv_error, errors.mean(1), rtol=1e-10)
    assert_allclose(res.cv_std, errors.std(1), rtol=1e-8)
    assert alpha == (alphas[0][errors.mean(1).argmin()],)


def test_select_penweight_kfold_mgcv():
    # R 4.6.2, mgcv 1.9.4, refitting without each of 4 contiguous folds, with
    # the knots of BSplines and sp = 2 * alpha, and cost
    # sqrt(sum((city_mpg - predict(m, test, type = "response"))^2)) / nrow(test)
    #   gam(city_mpg ~ fuel + drive + s(weight, bs = "bs", k = 12)
    #           + s(hp, bs = "bs", k = 10), family = poisson("log"),
    #       data = d[fold != k, ], knots = kn, sp = 2 * alpha,
    #       control = gam.control(scalePenalty = FALSE, epsilon = 1e-13))
    exog = np.column_stack(
        [
            np.ones(len(df_autos)),
            df_autos["fuel"] == "gas",
            df_autos["drive"] == "fwd",
            df_autos["drive"] == "rwd",
        ]
    ).astype(float)
    smoother = BSplines(
        df_autos[["weight", "hp"]].to_numpy(dtype=float),
        df=[12, 10],
        degree=[3, 3],
        constraints="center",
        include_intercept=True,
    )
    model = GLMGam(
        df_autos["city_mpg"].to_numpy(dtype=float),
        exog,
        smoother=smoother,
        family=family.Poisson(),
    )
    alphas = [np.array([1e8, 1e10]), np.array([1e5, 1e7, 1e9])]
    _, res = model.select_penweight_kfold(alphas=alphas, cv_iterator=KFold(4))
    cv_error = [
        0.391357108691332,
        0.385769947606317,
        0.389738330651212,
        0.40657928405706,
        0.388194729934204,
        0.389982179151938,
    ]
    assert_allclose(res.cv_error, cv_error, rtol=1e-8)


def test_select_penweight_kfold_same_folds():
    # each value of alpha is evaluated on the same folds
    rng = np.random.default_rng(20261231)
    x = rng.uniform(0, 1, 60)
    y = np.sin(6 * x) + rng.standard_normal(60)
    smoother = BSplines(x, df=[8], degree=[3], include_intercept=True)
    model = GLMGam(y, smoother=smoother)
    _, res = model.select_penweight_kfold(alphas=[[0.1, 0.1, 0.1]], rng=12345)
    assert_allclose(res.cv_error, res.cv_error[0], rtol=1e-12)
