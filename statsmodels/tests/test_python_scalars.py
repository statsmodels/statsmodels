"""Scalar results outside of statsmodels.stats are Python scalars"""

from dataclasses import fields, is_dataclass

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

import statsmodels.api as sm
from statsmodels.base._parameter_inference import gbic, tic
from statsmodels.base.transform import BoxCox
from statsmodels.discrete.conditional_models import ConditionalMNLogit
from statsmodels.duration.survfunc import SurvfuncRight, survdiff
from statsmodels.emplike.descriptive import DescStat
from statsmodels.genmod.cov_struct import Autoregressive, GlobalOddsRatio
from statsmodels.imputation import mice
from statsmodels.nonparametric import bandwidths
from statsmodels.regression import linear_model, quantile_regression
from statsmodels.robust import covariance, norms, scale, tools as robust_tools
from statsmodels.tools import eval_measures, linalg, rootfinding, sequences, tools
from statsmodels.treatment.treatment_effects import TreatmentEffect
from statsmodels.tsa import stattools
from statsmodels.tsa.ar_model import ar_select_order
from statsmodels.tsa.ardl import UECM
from statsmodels.tsa.arima.tools import standardize_lag_order
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.tools import is_invertible
from statsmodels.tsa.vector_ar.util import norm_signif_level
from statsmodels.tsa.vector_ar.vecm import select_order

RNG = np.random.default_rng(0)
X, Y = RNG.normal(size=(2, 60))
X2 = RNG.normal(size=(60, 2))
WALK = 50 + Y.cumsum()
EXOG = np.column_stack([np.ones(60), X, X2[:, 0]])
GROUPS = np.repeat(np.arange(15), 4)
BINARY = (Y + X > 0).astype(int)
RES = sm.OLS(Y, EXOG).fit()
RES_R = sm.OLS(Y, EXOG[:, :2]).fit()
LOGIT = sm.Logit(BINARY, EXOG).fit(disp=0)
GLM = sm.GLM(BINARY, EXOG, family=sm.families.Binomial()).fit()
BIWEIGHT = norms.TukeyBiweight(4.0)


def _numpy_scalars(value, name="result"):
    # the names of the NumPy scalars and 0-d arrays in a result
    if isinstance(value, np.generic) or (
        isinstance(value, np.ndarray) and value.ndim == 0
    ):
        return [name]
    if is_dataclass(value):
        items = [(field.name, getattr(value, field.name)) for field in fields(value)]
    elif isinstance(value, dict):
        keys = [key for key in value if _numpy_scalars(key)]
        items = [*value.items(), *(("key", key) for key in keys)]
    elif isinstance(value, (tuple, list)):
        names = getattr(value, "_fields", range(len(value)))
        items = list(zip(names, value, strict=True))
    else:
        return []
    return [res for key, val in items for res in _numpy_scalars(val, f"{name}.{key}")]


def _attributes(obj, names):
    return {name: getattr(obj, name) for name in names.split()}


def _gee(cov_struct, endog=BINARY):
    time = np.tile([0.0, 1, 2, 3], 15)
    model = sm.GEE(
        endog,
        EXOG,
        groups=GROUPS,
        time=time,
        family=sm.families.Binomial(),
        cov_struct=cov_struct,
    )
    return model.fit()


def _treatment():
    treat = sm.Probit(BINARY, EXOG[:, :2]).fit(disp=0)
    teff = TreatmentEffect(sm.OLS(Y, EXOG), BINARY, results_select=treat)
    methods = ("ipw", "ra", "aipw", "aipw_wls", "ipw_ra")
    return [getattr(teff, method)(return_results=False) for method in methods]


def _mice():
    data = pd.DataFrame({"y": Y, "x": X})
    data.loc[:9, "x"] = np.nan
    imp = mice.MICEData(data, rng=np.random.default_rng(1))
    model = mice.MICE("y ~ x", sm.OLS, imp)
    return model.fit(n_burnin=1, n_imputations=3).scale


def _l1():
    names = "nnz_params df_model df_resid"
    res = sm.Logit(BINARY, EXOG).fit_regularized(alpha=1.0, disp=0)
    return _attributes(res, names)


def _conditional_mnlogit():
    endog = np.tile([0, 1, 2, 1], 15)
    model = ConditionalMNLogit(endog, EXOG[:, 1:], groups=GROUPS)
    return _attributes(model, "k_cat J df_model df_resid")


def _sarimax():
    model = SARIMAX(WALK, order=(1, 1, 0), concentrate_scale=True)
    res = model.filter([0.3])
    criteria = [res.info_criteria(ic, method="lutkepohl") for ic in ("aic", "bic")]
    return {
        **_attributes(res, "scale df_model df_resid k_diffuse_states"),
        "info_criteria": [*criteria, res.info_criteria("aic")],
    }


def _recursive_ls():
    return _attributes(sm.RecursiveLS(Y, EXOG).fit(), "df_model df_resid")


def _var_order(orders):
    return _attributes(orders, "aic bic hqic fpe selected_orders ics")


def _ar_order():
    res = ar_select_order(Y, 2, glob=True)
    return [res.aic, res.bic, res.hqic, res.ar_lags]


FUNCTIONS = {
    # base and discrete
    "tic": lambda: tic(LOGIT),
    "gbic": lambda: gbic(LOGIT),
    "cov_params": lambda: RES.cov_params(column=1),
    "Logit.info_criteria": lambda: LOGIT.info_criteria("bic"),
    "GLM.pseudo_rsquared": GLM.pseudo_rsquared,
    "GLM.info_criteria": lambda: GLM.info_criteria("bic"),
    "GLM.llf_scaled": GLM.llf_scaled,
    "transform_boxcox": lambda: BoxCox().transform_boxcox(WALK, window_length=6)[1],
    "l1_params": _l1,
    "ConditionalMNLogit": _conditional_mnlogit,
    # genmod
    "Exchangeable": lambda: _gee(sm.cov_struct.Exchangeable()).cov_struct.dep_params,
    "Autoregressive": lambda: _gee(Autoregressive(grid=True)).cov_struct.dep_params,
    "GlobalOddsRatio": lambda: GlobalOddsRatio("ordinal").pooled_odds_ratio(
        [np.array([[10, 5], [3, 12]])]
    ),
    # regression
    "yule_walker": lambda: linear_model.yule_walker(Y, order=2, result_object=True),
    "burg": lambda: linear_model.burg(Y, order=2),
    "OLS.info_criteria": lambda: RES.info_criteria("bic"),
    "compare_f_test": lambda: RES.compare_f_test(RES_R),
    "compare_lm_test": lambda: RES.compare_lm_test(RES_R),
    "compare_lr_test": lambda: RES.compare_lr_test(RES_R),
    "OLS.el_test": lambda: RES.el_test([0.1], [1], result_object=True),
    "RecursiveLS": _recursive_ls,
    "hall_sheather": lambda: quantile_regression.hall_sheather(60, 0.5),
    "bofinger": lambda: quantile_regression.bofinger(60, 0.5),
    "chamberlain": lambda: quantile_regression.chamberlain(60, 0.5),
    # duration and emplike
    "survdiff": lambda: survdiff(WALK, BINARY, X > 0),
    "SurvfuncRight.quantile": lambda: SurvfuncRight(WALK, BINARY).quantile(0.2),
    "SurvfuncRight.quantile_ci": lambda: SurvfuncRight(WALK, BINARY).quantile_ci(0.2),
    "test_mean": lambda: DescStat(Y).test_mean(0.1, result_object=True),
    "test_var": lambda: DescStat(Y).test_var(1.0, result_object=True),
    "ci_mean": lambda: DescStat(Y).ci_mean(),
    "mv_test_mean": lambda: DescStat(X2).mv_test_mean([0.1, 0.1], result_object=True),
    # robust and nonparametric
    "mad": lambda: scale.mad(Y),
    "iqr": lambda: scale.iqr(Y),
    "huber": lambda: scale.huber(Y),
    "hubers_scale": lambda: scale.hubers_scale(3, 50, Y),
    "scale_trimmed": lambda: scale.scale_trimmed(Y, 0.1),
    "scale_tau": lambda: scale.scale_tau(Y),
    "eff_mvmean": lambda: robust_tools.eff_mvmean(BIWEIGHT, 2),
    "eff_mvshape": lambda: robust_tools.eff_mvshape(BIWEIGHT, 2),
    "scale_bias_cov": lambda: robust_tools.scale_bias_cov(BIWEIGHT, 2),
    "tuning_s_estimator_mean": lambda: robust_tools.tuning_s_estimator_mean(
        BIWEIGHT, 0.5
    ),
    "tukeybiweight_mvmean_eff": lambda: robust_tools.tukeybiweight_mvmean_eff(2, 0.95),
    "cov_ogk": lambda: covariance.cov_ogk(X2),
    "CovDetMCD": lambda: covariance.CovDetMCD(X2).fit(40),
    "CovDetS": lambda: covariance.CovDetS(X2).fit(),
    "bw_silverman": lambda: bandwidths.bw_silverman(Y),
    "select_bandwidth": lambda: bandwidths.select_bandwidth(Y, "scott", None),
    # tools
    "eval_measures": lambda: [
        getattr(eval_measures, name)(X, Y)
        for name in "mse rmse rmspe maxabs meanabs medianabs bias medianbias vare "
        "stde iqr".split()
    ],
    "eval_measures.ic": lambda: [
        getattr(eval_measures, name)(1.5, 60, 3)
        for name in "aic aicc bic hqic aic_sigma aicc_sigma bic_sigma hqic_sigma".split()
    ],
    "logdet_symm": lambda: linalg.logdet_symm(np.eye(2)),
    "discrepancy": lambda: sequences.discrepancy(np.array([[0.1, 0.2], [0.5, 0.7]])),
    "matrix_rank": lambda: tools.matrix_rank(EXOG, method="svd"),
    "nan_dot": lambda: tools.nan_dot(X, Y),
    "recipr": lambda: [tools.recipr(2.0), tools.recipr0(2.0)],
    "brentq_expanding": lambda: rootfinding.brentq_expanding(
        lambda x: np.exp(x) - 2, full_output=True
    )[1].increasing,
    # imputation and treatment
    "MICE.scale": _mice,
    "TreatmentEffect": _treatment,
    # tsa
    "adfuller": lambda: stattools.adfuller(WALK, result_object=True),
    "kpss": lambda: stattools.kpss(WALK, nlags=2, result_object=False),
    "range_unit_root_test": lambda: stattools.range_unit_root_test(
        WALK, result_object=True
    ),
    "zivot_andrews": lambda: stattools.zivot_andrews(WALK, maxlag=1, autolag=None),
    "leybourne": lambda: stattools.leybourne(WALK, arlags=1, method="ols"),
    "breakvar": lambda: stattools.breakvar_heteroskedasticity_test(Y),
    "bds": lambda: stattools.bds(Y),
    "levinson_durbin": lambda: stattools.levinson_durbin(Y, 2)[0],
    "grangercausalitytests": lambda: {
        lag: res[0] for lag, res in stattools.grangercausalitytests(X2, [1, 2]).items()
    },
    "arma_order_select_ic": lambda: stattools.arma_order_select_ic(
        Y, max_ar=1, max_ma=0, ic="aic"
    ).aic_min_order,
    "ar_select_order": _ar_order,
    "standardize_lag_order": lambda: standardize_lag_order([1, 2], "AR"),
    "is_invertible": lambda: is_invertible([1, -0.5]),
    "SARIMAX": _sarimax,
    "initial_values": lambda: ExponentialSmoothing(
        WALK, trend="add", initialization_method="estimated"
    ).initial_values()[:2],
    "UECM.bounds_test": lambda: UECM(WALK, 1, X[:, None], 1)
    .fit()
    .bounds_test(case=3)
    .statistic,
    "norm_signif_level": lambda: norm_signif_level(0.05),
    "VAR.select_order": lambda: _var_order(sm.tsa.VAR(X2).select_order(2)),
    "VECM.select_order": lambda: _var_order(select_order(X2.cumsum(0), 2)),
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("name", FUNCTIONS)
def test_scalar_results_are_python_scalars(name):
    assert _numpy_scalars(FUNCTIONS[name]()) == []


@pytest.mark.parametrize(
    "func",
    [scale.mad, scale.iqr, eval_measures.bias, bandwidths.bw_scott],
    ids=["mad", "iqr", "bias", "bw_scott"],
)
def test_reductions_of_2d_arrays_keep_their_type(func):
    # only scalars are converted, also a result with one element is an array
    args = (0,) if func is eval_measures.bias else ()
    for data in (X2, X2[:, :1]):
        res = func(data, *args)
        assert type(res) is np.ndarray
        assert res.shape == (data.shape[1],)
        assert_allclose([func(col, *args) for col in data.T], res, rtol=1e-12)
