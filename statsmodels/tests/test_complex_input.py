"""
Complex data are deprecated where they enter a model or a function

No statistic in statsmodels is defined for complex data. Models fit complex
data, but results are complex arrays, some of them wrong, and many results
methods raise. Each case passes one complex argument through the public API
and must give a FutureWarning that names it. The same values stored as float64
must not warn.
"""

from contextlib import nullcontext
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

import statsmodels.api as sm
from statsmodels.discrete.count_model import ZeroInflatedPoisson
from statsmodels.imputation.ros import impute_ros
from statsmodels.nonparametric.api import KDEMultivariate, KernelReg
from statsmodels.othermod.betareg import BetaModel
from statsmodels.regression.gmm import IVGMM
from statsmodels.regression.rolling import RollingOLS
from statsmodels.stats.diagnostic import breaks_cusumolsresid
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.statespace.mlemodel import MLEModel

NOBS = 60


def _data():
    rng = np.random.default_rng(1218)
    exog = sm.add_constant(rng.standard_normal(NOBS))
    endog = exog @ [1.0, 0.5] + rng.standard_normal(NOBS)
    positive = rng.uniform(1.0, 2.0, NOBS)
    counts = rng.poisson(np.exp(exog @ [0.5, 0.3]) * positive)
    return endog, exog, positive, counts


def _ivgmm(cast):
    endog, exog, positive, _ = _data()
    instrument = np.column_stack([exog, positive])
    return IVGMM(endog, exog, cast(instrument))


def _beta_predict(cast):
    _, exog, positive, _ = _data()
    endog = positive / 2.5
    mod = BetaModel(endog, exog, exog_precision=np.ones((NOBS, 1)))
    params = np.array([0.0, 0.1, 1.0])
    return mod.predict(
        params, exog, exog_precision=cast(np.ones((NOBS, 1))), which="precision"
    )


def _poisson_predict(cast):
    _, exog, positive, counts = _data()
    mod = sm.Poisson(counts, exog)
    return mod.predict(np.array([0.5, 0.3]), exog, exposure=cast(positive))


def _zip_predict(cast):
    _, exog, positive, counts = _data()
    mod = ZeroInflatedPoisson(counts, exog)
    return mod.predict(
        np.array([-1.0, 0.5, 0.3]),
        exog,
        exog_infl=np.ones((NOBS, 1)),
        exposure=cast(positive),
    )


def _glm_predict(cast):
    _, exog, positive, counts = _data()
    mod = sm.GLM(counts, exog, family=sm.families.Poisson())
    return mod.predict(np.array([0.5, 0.3]), exog, exposure=cast(positive))


def _impute_ros(cast):
    _, _, positive, _ = _data()
    censored = np.arange(NOBS) % 4 == 0
    # complex observations make pandas compare NaN while ranking them
    with np.errstate(invalid="ignore"):
        return impute_ros(cast(positive), censored)


# name of the complex argument, and a call that passes it through ``cast``
CASES = {
    "OLS endog": ("endog", lambda c: sm.OLS(c(_data()[0]), _data()[1])),
    "OLS exog": ("exog", lambda c: sm.OLS(_data()[0], c(_data()[1]))),
    "RollingOLS endog": (
        "endog",
        lambda c: RollingOLS(c(_data()[0]), _data()[1], window=20),
    ),
    "WLS weights": (
        "weights",
        lambda c: sm.WLS(_data()[0], _data()[1], weights=c(_data()[2])),
    ),
    "GLS sigma": (
        "sigma",
        lambda c: sm.GLS(_data()[0], _data()[1], sigma=c(_data()[2])),
    ),
    "GLM offset": ("offset", lambda c: sm.GLM(*_data()[:2], offset=c(_data()[2]))),
    "GLM exposure": (
        "exposure",
        lambda c: sm.GLM(
            _data()[3],
            _data()[1],
            family=sm.families.Poisson(),
            exposure=c(_data()[2]),
        ),
    ),
    "GLM freq_weights": (
        "freq_weights",
        lambda c: sm.GLM(*_data()[:2], freq_weights=c(_data()[2])),
    ),
    "GLM var_weights": (
        "var_weights",
        lambda c: sm.GLM(*_data()[:2], var_weights=c(_data()[2])),
    ),
    "GLM.predict exposure": ("exposure", _glm_predict),
    "Poisson exposure": (
        "exposure",
        lambda c: sm.Poisson(_data()[3], _data()[1], exposure=c(_data()[2])),
    ),
    "Poisson offset": (
        "offset",
        lambda c: sm.Poisson(_data()[3], _data()[1], offset=c(_data()[2])),
    ),
    "Poisson.predict exposure": ("exposure", _poisson_predict),
    "ZeroInflatedPoisson.predict exposure": ("exposure", _zip_predict),
    "IVGMM instrument": ("instrument", _ivgmm),
    "BetaModel.predict exog_precision": ("exog_precision", _beta_predict),
    "KDEMultivariate data": (
        "data",
        lambda c: KDEMultivariate(c(_data()[1][:, 1]), var_type="c", bw=[0.5]),
    ),
    "KernelReg exog": (
        "exog",
        lambda c: KernelReg(_data()[0], c(_data()[1][:, 1]), "c", bw=[0.5]),
    ),
    "impute_ros observations": ("observations", _impute_ros),
    "breaks_cusumolsresid resid": (
        "resid",
        lambda c: breaks_cusumolsresid(c(_data()[0])),
    ),
    "durbin_watson resids": ("resids", lambda c: durbin_watson(c(_data()[0]))),
}
# Complex input raised a TypeError here before it was deprecated, and still
# does after the warning
RAISES = {"impute_ros observations"}
# Converted to double after the warning, which drops the imaginary part with a
# ComplexWarning, as before
DROPS_IMAGINARY = {"RollingOLS endog"}


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("case", sorted(CASES))
def test_complex_input_warns(case, dtype):
    name, func = CASES[case]

    def cast(arr):
        return np.asarray(arr).astype(dtype)

    raises = pytest.raises(TypeError) if case in RAISES else nullcontext()
    drops = nullcontext()
    if case in DROPS_IMAGINARY:
        drops = pytest.warns(np.exceptions.ComplexWarning)
    with drops, pytest.warns(FutureWarning, match=f"^{name} is complex"), raises:
        func(cast)


@pytest.mark.parametrize("case", sorted(CASES))
def test_real_input_does_not_warn(case):
    _, func = CASES[case]
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        func(lambda arr: np.asarray(arr, dtype=np.float64))


@pytest.mark.parametrize(
    "container",
    [
        list,
        pd.Series,
        lambda arr: pd.DataFrame({"y": arr}),
    ],
    ids=["list", "Series", "DataFrame"],
)
def test_model_complex_endog_containers(container):
    endog, exog, _, _ = _data()
    with pytest.warns(FutureWarning, match="^endog is complex"):
        sm.OLS(container(endog.astype(complex)), exog, missing="drop")


def test_model_complex_column_of_frame():
    # only one column of the DataFrame is complex
    endog, exog, _, _ = _data()
    frame = pd.DataFrame({"const": exog[:, 0], "x": exog[:, 1].astype(complex)})
    # pandas exog is converted to double, without the imaginary part
    with pytest.warns(np.exceptions.ComplexWarning):
        with pytest.warns(FutureWarning, match="^exog is complex"):
            sm.OLS(endog, frame)


@pytest.mark.parametrize(
    "model",
    [
        lambda endog: MLEModel(endog, k_states=1, k_posdef=1),
        lambda endog: sm.tsa.SARIMAX(endog, order=(1, 0, 0)),
    ],
    ids=["MLEModel", "SARIMAX"],
)
def test_state_space_complex_endog_does_not_warn(model):
    # The state space representation has complex variants
    endog = _data()[0].astype(complex)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        mod = model(endog)
    assert mod.ssm.prefix == "z"


def test_complex_input_results_unchanged():
    # Until complex data raise, the estimates are those of the real data,
    # stored as complex
    endog, exog, _, _ = _data()
    expected = sm.OLS(endog, exog).fit().params
    with pytest.warns(FutureWarning, match="^endog is complex"):
        res = sm.OLS(endog.astype(complex), exog).fit()
    assert np.iscomplexobj(res.params)
    assert_allclose(res.params, expected, rtol=1e-10)
