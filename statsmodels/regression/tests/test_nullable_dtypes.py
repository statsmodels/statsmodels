"""
Tests of pandas data with nullable dtypes in the regression models

Data with a nullable or pyarrow dtype (``Float64``, ``Int64``,
``double[pyarrow]``, ...) give the results of the same data as float64, with
missing values (``pd.NA``) treated like NaN, issue #12267.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.regression.gmm import IVGMM
from statsmodels.regression.linear_model import GLS, GLSAR, OLS, WLS
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.regression.process_regression import ProcessMLE
from statsmodels.regression.quantile_regression import QuantReg, QuantRegSmoothed

NOBS = 40


@pytest.fixture
def data():
    rng = np.random.default_rng(12267)
    exog = pd.DataFrame(
        rng.integers(0, 10, size=(NOBS, 2)).astype(float), columns=["a", "b"]
    )
    exog["const"] = 1.0
    endog = pd.Series(rng.integers(0, 10, size=NOBS).astype(float), name="y")
    # new data for predictions, with missing values
    exog_new = exog.iloc[:10].copy()
    exog_new.iloc[[1, 5], 0] = np.nan
    groups = np.repeat(np.arange(NOBS // 5), 5)
    return endog, exog, exog_new, groups


def _process_data(rng):
    exog_scale = pd.DataFrame(
        {"c": 1.0, "s": rng.integers(0, 3, size=NOBS).astype(float)}
    )
    exog_smooth = pd.DataFrame(
        {"c": 1.0, "m": rng.integers(0, 3, size=NOBS).astype(float)}
    )
    exog_noise = pd.DataFrame(
        {"c": 1.0, "n": rng.integers(0, 3, size=NOBS).astype(float)}
    )
    time = np.tile(np.arange(5.0), NOBS // 5)
    return exog_scale, exog_smooth, exog_noise, time


def _ols(endog, exog, groups):
    return OLS(endog, exog)


def _wls(endog, exog, groups):
    return WLS(endog, exog, weights=np.arange(1.0, NOBS + 1))


def _gls(endog, exog, groups):
    return GLS(endog, exog, sigma=np.arange(1.0, NOBS + 1))


def _glsar(endog, exog, groups):
    return GLSAR(endog, exog, rho=1)


def _quantreg(endog, exog, groups):
    return QuantReg(endog, exog)


def _quantreg_smoothed(endog, exog, groups):
    return QuantRegSmoothed(endog, exog, q=0.4)


def _mixedlm(endog, exog, groups):
    return MixedLM(endog, exog, groups)


def _processmle(endog, exog, groups):
    exog_scale, exog_smooth, _, time = _process_data(np.random.default_rng(0))
    return ProcessMLE(endog, exog, exog_scale, exog_smooth, None, time, groups)


def _ivgmm(endog, exog, groups):
    instrument = exog.copy()
    instrument["z"] = np.arange(NOBS) % 7
    return IVGMM(endog, exog, instrument)


@pytest.mark.parametrize(
    "model",
    [
        _ols,
        _wls,
        _gls,
        _glsar,
        _quantreg,
        _quantreg_smoothed,
        _mixedlm,
        _processmle,
        _ivgmm,
    ],
)
def test_model_predict_exog_frame(data, nullable_dtype, model):
    endog, exog, exog_new, groups = data
    mod = model(endog, exog, groups)
    # the methods use the first exog.shape[1] parameters
    params = np.array([0.5, -0.25, 2.0, 1.0])[: mod.exog.shape[1]]
    if isinstance(mod, MixedLM):
        params = np.r_[params, 1.0]
    expected = mod.predict(params, exog_new)
    result = mod.predict(params, exog_new.astype(nullable_dtype))
    assert_allclose(result, expected, rtol=1e-12)


def test_get_prediction_exog_frame(data, nullable_dtype):
    endog, exog, exog_new, _ = data
    res = OLS(endog, exog).fit()
    expected = res.get_prediction(exog_new).summary_frame()
    result = res.get_prediction(exog_new.astype(nullable_dtype)).summary_frame()
    assert_allclose(result, expected, rtol=1e-12)


def test_gls_sigma_frame_missing_drop(data, nullable_dtype):
    endog, exog, _, _ = data
    rng = np.random.default_rng(12267)
    sigma = pd.DataFrame(np.diag(rng.integers(1, 5, size=NOBS)) + 1.0)
    # an observation with a missing variance is dropped
    sigma.iloc[7, :] = np.nan
    sigma.iloc[:, 7] = np.nan
    expected = GLS(endog, exog, sigma=sigma, missing="drop").fit()
    sigma = sigma.astype(nullable_dtype)
    result = GLS(endog, exog, sigma=sigma, missing="drop").fit()
    assert result.nobs == NOBS - 1
    assert_allclose(result.params, expected.params, rtol=1e-12)
    assert_allclose(result.bse, expected.bse, rtol=1e-12)


@pytest.mark.parametrize("two_way", [False, True])
def test_cluster_groups(data, nullable_dtype, two_way):
    endog, exog, _, groups = data
    groups = pd.DataFrame({"g": groups, "t": np.arange(NOBS) % 5})
    if not two_way:
        groups = groups["g"]
    restricted = OLS(endog, exog[["const", "a"]]).fit()
    # the group labels are integers
    cov_kwds = {"groups": groups}
    expected = OLS(endog, exog).fit(cov_type="cluster", cov_kwds=cov_kwds)
    expected_lm = expected.compare_lm_test(restricted)
    cov_kwds = {"groups": groups.astype(nullable_dtype)}
    result = OLS(endog, exog).fit(cov_type="cluster", cov_kwds=cov_kwds)
    assert_allclose(result.bse, expected.bse, rtol=1e-12)
    result_lm = result.compare_lm_test(restricted)
    assert_allclose(result_lm, expected_lm, rtol=1e-12)


def test_mixedlm_exog_re_frame(data, nullable_dtype):
    endog, exog, _, groups = data
    exog_re = exog[["const", "a"]].copy()
    exog_re.iloc[[3, 11], 1] = np.nan
    expected = MixedLM(endog, exog, groups, exog_re=exog_re)
    result = MixedLM(endog, exog, groups, exog_re=exog_re.astype(nullable_dtype))
    assert result.exog_re.dtype == np.float64
    assert_allclose(result.exog_re, expected.exog_re, rtol=1e-12)


def test_mixedlm_get_distribution_exog_frame(data, nullable_dtype):
    endog, exog, _, groups = data
    exog = exog.copy()
    exog.iloc[[2, 9], 0] = np.nan
    mod = MixedLM(endog, exog.fillna(0), groups)
    params = np.array([0.5, -0.25, 2.0, 0.5])
    expected = mod.get_distribution(params, 1.5, exog).rvs(NOBS, rng=12267)
    dist = mod.get_distribution(params, 1.5, exog.astype(nullable_dtype))
    result = dist.rvs(NOBS, rng=12267)
    assert_allclose(result, expected, rtol=1e-12)


@pytest.mark.parametrize("missing", ["none", "drop"])
def test_processmle_exog_frames(data, nullable_dtype, missing):
    endog, exog, _, groups = data
    frames = _process_data(np.random.default_rng(12267))[:3]
    if missing == "drop":
        # rows with a missing value in any of the frames are dropped
        for i, frame in enumerate(frames):
            frame.iloc[[2 + 5 * i, 3 + 7 * i], 1] = np.nan
    time = _process_data(np.random.default_rng(12267))[3]
    mod = ProcessMLE(endog, exog, *frames, time, groups, missing=missing)
    frames = [frame.astype(nullable_dtype) for frame in frames]
    mod_nullable = ProcessMLE(endog, exog, *frames, time, groups, missing=missing)
    params = np.array([0.5, -0.25, 2.0, 0.1, -0.1, 0.2, -0.2, 0.1, 0.1])
    assert_allclose(mod_nullable.loglike(params), mod.loglike(params), rtol=1e-12)
    assert_allclose(mod_nullable.score(params), mod.score(params), rtol=1e-12)


def test_processmle_covariance_frames(data, nullable_dtype):
    endog, exog, _, groups = data
    exog_scale, exog_smooth, _, time = _process_data(np.random.default_rng(12267))
    mod = ProcessMLE(endog, exog, exog_scale, exog_smooth, None, time, groups)
    scale_params = np.array([0.1, -0.1])
    smooth_params = np.array([0.2, -0.2])
    scale_data = exog_scale.iloc[:5]
    smooth_data = exog_smooth.iloc[:5]
    expected = mod.covariance(
        time[:5], scale_params, smooth_params, scale_data, smooth_data
    )
    result = mod.covariance(
        time[:5],
        scale_params,
        smooth_params,
        scale_data.astype(nullable_dtype),
        smooth_data.astype(nullable_dtype),
    )
    assert_allclose(result, expected, rtol=1e-12)
