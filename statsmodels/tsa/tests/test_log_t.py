"""Tests of the Phillips-Sul log t test"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.datasets import grunfeld
from statsmodels.tools._testing import is_python_float
from statsmodels.tools.sm_exceptions import MissingDataError
from statsmodels.tsa.stattools import LogTResult, log_t_test

FIELDS = ("slope", "bse", "statistic", "pvalue", "bandwidth")

# Reference values from R 4.6.1 with sandwich 3.1.3. x has the periods in rows:
#
# library(sandwich)
# log_t <- function(x, trim) {
#   h <- x / rowMeans(x)
#   H <- rowMeans((h - 1)^2)
#   n <- nrow(x)
#   t <- (floor(trim * n + 1e-8) + 1):n
#   y <- log(H[1] / H[t]) - 2 * log(log(t))
#   fit <- lm(y ~ log(t))
#   u <- residuals(fit)
#   # lrvar is the variance of the mean, so it is multiplied by nobs
#   omega2 <- length(u) * lrvar(u, type = "Andrews", prewhite = FALSE,
#                               adjust = FALSE)
#   bse <- sqrt(omega2 / sum((log(t) - mean(log(t)))^2))
#   slope <- unname(coef(fit)[2])
#   c(slope, bse, slope / bse, pnorm(slope / bse),
#     bwAndrews(lm(u ~ 1), kernel = "Quadratic Spectral", prewhite = FALSE))
# }
#
# value and capital are the variables of the Grunfeld data, one column for each
# firm. The other two panels are
#
# p <- 1:40
# smooth <- sapply(1:5, function(i) 1 + i / 10 * p^-0.5)
# noisy <- sapply(1:5, function(i)
#   1 + (i - 3) / 10 * p^-0.5 + 0.01 * i * sin(i * p) / p)
R_RESULTS = {
    ("value", 0.2): (
        -0.738414524980768,
        0.0524259248446942,
        -14.084911752501,
        2.35122922088719e-45,
        1.82012121144957,
    ),
    ("value", 0.3): (
        -0.633507925253497,
        0.0541247649775052,
        -11.7045852396179,
        6.03741046867807e-32,
        1.11617679685141,
    ),
    ("capital", 0.2): (
        -1.31241518331771,
        0.069321095266276,
        -18.932406914179,
        3.08393789332965e-80,
        6.46101247405246,
    ),
    ("smooth", 0.3): (
        0.304109201327779,
        0.0112692806997529,
        26.985679869918,
        1,
        15.4906251999666,
    ),
    ("noisy", 0.3): (
        0.372942355555827,
        0.0192696246869715,
        19.3538982525165,
        1,
        2.25880339410657,
    ),
}


@pytest.fixture(scope="module")
def panels():
    data = grunfeld.load_pandas().data
    period = np.arange(1, 41.0)[:, None]
    unit = np.arange(1, 6.0)
    return {
        "value": data.pivot(index="year", columns="firm", values="value"),
        "capital": data.pivot(index="year", columns="firm", values="capital"),
        "smooth": 1 + unit / 10 * period**-0.5,
        "noisy": 1
        + (unit - 3) / 10 * period**-0.5
        + 0.01 * unit * np.sin(unit * period) / period,
    }


@pytest.fixture
def small_integers():
    # small enough for every integer dtype, without equal units in a period
    rng = np.random.default_rng(0)
    return np.arange(1.0, 6.0) + rng.integers(0, 5, size=(20, 5)) * 10


@pytest.mark.parametrize(("name", "trim"), R_RESULTS)
def test_against_r(panels, name, trim):
    res = log_t_test(panels[name], trim=trim)
    assert_allclose(
        [getattr(res, field) for field in FIELDS], R_RESULTS[name, trim], rtol=1e-9
    )


def test_result(panels):
    res = log_t_test(panels["value"])
    assert isinstance(res, LogTResult)
    statistic, pvalue = res
    assert statistic == res.statistic
    assert pvalue == res.pvalue
    # 20 periods without the first 6
    assert res.nobs == 14
    assert all(is_python_float(getattr(res, field)) for field in FIELDS)


def test_scale_of_period_does_not_matter(panels):
    # the test only uses each unit relative to the average of its period
    x = panels["value"].to_numpy()
    scale = np.linspace(1, 50, x.shape[0])[:, None]
    assert_allclose(log_t_test(x * scale).statistic, log_t_test(x).statistic, rtol=1e-8)


def test_trim_rounding(panels):
    # 0.29 * 100 is slightly below 29 in floating point
    x = np.tile(panels["smooth"], (3, 1))[:100]
    assert log_t_test(x, trim=0.29).nobs == 71


def test_convergence_and_divergence():
    rng = np.random.default_rng(12345)
    period = np.arange(1, 101)[:, None]
    noise = 0.1 * rng.standard_normal((100, 50)) / (np.log(period + 1) * period**0.2)
    assert log_t_test(1 + noise).pvalue > 0.05
    # the units go to different values
    assert log_t_test(np.linspace(1, 2, 50) + noise).pvalue < 0.01


def _assert_log_t_equal(actual, expected):
    for field in FIELDS:
        assert_allclose(
            getattr(actual, field), getattr(expected, field), rtol=1e-12, err_msg=field
        )
    assert actual.nobs == expected.nobs


@pytest.mark.parametrize("dtype", ["int8", "uint8", np.intp, "float32", "float64"])
def test_dtypes(small_integers, dtype):
    res = log_t_test(small_integers.astype(dtype))
    _assert_log_t_equal(res, log_t_test(small_integers))


def test_nullable_dtypes(small_integers, nullable_dtype):
    x = pd.DataFrame(small_integers)
    _assert_log_t_equal(log_t_test(x.astype(nullable_dtype)), log_t_test(x))
    x.iloc[3, 1] = np.nan
    with pytest.raises(MissingDataError, match="finite"):
        log_t_test(x.astype(nullable_dtype))


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_not_finite(small_integers, value):
    small_integers[0, 0] = value
    with pytest.raises(MissingDataError, match="finite"):
        log_t_test(small_integers)


@pytest.mark.parametrize("trim", [0, 1, -0.1, 1.5, np.nan])
def test_trim_out_of_range(small_integers, trim):
    with pytest.raises(ValueError, match="between 0 and 1"):
        log_t_test(small_integers, trim=trim)


@pytest.mark.parametrize("trim", [0.01, 0.85])
def test_trim_leaves_too_many_or_too_few(small_integers, trim):
    with pytest.raises(ValueError, match="leaves out"):
        log_t_test(small_integers, trim=trim)


def test_invalid_panel(small_integers):
    with pytest.raises(ValueError, match="at least two units"):
        log_t_test(small_integers[:, :1])
    with pytest.raises(ValueError, match="must be positive"):
        log_t_test(-small_integers)
    small_integers[7] = 3
    with pytest.raises(ValueError, match="all units are equal"):
        log_t_test(small_integers)
