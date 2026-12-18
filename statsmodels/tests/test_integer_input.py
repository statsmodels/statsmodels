"""
Integer data give the same results as the same values stored as double

Products, powers and differences of small integer data, such as int8, wrap
around silently in the integer dtype. Public functions convert integer input
to floating point where it enters, so int8, uint8 and int16 data must give the
results of the same values stored as float64.

Each case draws its data from ``make``. The two runs of a case see identical
values, as float64 in the reference run and in the integer dtype under test
in the other.
"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.distributions.empirical_distribution import monotone_fn_inverter
from statsmodels.nonparametric.api import (
    KDEMultivariate,
    KDEMultivariateConditional,
    KernelCensoredReg,
    KernelReg,
)
from statsmodels.stats.descriptivestats import describe
from statsmodels.stats.diagnostic import breaks_cusumolsresid, linear_lm
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.statespace.tools import companion_matrix, diff, is_invertible

DTYPES = [np.int8, np.uint8, np.int16]
# Realistic magnitudes that fit the dtype; their squares and sums do not
RANGES = {np.int8: (-100, 100), np.uint8: (0, 200), np.int16: (-2000, 2000)}


class Maker:
    """Draw integer-valued data, stored as ``dtype``, in the range of ``kind``"""

    def __init__(self, dtype, kind):
        self.dtype = dtype
        self.low, self.high = RANGES[kind]
        self.rng = np.random.default_rng(20261218)

    def __call__(self, shape, const=False, positive=False):
        low = 1 if positive else self.low
        values = self.rng.integers(low, self.high, size=shape, endpoint=True)
        if const:
            values = np.column_stack([np.ones(values.shape[0], dtype=int), values])
        return values.astype(self.dtype)


def _linear_lm(make):
    lm, lm_pval, ftest = linear_lm(make(200), make((200, 2), const=True))
    return lm, lm_pval, ftest.fvalue


def _bw(x):
    # A bandwidth of the scale of the data, the same in both runs
    return np.std(np.asarray(x, dtype=float), axis=0)


def _kde_multivariate(make):
    data = make((60, 2))
    kde = KDEMultivariate(data, var_type="cc", bw="normal_reference")
    return kde.bw, kde.pdf(), kde.cdf(data[:5])


def _kde_conditional(make):
    endog, exog = make(60), make(60)
    kde = KDEMultivariateConditional(
        endog, exog, dep_type="c", indep_type="c", bw="normal_reference"
    )
    return kde.bw, kde.pdf(), kde.cdf()


def _kernel_reg(make):
    endog, exog = make(60), make((60, 1))
    mean, mfx = KernelReg(endog, exog, var_type="c", bw=_bw(exog)).fit(exog[:5])
    return mean, mfx


def _kernel_censored_reg(make):
    endog, exog = make(60, positive=True), make((60, 1))
    mod = KernelCensoredReg(endog, exog, var_type="c", reg_type="ll", bw=_bw(exog))
    return mod.fit()


def _monotone_fn_inverter(make):
    x = np.sort(make(50, positive=True))
    inverse = monotone_fn_inverter(np.sqrt, x)
    low, high = np.sqrt(float(x[0])), np.sqrt(float(x[-1]))
    return inverse(np.linspace(low, high, 20))


CASES = {
    "KDEMultivariate": _kde_multivariate,
    "KDEMultivariateConditional": _kde_conditional,
    "KernelCensoredReg": _kernel_censored_reg,
    "KernelReg": _kernel_reg,
    "monotone_fn_inverter": _monotone_fn_inverter,
    "breaks_cusumolsresid": lambda make: breaks_cusumolsresid(make(200))[:2],
    "describe": lambda make: describe(make((200, 2))).to_numpy(),
    "durbin_watson": lambda make: durbin_watson(make((200, 2))),
    "linear_lm": _linear_lm,
    "statespace.tools.diff": lambda make: diff(
        make(200), k_diff=1, k_seasonal_diff=1, seasonal_periods=4
    ),
}


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dt: np.dtype(dt).name)
@pytest.mark.parametrize("name", sorted(CASES))
def test_integer_input(name, dtype):
    func = CASES[name]
    expected = func(Maker(np.float64, dtype))
    actual = func(Maker(dtype, dtype))
    if not isinstance(expected, tuple):
        expected, actual = (expected,), (actual,)
    assert len(actual) == len(expected)
    for act, exp in zip(actual, expected, strict=True):
        assert_allclose(np.asarray(act, dtype=float), exp, rtol=1e-10)



@pytest.mark.parametrize("dtype", ["uint8", "UInt8", "Int8", "int16", "bool"])
@pytest.mark.parametrize("frame", [False, True], ids=["Series", "DataFrame"])
def test_statespace_diff_pandas(dtype, frame):
    # Series.diff wraps around for uint8, keeps nullable integer dtypes and
    # takes the xor of bool
    kind = {"uint8": np.uint8, "UInt8": np.uint8, "Int8": np.int8}.get(dtype, np.int16)
    values = Maker(np.float64, kind)(40)
    if dtype == "bool":
        values = values % 2
    data = pd.Series(values).astype(dtype)
    if frame:
        data = pd.DataFrame({"x": data, "y": np.arange(40, dtype=np.float32)})
    kwargs = {"k_diff": 1, "k_seasonal_diff": 1, "seasonal_periods": 4}
    expected = diff(np.asarray(data, dtype=float), **kwargs)
    actual = diff(data, **kwargs)
    assert isinstance(actual, type(data))
    assert_allclose(np.asarray(actual, dtype=float), expected, rtol=1e-12)
    if frame:
        assert actual["y"].dtype == np.float32


@pytest.mark.parametrize("dtype", [int, np.int8, np.uint8, np.int16])
def test_companion_matrix_integer_coefficients(dtype):
    # the coefficients are divided by the leading one, 2, and negated
    polynomial = np.array([2, 1, 3], dtype=dtype)
    expected = companion_matrix(polynomial.astype(float))
    assert_allclose(expected, [[-0.5, 1.0], [-1.5, 0.0]], rtol=1e-12)
    assert_allclose(companion_matrix(polynomial), expected, rtol=1e-12)
    assert_allclose(companion_matrix(polynomial.tolist()), expected, rtol=1e-12)
    # matrix coefficients, with a leading matrix that is not the identity,
    # with the identity given as 1, and stacked in a 3-dim array
    leading = 2 * np.eye(2, dtype=dtype)
    lag = np.array([[1, 2], [3, 4]], dtype=dtype)
    for coefficients in ([leading, lag], [1, lag], np.stack([leading, lag])):
        expected = companion_matrix([np.asarray(c, dtype=float) for c in coefficients])
        assert_allclose(companion_matrix(coefficients), expected, rtol=1e-12)


@pytest.mark.parametrize(
    "polynomial, invertible",
    # 2 - L - L**2 = (1 - L)(2 + L) has a unit root
    [(np.array([2, -1, -1]), False), (np.array([4, 1, 1], dtype=np.uint8), True)],
    ids=["unit-root", "uint8"],
)
def test_is_invertible_integer_coefficients(polynomial, invertible):
    assert is_invertible(polynomial.astype(float)) == invertible
    assert is_invertible(polynomial) == invertible

