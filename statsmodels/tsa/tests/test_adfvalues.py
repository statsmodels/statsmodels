from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.datasets import macrodata
from statsmodels.tsa.adfvalues import mackinnoncrit, mackinnonp
from statsmodels.tsa.stattools import coint

RESULTS_PATH = Path(__file__).parent / "results"


@pytest.mark.parametrize("regression", ["c", "n", "ct", "ctt"])
def test_mackinnonp_valid_regression(regression):
    # smoke test: must not raise, and returns a probability
    pvalue = mackinnonp(-2.5, regression=regression)
    assert 0 <= pvalue <= 1


def test_mackinnonp_invalid_regression_raises():
    with pytest.raises(ValueError, match="regression"):
        mackinnonp(-2.5, regression="not-a-regression")


@pytest.mark.parametrize("regression", ["c", "n", "ct", "ctt"])
def test_mackinnoncrit_valid_regression(regression):
    crit = mackinnoncrit(regression=regression)
    assert np.asarray(crit).shape == (3,)


# rows of Table 2 of MacKinnon (2010), Queen's Economics Department Working
# Paper No. 1227: N, column of the level (1%, 5%, 10%), coefficients
@pytest.mark.parametrize(
    "n_series, level, coefs",
    [
        (1, 0, (-3.43035, -6.5393, -16.786, -79.433)),
        (2, 0, (-3.89644, -10.9519, -22.527, 0)),
        (3, 1, (-3.74066, -8.5631, -10.852, 27.982)),
        (5, 1, (-4.41519, -14.0406, -12.575, 0)),
        (6, 2, (-4.42501, -13.1875, -5.104, 27.877)),
        (7, 2, (-4.69648, -15.7315, -6.922, 67.721)),
    ],
)
@pytest.mark.parametrize("nobs", [20, 100])
def test_mackinnoncrit_table2(n_series, level, coefs, nobs):
    crit = mackinnoncrit(N=n_series, regression="c", nobs=nobs)
    expected = sum(b / nobs**i for i, b in enumerate(coefs))
    # a change of the last digit of a coefficient is 2e-7 (relative) or more
    assert_allclose(crit[level], expected, rtol=1e-12)


def test_mackinnoncrit_invalid_regression_raises():
    with pytest.raises(ValueError, match="regression"):
        mackinnoncrit(regression="not-a-regression")


@pytest.mark.parametrize("n_series", range(1, 7))
@pytest.mark.parametrize("regression", ["n", "c", "ct", "ctt"])
def test_mackinnonp_1996(regression, n_series):
    # The tabulated distribution of MacKinnon (1996) in R package urca, see
    # results/generate_results_mackinnon.R. mackinnonp uses the older response
    # surfaces of MacKinnon (1994), an approximation of the same distribution.
    results = pd.read_csv(RESULTS_PATH / "results_mackinnon_pvalue.csv")
    results = results[
        (results["regression"] == regression) & (results["n_series"] == n_series)
    ]
    pvalue = np.array(
        [mackinnonp(stat, regression, n_series) for stat in results["stat"]]
    )
    expected = results["pvalue"].to_numpy()
    tail = expected < 0.15
    # atol: the two approximations agree to 3 decimals in the left tail and to 2
    # decimals elsewhere
    assert_allclose(pvalue[tail], expected[tail], rtol=0, atol=3e-4)
    assert_allclose(pvalue, expected, rtol=0, atol=6e-3)


@pytest.mark.parametrize("nobs", [np.inf, 200, 50])
@pytest.mark.parametrize("regression", ["n", "c", "ct", "ctt"])
def test_mackinnoncrit_1996(regression, nobs):
    # As above, for 1 to 12 series. atol: the response surfaces of MacKinnon
    # (2010) are from new simulations.
    results = pd.read_csv(RESULTS_PATH / "results_mackinnon_crit.csv")
    nobs_r = 0 if np.isinf(nobs) else nobs
    results = results[
        (results["regression"] == regression) & (results["nobs"] == nobs_r)
    ]
    crit = [mackinnoncrit(n, regression, nobs) for n in results["n_series"]]
    expected = results[["crit1", "crit5", "crit10"]].to_numpy()
    assert expected.shape == (1 if regression == "n" else 12, 3)
    assert_allclose(crit, expected, rtol=0, atol=2e-3)


@pytest.mark.parametrize(
    "n_series, trend, statistic, pvalue",
    [
        (2, "c", -3.06800838288, 0.0949519779124),
        (3, "c", -2.77620601357, 0.341694822642),
        (4, "ct", -2.57564555433, 0.798722988957),
        (5, "c", -3.16242700966, 0.499882798149),
        (6, "ctt", -4.61958477437, 0.204580609656),
    ],
)
def test_coint_pvalue_gretl(n_series, trend, statistic, pvalue):
    # results/generate_results_coint_pvalue.inp, MacKinnon (1996) p-values
    names = ["realcons", "realgdp", "realinv", "realgovt", "realdpi", "m1"]
    data = np.log(macrodata.load_pandas().data[names[:n_series]].to_numpy())
    res = coint(data[:, 0], data[:, 1:], trend=trend, maxlag=2, autolag=None)
    assert_allclose(res[0], statistic, rtol=1e-9)
    assert_allclose(res[1], pvalue, rtol=0, atol=4e-4)
