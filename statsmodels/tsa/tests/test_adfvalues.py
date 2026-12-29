import numpy as np
from numpy.testing import assert_allclose
import pytest

from statsmodels.tsa.adfvalues import mackinnoncrit, mackinnonp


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
