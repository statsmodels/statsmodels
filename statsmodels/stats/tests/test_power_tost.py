import math

import pytest
from scipy import stats

from statsmodels.stats.power_tost import ttost_power, ztost_power


def test_z_power():
    expected = stats.norm.cdf(2 - stats.norm.isf(.05)) - stats.norm.cdf(
        -2 + stats.norm.isf(.05)
    )
    assert ztost_power(-2, 2, 0, 1) == pytest.approx(expected)
    assert ztost_power(-1, 1, 0, 1) == 0
    assert ztost_power(-2, 3, 1, .5) == pytest.approx(
        stats.norm.cdf(4 - stats.norm.isf(.05))
        - stats.norm.cdf(-6 + stats.norm.isf(.05))
    )
    assert ztost_power(-2, 2, 2, .5) < ztost_power(-2, 2, 0, .5)


def test_t_power():
    assert 0 < ttost_power(-2, 2, 0, 1, 10) < 1
    assert ttost_power(-2, 2, 0, 1, 10000) == pytest.approx(
        ztost_power(-2, 2, 0, 1), abs=2e-4
    )
    assert ttost_power(-2, 2, 1, 1, 10) == pytest.approx(
        ttost_power(-2, 2, -1, 1, 10)
    )


@pytest.mark.parametrize("args", [(1, 0, 0, 1), (0, 1, 0, 0),
                                 (0, 1, math.inf, 1), (0, 1, 0, 1, .5)])
def test_invalid(args):
    with pytest.raises(ValueError):
        ztost_power(*args)
    with pytest.raises(ValueError):
        ttost_power(0, 1, 0, 1, -1)
