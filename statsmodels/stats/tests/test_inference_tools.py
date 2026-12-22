import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import optimize

from statsmodels.stats._inference_tools import _mover_confint
from statsmodels.stats.rates import confint_poisson, confint_poisson_2indep


def test_mover_confint_invalid_contrast_raises():
    with pytest.raises(ValueError, match="contrast"):
        _mover_confint(1.0, 2.0, (0.5, 1.5), (1.5, 2.5), contrast="not-a-contrast")


def _mover_ratio_set(stat1, ci1, stat2, ci2):
    # Limits of the MOVER interval of the ratio from its definition: the set
    # of ratios t >= 0 for which the MOVER interval of stat1 - t * stat2
    # contains 0, located on a grid and refined by root finding. The upper
    # limit is inf if the set extends beyond the grid.
    low1, upp1 = ci1
    low2, upp2 = ci2

    def lower_diff(t):
        return stat1 - t * stat2 - np.hypot(stat1 - low1, t * (upp2 - stat2))

    def upper_diff(t):
        return stat1 - t * stat2 + np.hypot(upp1 - stat1, t * (stat2 - low2))

    grid = np.concatenate([[0], np.logspace(-6, 8, 2801)])
    inside = (lower_diff(grid) <= 0) & (upper_diff(grid) >= 0)
    idx = np.nonzero(inside)[0]
    if idx.size == 0:
        return np.nan, np.nan
    if idx[0] == 0:
        low = 0.0
    else:
        low = optimize.brentq(lower_diff, grid[idx[0] - 1], grid[idx[0]], xtol=1e-14)
    if idx[-1] == len(grid) - 1:
        upp = np.inf
    else:
        upp = optimize.brentq(upper_diff, grid[idx[-1]], grid[idx[-1] + 1], xtol=1e-14)
    return low, upp


# R 4.6.2, ratesci 1.1.1, the MOVER interval with Wilson (score) intervals
#   library(ratesci)
#   moverci(x1 = 5, n1 = 10, x2 = 0, n2 = 12, distrib = "poi",
#           contrast = "RR", type = "wilson", level = 0.95, cc = FALSE)
@pytest.mark.parametrize(
    "counts, alpha, expected",
    [
        ((5, 10, 0, 12), 0.05, (1.28022206521474, np.inf)),
        ((0, 10, 0, 12), 0.05, (0, np.inf)),
        ((1, 4, 0, 7), 0.05, (0.258460624284365, np.inf)),
        ((5, 10, 3, 12), 0.05, (0.4994148807898, 7.81026682544607)),
        ((0, 10, 3, 12), 0.05, (0, 2.04511082919842)),
        ((12, 20, 1, 15), 0.05, (1.40359188106033, 53.8624922642578)),
        ((5, 10, 0, 12), 0.1, (1.90332501254026, np.inf)),
        ((0, 10, 0, 12), 0.1, (0, np.inf)),
        ((1, 4, 0, 7), 0.1, (0.407247280393985, np.inf)),
        ((5, 10, 3, 12), 0.1, (0.617005391333595, 6.36381747772102)),
        ((0, 10, 3, 12), 0.1, (0, 1.35321798211612)),
        ((12, 20, 1, 15), 0.1, (1.81953455393229, 42.3214576232543)),
    ],
)
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_mover_ratio_ratesci(counts, alpha, expected):
    # The upper limit is infinite if the second count is zero. It was nan.
    ci = confint_poisson_2indep(
        *counts, method="mover", compare="ratio", alpha=alpha
    )
    assert_allclose(ci, expected, rtol=1e-10)


@pytest.mark.parametrize("method_mover", ["score", "jeff", "wald", "sqrt"])
@pytest.mark.parametrize("count1", [0, 1, 4])
@pytest.mark.parametrize("count2", [0, 1, 4])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_mover_ratio_boundary(method_mover, count1, count2):
    # The confidence set of the ratio contains 0 or is unbounded above if
    # the intervals of the rates reach 0, or do not contain the estimate
    # (jeff and sqrt for a zero count). The degenerate wald interval of a
    # zero count gives an empty set if the other interval excludes 0.
    exposure1, exposure2, alpha = 10, 12, 0.1
    ci = confint_poisson_2indep(
        count1,
        exposure1,
        count2,
        exposure2,
        method="mover",
        compare="ratio",
        alpha=alpha,
        method_mover=method_mover,
    )
    ci1 = confint_poisson(count1, exposure1, method=method_mover, alpha=alpha)
    ci2 = confint_poisson(count2, exposure2, method=method_mover, alpha=alpha)
    expected = _mover_ratio_set(count1 / exposure1, ci1, count2 / exposure2, ci2)
    assert_allclose(ci, expected, rtol=1e-8)


def test_mover_ratio_vectorized():
    count1 = np.array([5, 0, 12, 1])
    count2 = np.array([0, 0, 1, 3])
    low, upp = confint_poisson_2indep(count1, 10, count2, 12, method="mover")
    for i in range(4):
        expected = confint_poisson_2indep(count1[i], 10, count2[i], 12, method="mover")
        assert_allclose((low[i], upp[i]), expected, rtol=1e-14)
    assert_allclose(upp[:2], np.inf)


def test_mover_confint_contrasts():
    stat1, stat2 = 3.0, 5.0
    ci1, ci2 = (2.0, 4.0), (4.0, 6.0)

    low_diff, upp_diff = _mover_confint(stat1, stat2, ci1, ci2, contrast="diff")
    assert low_diff < stat1 - stat2 < upp_diff

    # the unused "sum" contrast was removed
    with pytest.raises(ValueError, match="contrast"):
        _mover_confint(stat1, stat2, ci1, ci2, contrast="sum")

    low_ratio, upp_ratio = _mover_confint(stat1, stat2, ci1, ci2, contrast="ratio")
    assert low_ratio < stat1 / stat2 < upp_ratio
