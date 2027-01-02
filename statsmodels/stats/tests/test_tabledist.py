"""
Test data from Lilliefors test for normality
An Analytic Approximation to the Distribution of Lilliefors's
Test Statistic for Normality
Author(s): Gerard E. Dallal and Leland WilkinsonSource: The American
Statistician, Vol. 40, No. 4 (Nov., 1986), pp. 294-296
"""
import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal
import pytest

from statsmodels.stats import tabledist
from statsmodels.stats._lilliefors import get_lilliefors_table
from statsmodels.stats.tabledist import TableDist


def _small_table(**kwargs):
    # upper tail probabilities, so the critical values decrease along rows
    alpha = [0.01, 0.05, 0.1]
    size = [10.0, 20.0, 30.0]
    crit = [[0.30, 0.26, 0.24], [0.22, 0.19, 0.17], [0.18, 0.16, 0.14]]
    return TableDist(alpha, size, crit, **kwargs)


def _small_asymptotic(n):
    return np.array([0.22, 0.19, 0.17]) * np.sqrt(20 / n)


def test_crit_outside_of_table():
    # The check for probabilities outside of alpha[0], ..., alpha[-1] used
    # "or" instead of "and", so it never applied: crit raised an
    # interpolation error and crit3 extrapolated, also in n.
    lf = _small_table(asymptotic=_small_asymptotic)
    for crit in (lf.crit, lf.crit3):
        assert np.isnan(crit(0.005, 20))
        assert np.isnan(crit(0.2, 20))
        # the ends of the table are inside
        assert_allclose(crit(0.01, 20), 0.22, rtol=1e-8)
        assert_allclose(crit(0.1, 20), 0.17, rtol=1e-8)
    # 0.075 is halfway between 0.05 and 0.1
    res = lf.crit(np.array([0.005, 0.01, 0.075, 0.1, 0.2]), 20)
    assert_allclose(res, [np.nan, 0.22, 0.18, 0.17, np.nan], rtol=1e-12)
    # crit3 does not use the asymptotic distribution, but includes the
    # smallest and largest size
    assert_allclose(lf.crit(0.05, 80), 0.095, rtol=1e-12)
    assert np.isnan(lf.crit3(0.05, 80))
    assert np.isnan(lf.crit3(0.05, 5))
    assert_allclose([lf.crit3(0.05, 10), lf.crit3(0.05, 30)], [0.26, 0.16],
                    rtol=1e-8)


def test_crit3_array():
    # crit3 passed a scalar n and an array of probabilities to Rbf, which
    # needs arguments with the same shape, so every array raised
    lf = _small_table()
    prob = np.array([[0.01, 0.05], [0.1, 0.075]])
    res = lf.crit3(prob, 20)
    assert res.shape == (2, 2)
    # exact at the table points, the same as the scalar path in between
    assert_allclose(res.ravel()[:3], [0.22, 0.19, 0.17], rtol=1e-8)
    expected = [[lf.crit3(p, 20) for p in row] for row in prob]
    assert_allclose(res, expected, rtol=1e-12)
    res = lf.crit3([0.05], 20)
    assert res.shape == (1,)
    assert_allclose(res, [0.19], rtol=1e-8)
    # nan outside of the table
    assert_allclose(lf.crit3([0.005, 0.05, 0.2], 20), [np.nan, 0.19, np.nan],
                    rtol=1e-8)
    assert np.isnan(lf.crit3([0.01, 0.05], 40)).all()


def test_tabledist():
    # for this test alpha is sf probability, i.e., right tail probability
    alpha = np.array([0.2, 0.15, 0.1, 0.05, 0.01, 0.001])[::-1]
    size = np.array([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                     16, 17, 18, 19, 20, 25, 30, 40, 100, 400, 900], float)

    # critical values, rows are by sample size, columns are by alpha
    crit_lf = np.array([[303, 321, 346, 376, 413, 433],
                        [289, 303, 319, 343, 397, 439],
                        [269, 281, 297, 323, 371, 424],
                        [252, 264, 280, 304, 351, 402],
                        [239, 250, 265, 288, 333, 384],
                        [227, 238, 252, 274, 317, 365],
                        [217, 228, 241, 262, 304, 352],
                        [208, 218, 231, 251, 291, 338],
                        [200, 210, 222, 242, 281, 325],
                        [193, 202, 215, 234, 271, 314],
                        [187, 196, 208, 226, 262, 305],
                        [181, 190, 201, 219, 254, 296],
                        [176, 184, 195, 213, 247, 287],
                        [171, 179, 190, 207, 240, 279],
                        [167, 175, 185, 202, 234, 273],
                        [163, 170, 181, 197, 228, 266],
                        [159, 166, 176, 192, 223, 260],
                        [143, 150, 159, 173, 201, 236],
                        [131, 138, 146, 159, 185, 217],
                        [115, 120, 128, 139, 162, 189],
                        [74, 77, 82, 89, 104, 122],
                        [37, 39, 41, 45, 52, 61],
                        [25, 26, 28, 30, 35, 42]])[:, ::-1] / 1000.

    lf = TableDist(alpha, size, crit_lf)

    assert_almost_equal(lf.prob(0.166, 20), 0.15)
    assert_almost_equal(lf.crit(0.15, 20), 0.166)
    assert_almost_equal(lf.crit3(0.15, 20), 0.166)

    assert .159 <= lf.crit(0.17, 20) <= .166
    assert .159 <= lf.crit3(0.17, 20) <= .166

    assert .159 <= lf.crit(0.19, 20) <= .166
    assert .159 <= lf.crit3(0.19, 20) <= .166

    assert .159 <= lf.crit(0.199, 20) <= .166
    assert .159 <= lf.crit3(0.199, 20) <= .166

    # testing
    vals = [lf.prob(c, size[i]) for i in range(len(size)) for c in crit_lf[i]]
    vals = np.array(vals).reshape(-1, lf.n_alpha)
    delta = np.abs(vals) - lf.alpha
    assert_allclose(delta, np.zeros_like(delta))

    # 1.6653345369377348e-16
    vals = [lf.crit(c, size[i]) for i in range(len(size)) for c in lf.alpha]
    vals = np.array(vals).reshape(-1, lf.n_alpha)
    delta = np.abs(vals - crit_lf)
    assert_allclose(delta, np.zeros_like(delta))

    # Rbf interpolates, so crit3 is exact at the table points up to the
    # accuracy of the dense linear solve in Rbf (about 3e-12 here)
    vals = [lf.crit3(c, size[i]) for i in range(len(size)) for c in lf.alpha]
    vals = np.array(vals).reshape(-1, lf.n_alpha)
    assert_allclose(vals, crit_lf, rtol=1e-8)
    # 4.0615705243496336e-12)
    vals = [lf.crit3(c, size[i]) for i in range(len(size))
            for c in lf.alpha[:-1] * 1.1]
    vals = np.array(vals).reshape(-1, lf.n_alpha - 1)
    assert (vals < crit_lf[:, :-1]).all()

    vals = [lf.crit3(c, size[i]) for i in range(len(size)) for c in
            lf.alpha[:-1] * 1.1]
    vals = np.array(vals).reshape(-1, lf.n_alpha - 1)
    assert (vals > crit_lf[:, 1:]).all()

    vals = [lf.prob(c * 0.9, size[i]) for i in range(len(size))
            for c in crit_lf[i, :-1]]
    vals = np.array(vals).reshape(-1, lf.n_alpha - 1)
    assert (vals > lf.alpha[:-1]).all()

    vals = [lf.prob(c * 1.1, size[i]) for i in range(len(size)) for c in
            crit_lf[i, 1:]]
    vals = np.array(vals).reshape(-1, lf.n_alpha - 1)
    assert (vals < lf.alpha[1:]).all()

    # start at size_idx=2 because of non-monotonicity of lf_crit
    vals = [lf.prob(c, size[i] * 0.9) for i in range(2, len(size))
            for c in crit_lf[i, :-1]]
    vals = np.array(vals).reshape(-1, lf.n_alpha - 1)
    assert (vals > lf.alpha[:-1]).all()


# Dallal and Wilkinson (1986), Table 1, rows n = 4, ..., 10, in upper tail
# probabilities (sf). The columns are alpha = 0.001, 0.01, 0.05, 0.1, 0.15,
# 0.2, so the critical values decrease along each row.
DW_ALPHA = np.array([0.001, 0.01, 0.05, 0.1, 0.15, 0.2])
DW_SIZE = np.arange(4.0, 11.0)
DW_CRIT = np.array([[303, 321, 346, 376, 413, 433],
                    [289, 303, 319, 343, 397, 439],
                    [269, 281, 297, 323, 371, 424],
                    [252, 264, 280, 304, 351, 402],
                    [239, 250, 265, 288, 333, 384],
                    [227, 238, 252, 274, 317, 365],
                    [217, 228, 241, 262, 304, 352]])[:, ::-1] / 1000.


def _dw_table(tail="sf", **kwargs):
    if tail == "sf":
        return TableDist(DW_ALPHA, DW_SIZE, DW_CRIT, **kwargs)
    # the same table in lower tail probabilities (cdf), where the critical
    # values increase along each row
    return TableDist(1 - DW_ALPHA[::-1], DW_SIZE, DW_CRIT[:, ::-1], **kwargs)


def _asymptotic(n):
    # Shrinks with 1 / sqrt(n) as the Lilliefors statistic does, and differs
    # from the last row of the table (n = 10) at n = 10
    return DW_CRIT[-1] * np.sqrt(9.0 / n)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"alpha": DW_ALPHA[None, :]}, "alpha is not 1d"),
        ({"alpha": DW_ALPHA[::-1]}, "alpha is not sorted"),
        ({"size": DW_SIZE[None, :]}, "size is not 1d"),
        ({"size": np.r_[DW_SIZE[:-1], 9.0]}, "size is not sorted"),
        ({"crit_table": DW_CRIT[:, 1:]}, "crit_table must have shape"),
        (
            {"asymptotic": lambda n: _asymptotic(n)[1:]},
            "asymptotic does not return len",
        ),
        ({"min_nobs": 11}, r"min_nobs > max\(size\)"),
        ({"max_nobs": 11}, r"max_nobs > max\(size\)"),
    ],
    ids=[
        "alpha-2d",
        "alpha-decreasing",
        "size-2d",
        "size-repeated",
        "crit-table-shape",
        "asymptotic-length",
        "min-nobs",
        "max-nobs",
    ],
)
def test_tabledist_invalid_input(kwargs, match):
    args = {"alpha": DW_ALPHA, "size": DW_SIZE, "crit_table": DW_CRIT}
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        TableDist(**args)


def test_tabledist_asymptotic_raises():
    def asymptotic(n):
        raise OverflowError(f"cannot evaluate at n = {n}")

    # the error type is kept and the message shows the original message for
    # the check at max(size) + 1
    with pytest.raises(OverflowError, match="cannot evaluate at n = 11"):
        TableDist(DW_ALPHA, DW_SIZE, DW_CRIT, asymptotic=asymptotic)


def test_tabledist_error_messages():
    # an exception without arguments raised IndexError (exc.args[0]) while
    # the message was built
    def asymptotic(n):
        raise RuntimeError

    match = r"Calling asymptotic\(max\(size\) \+ 1\) failed"
    with pytest.raises(RuntimeError, match=match):
        TableDist(DW_ALPHA, DW_SIZE, DW_CRIT, asymptotic=asymptotic)
    # missing space and misspelling
    match = r"crit_table must have shape \(len\(size\), len\(alpha\)\)"
    with pytest.raises(ValueError, match=match):
        TableDist(DW_ALPHA, DW_SIZE, DW_CRIT[:, 1:])
    with pytest.raises(ValueError, match="no asymptotic distribution is"):
        TableDist(DW_ALPHA, DW_SIZE, DW_CRIT).crit(0.05, 11)


@pytest.mark.parametrize("tail", ["sf", "cdf"])
def test_tabledist_table_points(tail):
    lf = _dw_table(tail)
    alpha = DW_ALPHA if tail == "sf" else 1 - DW_ALPHA[::-1]
    crit = DW_CRIT if tail == "sf" else DW_CRIT[:, ::-1]
    for i, n in enumerate(DW_SIZE):
        assert_allclose([lf.prob(c, n) for c in crit[i]], alpha, rtol=1e-13)
        assert_allclose(lf.crit(alpha, n), crit[i], rtol=1e-13)


@pytest.mark.parametrize("tail", ["sf", "cdf"])
def test_tabledist_prob_array(tail):
    lf = _dw_table(tail)
    # Row n = 5: critical values 0.439, 0.397, 0.343, 0.319, 0.303, 0.289 for
    # sf = 0.001, 0.01, 0.05, 0.1, 0.15, 0.2. 0.331 is halfway between 0.343
    # and 0.319, 0.37 halfway between 0.397 and 0.343. Values outside of the
    # row get the probability of the closest end of the row.
    x = np.array([[0.1, 0.289, 0.331], [0.37, 0.439, 0.5]])
    sf = np.array([[0.2, 0.2, 0.075], [0.03, 0.001, 0.001]])
    expected = sf if tail == "sf" else 1 - sf
    res = lf.prob(x, 5)
    assert res.shape == x.shape
    assert_allclose(res, expected, rtol=1e-12)
    # the scalar path agrees element by element
    assert_allclose(res, [[lf.prob(v, 5) for v in row] for row in x], rtol=1e-14)


@pytest.mark.parametrize("form", [list, tuple])
def test_tabledist_prob_sequence(form):
    # x is array_like, but lists and tuples raised AttributeError (no shape)
    lf = _dw_table()
    x = form([0.1, 0.289, 0.331, 0.37, 0.439, 0.5])
    res = lf.prob(x, 5)
    assert isinstance(res, np.ndarray)
    assert_allclose(res, [0.2, 0.2, 0.075, 0.03, 0.001, 0.001], rtol=1e-12)


@pytest.mark.parametrize("shape", [(1,), (1, 1)])
def test_tabledist_prob_one_element(shape):
    # A one-element x gave an array inside of the tabulated range and a float
    # outside. It now gives an array with the shape of x, and a scalar x a
    # float. See test_tabledist_prob_array for the values in row n = 5.
    lf = _dw_table()
    for x, sf in [(0.331, 0.075), (0.1, 0.2), (0.5, 0.001)]:
        res = lf.prob(np.full(shape, x), 5)
        assert isinstance(res, np.ndarray)
        assert res.shape == shape
        assert_allclose(res, np.full(shape, sf), rtol=1e-12)
        res = lf.prob(np.full(shape, x).tolist(), 5)
        assert isinstance(res, np.ndarray)
        assert res.shape == shape
        for scalar in [x, np.float64(x), np.array(x)]:
            res = lf.prob(scalar, 5)
            assert isinstance(res, float)
            assert_allclose(res, sf, rtol=1e-12)


def test_tabledist_cdf_equals_one_minus_sf():
    sf = _dw_table("sf")
    cdf = _dw_table("cdf")
    # between rows n = 6 and n = 7
    x = np.linspace(0.27, 0.40, 14)
    assert_allclose(cdf.prob(x, 6.5), 1 - sf.prob(x, 6.5), rtol=1e-12)
    prob = np.linspace(0.001, 0.2, 21)
    assert_allclose(cdf.crit(1 - prob, 6.5), sf.crit(prob, 6.5), rtol=1e-12)


def test_tabledist_linear_interpolation():
    lf = _dw_table()
    # halfway between alpha = 0.05 and 0.1 in row n = 5 (0.343 and 0.319)
    assert_allclose(lf.crit(0.075, 5), 0.331, rtol=1e-12)
    assert_allclose(lf.crit([0.001, 0.075, 0.2], 5), [0.439, 0.331, 0.289],
                    rtol=1e-12)
    # a quarter of the way from n = 5 to n = 6 at alpha = 0.05 (0.343, 0.323)
    assert_allclose(lf.crit(0.05, 5.25), 0.338, rtol=1e-12)
    assert_allclose(lf.prob(0.338, 5.25), 0.05, rtol=1e-12)


def test_tabledist_asymptotic():
    lf = _dw_table(asymptotic=_asymptotic)
    # max(size) uses the table, larger sizes the asymptotic critical values
    assert_allclose(lf.crit(DW_ALPHA, 10), DW_CRIT[-1], rtol=1e-13)
    assert_allclose([lf.prob(c, 10) for c in DW_CRIT[-1]], DW_ALPHA,
                    rtol=1e-13)
    for n in [10.5, 40, 1000]:
        cv = _asymptotic(n)
        assert_allclose(lf.crit(DW_ALPHA, n), cv, rtol=1e-13)
        assert_allclose([lf.prob(c, n) for c in cv], DW_ALPHA, rtol=1e-13)
    # sizes within the table do not use the asymptotic critical values
    assert_allclose(lf.crit(DW_ALPHA, 7), DW_CRIT[3], rtol=1e-13)


def test_tabledist_blend_asymptotic():
    # From min_nobs to max_nobs the critical values are a linear blend of
    # those in the table and the asymptotic ones. The blend multiplied a list
    # by a float and raised TypeError.
    lf = _dw_table(asymptotic=_asymptotic, min_nobs=6, max_nobs=9)
    rows = {
        6.5: (DW_CRIT[2] + DW_CRIT[3]) / 2,
        7: DW_CRIT[3],
        8.25: 0.75 * DW_CRIT[4] + 0.25 * DW_CRIT[5],
    }
    for n, row in rows.items():
        w = (n - 6) / (9 - 6)
        expected = w * _asymptotic(n) + (1 - w) * row
        assert_allclose(lf.crit(DW_ALPHA, n), expected, rtol=1e-12)
        assert_allclose([lf.prob(c, n) for c in expected], DW_ALPHA,
                        rtol=1e-12)
        assert_allclose(lf.prob(expected, n), DW_ALPHA, rtol=1e-12)
    # only the table up to min_nobs, only the asymptotic values from max_nobs
    assert_allclose(lf.crit(DW_ALPHA, 6), DW_CRIT[2], rtol=1e-13)
    for n in [9, 9.5, 10]:
        assert_allclose(lf.crit(DW_ALPHA, n), _asymptotic(n), rtol=1e-13)
    # with min_nobs == max_nobs the weight was 0 / 0 (ZeroDivisionError)
    lf = _dw_table(asymptotic=_asymptotic, min_nobs=7, max_nobs=7)
    assert_allclose(lf.crit(DW_ALPHA, 7), DW_CRIT[3], rtol=1e-13)
    assert_allclose(lf.crit(DW_ALPHA, 7.5), _asymptotic(7.5), rtol=1e-13)
    # min_nobs without an asymptotic distribution (TypeError: None called)
    lf = _dw_table(min_nobs=7)
    assert_allclose(lf.crit(DW_ALPHA, 7), DW_CRIT[3], rtol=1e-13)
    with pytest.raises(ValueError, match="n is above min_nobs"):
        lf.crit(0.05, 8)


def test_tabledist_max_nobs_only():
    # min_nobs defaults to max_nobs, so that the critical values switch from
    # the table to the asymptotic ones above max_nobs. The default was
    # max(size), so that max_nobs alone had no effect.
    lf = _dw_table(asymptotic=_asymptotic, max_nobs=7)
    assert (lf.min_nobs, lf.max_nobs) == (7, 7)
    rows = {5: DW_CRIT[1], 6.5: (DW_CRIT[2] + DW_CRIT[3]) / 2, 7: DW_CRIT[3]}
    for n, row in rows.items():
        assert_allclose(lf.crit(DW_ALPHA, n), row, rtol=1e-13)
    for n in [7.5, 8, 10, 40]:
        cv = _asymptotic(n)
        assert_allclose(lf.crit(DW_ALPHA, n), cv, rtol=1e-13)
        assert_allclose([lf.prob(c, n) for c in cv], DW_ALPHA, rtol=1e-13)


def test_tabledist_max_nobs_without_asymptotic_deprecated():
    # without an asymptotic distribution the table was used up to max(size)
    lf = _dw_table(max_nobs=7)
    assert_allclose(lf.crit(DW_ALPHA, 7), DW_CRIT[3], rtol=1e-13)
    expected = _dw_table().crit(DW_ALPHA, 8)
    with pytest.warns(FutureWarning, match="n above max_nobs"):
        assert_allclose(lf.crit(DW_ALPHA, 8), expected, rtol=1e-13)
    with pytest.warns(FutureWarning, match="n above max_nobs"):
        assert_allclose(lf.prob(expected, 8), DW_ALPHA, rtol=1e-13)
    with pytest.raises(ValueError, match=r"n is above max\(size\)"):
        lf.crit(0.05, 11)
    # min_nobs without an asymptotic distribution never ran above min_nobs
    lf = _dw_table(min_nobs=7, max_nobs=9)
    with pytest.raises(ValueError, match="n is above min_nobs"):
        lf.crit(0.05, 8)


@pytest.mark.parametrize("min_nobs, max_nobs", [(8, 7), (10, 4)])
def test_tabledist_min_nobs_above_max_nobs(min_nobs, max_nobs):
    # only the table up to min_nobs is meaningful, the weight of the
    # asymptotic critical values was negative above it
    match = rf"min_nobs \({min_nobs}\) > max_nobs \({max_nobs}\)"
    with pytest.warns(FutureWarning, match=match):
        lf = _dw_table(
            asymptotic=_asymptotic, min_nobs=min_nobs, max_nobs=max_nobs
        )
    for n in [5, min_nobs]:
        expected = _dw_table().crit(DW_ALPHA, n)
        assert_allclose(lf.crit(DW_ALPHA, n), expected, rtol=1e-13)
    assert_allclose(lf.crit(DW_ALPHA, 11), _asymptotic(11), rtol=1e-13)
    if min_nobs < 10:
        with pytest.raises(ValueError, match="there are no critical values"):
            lf.crit(0.05, min_nobs + 1)


def test_tabledist_above_table_without_asymptotic():
    lf = _dw_table()
    with pytest.raises(ValueError, match=r"n is above max\(size\)"):
        lf.crit(0.05, 11)
    with pytest.raises(ValueError, match=r"n is above max\(size\)"):
        lf.prob(0.3, 10.5)


def test_lilliefors_table_dallal_wilkinson():
    # The Lilliefors table comes from a simulation with 10,000,000
    # replications. Dallal and Wilkinson (1986, Table 1) publish the same
    # quantiles rounded to 3 decimals, for alpha = 0.1, 0.05 and 0.01 below.
    # n = 900 is not a size of the simulated table (800 and 1600 are), so it
    # checks the interpolation in n. atol: the published values are rounded
    # to 3 decimals and come from an approximation themselves.
    published = {
        10: [0.241, 0.262, 0.304],
        20: [0.176, 0.192, 0.223],
        40: [0.128, 0.139, 0.162],
        100: [0.082, 0.089, 0.104],
        400: [0.041, 0.045, 0.052],
        900: [0.028, 0.030, 0.035],
    }
    lf = get_lilliefors_table("norm")
    for n, crit in published.items():
        assert_allclose(lf.crit([0.1, 0.05, 0.01], n), crit, atol=1e-3)


@pytest.mark.parametrize(
    "dist, nobs, crit",
    [
        ("norm", 35, [0.135573, 0.147561, 0.171949]),
        ("norm", 150, [0.067060, 0.073047, 0.085073]),
        ("norm", 300, [0.047676, 0.051926, 0.060360]),
        ("norm", 600, [0.033824, 0.036808, 0.042912]),
        ("exp", 35, [0.163013, 0.179324, 0.212184]),
        ("exp", 150, [0.080071, 0.088139, 0.104470]),
        ("exp", 300, [0.056909, 0.062603, 0.074213]),
        ("exp", 600, [0.040305, 0.044339, 0.052513]),
    ],
)
def test_lilliefors_table_between_sizes(dist, nobs, crit):
    # Critical values for alpha = 0.1, 0.05 and 0.01 at sizes that are not in
    # the table, from 300,000 (nobs=600) to 1,500,000 (nobs=35) simulated
    # samples. Linear interpolation in nobs was up to 4% too large, which gave
    # a p-value of about 0.07 at the 5% critical value.
    alpha = [0.1, 0.05, 0.01]
    lf = get_lilliefors_table(dist)
    assert_allclose(lf.crit(alpha, nobs), crit, rtol=4e-3)
    assert_allclose(lf.prob(crit, nobs), alpha, rtol=0.03)


@pytest.mark.parametrize("dist", ["norm", "exp"])
def test_lilliefors_table_monotone(dist):
    # Both tables decrease in alpha (upper tail probabilities) and, from n = 5
    # on, in n. The interpolation keeps this between the table points, and
    # prob inverts crit.
    lf = get_lilliefors_table(dist)
    alpha = np.linspace(lf.alpha[0], lf.alpha[-1], 101)
    for n in [5, 7.5, 33, 1000, 2000]:
        crit = lf.crit(alpha, n)
        assert np.all(np.diff(crit) < 0)
        assert_allclose(lf.prob(crit, n), alpha, rtol=1e-10)
    nobs = np.linspace(5, lf.max_size, 101)
    for prob in lf.alpha:
        crit = np.array([lf.crit(prob, n) for n in nobs])
        assert np.all(np.diff(crit) < 0)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("tail", ["sf", "cdf"])
def test_tabledist_critv_bounds_deprecated(tail):
    # critv_bounds is no longer set in __init__, so that only its use warns
    lf = _dw_table(tail)
    match = r"critv_bounds is deprecated and will be removed in statsmodels 0\.18"
    with pytest.warns(FutureWarning, match=match):
        bounds = lf.critv_bounds
    # columns 0 and 1, swapped for the sf table whose rows decrease
    crit = DW_CRIT if tail == "sf" else DW_CRIT[:, ::-1]
    expected = crit[:, [1, 0]] if tail == "sf" else crit[:, [0, 1]]
    assert_allclose(bounds, expected, rtol=1e-15)


def test_no_interp2d():
    # GH#8909: scipy.interpolate.interp2d was removed in SciPy 1.14.0. Its only
    # usage was the unused TableDist.poly2d method, which raised
    # NotImplementedError when called. Ensure neither the removed dependency nor
    # the dead method is referenced anymore, while the surviving interpolation
    # methods still work.
    assert not hasattr(tabledist, "interp2d")
    assert "poly2d" not in vars(TableDist)

    alpha = np.array([0.2, 0.15, 0.1, 0.05, 0.01, 0.001])[::-1]
    size = np.array([4, 5, 6, 7, 8, 9, 10], float)
    crit = np.array([[303, 321, 346, 376, 413, 433],
                     [289, 303, 319, 343, 397, 439],
                     [269, 281, 297, 323, 371, 424],
                     [252, 264, 280, 304, 351, 402],
                     [239, 250, 265, 288, 333, 384],
                     [227, 238, 252, 274, 317, 365],
                     [217, 228, 241, 262, 304, 352]])[:, ::-1] / 1000.
    lf = TableDist(alpha, size, crit)
    assert_almost_equal(lf.crit(0.15, 5), lf.crit3(0.15, 5), decimal=3)
    assert 0 < lf.prob(0.30, 5) < 1


@pytest.mark.parametrize(
    "alpha, size, crit_table, match",
    [
        ([0.01, np.nan, 0.1], [10, 20], [[1, 2, 3], [1, 2, 3]], "alpha must be non-empty and finite"),
        ([0.01, 0.05, np.inf], [10, 20], [[1, 2, 3], [1, 2, 3]], "alpha must be non-empty and finite"),
        ([-np.inf, 0.05], [10, 20], [[1, 2], [1, 2]], "alpha must be non-empty and finite"),
        ([], [10], np.empty((1, 0)), "alpha must be non-empty and finite"),
        ([0.05, 0.1], [10, np.nan, 30], [[1, 2], [1, 2], [1, 2]], "size must be non-empty and finite"),
        ([0.05, 0.1], [10, np.inf], [[1, 2], [1, 2]], "size must be non-empty and finite"),
        ([0.05], [], np.empty((0, 1)), "size must be non-empty and finite"),
    ],
)
def test_tabledist_rejects_nonfinite_or_empty_grid(alpha, size, crit_table, match):
    with pytest.raises(ValueError, match=match):
        TableDist(alpha, size, crit_table)


@pytest.mark.filterwarnings("error")
def test_tabledist_singleton_grid():
    td = TableDist([0.05], [1.0], [[1.0]])
    assert td.signcrit == 0.0
    assert_allclose(td.crit3(0.05, 1.0), 1.0)
    assert_allclose(td.crit3([0.01, 0.05, 0.1], 1.0), [np.nan, 1.0, np.nan])
    assert np.isnan(td.crit3(0.05, 2.0))
    assert_allclose(td.crit(0.05, 1.0), 1.0)
    assert_allclose(td.prob(1.0, 1.0), 0.05)
