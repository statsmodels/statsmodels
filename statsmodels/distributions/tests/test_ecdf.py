import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

from statsmodels.distributions import ECDFDiscrete, StepFunction, monotone_fn_inverter
from statsmodels.distributions.empirical_distribution import ECDF


class TestDistributions:

    def test_StepFunction(self):
        x = np.arange(20)
        y = np.arange(20)
        f = StepFunction(x, y)
        vals = f(np.array([[3.2, 4.5], [24, -3.1], [3.0, 4.0]]))
        npt.assert_almost_equal(vals, [[3, 4], [19, 0], [2, 3]])

    def test_StepFunctionBadShape(self):
        x = np.arange(20)
        y = np.arange(21)
        with pytest.raises(ValueError):
            StepFunction(x, y)
        x = np.zeros((2, 2))
        y = np.zeros((2, 2))
        with pytest.raises(ValueError):
            StepFunction(x, y)

    def test_StepFunctionValueSideRight(self):
        x = np.arange(20)
        y = np.arange(20)
        f = StepFunction(x, y, side="right")
        vals = f(np.array([[3.2, 4.5], [24, -3.1], [3.0, 4.0]]))
        npt.assert_almost_equal(vals, [[3, 4], [19, 0], [3, 4]])

    def test_StepFunctionRepeatedValues(self):
        x = [1, 1, 2, 2, 2, 3, 3, 3, 4, 5]
        y = [6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        f = StepFunction(x, y)
        npt.assert_almost_equal(f([1, 2, 3, 4, 5]), [0, 7, 10, 13, 14])
        f2 = StepFunction(x, y, side="right")
        npt.assert_almost_equal(f2([1, 2, 3, 4, 5]), [7, 10, 13, 14, 15])

    @pytest.mark.parametrize(
        "side, expected",
        [
            ("left", [3, 3, 3, 10, 10, 20, 20]),
            ("right", [3, 3, 10, 10, 20, 20, 20]),
        ],
    )
    def test_stepfunction_infinite_boundaries(self, side, expected):
        f = StepFunction([1, 2], [10, 20], ival=3, side=side)
        time = np.array([-np.inf, 0, 1, 1.5, 2, 3, np.inf])
        npt.assert_array_equal(f(time), expected)

    @pytest.mark.parametrize("side", ["left", "right"])
    def test_stepfunction_negative_infinity_scalar(self, side):
        f = StepFunction([1, 2], [10, 20], ival=3, side=side)
        assert f(-np.inf) == 3

    @pytest.mark.parametrize("side", ["left", "right"])
    def test_ecdf_negative_infinity(self, side):
        ecdf = ECDF([1, 2], side=side)
        assert ecdf(-np.inf) == 0

    def test_stepfunction_repeated_negative_infinity(self):
        x = [-np.inf] * 253 + [1, 2, 3]
        y = np.arange(len(x))
        f = StepFunction(x[::-1], y[::-1], ival=3)
        assert f(-np.inf) == 3

    @pytest.mark.parametrize("side", ["left", "right"])
    def test_stepfunction_unsorted_ties(self, side):
        # At a point, the value is the last y, in the order of the input, of
        # the tied largest x that is not above the point (side="right") or is
        # below it (side="left"). x includes repeated -inf.
        rng = np.random.default_rng(11257)
        nobs = 300
        x = rng.integers(0, 5, nobs).astype(float)
        x[::7] = -np.inf
        y = np.arange(nobs, dtype=float)
        ival = -1.0
        time = np.r_[-np.inf, np.arange(-1, 5.5, 0.5), np.inf]

        expected = []
        for t in time:
            reached = x <= t if side == "right" else x < t
            if reached.any():
                expected.append(y[reached & (x == x[reached].max())][-1])
            else:
                expected.append(ival)

        f = StepFunction(x, y, ival=ival, side=side)
        npt.assert_array_equal(f(time), expected)

    def test_monotone_fn_inverter(self):
        x = [6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

        def fn(x):
            return 1.0 / x

        y = fn(np.array(x))
        f = monotone_fn_inverter(fn, x)
        npt.assert_array_equal(f.y, x[::-1])
        npt.assert_array_equal(f.x, y[::-1])

    @pytest.mark.parametrize("vectorized", [True, False])
    @pytest.mark.parametrize("power", [3.0, -2.0])
    def test_monotone_fn_inverter_keywords(self, power, vectorized):
        # fn only accepts a scalar if vectorized is False: float() of an
        # array with more than one element raises.
        def fn_scalar(x, power):
            return float(x) ** power

        def fn_array(x, power):
            return x**power

        grid = np.linspace(1.0, 4.0, 13)
        fn = fn_array if vectorized else fn_scalar
        inverse = monotone_fn_inverter(fn, grid, vectorized=vectorized, power=power)
        values = grid**power
        # exact at the grid, whether fn is increasing or decreasing
        npt.assert_allclose(inverse(values), grid, rtol=1e-12)
        # linear interpolation between the grid points: in the middle of two
        # neighbouring values the inverse is the middle of the grid points
        mid = (values[1:] + values[:-1]) / 2
        npt.assert_allclose(inverse(mid), (grid[1:] + grid[:-1]) / 2, rtol=1e-12)
        # a coarse inverse of x**power is close to the true inverse
        probe = np.linspace(values.min(), values.max(), 7)
        npt.assert_allclose(inverse(probe), probe ** (1 / power), rtol=2e-2)

    @pytest.mark.parametrize("dtype", [np.int64, np.int8, np.uint8])
    def test_monotone_fn_inverter_integer_fn_deprecated(self, dtype):
        # fn indexes a table, which fails for the double grid
        table = np.array([0.0, 0.1, 0.4, 0.8, 1.0])
        grid = np.arange(5, dtype=dtype)
        expected = monotone_fn_inverter(lambda i: table[i.astype(int)], grid)
        with pytest.warns(FutureWarning, match="needs an integer grid"):
            inverse = monotone_fn_inverter(lambda i: table[i], grid)
        npt.assert_allclose(inverse(table), np.arange(5.0), rtol=1e-14)
        npt.assert_allclose(inverse([0.25, 0.9]), expected([0.25, 0.9]), rtol=1e-14)

    def test_monotone_fn_inverter_range_fn_deprecated(self):
        # range needs an int, the triangular numbers 0, 1, 3, 6, 10, 15
        with pytest.warns(FutureWarning, match="raise a TypeError"):
            inverse = monotone_fn_inverter(
                lambda k: sum(range(k + 1)), np.arange(6), vectorized=False
            )
        npt.assert_allclose(inverse([4.0, 10.0]), [2 + 1 / 3, 4.0], rtol=1e-14)

    def test_monotone_fn_inverter_float_grid_error(self):
        # a double grid is an error of fn, as before
        with pytest.raises(IndexError):
            monotone_fn_inverter(lambda i: np.arange(5)[i], np.arange(5.0))

    def test_ecdf_discrete(self):
        x = [3, 3, 1, 4]
        e = ECDFDiscrete(x)
        npt.assert_array_equal(e.x, [-np.inf, 1, 3, 4])
        npt.assert_array_equal(e.y, [0, 0.25, 0.75, 1])
        e1 = ECDFDiscrete([3.5, 3.5, 1.5, 1, 4])
        e2 = ECDFDiscrete([3.5, 1.5, 1, 4], freq_weights=[2, 1, 1, 1])
        npt.assert_array_equal(e1.x, e2.x)
        npt.assert_array_equal(e1.y, e2.y)

    @pytest.mark.parametrize("side", ["up", "", "middle", "leftright"])
    @pytest.mark.parametrize(
        "make",
        [
            lambda side: StepFunction([1, 2], [3, 4], side=side),
            lambda side: ECDF([1, 2], side=side),
            lambda side: ECDFDiscrete([1, 2], side=side),
        ],
        ids=["StepFunction", "ECDF", "ECDFDiscrete"],
    )
    def test_invalid_side(self, make, side):
        with pytest.raises(ValueError, match="side must be one of"):
            make(side)

    @pytest.mark.parametrize("side", [None, 1, b"left"])
    @pytest.mark.parametrize("make", [StepFunction, ECDF, ECDFDiscrete])
    def test_side_not_a_string(self, make, side):
        args = ([1, 2], [3, 4]) if make is StepFunction else ([1, 2],)
        with pytest.raises(TypeError, match="side must be a string"):
            make(*args, side=side)

    @pytest.mark.parametrize("side", ["Left", "RIGHT"])
    def test_side_case_is_ignored(self, side):
        points = [0.5, 1.0, 2.0, 3.0]
        result = StepFunction([1, 2], [10, 20], side=side)(points)
        # (a, b] intervals for "left" and [a, b) for "right"
        expected = {"Left": [0, 0, 10, 20], "RIGHT": [0, 10, 20, 20]}[side]
        npt.assert_array_equal(result, expected)

    @pytest.mark.parametrize("side", ["left", "right"])
    def test_ecdf_matches_count(self, side):
        # F(t) is the share of the observations with x <= t for the "right"
        # (right-continuous) ecdf and with x < t for the "left" one. The
        # data have many ties and the grid contains the data points.
        rng = np.random.default_rng(8765)
        x = rng.integers(0, 12, size=60) / 2
        grid = np.r_[-np.inf, np.arange(-1, 7.25, 0.25), np.inf]
        if side == "right":
            expected = (x[None, :] <= grid[:, None]).mean(axis=1)
        else:
            expected = (x[None, :] < grid[:, None]).mean(axis=1)
        ecdf = ECDF(x, side=side)
        # the weights are k / nobs, computed by linspace
        npt.assert_allclose(ecdf(grid), expected, rtol=1e-12)
        # a list or a Series of the data, a 2-d grid and a scalar
        npt.assert_allclose(ECDF(list(x), side=side)(grid), expected, rtol=1e-12)
        npt.assert_allclose(ECDF(pd.Series(x), side=side)(grid), expected, rtol=1e-12)
        npt.assert_allclose(
            ecdf(grid[1:-1].reshape(-1, 3)),
            expected[1:-1].reshape(-1, 3),
            rtol=1e-12,
        )
        npt.assert_allclose(ecdf(2.5), expected[grid == 2.5][0], rtol=1e-12)

    @pytest.mark.parametrize("side", ["left", "right"])
    def test_ecdf_discrete_weighted_matches_count(self, side):
        rng = np.random.default_rng(4321)
        support = np.array([3.5, -1.0, 0.0, 7.25, 2.0, 5.0])  # not sorted
        weights = rng.uniform(0.5, 4.0, size=support.shape[0])
        grid = np.r_[-np.inf, np.arange(-2, 9, 0.5), np.inf]
        # share of the weight on the support points <= t (or < t)
        if side == "right":
            reached = support[None, :] <= grid[:, None]
        else:
            reached = support[None, :] < grid[:, None]
        expected = (reached * weights).sum(axis=1) / weights.sum()
        ecdf = ECDFDiscrete(support, freq_weights=weights, side=side)
        npt.assert_allclose(ecdf(grid), expected, rtol=1e-12)

        # integer counts are the same as repeating the observations
        counts = rng.integers(1, 5, size=support.shape[0], dtype=np.intp)
        data = np.repeat(support, counts)
        e_counts = ECDFDiscrete(support, freq_weights=counts, side=side)
        e_data = ECDFDiscrete(data, side=side)
        npt.assert_allclose(e_counts(grid), e_data(grid), rtol=1e-12)
        if side == "right":
            direct = (data[None, :] <= grid[:, None]).mean(axis=1)
        else:
            direct = (data[None, :] < grid[:, None]).mean(axis=1)
        npt.assert_allclose(e_data(grid), direct, rtol=1e-12)

    def test_ecdf_data_modification(self):
        # GH9383
        rs = np.random.RandomState(78439891)
        now = pd.to_datetime("2024-01-01")
        weeks = 2
        testdata = pd.DataFrame(columns=["dates", "values", "othervalues"])
        testdata["dates"] = pd.date_range(start=now, periods=weeks * 7, freq="D")
        testdata["values"] = rs.randint(0, 100, size=(weeks * 7))
        testdata["othervalues"] = rs.randint(0, 100, size=(weeks * 7))
        orig_testadata = testdata.copy()

        ECDF(testdata["values"])
        pd.testing.assert_frame_equal(orig_testadata, testdata)


@pytest.mark.parametrize("convert", [list, pd.Series, np.asarray])
def test_step_function_array_like(convert):
    x = np.array([1.0, 2.0, 4.0])
    y = np.array([10.0, 20.0, 40.0])
    f = StepFunction(convert(x), convert(y))
    # left-continuous steps: the value of the last x strictly below t
    npt.assert_allclose(f([0.5, 1.5, 2.0, 3.0, 5.0]), [0, 10, 10, 20, 40])


@pytest.mark.parametrize(
    "x, y, name",
    [
        (np.arange(3.0)[:, None], np.arange(3.0)[:, None], "x"),
        (np.arange(3.0)[None, :], np.arange(3.0)[None, :], "x"),
        (np.zeros((2, 2)), np.zeros((2, 2)), "x"),
        (1.0, 2.0, "x"),
        (np.arange(3.0), np.arange(3.0)[:, None], "y"),
    ],
    ids=["column", "row", "2x2", "scalar", "y-column"],
)
def test_step_function_rejects_non_1d(x, y, name):
    with pytest.raises(ValueError, match=f"{name} must have"):
        StepFunction(x, y)


def test_step_function_keeps_complex_values():
    f = StepFunction([1.0, 2.0, 3.0], [1j, 2j, 3j])
    npt.assert_allclose(f([0.5, 2.5, 3.5]), [0, 2j, 3j])


def test_ecdf_rejects_2d():
    with pytest.raises(ValueError, match="x must have"):
        ECDF(np.ones((3, 2)))
