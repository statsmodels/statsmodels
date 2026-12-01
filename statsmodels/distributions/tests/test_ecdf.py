import warnings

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

    def test_ecdf_discrete(self):
        x = [3, 3, 1, 4]
        e = ECDFDiscrete(x)
        npt.assert_array_equal(e.x, [-np.inf, 1, 3, 4])
        npt.assert_array_equal(e.y, [0, 0.25, 0.75, 1])
        e1 = ECDFDiscrete([3.5, 3.5, 1.5, 1, 4])
        e2 = ECDFDiscrete([3.5, 1.5, 1, 4], freq_weights=[2, 1, 1, 1])
        npt.assert_array_equal(e1.x, e2.x)
        npt.assert_array_equal(e1.y, e2.y)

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


# --- Regressions: large finite weights and non-finite weight compatibility ---
_X3 = [0, 1, 2]
_EQUAL_EXPECTED = [1 / 3, 2 / 3, 1.0]


@pytest.mark.parametrize(
    "weights",
    [
        [2**62] * 3,
        np.array([2**62] * 3, dtype=np.int64),
    ],
    ids=["python-int", "np.int64"],
)
def test_ecdf_discrete_large_int_weights(weights):
    e = ECDFDiscrete(_X3, freq_weights=weights)
    npt.assert_allclose(e(_X3), _EQUAL_EXPECTED, rtol=1e-14)


@pytest.mark.parametrize(
    "weights",
    [
        [np.finfo(np.float64).max] * 3,
        np.array([np.finfo(np.float32).max] * 3, dtype=np.float32),
    ],
    ids=["float64-max", "float32-max"],
)
def test_ecdf_discrete_large_finite_float_weights(weights):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        e = ECDFDiscrete(_X3, freq_weights=weights)
    npt.assert_allclose(e(_X3), _EQUAL_EXPECTED, rtol=1e-14)


@pytest.mark.parametrize("dtype", [int, np.int32, np.int64, np.float32, np.float64])
def test_ecdf_discrete_large_weight_scale_invariance(dtype):
    small = np.array([1, 2, 3], dtype=dtype)
    large = small * np.array(2**28, dtype=dtype)
    w_before = large.copy()
    expected = [1 / 6, 1 / 2, 1.0]
    npt.assert_allclose(ECDFDiscrete(_X3, freq_weights=small)(_X3),
                        expected, rtol=1e-6)
    npt.assert_allclose(ECDFDiscrete(_X3, freq_weights=large)(_X3),
                        expected, rtol=1e-6)
    npt.assert_array_equal(large, w_before)


def test_ecdf_discrete_zero_weight_preserved():
    result = ECDFDiscrete(_X3, freq_weights=[0.0, 1.0, 2.0])(_X3)
    npt.assert_allclose(result, [0.0, 1 / 3, 1.0])


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 7, 11, 42, 11257, 11304])
def test_ecdf_discrete_endpoint_is_exactly_one(seed):
    # Scaling by max|w| rounds the weights, so the endpoint of an unweighted
    # ECDFDiscrete can exceed one; scaling by a power of two is exact.
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 20, 100)
    for weights in (None, rng.integers(0, 5, 100)):
        e = ECDFDiscrete(x, freq_weights=weights)
        assert e(np.inf) == 1.0
        assert e.y.max() <= 1.0


def test_ecdf_discrete_maintainer_counterexample():
    # Reported at https://github.com/statsmodels/statsmodels/pull/11304
    x = [15, 16, 2, 7, 12, 9, 13, 13, 13, 1]
    e = ECDFDiscrete(x)
    assert e(np.inf) == 1.0
    assert e.y.max() <= 1.0
    npt.assert_allclose(e([1, 2, 7, 9, 12, 13, 15, 16]),
                        [0.1, 0.2, 0.3, 0.4, 0.5, 0.8, 0.9, 1.0])


@pytest.mark.parametrize(
    "weights",
    [
        [2**62] * 3,
        np.array([2**62] * 3, dtype=np.int64),
        [np.finfo(np.float64).max] * 3,
        np.array([np.finfo(np.float32).max] * 3, dtype=np.float32),
    ],
    ids=["python-int", "np.int64", "float64-max", "float32-max"],
)
def test_ecdf_discrete_endpoint_large_weights(weights):
    e = ECDFDiscrete(_X3, freq_weights=weights)
    assert e(np.inf) == 1.0
    assert e.y.max() <= 1.0
    npt.assert_allclose(e(_X3), _EQUAL_EXPECTED, rtol=1e-14)


def test_ecdf_discrete_subnormal_weights():
    tiny = np.nextafter(0.0, 1.0)
    weights = np.array([tiny, tiny, 2 * tiny, 4 * tiny])
    e = ECDFDiscrete([0, 1, 2, 3], freq_weights=weights)
    assert e(np.inf) == 1.0
    assert e.y.max() <= 1.0
    npt.assert_allclose(e([0, 1, 2, 3]), [1 / 8, 1 / 4, 1 / 2, 1.0])


@pytest.mark.parametrize("seed", [0, 5, 17, 11304])
def test_ecdf_discrete_endpoint_float_weights(seed):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 6, 50)
    # Float dtype with binary-exact (integer-valued) weights: np.cumsum and
    # np.sum agree exactly, so the endpoint must be exactly one.
    weights = rng.integers(1, 20, 50).astype(float)
    e = ECDFDiscrete(x, freq_weights=weights)
    assert e(np.inf) == 1.0
    assert e.y.max() <= 1.0


def test_ecdf_discrete_endpoint_dyadic_float_weights():
    weights = np.array([0.5, 1.25, 2.0, 0.75, 4.0, 1.5])
    e = ECDFDiscrete(np.arange(6), freq_weights=weights)
    assert e(np.inf) == 1.0
    assert e.y.max() <= 1.0
    npt.assert_allclose(e(np.arange(6)), np.cumsum(weights) / weights.sum())


def test_ecdf_discrete_fractional_float_endpoint_regression():
    # Independent audit counterexample. With binary-power scaling alone the
    # endpoint was 1.0000000000000002 because np.cumsum and np.sum use
    # different summation orders. The final cumulative sum is the single
    # denominator, so the endpoint must be exactly one.
    from fractions import Fraction

    x = [3, 7, 0, 6, 4, 5, 1, 2]
    w = [0.9, 0.3, 0.3, 0.2, 0.2, 0.8, 0.3, 0.9]
    e = ECDFDiscrete(x, freq_weights=w)
    assert e(np.inf) == 1.0
    assert e.y.max() <= 1.0
    assert np.all(np.diff(e.y) >= 0)

    # Exact reference from the decimal literals. Intermediate probabilities
    # may differ by a few ulps from binary float inputs; the endpoint does not.
    order = np.argsort(np.asarray(x))
    total = sum(Fraction(str(value)) for value in w)
    running = Fraction(0)
    expected = []
    for idx in order:
        running += Fraction(str(w[idx]))
        expected.append(float(running / total))
    npt.assert_allclose(e.y[1:], expected, rtol=0, atol=2e-15)


def test_ecdf_discrete_power_of_two_scaling_is_exact():
    # Dividing by a power of two rounds no significand bits; dividing by
    # max|w| does. Against an exact Fraction reference this weight vector
    # stays within one ulp with power-of-two scaling and reaches five ulps
    # with max-abs scaling, so the test detects either scaling regression.
    from fractions import Fraction

    weights = [
        8.584401301312452, 7.163575221373315, 3.9187545315218375,
        2.85376762444461, 8.530670586887997, 0.7390812617270457,
        4.508949495502493, 0.9404558871756051, 7.572891284205915,
        8.955842962840585, 3.863892140623078, 6.215945701072631,
        8.067705085109946, 2.9808628264237895, 0.921936313137108,
        3.2903285465547105, 8.884480918846023, 2.4197883742095776,
        1.0914517807300843,
    ]
    running = Fraction(0)
    total = sum(Fraction(value) for value in weights)
    expected = []
    for value in weights:
        running += Fraction(value)
        expected.append(float(running / total))
    expected = np.asarray(expected)
    e = ECDFDiscrete(np.arange(len(weights)), freq_weights=weights)
    assert e(np.inf) == 1.0
    assert e.y.max() <= 1.0
    assert np.all(np.diff(e.y) >= 0)
    assert np.all(np.abs(e.y[1:] - expected) <= 2 * np.spacing(expected))


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 5, 7, 11, 17, 42, 11257, 11304])
def test_ecdf_discrete_endpoint_irregular_float_weights(seed):
    # Ordinary non-binary float weights: independent seeds exercise the
    # cumsum/sum ordering difference that caused the endpoint regression.
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 20, 100)
    weights = rng.uniform(0.1, 5.0, size=100)
    e = ECDFDiscrete(x, freq_weights=weights)
    assert e(np.inf) == 1.0
    assert e.y.max() <= 1.0
    assert np.all(np.diff(e.y) >= 0)
