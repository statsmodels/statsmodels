"""
Test functions for models.robust.scale
"""
import itertools
from pathlib import Path

import numpy as np
from numpy.random import standard_normal
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest
from scipy import optimize, stats
from scipy.stats import norm as Gaussian

import statsmodels.api as sm
from statsmodels.robust import scale
import statsmodels.robust.norms as rnorms
from statsmodels.robust.scale import mad, scale_tau
from statsmodels.tools._testing import is_python_float

from .results.results_robust_r import results_r

cur_dir = Path(__file__).parent.resolve()

file_name = "hbk.csv"
file_path = Path(cur_dir).joinpath("results", file_name)
dta_hbk = pd.read_csv(file_path)


# Example from Section 5.5, Venables & Ripley (2002)

DECIMAL = 4
# TODO: Can replicate these tests using stackloss data and R if this
#  data is a problem


class TestChem:
    @classmethod
    def setup_class(cls):
        cls.chem = np.array(
            [
                2.20,
                2.20,
                2.4,
                2.4,
                2.5,
                2.7,
                2.8,
                2.9,
                3.03,
                3.03,
                3.10,
                3.37,
                3.4,
                3.4,
                3.4,
                3.5,
                3.6,
                3.7,
                3.7,
                3.7,
                3.7,
                3.77,
                5.28,
                28.95,
            ]
        )

    def test_mean(self):
        assert_almost_equal(np.mean(self.chem), 4.2804, DECIMAL)

    def test_median(self):
        assert_almost_equal(np.median(self.chem), 3.385, DECIMAL)

    def test_mad(self):
        assert_almost_equal(scale.mad(self.chem), 0.52632, DECIMAL)

    def test_iqr(self):
        assert_almost_equal(scale.iqr(self.chem), 0.68570, DECIMAL)

    def test_qn(self):
        # robustbase Qn(chem, constant = 1 / (sqrt(2) * qnorm(5/8)),
        #               finite.corr = FALSE), R 4.6.2
        assert_allclose(scale.qn_scale(self.chem), 0.73231767377507417, rtol=1e-13)

    def test_huber_scale(self):
        assert_almost_equal(scale.huber(self.chem)[0], 3.20549, DECIMAL)

    def test_huber_location(self):
        assert_almost_equal(scale.huber(self.chem)[1], 0.67365, DECIMAL)

    def test_huber_huberT(self):
        n = scale.norms.HuberT()
        n.t = 1.5
        h = scale.Huber(norm=n)
        assert_almost_equal(scale.huber(self.chem)[0], h(self.chem)[0], DECIMAL)
        assert_almost_equal(scale.huber(self.chem)[1], h(self.chem)[1], DECIMAL)

    def test_huber_Hampel(self):
        hh = scale.Huber(norm=scale.norms.Hampel())
        assert_almost_equal(hh(self.chem)[0], 3.17434, DECIMAL)
        assert_almost_equal(hh(self.chem)[1], 0.66782, DECIMAL)


class TestMad:
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(54321)
        cls.X = rs.standard_normal((40, 10))

    def test_mad(self):
        m = scale.mad(self.X)
        assert_equal(m.shape, (10,))

    def test_mad_empty(self):
        empty = np.empty(0)
        assert np.isnan(scale.mad(empty))
        empty = np.empty((10, 100, 0))
        assert_equal(scale.mad(empty, axis=1), np.empty((10, 0)))
        empty = np.empty((100, 100, 0, 0))
        assert_equal(scale.mad(empty, axis=-1), np.empty((100, 100, 0)))

    def test_mad_center(self):
        n = scale.mad(self.X, center=0)
        assert_equal(n.shape, (10,))
        with pytest.raises(TypeError):
            scale.mad(self.X, center=None)
        assert_almost_equal(
            scale.mad(self.X, center=1),
            np.median(np.abs(self.X - 1), axis=0) / Gaussian.ppf(3 / 4.0),
            DECIMAL,
        )


class TestMadAxes:
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(54321)
        cls.X = rs.standard_normal((40, 10, 30))

    def test_axis0(self):
        m = scale.mad(self.X, axis=0)
        assert_equal(m.shape, (10, 30))

    def test_axis1(self):
        m = scale.mad(self.X, axis=1)
        assert_equal(m.shape, (40, 30))

    def test_axis2(self):
        m = scale.mad(self.X, axis=2)
        assert_equal(m.shape, (40, 10))

    def test_axisneg1(self):
        m = scale.mad(self.X, axis=-1)
        assert_equal(m.shape, (40, 10))


class TestIqr:
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(54321)
        cls.X = rs.standard_normal((40, 10))

    def test_iqr(self):
        m = scale.iqr(self.X)
        assert_equal(m.shape, (10,))

    def test_iqr_empty(self):
        empty = np.empty(0)
        assert np.isnan(scale.iqr(empty))
        empty = np.empty((10, 100, 0))
        assert_equal(scale.iqr(empty, axis=1), np.empty((10, 0)))
        empty = np.empty((100, 100, 0, 0))
        assert_equal(scale.iqr(empty, axis=-1), np.empty((100, 100, 0)))
        empty = np.empty(shape=())
        with pytest.raises(ValueError):
            scale.iqr(empty)


class TestIqrAxes:
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(54321)
        cls.X = rs.standard_normal((40, 10, 30))

    def test_axis0(self):
        m = scale.iqr(self.X, axis=0)
        assert_equal(m.shape, (10, 30))

    def test_axis1(self):
        m = scale.iqr(self.X, axis=1)
        assert_equal(m.shape, (40, 30))

    def test_axis2(self):
        m = scale.iqr(self.X, axis=2)
        assert_equal(m.shape, (40, 10))

    def test_axisneg1(self):
        m = scale.iqr(self.X, axis=-1)
        assert_equal(m.shape, (40, 10))

    @pytest.mark.parametrize(
        "values, axis, expected",
        [
            # A singleton non-reduced dimension must be preserved.
            # Columns [0, 2, 4] and [1, 3, 5] have Q1 [1, 2], Q3 [3, 4].
            (np.arange(6.0).reshape(3, 1, 2), 0, [[2.0, 2.0]]),
            (np.arange(6.0).reshape(3, 1, 2), -3, [[2.0, 2.0]]),
            # Row [0, 2, 4] has Q1 [1, 2], Q3 [3, 4].
            (np.arange(6.0).reshape(1, 3, 2), 1, [[2.0, 2.0]]),
            (np.arange(6.0).reshape(1, 3, 2), -2, [[2.0, 2.0]]),
            # Rows [0, 1, 2] and [4, 5, 6] have Q1 [0.5, 4.5],
            # Q3 [1.5, 5.5].
            (np.array([[[0, 1, 2]], [[4, 5, 6]]]), -1, [[1.0], [1.0]]),
            (np.array([[[0, 1, 2]], [[4, 5, 6]]]), 2, [[1.0], [1.0]]),
            # Only the reduced singleton dimension is removed.
            # Each column of [0; 4; 8] has Q1 = Q3.
            (np.arange(3.0).reshape(1, 3), 0, [0.0, 0.0, 0.0]),
            (np.arange(3.0).reshape(1, 3), -2, [0.0, 0.0, 0.0]),
            # Columns [0, 4, 8] and [2, 8, 32] have Q1 [2, 5],
            # Q3 [6, 20].
            ([[0, 2], [4, 8], [8, 32]], 0, [4.0, 15.0]),
            ([[0, 2], [4, 8], [8, 32]], -2, [4.0, 15.0]),
            # Rows [0, 2], [4, 8], [8, 32] have Q1 [0.5, 5, 14],
            # Q3 [1.5, 7, 26].
            ([[0, 2], [4, 8], [8, 32]], 1, [1.0, 2.0, 12.0]),
            ([[0, 2], [4, 8], [8, 32]], -1, [1.0, 2.0, 12.0]),
            # Along axis 0, paired values differ by 12: Q3 - Q1 = 6.
            (np.arange(24.0).reshape(2, 3, 4), 0, np.full((3, 4), 6.0)),
            (np.arange(24.0).reshape(2, 3, 4), -3, np.full((3, 4), 6.0)),
            # Along axis 1, triplets differ by 4: Q3 - Q1 = 4.
            (np.arange(24.0).reshape(2, 3, 4), 1, np.full((2, 4), 4.0)),
            (np.arange(24.0).reshape(2, 3, 4), -2, np.full((2, 4), 4.0)),
            # Along axis 2, quartets differ by 1: Q3 - Q1 = 1.5.
            (np.arange(24.0).reshape(2, 3, 4), 2, np.full((2, 3), 1.5)),
            (np.arange(24.0).reshape(2, 3, 4), -1, np.full((2, 3), 1.5)),
            # All values 0 through 23: Q1 = 5.75 and Q3 = 17.25.
            (np.arange(24.0).reshape(2, 3, 4), None, 11.5),
        ],
    )
    def test_hand_calculated_axes(self, values, axis, expected):
        result = scale.iqr(values, c=1, axis=axis)
        assert_equal(np.shape(result), np.shape(expected))
        assert_allclose(result, expected, rtol=1e-14)

    @pytest.mark.parametrize(
        "axis, expected",
        [
            # a is arange(24).reshape(2, 3, 4)
            # (0, 1): the values j, j + 4, ..., j + 20 have Q1 = j + 5 and
            # Q3 = j + 15
            ((0, 1), np.full(4, 10.0)),
            ((-3, -2), np.full(4, 10.0)),
            ([0, 1], np.full(4, 10.0)),
            (np.array([0, 1]), np.full(4, 10.0)),
            # (1, 2): the values 12 i, ..., 12 i + 11 have Q1 = 12 i + 2.75
            # and Q3 = 12 i + 8.25
            ((1, 2), np.full(2, 5.5)),
            ((-1, 1), np.full(2, 5.5)),
            # (0, 2): the values 4 j + [0, 1, 2, 3, 12, 13, 14, 15] have
            # Q1 = 4 j + 1.75 and Q3 = 4 j + 13.25
            ((0, 2), np.full(3, 11.5)),
            # a tuple with one element is the same as the integer
            ((1,), np.full((2, 4), 4.0)),
            # numpy integers and 0-d integer arrays are integers
            (np.int64(1), np.full((2, 4), 4.0)),
            (np.array(-2), np.full((2, 4), 4.0)),
            # all axes
            ((0, 1, 2), 11.5),
            (None, 11.5),
        ],
    )
    def test_tuple_and_integer_like_axes(self, axis, expected):
        values = np.arange(24.0).reshape(2, 3, 4)
        result = scale.iqr(values, c=1, axis=axis)
        assert_equal(np.shape(result), np.shape(expected))
        assert_allclose(result, expected, rtol=1e-14)

    @pytest.mark.parametrize("axis", [False, True, np.True_])
    def test_bool_axis_deprecated(self, axis):
        values = np.arange(24.0).reshape(2, 3, 4)
        with pytest.warns(FutureWarning, match="axis of type bool") as rec:
            result = scale.iqr(values, c=1, axis=axis)
        assert rec[0].filename == __file__
        assert_equal(result, scale.iqr(values, c=1, axis=int(axis)))

    @pytest.mark.parametrize(
        "axis",
        [1.0, np.float64(2.0), "0", (0, 1.0), (0, "a"), [[0, 1]]],
    )
    @pytest.mark.parametrize("values", [np.arange(24.0).reshape(2, 3, 4), np.empty(0)])
    def test_invalid_axis_type(self, values, axis):
        # also for an empty array, which returns before the axis is used
        with pytest.raises(TypeError, match="axis must be integer_like"):
            scale.iqr(values, axis=axis)

    @pytest.mark.parametrize("axis", [3, -4, (0, 3), (0, 0)])
    def test_invalid_axis_value(self, axis):
        # out of range and repeated axes are still reported by NumPy
        with pytest.raises(ValueError):
            scale.iqr(np.arange(24.0).reshape(2, 3, 4), axis=axis)

    @pytest.mark.parametrize("axis", [None, 0, -1])
    def test_scalar_shape_contract(self, axis):
        # [0, 1, 2, 3, 4, 5] has Q1 = 1.25 and Q3 = 3.75.
        result = scale.iqr(np.arange(6.0), c=1, axis=axis)
        assert is_python_float(result)
        assert_allclose(result, 2.5, rtol=1e-14)

    @pytest.mark.parametrize("axis, shape", [(None, ()), (0, (3,)), (-1, (0,))])
    def test_empty_returns_nan_of_reduced_shape(self, axis, shape):
        # Empty input returns nan for each element of the reduced shape; it
        # used to return a single nan whatever the axis.
        result = scale.iqr(np.empty((0, 3)), axis=axis)
        assert_equal(np.shape(result), shape)
        assert np.isnan(result).all()

    @pytest.mark.parametrize("c", [0, -1, np.nan])
    def test_invalid_normalization(self, c):
        with pytest.raises(ValueError, match="c must be positive"):
            scale.iqr(np.arange(6.0), c=c)


class TestQn:
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(54321)
        cls.normal = standard_normal(size=40)
        cls.range = np.arange(0, 40)
        cls.exponential = rs.exponential(size=40)
        cls.stackloss = sm.datasets.stackloss.load_pandas().data
        cls.sunspot = sm.datasets.sunspots.load_pandas().data.SUNACTIVITY

    def test_qn_naive(self):
        assert_almost_equal(
            scale.qn_scale(self.normal), scale._qn_naive(self.normal), DECIMAL
        )
        assert_almost_equal(
            scale.qn_scale(self.range), scale._qn_naive(self.range), DECIMAL
        )
        assert_almost_equal(
            scale.qn_scale(self.exponential),
            scale._qn_naive(self.exponential),
            DECIMAL,
        )

    def test_qn_robustbase(self):
        # from R's robustbase with finite.corr = FALSE
        assert_almost_equal(scale.qn_scale(self.range), 13.3148, DECIMAL)
        assert_almost_equal(
            scale.qn_scale(self.stackloss),
            np.array([8.87656, 8.87656, 2.21914, 4.43828]),
            DECIMAL,
        )
        # sunspot.year from datasets in R only goes up to 289
        assert_almost_equal(scale.qn_scale(self.sunspot[0:289]), 33.50901, DECIMAL)

    @pytest.mark.parametrize("n", [46341, 72000])
    def test_qn_large_n(self, n):
        # n * (n + 1) // 2 and n ** 2 pass 2 ** 31 - 1 at n = 46341, which
        # used to break the counters in _qn. Qn of arange(n) is exact and
        # cheap to state: the distance d occurs n - d times among the pairs,
        # so the k-th order statistic of the distances is found by counting.
        h = n // 2 + 1
        k = h * (h - 1) // 2
        counts = np.cumsum(n - np.arange(1, n, dtype=np.int64))
        d = np.searchsorted(counts, k) + 1
        assert_allclose(
            scale.qn_scale(np.arange(n, dtype=float)),
            scale.ONE_OVER_SQRT2_GAUSSIAN_5_8 * d,
        )

    def test_qn_empty(self):
        empty = np.empty(0)
        assert np.isnan(scale.qn_scale(empty))
        empty = np.empty((10, 100, 0))
        assert_equal(scale.qn_scale(empty, axis=1), np.empty((10, 0)))
        empty = np.empty((100, 100, 0, 0))
        assert_equal(scale.qn_scale(empty, axis=-1), np.empty((100, 100, 0)))
        empty = np.empty(shape=())
        with pytest.raises(ValueError, match="at least one dimension"):
            scale.qn_scale(empty)

    @pytest.mark.parametrize(
        "x, expected",
        [
            # robustbase 0.99-7, R 4.6.2:
            # Qn(x, constant = 1 / (sqrt(2) * qnorm(5/8)), finite.corr = FALSE)
            # For this sample robustbase returns c * float32(2.2), which differs
            # by 2e-8 (relative) from c * 2.2, the exact k-th distance times c.
            (
                [3.1, -0.4, 2.2, 7.9, 0.0, 1.5, -2.3, 4.4, 4.4, 0.8, 12.0],
                4.8821179309842213,
            ),
            ([3.1, -0.4, 2.2, 7.9, 0.0, 1.5, -2.3, 4.4, 4.4, 0.8], 4.8821178251671675),
            ([5.0, 1.0, 2.5], 3.3287166989776136),
            ([1, 1, 1, 2, 2, 5, 5, 5, 5, 9], 2.2191444659850759),
        ],
    )
    def test_qn_direct_and_robustbase(self, x, expected):
        x = np.asarray(x, dtype=float)
        # the k-th order statistic of the n (n - 1) / 2 distances, with
        # h = n // 2 + 1 and k = h (h - 1) / 2, computed from all pairs
        n = x.shape[0]
        dist = np.sort(np.abs(x[:, None] - x[None, :])[np.triu_indices(n, 1)])
        h = n // 2 + 1
        k = h * (h - 1) // 2
        c = 1 / (np.sqrt(2) * stats.norm.ppf(5 / 8))
        res = scale.qn_scale(x)
        assert isinstance(res, float)
        assert_allclose(res, c * dist[k - 1], rtol=1e-14)
        assert_allclose(res, expected, rtol=1e-7)
        # c is a multiplicative normalization constant
        assert_allclose(scale.qn_scale(x, c=1.0), dist[k - 1], rtol=1e-14)

    def test_qn_too_few_observations(self):
        # Qn needs at least 2 observations, empty input is nan, see above
        with pytest.raises(ValueError, match="at least 2 observations"):
            scale.qn_scale(np.array([1.0]))
        with pytest.raises(ValueError, match="at least 2 observations"):
            scale.qn_scale(np.array([[1.0, 2.0, 3.0]]), axis=0)
        with pytest.raises(ValueError, match="at least 2 observations"):
            scale.qn_scale(np.array([[1.0], [2.0]]), axis=1)
        # two observations are enough: c * |a[1] - a[0]|
        assert_allclose(
            scale.qn_scale(np.array([1.0, 3.0])),
            2 * scale.ONE_OVER_SQRT2_GAUSSIAN_5_8,
        )


    def test_qn_ties_exhaustive(self):
        # all multisets of small samples from a small alphabet, which covers
        # every pattern of ties of the differences
        for n_values, n_max in [(3, 9), (4, 8), (5, 7)]:
            for n in range(2, n_max + 1):
                for values in itertools.combinations_with_replacement(
                    range(n_values), n
                ):
                    x = np.array(values, dtype=float)
                    assert_allclose(
                        scale.qn_scale(x), scale._qn_naive(x), rtol=1e-12
                    )

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_qn_nonfinite(self, bad):
        # The result for NaN was a finite value in most cases, and for
        # infinite values it was a wrong value or the RuntimeError of the
        # guard of the candidate set of _qn.
        rng = np.random.default_rng(8446)
        for n in range(2, 30):
            for position in (0, n // 2, n - 1):
                x = rng.standard_normal(n)
                x[position] = bad
                assert np.isnan(scale.qn_scale(x))
        x = np.array([-0.883, 0.405, -2.219, -0.481, np.inf, -1.118])
        assert np.isnan(scale.qn_scale(x))
        x = np.array([0.3, 0.54, np.nan, 0.47])
        assert np.isnan(scale.qn_scale(x))
        # two infinite values of the same sign
        assert np.isnan(scale.qn_scale(np.array([np.inf, np.inf, 1.0, 2.0, 3.0])))

    def test_qn_nonfinite_axis(self):
        # only the columns with a value that is not finite are nan
        rng = np.random.default_rng(8446)
        x = rng.standard_normal((20, 4))
        x[3, 1] = np.nan
        x[7, 3] = np.inf
        res = scale.qn_scale(x)
        assert_equal(np.isnan(res), [False, True, False, True])
        for j in (0, 2):
            assert_allclose(res[j], scale._qn_naive(x[:, j]), rtol=1e-12)
        res = scale.qn_scale(x.T, axis=1)
        assert_equal(np.isnan(res), [False, True, False, True])


class TestQnAxes:
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(54321)
        cls.X = rs.standard_normal((40, 10, 30))

    def test_axis0(self):
        m = scale.qn_scale(self.X, axis=0)
        assert_equal(m.shape, (10, 30))

    def test_axis1(self):
        m = scale.qn_scale(self.X, axis=1)
        assert_equal(m.shape, (40, 30))

    def test_axis2(self):
        m = scale.qn_scale(self.X, axis=2)
        assert_equal(m.shape, (40, 10))

    def test_axisneg1(self):
        m = scale.qn_scale(self.X, axis=-1)
        assert_equal(m.shape, (40, 10))

    @pytest.mark.parametrize("axis", [0, 1, 2, -1])
    def test_axis_values(self, axis):
        # each slice along axis against the order statistic of its distances
        x = self.X[:12, :5, :7]
        res = scale.qn_scale(x, axis=axis)
        xm = np.moveaxis(x, axis, -1)
        n = xm.shape[-1]
        h = n // 2 + 1
        k = h * (h - 1) // 2
        iu = np.triu_indices(n, 1)
        dist = np.abs(xm[..., :, None] - xm[..., None, :])[..., iu[0], iu[1]]
        expected = np.sort(dist, axis=-1)[..., k - 1]
        assert_allclose(res, scale.ONE_OVER_SQRT2_GAUSSIAN_5_8 * expected, rtol=1e-14)


class TestHuber:
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(54321)
        cls.X = rs.standard_normal((40, 10))

    def test_huber_result_shape(self):
        h = scale.Huber(maxiter=100)
        m, s = h(self.X)
        assert_equal(m.shape, (10,))


def _huber_proposal2_root(x, c=1.5):
    # solve the proposal 2 estimating equations directly
    #   sum(psi((x - mu) / s)) = 0
    #   sum(psi((x - mu) / s)**2) = (n - 1) * gamma
    th = 2 * Gaussian.cdf(c) - 1
    gamma = th + c**2 * (1 - th) - 2 * c * Gaussian.pdf(c)
    nm1 = len(x) - 1

    def equations(p):
        z = np.clip((x - p[0]) / p[1], -c, c)
        return [z.sum(), (z**2).sum() - nm1 * gamma]

    return optimize.root(equations, [np.median(x), mad(x)], tol=1e-13).x


class TestHuberConvergence:
    # GH 550, these needed more than the old default maxiter=30

    yy2 = np.array([150.4, 28.8, 46.6, 40.2, 46.5])

    def test_issue_example(self):
        mu, s = scale.Huber()(self.yy2)
        # reference values from _huber_proposal2_root(yy2)
        assert_allclose(mu, 50.428558776112176, rtol=1e-6)
        assert_allclose(s, 26.40949006963247, rtol=1e-6)

    def test_contaminated_sample(self):
        rng = np.random.default_rng(1234)
        x = rng.standard_normal(40)
        x[:10] += 10
        mu, s = scale.Huber()(x)
        assert_allclose([mu, s], _huber_proposal2_root(x), rtol=1e-6)

    def test_maxiter_still_raises(self):
        with pytest.raises(ValueError, match="failed to converge in 30"):
            scale.Huber(maxiter=30)(self.yy2)

    def test_scalar_initscale(self):
        h = scale.Huber()
        res = h(self.yy2, initscale=44)
        assert_allclose(res, h(self.yy2, initscale=np.array(44.0)))
        assert_allclose(res, h(self.yy2), rtol=1e-6)

    def test_scalar_mu(self):
        h = scale.Huber()
        mu, s = h(self.yy2, mu=45)
        _, s_a = h(self.yy2, mu=np.array(45.0))
        assert_equal(mu, 45)
        assert_allclose(s, s_a)


# The slices of a 2d array iterate until the slowest one converges, so they
# match the 1d results to the tolerance of the iteration and not exactly
HUBER_TOL = 1e-12


@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("shape", [(30, 4), (4, 30)])
def test_huber_scalar_mu_initscale_2d(shape, axis):
    # A scalar mu or initscale is used for every slice along axis, GH 550
    x = np.random.default_rng(20241210).standard_normal(shape) + 2
    h = scale.Huber(tol=HUBER_TOL)
    slices = np.moveaxis(x, axis, -1).reshape(-1, x.shape[axis])
    mu, s = h(x, initscale=1.2, axis=axis)
    expected = np.array([h(v, initscale=1.2) for v in slices])
    assert_allclose(mu, expected[:, 0], rtol=1e-9)
    assert_allclose(s, expected[:, 1], rtol=1e-9)
    # mu is not estimated; a 0-d array and a list of one value are the same
    mu, s = h(x, mu=1.5, axis=axis)
    expected = np.array([h(v, mu=1.5) for v in slices])
    assert_equal(mu, np.full(slices.shape[0], 1.5))
    assert_allclose(s, expected[:, 1], rtol=1e-9)
    for mu_in in (np.array(1.5), [1.5]):
        assert_equal(h(x, mu=mu_in, axis=axis)[1], s)


def test_huber_scalar_mu_initscale_3d():
    x = np.random.default_rng(77).standard_normal((12, 3, 5)) + 1
    h = scale.Huber(tol=HUBER_TOL)
    mu, s = h(x, mu=0.9, initscale=1.1, axis=1)
    assert_equal(mu.shape, (12, 5))
    for i, j in itertools.product(range(12), range(5)):
        _, s_ij = h(x[i, :, j], mu=0.9, initscale=1.1)
        assert_allclose(s[i, j], s_ij, rtol=1e-9)


def test_huber_mu_initscale_per_slice():
    # one value per slice is still used for its own slice
    x = np.random.default_rng(5).standard_normal((30, 3)) + np.array([0, 1, 2])
    h = scale.Huber(tol=HUBER_TOL)
    mu = np.array([0.0, 1.0, 2.0])
    _, s = h(x, mu=mu, initscale=np.array([1.0, 1.1, 1.2]))
    for j in range(3):
        _, s_j = h(x[:, j], mu=mu[j], initscale=1.0 + 0.1 * j)
        assert_allclose(s[j], s_j, rtol=1e-9)


@pytest.mark.parametrize("kwargs", [{"mu": "a"}, {"initscale": "a"}])
def test_huber_mu_initscale_validation(kwargs):
    x = np.random.default_rng(5).standard_normal(30)
    with pytest.raises(ValueError):
        scale.Huber()(x, **kwargs)


class TestHuberAxes:
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(54321)
        cls.X = rs.standard_normal((40, 10, 30))
        cls.h = scale.Huber(maxiter=100, tol=1.0e-05)

    def test_default(self):
        m, s = self.h(self.X, axis=0)
        assert_equal(m.shape, (10, 30))

    def test_axis1(self):
        m, s = self.h(self.X, axis=1)
        assert_equal(m.shape, (40, 30))

    def test_axis2(self):
        m, s = self.h(self.X, axis=2)
        assert_equal(m.shape, (40, 10))

    def test_axisneg1(self):
        m, s = self.h(self.X, axis=-1)
        assert_equal(m.shape, (40, 10))


@pytest.mark.parametrize("axis", [0, 1, 2, -1, -2, -3])
def test_huber_norm_axis(axis):
    # With a norm, an axis other than 0 used to raise a broadcast error
    x = np.random.default_rng(9317).standard_normal((15, 4, 5)) + 3
    h = scale.Huber(maxiter=500, tol=1e-12, norm=rnorms.HuberT())
    mu, s = h(x, axis=axis)
    xm = np.moveaxis(x, axis, -1)
    slices = [h(v) for v in xm.reshape(-1, xm.shape[-1])]
    assert_allclose(mu, np.reshape([m for m, _ in slices], xm.shape[:-1]), rtol=1e-8)
    assert_allclose(s, np.reshape([v for _, v in slices], xm.shape[:-1]), rtol=1e-8)


@pytest.mark.parametrize("func", [scale.mad, scale.iqr, scale.qn_scale])
@pytest.mark.parametrize(
    "shape, axis, expected",
    [
        ((0, 3), 0, (3,)),
        ((0, 3), -2, (3,)),
        ((0, 3), 1, (0,)),
        ((2, 0, 3), 1, (2, 3)),
        ((2, 0, 3), -2, (2, 3)),
    ],
)
def test_empty_reduced_shape(func, shape, axis, expected):
    # An empty array returns nan for each element of the reduced shape. mad
    # used to return an uninitialized array, iqr and qn_scale a single nan.
    res = func(np.empty(shape), axis=axis)
    assert_equal(np.shape(res), expected)
    assert np.isnan(res).all()


@pytest.mark.parametrize("func", [scale.mad, scale.iqr, scale.qn_scale])
def test_empty_axis_out_of_range(func):
    with pytest.raises(np.exceptions.AxisError):
        func(np.empty((0, 3)), axis=2)


def test_mad_axis_none():
    # GH 7027
    a = np.array([[0, 1, 2], [2, 3, 2]])

    def m(x):
        return np.median(x)

    direct = mad(a=a, axis=None)
    custom = mad(a=a, axis=None, center=m)
    axis0 = mad(a=a.ravel(), axis=0)

    np.testing.assert_allclose(direct, custom)
    np.testing.assert_allclose(direct, axis0)


def test_tau_scale1():
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 1000.0]

    # from R robustbase
    # > scaleTau2(x, mu.too = TRUE, consistency = FALSE)
    res2 = [4.09988889476747, 2.82997006475080]
    res1 = scale_tau(x, normalize=False, ddof=0)
    assert_allclose(res1, res2, rtol=1e-13)

    # > scaleTau2(x, mu.too = TRUE)
    res2 = [4.09988889476747, 2.94291554004125]
    res1 = scale_tau(x, ddof=0)
    assert_allclose(res1, res2, rtol=1e-13)


@pytest.mark.parametrize("data", ["list", "array", "series"])
def test_tau_scale_ddof(data):
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 1000.0]
    x = {"list": x, "array": np.array(x), "series": pd.Series(x)}[data]
    # from R robustbase 0.99-7, R 4.6.2
    # > scaleTau2(x, mu.too = TRUE, consistency = "finiteSample")
    res2 = [4.0998888947674725, 3.3981861584902999]
    res1 = scale_tau(x, ddof=2)
    assert_allclose(res1, res2, rtol=1e-13)
    # the variance is divided by nobs - ddof
    res0 = scale_tau(x, ddof=0)
    assert_allclose(res1[1], res0[1] * np.sqrt(8 / 6), rtol=1e-13)


def test_tau_scale2():
    import pandas as pd

    cur_dir = Path(__file__).parent.resolve()
    file_name = "hbk.csv"
    file_path = Path(cur_dir).joinpath("results", file_name)
    dta_hbk = pd.read_csv(file_path)

    # from R robustbase
    # > scaleTau2(hbk[,1], mu.too = TRUE, consistency = FALSE)
    # [1] 1.55545438650723 1.93522607240954
    # > scaleTau2(hbk[,2], mu.too = TRUE, consistency = FALSE)
    # [1] 1.87924505206092 1.72121373687210
    # > scaleTau2(hbk[,3], mu.too = TRUE, consistency = FALSE)
    # [1] 1.74163126730520 1.81045973143159
    # > scaleTau2(hbk[,4], mu.too = TRUE, consistency = FALSE)
    # [1] -0.0443521228044396  0.8343974588144727

    res2 = np.array(
        [
            [1.55545438650723, 1.93522607240954],
            [1.87924505206092, 1.72121373687210],
            [1.74163126730520, 1.81045973143159],
            [-0.0443521228044396, 0.8343974588144727],
        ]
    )
    res1 = scale_tau(dta_hbk, normalize=False, ddof=0)
    assert_allclose(np.asarray(res1).T, res2, rtol=1e-13)

    # > scaleTau2(hbk[,1], mu.too = TRUE, consistency = TRUE)
    # [1] 1.55545438650723 2.01246188181448
    # > scaleTau2(hbk[,2], mu.too = TRUE, consistency = TRUE)
    # [1] 1.87924505206092 1.78990821036102
    # > scaleTau2(hbk[,3], mu.too = TRUE, consistency = TRUE)
    # [1] 1.74163126730520 1.88271605576794
    # > scaleTau2(hbk[,4], mu.too = TRUE, consistency = TRUE)
    # [1] -0.0443521228044396  0.8676986653327993

    res2 = np.array(
        [
            [1.55545438650723, 2.01246188181448],
            [1.87924505206092, 1.78990821036102],
            [1.74163126730520, 1.88271605576794],
            [-0.0443521228044396, 0.8676986653327993],
        ]
    )
    res1 = scale_tau(dta_hbk, ddof=0)
    assert_allclose(np.asarray(res1).T, res2, rtol=1e-13)


def test_scale_iter():
    # regression test, and approximately correct
    rs = np.random.RandomState(54321)
    v = np.array([1, 0.5, 0.4])
    x = rs.standard_normal((40, 3)) * np.sqrt(v)
    x[:2] = [2, 2, 2]

    x = x[:, 0]  # 1d only ?
    v = v[0]

    def meef_scale(x):
        return rnorms.TukeyBiweight().rho(x)

    scale_bias = 0.43684963023076195
    s = scale._scale_iter(x, meef_scale=meef_scale, scale_bias=scale_bias)
    assert_allclose(s, v, rtol=1e-1)
    assert_allclose(s, 1.0683298, rtol=1e-6)  # regression test number

    chi = rnorms.TukeyBiweight()
    scale_bias = 0.43684963023076195
    mscale_biw = scale.MScale(chi, scale_bias)
    s_biw = mscale_biw(x)
    assert_allclose(s_biw, s, rtol=1e-10)

    # regression test with 50% breakdown tuning
    chi = rnorms.TukeyBiweight(c=1.547)
    scale_bias = 0.1995
    mscale_biw = scale.MScale(chi, scale_bias)
    s_biw = mscale_biw(x)
    assert_allclose(s_biw, 1.0326176662, rtol=1e-9)  # regression test number


class TestMScale:

    def test_huber_equivalence(self):
        rs = np.random.RandomState(54321)
        nobs = 50
        x = 1.5 * rs.standard_normal(nobs)

        # test equivalence of HuberScale and TrimmedMean M-scale
        chi_tm = rnorms.TrimmedMean(c=2.5)
        scale_bias_tm = 0.4887799917273257
        mscale_tm = scale.MScale(chi_tm, scale_bias_tm)
        s_tm = mscale_tm(x)

        mscale_hub = scale.HuberScale()
        s_hub = mscale_hub(nobs, nobs, x)

        assert_allclose(s_tm, s_hub, rtol=1e-6)

    def test_biweight(self):
        y = dta_hbk["Y"].to_numpy()
        ry = y - np.median(y)

        chi = rnorms.TukeyBiweight(c=1.54764)
        scale_bias = 0.19959963130721095
        mscale_biw = scale.MScale(chi, scale_bias)
        scale0 = mscale_biw(ry)
        scale1 = 0.817260483784376  # from R RobStatTM scaleM
        assert_allclose(scale0, scale1, rtol=1e-6)


def test_hubers_scale_deprecated():
    match = "robust.scale.hubers_scale is not used by statsmodels"
    with pytest.warns(FutureWarning, match=match) as rec:
        from statsmodels.robust.scale import hubers_scale
    # the warning points at the caller
    assert rec[0].filename == __file__
    match = "robust.hubers_scale is not used by statsmodels"
    with pytest.warns(FutureWarning, match=match) as rec:
        hubers_scale_robust = sm.robust.hubers_scale
    assert rec[0].filename == __file__
    assert hubers_scale_robust is hubers_scale
    assert "hubers_scale" not in sm.robust.__all__
    # a HuberScale with the default constants, which equals the M-scale of
    # the TrimmedMean norm, as in TestMScale.test_huber_equivalence
    assert isinstance(hubers_scale, scale.HuberScale)
    x = 1.5 * np.random.default_rng(3469).standard_normal(50)
    s_tm = scale.MScale(rnorms.TrimmedMean(c=2.5), 0.4887799917273257)(x)
    assert_allclose(hubers_scale(50, 50, x), s_tm, rtol=1e-6)
    # other names still raise
    with pytest.raises(AttributeError, match="has no attribute 'not_a_name'"):
        sm.robust.not_a_name  # noqa: B018
    with pytest.raises(ImportError, match="cannot import name 'not_a_name'"):
        from statsmodels.robust.scale import not_a_name  # noqa: F401


def test_scale_trimmed_approx():
    scale_trimmed = scale.scale_trimmed  # shorthand
    nobs = 500
    rs = np.random.RandomState(965578)
    x = 2 * rs.randn(nobs)
    x[:10] = 60

    alpha = 0.2
    res = scale_trimmed(x, alpha)
    assert_allclose(res.scale, 2, rtol=1e-1)
    s = scale_trimmed(np.column_stack((x, 2 * x)), alpha).scale
    assert_allclose(s, [2, 4], rtol=1e-1)
    s = scale_trimmed(np.column_stack((x, 2 * x)).T, alpha, axis=1).scale
    assert_allclose(s, [2, 4], rtol=1e-1)
    s = scale_trimmed(np.column_stack((x, x)).T, alpha, axis=None).scale
    assert_allclose(s, [2], rtol=1e-1)
    s2 = scale_trimmed(np.column_stack((x, x)).ravel(), alpha).scale
    assert_allclose(s2, [2], rtol=1e-1)
    assert_allclose(s2, s, rtol=1e-1)
    s = scale_trimmed(x, alpha, distr=stats.t, distargs=(100,)).scale
    assert_allclose(s, [2], rtol=1e-1)

    # "med" is a documented alias for "median"
    res_med = scale_trimmed(x, alpha, center="med")
    res_median = scale_trimmed(x, alpha, center="median")
    assert_allclose(res_med.scale, res_median.scale)

    # center may also be array_like, not just one of the 4 string options
    res_num = scale_trimmed(x, alpha, center=0.0)
    assert res_num.center_type == "user"

    with pytest.raises(ValueError, match="center"):
        scale_trimmed(x, alpha, center="not-a-center")


@pytest.mark.parametrize("center", ["median", "mean", "tmean"])
@pytest.mark.parametrize("axis", [0, -1, None])
def test_scale_trimmed_nothing_trimmed(center, axis):
    # With nobs * alpha < 1 no observation is trimmed (27 * 0.03 < 1 also for
    # axis=None). The trimmed sample used to be x[0:-0], which is empty, and
    # the scale was 0.
    alpha = 0.03
    x = np.random.default_rng(58301).standard_normal((9, 3)) * [1.0, 2.0, 5.0]
    if axis == -1:
        x = x.T
    res = scale.scale_trimmed(x, alpha, center=center, axis=axis)
    assert res.trim_idx == 0
    data = x.ravel()[:, None] if axis is None else (x if axis == 0 else x.T)
    nobs = data.shape[0]
    centers = np.median(data, 0) if center == "median" else data.mean(0)
    # the second moment of the standard normal truncated to (-b, b)
    b = Gaussian.ppf(1 - alpha)
    c_inv = (2 * Gaussian.cdf(b) - 1) - 2 * b * Gaussian.pdf(b)
    expected = np.sqrt(((data - centers) ** 2).sum(0) / nobs / c_inv)
    assert_allclose(res.scale, expected.squeeze(), rtol=1e-8)
    assert_allclose(res.scale_correction, 1 / c_inv, rtol=1e-8)


@pytest.mark.parametrize("center", ["median", "mean", "tmean", 0.5])
def test_scale_trimmed_raw(center):
    # distr="raw" does not normalize: root of the sum of squared deviations
    # of the 2 * 3 middle observations of each column of 10, divided by 10
    x = np.random.default_rng(73102).standard_normal((10, 2)) * [1.0, 3.0]
    x[0] = [25.0, -40.0]
    res = scale.scale_trimmed(x, 0.2, center=center, distr="raw")
    xs = np.sort(x, axis=0)
    trimmed = xs[2:8]
    centers = {
        "median": np.median(x, 0),
        "mean": x.mean(0),
        "tmean": trimmed.mean(0),
    }.get(center, center)
    expected = np.sqrt(((trimmed - centers) ** 2).sum(0) / 10)
    assert_allclose(res.scale, expected, rtol=1e-13)
    # an estimated center keeps the reduced axis, a user center is returned
    # as given
    if isinstance(center, str):
        assert_equal(res.center.shape, (1, 2))
    assert_allclose(np.squeeze(res.center), centers, rtol=1e-13)
    assert res.trim_idx == 2
    assert res.nobs == 10
    assert res.distr == "raw"
    assert_allclose(res.scale_correction, 1.0, rtol=1e-15)
    assert res.center_type == (center if isinstance(center, str) else "user")


def test_scale_trimmed_distarge():
    nobs = 500
    rs = np.random.RandomState(965578)
    x = 2 * rs.randn(nobs)
    x[:10] = 60

    alpha = 0.2
    res = scale.scale_trimmed(x, alpha)
    assert_allclose(res.scale, 2, rtol=1e-1)
    distr = stats.norm
    res_distr = scale.scale_trimmed(x, alpha, distr=distr)
    assert_allclose(res_distr.scale, res.scale)
    res_distargs = scale.scale_trimmed(x, alpha, distargs=())
    assert_allclose(res_distargs.scale, res.scale)


@pytest.mark.parametrize("c", [1.5, 2, 2.5])
def test_huber_mass_hubers(c):
    chem = results_r["chem"]["data"]
    huber = scale.Huber(c=c, tol=1e-13)
    # the divisor of the scale is nobs if mu is given and nobs - 1 if not
    expected = results_r[f"hubers_mu_{c}"]
    # hubers stops after 30 iterations, for c=2.5 at a relative error of 1.6e-9
    assert_allclose(huber(chem, mu=3.0), (3.0, expected["scale"]), rtol=1e-8)
    expected = results_r[f"hubers_{c}"]
    assert_allclose(huber(chem), (expected["mu"], expected["scale"]), rtol=1e-9)


def test_huber_hampel_mass_rlm():
    # rlm on a constant with psi.hampel and scale.est = "proposal 2", k2 = 1.5
    chem = results_r["chem"]["data"]
    expected = results_r["hubers_hampel"]
    res = scale.Huber(norm=rnorms.Hampel(), tol=1e-13)(chem)
    assert_allclose(res, (expected["mu"], expected["scale"]), rtol=1e-9)


@pytest.mark.parametrize("center", ["median", "mean", "tmean"])
@pytest.mark.parametrize("alpha", [0.05, 0.2])
def test_scale_trimmed_r(alpha, center):
    # The factor for the normal distribution is from .MCDcons of robustbase and
    # the one for the t distribution from numerical integration
    chem = results_r["chem"]["data"]
    corr = results_r[f"trimmed_{alpha}"]
    expected = results_r[f"trimmed_{center}_{alpha}"]
    res = scale.scale_trimmed(chem, alpha, center=center)
    assert_allclose(res.scale_correction, corr["corr_norm"], rtol=1e-10)
    assert_allclose(res.scale, expected["norm"], rtol=1e-10)
    res = scale.scale_trimmed(
        chem, alpha, center=center, distr=stats.t, distargs=(4,)
    )
    assert_allclose(res.scale_correction, corr["corr_t4"], rtol=1e-10)
    assert_allclose(res.scale, expected["t4"], rtol=1e-10)
