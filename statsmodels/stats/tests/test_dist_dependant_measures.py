import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal
import pandas as pd
import pytest
from scipy import stats
from scipy.spatial.distance import pdist, squareform

from statsmodels.datasets import get_rdataset, macrodata
from statsmodels.datasets.tests.test_utils import IGNORED_EXCEPTIONS, USES_NETWORK
import statsmodels.stats.dist_dependence_measures as ddm
from statsmodels.stats.tests.results.results_diagnostics import r_values


def _permutation_statistics(x, y, n_perm, seed):
    # The statistics n dCov^2 of x and of the rows of y shuffled in place
    # n_perm times by default_rng(seed), the permutations that
    # distance_covariance_test draws, from the doubly centered distances
    x = np.asarray(x, dtype=float).reshape((len(x), -1))
    y = np.asarray(y, dtype=float).reshape((len(y), -1)).copy()
    rng = np.random.default_rng(seed)
    a = squareform(pdist(x))
    a = a - a.mean(0) - a.mean(1)[:, None] + a.mean()
    out = np.empty(n_perm)
    for i in range(n_perm):
        rng.shuffle(y)
        b = squareform(pdist(y))
        b = b - b.mean(0) - b.mean(1)[:, None] + b.mean()
        out[i] = len(x) * (a * b).mean()
    return out


@pytest.mark.parametrize(
    "form", ["list", "tuple", "series", "frame", "column", "int", "frame-2d"]
)
def test_array_like_inputs(form):
    # R energy values (nV^2, dCor, dCov, dVarX, dVarY), see
    # test_statistics_for_1d_input (x = 1, ..., 20) and setup_class
    # (x = 1, ..., 100 in 20 rows) below
    x = np.arange(1, 21, dtype=float)
    index = pd.date_range("2000-01-01", periods=20, freq="D")
    if form == "frame-2d":
        x = np.arange(1, 101, dtype=float).reshape((20, 5))
        expected = (45829, 0.9999704, 47.86925, 47.28702, 48.46151)
    else:
        expected = (398.94623, 0.9996107, 4.4662414, 4.2294799, 4.7199304)
    y = x + np.log(x)
    convert = {
        "list": lambda: (list(x), list(y)),
        "tuple": lambda: (tuple(x), tuple(y)),
        "series": lambda: (pd.Series(x, index=index), pd.Series(y, index=index)),
        "frame": lambda: (pd.DataFrame({"x": x}), pd.DataFrame({"y": y})),
        "column": lambda: (x[:, None], y[:, None]),
        "int": lambda: (np.arange(1, 21), y),
        "frame-2d": lambda: (pd.DataFrame(x), pd.DataFrame(y)),
    }
    xx, yy = convert[form]()
    res = ddm.distance_statistics(xx, yy)
    # the R values have 5 to 8 significant digits
    assert_allclose(res[:5], expected, rtol=1e-5)
    assert_allclose(ddm.distance_correlation(xx, yy), expected[1], rtol=1e-5)
    assert_allclose(ddm.distance_covariance(xx, yy), expected[2], rtol=1e-5)
    assert_allclose(ddm.distance_variance(xx), expected[3], rtol=1e-5)
    # S is the product of the means of the n x n distance matrices, whose
    # diagonals are 0
    x2, y2 = x.reshape((20, -1)), y.reshape((20, -1))
    s = (2 * pdist(x2).sum() / 20**2) * (2 * pdist(y2).sum() / 20**2)
    assert_allclose(res.S, s, rtol=1e-12)
    # asymptotic test: sqrt(n dCov^2 / S) and the two-sided normal p-value
    statistic, pval, method = ddm.distance_covariance_test(xx, yy, method="asym")
    assert method == "asym"
    assert_allclose(statistic, np.sqrt(expected[0] / s), rtol=1e-5)
    assert_allclose(pval, 2 * stats.norm.sf(statistic), rtol=1e-12)


@pytest.mark.parametrize(
    "func",
    [
        ddm.distance_covariance_test,
        ddm.distance_statistics,
        ddm.distance_covariance,
        ddm.distance_correlation,
    ],
)
@pytest.mark.parametrize("shape", [(5,), (5, 2)])
def test_nobs_mismatch_raises(func, shape):
    # 5 observations of x, 1-d or 2-d, and 12 of y
    x = np.arange(np.prod(shape), dtype=float).reshape(shape)
    y = np.arange(12.0)
    with pytest.raises(ValueError, match="same number of observations"):
        func(x, y)


class TestDistDependenceMeasures:
    @classmethod
    def setup_class(cls):
        """
        Values were obtained via the R `energy` package.

        R code:
        ------
        > dcov.test(x, y, R=200)

            dCov independence test (permutation test)

        data:  index 1, replicates 200
        nV^2 = 45829, p-value = 0.004975
        sample estimates:
            dCov
        47.86925

        > DCOR(x, y)
        $dCov
        [1] 47.86925

        $dCor
        [1] 0.9999704

        $dVarX
        [1] 47.28702

        $dVarY
        [1] 48.46151
        """
        cls.x = np.array(range(1, 101)).reshape((20, 5))
        cls.y = cls.x + np.log(cls.x)

        cls.dcor_exp = 0.9999704
        cls.dcov_exp = 47.86925
        cls.dvar_x_exp = 47.28702
        cls.dvar_y_exp = 48.46151
        cls.pval_emp_exp = 0.004975
        cls.test_stat_emp_exp = 45829

        # The values above are functions of the following values, and
        # therefore when the above group of variables is computed correctly
        # it means this group of variables was also correctly calculated.
        cls.S_exp = 5686.03162
        cls.test_stat_asym_exp = 2.8390102
        cls.pval_asym_exp = 0.00452

    def test_input_validation_nobs(self):
        rs = np.random.RandomState(34784729)
        with pytest.raises(ValueError, match="same number of observations"):
            ddm.distance_covariance_test(self.x[:2, :], self.y, rng=rs)

    def test_input_validation_unknown_method(self):
        rs = np.random.RandomState(34784729)
        with pytest.raises(ValueError, match="method"):
            ddm.distance_covariance_test(self.x, self.y, method="wrong_name", rng=rs)

    def test_statistic_value_asym_method(self):
        rs = np.random.RandomState(34784729)
        statistic, pval, method = ddm.distance_covariance_test(
            self.x, self.y, method="asym", rng=rs
        )

        assert method == "asym"
        assert_almost_equal(statistic, self.test_stat_asym_exp, 4)
        assert_almost_equal(pval, self.pval_asym_exp, 3)

    @pytest.mark.filterwarnings("error")
    @pytest.mark.parametrize("B", [200, None])
    def test_statistic_value_emp_method(self, B):
        # No permutation of the rows of y gives a statistic as large as that
        # of the data, so the p-value is 1 / (B + 1), its smallest value. R
        # energy's dcov.test(x, y, R=200) gives 0.004975 = 1 / 201. It was
        # 0 / B, which warned and fell back to the asymptotic p-value.
        statistic, pval, method = ddm.distance_covariance_test(
            self.x, self.y, method="emp", B=B, rng=np.random.default_rng(3478)
        )
        # B = 200 + 5000 / n by default
        n_perm = 200 if B is not None else 450
        perm_stats = _permutation_statistics(self.x, self.y, n_perm, 3478)

        assert method == "emp"
        assert_almost_equal(statistic, self.test_stat_emp_exp, 0)
        assert np.all(perm_stats < 0.5 * statistic)
        assert_allclose(pval, 1 / (n_perm + 1), rtol=1e-15)
        if B is not None:
            # R prints 4 significant digits
            assert_allclose(pval, self.pval_emp_exp, rtol=1e-3)

    @pytest.mark.filterwarnings("error")
    @pytest.mark.parametrize("B", [99, None])
    @pytest.mark.parametrize("seed", [0, 4, 7])
    def test_emp_pvalue_counts_permutations(self, seed, B):
        # Weak dependence, so some permutations give a statistic at least
        # that of the data. The p-value is (1 + #{T* >= T}) / (1 + B), where
        # the data count as one more arrangement; it was #{T* >= T} / B.
        rng = np.random.default_rng(seed)
        x = rng.standard_normal(30)
        y = np.column_stack(
            [0.15 * x**2 + rng.standard_normal(30), rng.standard_normal(30)]
        )
        statistic, pval, method = ddm.distance_covariance_test(
            x, y, method="emp", B=B, rng=np.random.default_rng(seed + 100)
        )
        # B = 200 + 5000 / n by default
        n_perm = 99 if B is not None else 366
        perm_stats = _permutation_statistics(x, y, n_perm, seed + 100)
        # No permutation statistic is within rounding of that of the data,
        # so the count does not depend on how either is rounded
        assert np.min(np.abs(perm_stats / statistic - 1)) > 1e-8
        n_extreme = np.sum(perm_stats >= statistic)
        assert 0 < n_extreme < n_perm

        assert method == "emp"
        assert_allclose(pval, (1 + n_extreme) / (1 + n_perm), rtol=1e-15)

    @pytest.mark.filterwarnings("error")
    def test_emp_pvalue_one(self):
        # With two observations, both orders of the rows of y have the same
        # distance matrix, so every permutation gives the statistic of the
        # data and the p-value is (1 + B) / (1 + B) = 1, the exact
        # permutation p-value. It warned and fell back to the asymptotic
        # p-value.
        x = np.array([0.0, 1.0])
        y = np.array([0.0, 2.0])
        statistic, pval, method = ddm.distance_covariance_test(
            x, y, method="emp", B=9, rng=np.random.default_rng(1913)
        )
        perm_stats = _permutation_statistics(x, y, 9, 1913)

        assert method == "emp"
        # The doubly centered distances are [[-1, 1], [1, -1]] / 2 and
        # [[-1, 1], [1, -1]], so n dCov^2 = 2 * 0.5 = 1
        assert_allclose(statistic, 1.0, rtol=1e-14)
        assert_allclose(perm_stats, 1.0, rtol=1e-14)
        assert_allclose(pval, 1.0, rtol=1e-15)

    def test_statistics_for_2d_input(self):
        stats = ddm.distance_statistics(
            np.asarray(self.x, dtype=float), np.asarray(self.y, dtype=float)
        )

        assert_almost_equal(stats.test_statistic, self.test_stat_emp_exp, 0)
        assert_almost_equal(stats.distance_correlation, self.dcor_exp, 4)
        assert_almost_equal(stats.distance_covariance, self.dcov_exp, 4)
        assert_almost_equal(stats.dvar_x, self.dvar_x_exp, 4)
        assert_almost_equal(stats.dvar_y, self.dvar_y_exp, 4)
        assert_almost_equal(stats.S, self.S_exp, 4)

    @pytest.mark.filterwarnings("error::RuntimeWarning")
    @pytest.mark.parametrize("constant", ["x", "y", "both"])
    def test_constant_input(self, constant):
        # The distance variance of a constant is 0, and Szekely et al. (2007)
        # define the distance correlation as 0 then, as R energy's dcor does.
        # It was 0 / 0 (nan with a RuntimeWarning).
        x = np.array(range(1, 21), dtype=float)
        y = x + np.log(x)
        if constant in ("x", "both"):
            x = np.full(20, 3.5)
        if constant in ("y", "both"):
            y = np.full((20, 2), -1.0)

        stats = ddm.distance_statistics(x, y)

        np.testing.assert_equal(stats.distance_correlation, 0.0)
        np.testing.assert_equal(ddm.distance_correlation(x, y), 0.0)
        np.testing.assert_equal(stats.distance_covariance, 0.0)
        np.testing.assert_equal(stats.test_statistic, 0.0)
        # R energy values for the non-constant input, see
        # test_statistics_for_1d_input
        dvar_x = 0.0 if constant in ("x", "both") else 4.2294799
        dvar_y = 0.0 if constant in ("y", "both") else 4.7199304
        assert_almost_equal(stats.dvar_x, dvar_x, 6)
        assert_almost_equal(stats.dvar_y, dvar_y, 6)

    @pytest.mark.filterwarnings("error")
    @pytest.mark.parametrize("constant", ["x", "y", "both"])
    @pytest.mark.parametrize(
        "method, nobs, chosen",
        [("emp", 20, "emp"), ("asym", 20, "asym"), ("auto", 20, "emp"),
         ("auto", 501, "asym")],
    )
    def test_constant_input_test(self, constant, method, nobs, chosen):
        # A constant x or y is independent of the other, and the test gives
        # the statistic 0 and the p-value 1 for both methods, as the distance
        # correlation is 0. The asymptotic method gave 0 / 0 (nan with a
        # RuntimeWarning), and the empirical one fell back to it with a
        # HypothesisTestWarning.
        rng = np.random.default_rng(1913)
        x = rng.standard_normal(nobs)
        y = np.column_stack([x**2, rng.standard_normal(nobs)])
        if constant in ("x", "both"):
            x = np.full(nobs, 3.5)
        if constant in ("y", "both"):
            y = np.full((nobs, 2), -1.0)
        # Every permutation of the rows of y gives the statistic 0 of the
        # data, so the exact permutation p-value (1 + #{T* >= T}) / (1 + B)
        # is 1
        for _ in range(3):
            perm = rng.permutation(nobs)
            perm_stat = ddm.distance_statistics(x, y[perm]).test_statistic
            # 0 is exact: the doubly centered distances of a constant are 0
            assert_allclose(perm_stat, 0.0, rtol=1e-15)

        statistic, pval, chosen_method = ddm.distance_covariance_test(
            x, y, method=method, rng=rng
        )

        assert chosen_method == chosen
        assert_allclose(statistic, 0.0, rtol=1e-15)
        assert_allclose(pval, 1.0, rtol=1e-15)

    def test_missing_values_dcor_nan(self):
        # Missing values still give nan, not the 0 of constant input
        x = np.array(range(1, 21), dtype=float)
        y = x + np.log(x)
        x[3] = np.nan
        stats = ddm.distance_statistics(x, y)
        assert np.isnan(stats.distance_correlation)
        assert np.isnan(stats.dvar_x)
        assert_almost_equal(stats.dvar_y, 4.7199304, 6)

    @pytest.mark.parametrize("method", ["auto", "emp", "asym"])
    @pytest.mark.parametrize("bad", [np.nan, np.inf])
    def test_missing_values_test_nan(self, method, bad):
        # The permutation p-value of a nan statistic was 1 / (B + 1), its
        # smallest value
        x = np.arange(1.0, 21.0)
        y = x + np.log(x)
        x[3] = bad
        with np.errstate(invalid="ignore"):
            statistic, pval, _ = ddm.distance_covariance_test(
                x, y, method=method, rng=4112
            )
        assert np.isnan(statistic)
        assert np.isnan(pval)

    def test_statistics_for_1d_input(self):
        x = np.array(range(1, 21), dtype=float)
        y = x + np.log(x)

        stats = ddm.distance_statistics(x, y)

        # Values were obtained using the R `energy` package
        assert_almost_equal(stats.test_statistic, 398.94623, 5)
        assert_almost_equal(stats.distance_correlation, 0.9996107, 4)
        assert_almost_equal(stats.distance_covariance, 4.4662414, 4)
        assert_almost_equal(stats.dvar_x, 4.2294799, 4)
        assert_almost_equal(stats.dvar_y, 4.7199304, 4)
        assert_almost_equal(stats.S, 49.880200, 4)

    @pytest.mark.parametrize("form", ["list", "tuple", "frame"])
    def test_statistics_distance_matrices(self, form):
        # x_dist and y_dist are array_like, but a list has no mean method
        # and DataFrame.mean has no keepdims
        import pandas as pd

        x = np.array(range(1, 21), dtype=float)
        y = x + np.log(x)
        a = np.abs(x[:, None] - x[None, :])
        b = np.abs(y[:, None] - y[None, :])
        if form == "list":
            a, b = a.tolist(), b.tolist()
        elif form == "tuple":
            a, b = tuple(map(tuple, a)), tuple(map(tuple, b))
        else:
            a, b = pd.DataFrame(a), pd.DataFrame(b)

        stats = ddm.distance_statistics(x, y, x_dist=a, y_dist=b)

        # R energy values, as in test_statistics_for_1d_input
        assert_almost_equal(stats.test_statistic, 398.94623, 5)
        assert_almost_equal(stats.distance_correlation, 0.9996107, 4)
        assert_almost_equal(stats.distance_covariance, 4.4662414, 4)
        assert_almost_equal(stats.dvar_x, 4.2294799, 4)
        assert_almost_equal(stats.dvar_y, 4.7199304, 4)
        assert_almost_equal(stats.S, 49.880200, 4)

    @USES_NETWORK
    def test_results_on_the_iris_dataset(self):
        """
        R code example from the `energy` package documentation for
        `energy::distance_covariance.test`:

        > x <- iris[1:50, 1:4]
        > y <- iris[51:100, 1:4]
        > set.seed(1)
        > dcov.test(x, y, R=200)

            dCov independence test (permutation test)

        data:  index 1, replicates 200
        nV^2 = 0.5254, p-value = 0.9552
        sample estimates:
             dCov
        0.1025087
        """
        rs = np.random.RandomState(34784725)
        try:
            iris = get_rdataset("iris").data.values[:, :4]
        except IGNORED_EXCEPTIONS:
            pytest.skip("Failed with HTTPError or URLError, these are random")

        x = np.asarray(iris[:50], dtype=float)
        y = np.asarray(iris[50:100], dtype=float)

        stats = ddm.distance_statistics(x, y)

        assert_almost_equal(stats.test_statistic, 0.5254, 4)
        assert_almost_equal(stats.distance_correlation, 0.3060479, 4)
        assert_almost_equal(stats.distance_covariance, 0.1025087, 4)
        assert_almost_equal(stats.dvar_x, 0.2712927, 4)
        assert_almost_equal(stats.dvar_y, 0.4135274, 4)
        assert_almost_equal(stats.S, 0.667456, 4)

        test_statistic, _, method = ddm.distance_covariance_test(x, y, B=199, rng=rs)

        assert_almost_equal(test_statistic, 0.5254, 4)
        assert method == "emp"

    @USES_NETWORK
    def test_results_on_the_quakes_dataset(self):
        """
        R code:
        ------

        > data("quakes")
        > x = quakes[1:50, 1:3]
        > y = quakes[51:100, 1:3]
        > dcov.test(x, y, R=200)

            dCov independence test (permutation test)

        data:  index 1, replicates 200
        nV^2 = 45046, p-value = 0.4577
        sample estimates:
            dCov
        30.01526
        """
        rs = np.random.RandomState(34784723)
        try:
            quakes = get_rdataset("quakes").data.values[:, :3]
        except IGNORED_EXCEPTIONS:
            pytest.skip("Failed with HTTPError or URLError, these are random")

        x = np.asarray(quakes[:50], dtype=float)
        y = np.asarray(quakes[50:100], dtype=float)

        stats = ddm.distance_statistics(x, y)

        assert_almost_equal(np.round(stats.test_statistic), 45046, 0)
        assert_almost_equal(stats.distance_correlation, 0.1894193, 4)
        assert_almost_equal(stats.distance_covariance, 30.01526, 4)
        assert_almost_equal(stats.dvar_x, 170.1702, 4)
        assert_almost_equal(stats.dvar_y, 147.5545, 4)
        assert_almost_equal(stats.S, 52265, 0)

        test_statistic, _, method = ddm.distance_covariance_test(x, y, B=199, rng=rs)

        assert_almost_equal(np.round(test_statistic), 45046, 0)
        assert method == "emp"

    def test_dcor(self):
        assert_almost_equal(ddm.distance_correlation(self.x, self.y), self.dcor_exp, 4)

    def test_dcov(self):
        assert_almost_equal(ddm.distance_covariance(self.x, self.y), self.dcov_exp, 4)

    def test_dvar(self):
        assert_almost_equal(ddm.distance_variance(self.x), self.dvar_x_exp, 4)


def _macro_xy():
    d = macrodata.load_pandas().data
    ggdp = 400 * np.diff(np.log(d["realgdp"].to_numpy()))
    x = np.column_stack([ggdp, d["realint"].to_numpy()[:-1]])[:40]
    return x, d[["infl", "tbilrate"]].to_numpy()[:40]


@pytest.mark.parametrize("case, method", [("macro", "asym"), ("long", "auto")])
def test_asymptotic_pvalue_r(case, method):
    # R dcortools::distcov.test(method="conservativesz"), the test of Szekely,
    # Rizzo and Bakirov (2007), which has a chi2(1) p-value for the square of
    # the statistic here
    if case == "macro":
        x, y = _macro_xy()
    else:
        # more than 500 observations, method="auto" uses the asymptotic p-value
        k = np.arange(1, 601)
        x = np.cos(k)
        y = np.cos(np.sqrt(2) * k) + 0.3 * x**2
    _, pvalue, chosen = ddm.distance_covariance_test(x, y, method=method)
    assert chosen == "asym"
    expected = r_values("distance_covariance_test")[f"{case} asym"][1]
    assert_allclose(pvalue, expected, rtol=1e-10)


def test_permutation_pvalue_r():
    # R energy::dcov.test with 199999 permutations
    x, y = _macro_xy()
    n_perm = 3999
    stat, pvalue, _ = ddm.distance_covariance_test(
        x, y, method="emp", B=n_perm, rng=np.random.default_rng(20261229)
    )
    expected = r_values("distance_covariance_test")["macro emp"]
    assert_allclose(stat, expected[0], rtol=1e-10)
    # 4 standard errors of the simulated p-value, about 0.014
    std_err = np.sqrt(expected[1] * (1 - expected[1]) / n_perm)
    assert_allclose(pvalue, expected[1], rtol=0, atol=4 * std_err)


@pytest.mark.parametrize("which", ["x", "y"])
def test_distance_statistics_non_numeric_with_distances_warns(which):
    words = np.array("a bb ccc dddd eeeee ffffff a bbb cc ddddd".split())
    length = np.array([len(w) for w in words], dtype=float)
    dist = np.abs(length[:, None] - length[None, :])
    other = length + np.random.default_rng(31).standard_normal(10)
    if which == "x":
        args, kwds = (words, other), {"x_dist": dist}
        expected = ddm.distance_statistics(length, other)
    else:
        args, kwds = (other, words.tolist()), {"y_dist": dist}
        expected = ddm.distance_statistics(other, length)
    with pytest.warns(FutureWarning, match="will raise a ValueError"):
        res = ddm.distance_statistics(*args, **kwds)
    assert_allclose(res, expected)
    # without the distances the observations are needed
    with pytest.raises(ValueError, match="could not convert"):
        ddm.distance_statistics(*args)
