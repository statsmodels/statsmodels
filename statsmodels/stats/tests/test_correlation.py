import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.stats.correlation_tools import (
    GaussianMultivariateKernel,
    kernel_covariance,
)
from statsmodels.tools.sm_exceptions import SpecificationWarning

from .results.results_covariance_tools import data as data_cov, results_r


def _kernel_data():
    # three independent copies of a 2-dimensional process at locations 0..3
    rng = np.random.default_rng(4415)
    exog = rng.standard_normal((12, 2))
    loc = np.tile(np.arange(4.0), 3)
    groups = np.repeat([10, 20, 30], 4)
    return exog, loc, groups


def test_kernel_covariance_bandwidth_vector():
    # C(x, y) is the kernel weighted average of the products of all pairs of
    # observations within a group; with one location column the Gaussian
    # kernel is exp(-(x - loc)**2 / (2 * bw**2)) / bw
    exog, loc, groups = _kernel_data()
    bw = 0.8

    def kern(x):
        return np.exp(-((x - loc) ** 2) / (2 * bw**2)) / bw

    def cov_by_hand(x, y):
        kx, ky = kern(x), kern(y)
        num, den = np.zeros((2, 2)), 0.0
        for g in np.unique(groups):
            idx = np.flatnonzero(groups == g)
            for j1 in idx:
                for j2 in idx:
                    num += kx[j1] * ky[j2] * np.outer(exog[j1], exog[j2])
                    den += kx[j1] * ky[j2]
        return num / den

    kernel = GaussianMultivariateKernel()
    kernel.set_bandwidth(np.array([bw]))
    assert_allclose(kernel.call(0.5, loc[:, None]), kern(0.5), rtol=1e-12)

    # a 1-d loc is a single location column
    for loc_arg in (loc, loc[:, None]):
        cv = kernel_covariance(exog, loc_arg, groups, bw=np.array([bw]))
        for x, y in [(0.0, 0.0), (0.5, 2.0), (3.0, 1.0)]:
            assert_allclose(cv(x, y), cov_by_hand(x, y), rtol=1e-12)


def test_gaussian_kernel_product():
    # The multivariate Gaussian kernel is the product of the univariate
    # kernels. The univariate kernels were summed, so that a location far
    # away in one dimension still got a large weight.
    rng = np.random.default_rng(4417)
    loc = rng.standard_normal((6, 2))
    x = np.array([0.3, -0.2])
    bw = np.array([0.8, 1.5])
    kernel = GaussianMultivariateKernel()
    kernel.set_bandwidth(bw)
    expected = np.ones(6)
    for j in range(2):
        kernel_j = GaussianMultivariateKernel()
        kernel_j.set_bandwidth(bw[j : j + 1])
        expected *= kernel_j.call(x[j], loc[:, j : j + 1])
    assert_allclose(kernel.call(x, loc), expected, rtol=1e-12)
    dist2 = (((x - loc) / bw) ** 2).sum(1)
    expected = np.exp(-dist2 / 2) / bw.prod()
    assert_allclose(kernel.call(x, loc), expected, rtol=1e-12)

    kernel.set_bandwidth(np.ones(2))
    assert kernel.call(np.zeros(2), np.array([[0.0, 100.0]]))[0] < 1e-100


def test_kernel_covariance_two_location_columns():
    # kernel_covariance with the product kernel, against a computation by
    # hand as in test_kernel_covariance_bandwidth_vector
    rng = np.random.default_rng(4418)
    exog = rng.standard_normal((12, 2))
    loc = rng.uniform(0, 3, size=(12, 2))
    groups = np.repeat([10, 20, 30], 4)
    bw = np.array([0.8, 1.2])

    def kern(x):
        return np.exp(-(((x - loc) / bw) ** 2).sum(1) / 2) / bw.prod()

    def cov_by_hand(x, y):
        kx, ky = kern(x), kern(y)
        num, den = np.zeros((2, 2)), 0.0
        for g in np.unique(groups):
            idx = np.flatnonzero(groups == g)
            for j1 in idx:
                for j2 in idx:
                    num += kx[j1] * ky[j2] * np.outer(exog[j1], exog[j2])
                    den += kx[j1] * ky[j2]
        return num / den

    cv = kernel_covariance(exog, loc, groups, bw=bw)
    for x, y in [([0.5, 1.0], [2.0, 0.5]), ([1.5, 1.5], [1.5, 1.5])]:
        x, y = np.array(x), np.array(y)
        assert_allclose(cv(x, y), cov_by_hand(x, y), rtol=1e-12)


def test_kernel_covariance_bandwidth_too_long():
    # with one location column the kernel was applied once for each element
    exog, loc, groups = _kernel_data()
    cv = kernel_covariance(exog, loc, groups, bw=[0.8, 0.8])
    with pytest.raises(ValueError, match="bw must have one element or one for each"):
        cv(0.5, 2.0)


def test_kernel_covariance_no_nearby_data():
    # Far outside the locations all kernel weights are zero
    exog, loc, groups = _kernel_data()
    cv = kernel_covariance(exog, loc, groups, bw=np.array([0.01]))
    with pytest.warns(SpecificationWarning, match="Effective sample size is 0"):
        res = cv(100.0, 100.0)
    assert res.shape == (2, 2)
    assert np.isnan(res).all()


def test_kernel_covariance_rows_mismatch():
    exog, loc, groups = _kernel_data()
    with pytest.raises(ValueError, match="same number of rows"):
        kernel_covariance(exog, loc[:-1], groups)
    with pytest.raises(ValueError, match="same number of rows"):
        kernel_covariance(exog, loc, groups[:-1])


def _default_bw(loc, ddof):
    # 0.9 * min(sd, iqr / 1.349) / nobs**0.2 for each column
    q25, q75 = np.percentile(loc, [25, 75], axis=0)
    sd = loc.std(0, ddof=ddof)
    return 0.9 * np.minimum(sd, (q75 - q25) / 1.349) / loc.shape[0] ** 0.2


def test_kernel_set_default_bw(recwarn):
    # The standard deviation decides the bandwidth of the uniform column and
    # the interquartile range that of the heavy tailed one. A list failed.
    rng = np.random.default_rng(4419)
    loc = np.column_stack([rng.standard_t(1, 50), rng.uniform(size=50)])
    bw0 = _default_bw(loc, 0)
    # np.asarray of a DataFrame, as the warning suggests, uses ddof=0
    for loc_arg in (loc, loc.tolist(), np.asarray(pd.DataFrame(loc))):
        kernel = GaussianMultivariateKernel()
        kernel.set_default_bw(loc_arg)
        assert_allclose(kernel.bw, bw0, rtol=1e-13)
        kernel.set_default_bw(loc_arg, bwm=2.5)
        assert_allclose(kernel.bw, 2.5 * bw0, rtol=1e-13)
    assert not [w for w in recwarn if issubclass(w.category, FutureWarning)]

    # pandas input still uses the standard deviation with ddof=1, but warns
    # when the bandwidth changes in statsmodels 0.18.0
    kernel = GaussianMultivariateKernel()
    with pytest.warns(FutureWarning, match="ddof=0 too, which changes the"):
        kernel.set_default_bw(pd.DataFrame(loc))
    assert_allclose(kernel.bw, _default_bw(loc, 1), rtol=1e-13)
    assert kernel.bw[1] > bw0[1]
    with pytest.warns(FutureWarning, match="ddof=0 too, which changes the"):
        kernel.set_default_bw(pd.Series(loc[:, 1]))
    assert_allclose(kernel.bw, _default_bw(loc[:, 1], 1), rtol=1e-13)

    # no change and no warning if the interquartile range decides
    recwarn.clear()
    kernel.set_default_bw(pd.DataFrame(loc[:, :1]))
    assert_allclose(kernel.bw, bw0[:1], rtol=1e-13)
    assert not [w for w in recwarn if issubclass(w.category, FutureWarning)]


def test_kernel_covariance():

    rs = np.random.RandomState(342)

    # Number of independent observations
    ng = 1000

    # Dimension of the process
    p = 3

    # Each component of the process in an AR(r) with 10 values
    # observed on a grid
    r = 0.5
    ii = np.arange(10)
    qm = r ** np.abs(np.subtract.outer(ii, ii))
    qm = np.linalg.cholesky(qm)

    exog, groups, pos = [], [], []
    for j in range(ng):
        pos1 = np.arange(10)[:, None]
        groups1 = j * np.ones(10)

        # The components are independent AR processes
        ex1 = rs.normal(size=(10, 3))

        ex1 = np.dot(qm, ex1)
        pos.append(pos1)
        groups.append(groups1)
        exog.append(ex1)

    groups = np.concatenate(groups)
    pos = np.concatenate(pos, axis=0)
    exog = np.concatenate(exog, axis=0)

    for j in range(4):

        if j == 0:
            kernel = None
            bw = None
        elif j == 1:
            kernel = GaussianMultivariateKernel()
            bw = None
        elif j == 2:
            kernel = GaussianMultivariateKernel()
            bw = 1
        elif j == 3:
            kernel = GaussianMultivariateKernel()
            bw = kernel.set_default_bw(pos)

        cv = kernel_covariance(exog, pos, groups, kernel=kernel, bw=bw)
        assert_allclose(cv(0, 0), np.eye(p), atol=0.1, rtol=0.01)
        assert_allclose(cv(0, 1), 0.5 * np.eye(p), atol=0.1, rtol=0.01)
        assert_allclose(cv(0, 2), 0.25 * np.eye(p), atol=0.1, rtol=0.01)
        assert_allclose(cv(1, 2), 0.5 * np.eye(p), atol=0.1, rtol=0.01)


def test_kernel_bandwidth_sequence():
    # set_bandwidth, and kernel_covariance with a bw that is not a scalar,
    # accept a list or tuple of bandwidths, not only an ndarray
    loc = np.arange(5.0)[:, None]
    expected = np.exp(-((0.5 - loc[:, 0]) ** 2) / (2 * 0.8**2)) / 0.8
    rng = np.random.default_rng(4416)
    exog = rng.standard_normal((15, 2))
    loc3 = np.tile(np.arange(5.0), 3)
    groups = np.repeat([0, 1, 2], 5)
    cv_ref = kernel_covariance(exog, loc3, groups, bw=np.array([0.8]))
    for bw in ([0.8], (0.8,), np.array([0.8])):
        kernel = GaussianMultivariateKernel()
        kernel.set_bandwidth(bw)
        assert_allclose(kernel.call(0.5, loc), expected, rtol=1e-12)
        cv = kernel_covariance(exog, loc3, groups, bw=bw)
        assert_allclose(cv(0.5, 2.0), cv_ref(0.5, 2.0), rtol=1e-12)


@pytest.mark.parametrize("case", ["bw", "one_location", "default", "scaled"])
def test_kernel_covariance_r(case):
    # R np::npreg, the local constant regression with Gaussian kernel of the
    # products of all pairs of observations within a group on their locations
    res = results_r["kernel"]
    loc = data_cov[["loc1", "loc2"]].to_numpy()
    point = np.array(res["pt1"]).reshape(2, 2)
    if case == "one_location":
        loc, point = loc[:, :1], np.array(res["pt_uni"])
        bw, name = [res["bw_uni"]], "cov_uni"
    else:
        bw, name = {
            "bw": (res["bw"], "cov1"),
            "default": (None, "cov_default"),
            "scaled": (2, "cov_scaled"),
        }[case]
    cov = kernel_covariance(data_cov[["y1", "y2"]], loc, data_cov["group"], bw=bw)
    assert_allclose(cov(*point), res[name], rtol=1e-10)


def test_kernel_set_default_bw_r():
    # R bw.nrd0, 0.9 * min(sd, IQR / 1.34) * nobs**-0.2. statsmodels divides by nobs
    # and not nobs - 1 in sd, and the IQR by 1.349. The sd is the smaller one for
    # the first column and the IQR for the second.
    kernel = GaussianMultivariateKernel()
    kernel.set_default_bw(data_cov[["loc1", "y2"]].to_numpy())
    nobs = len(data_cov)
    factor = [np.sqrt((nobs - 1) / nobs), 1.34 / 1.349]
    expected = np.array(results_r["kernel"]["nrd0_mixed"]) * factor
    assert_allclose(kernel.bw, expected, rtol=1e-12)


_ID_DIST = np.abs(np.subtract.outer(np.arange(30), np.arange(30))).astype(float)


class _LookupKernel(GaussianMultivariateKernel):
    # distances are looked up by the location id
    def set_default_bw(self, loc, bwm=None):
        self.bw = 5.0

    def call(self, x, loc):
        index = loc[:, 0]
        if index.dtype.kind in "OSU":
            index = index.astype(int)
        return np.exp(-_ID_DIST[x, index] / self.bw)


@pytest.mark.parametrize("convert", [np.int8, np.intp, np.uint16, str])
def test_kernel_covariance_kernel_needs_ids(convert):
    rng = np.random.default_rng(12)
    exog = rng.standard_normal((30, 2))
    groups = np.repeat(np.arange(6), 5)
    loc = np.array([convert(i) for i in range(30)])

    # the weighted average of the products of all pairs of the groups
    weights = np.exp(-_ID_DIST / 5.0)
    same = groups[:, None] == groups
    w = np.outer(weights[3], weights[7]) * same
    expected = exog.T @ w @ exog / w.sum()

    def estimate():
        cov = kernel_covariance(exog, loc, groups, kernel=_LookupKernel())
        return cov(3, 7)

    with pytest.warns(FutureWarning, match="needs integer or string loc"):
        result = estimate()
    assert_allclose(result, expected)


def test_kernel_covariance_string_loc_without_kernel():
    rng = np.random.default_rng(12)
    exog = rng.standard_normal((10, 2))
    loc = np.array(list("abcdefghij"))
    with pytest.raises(ValueError, match="could not convert"):
        kernel_covariance(exog, loc, np.repeat(np.arange(2), 5))
