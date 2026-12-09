from statsmodels.compat.platform import PLATFORM_WIN32

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest

from statsmodels.multivariate.pca import PCA, pca
from statsmodels.multivariate.tests.results.datamlw import (
    data,
    princomp1,
    princomp2,
)
from statsmodels.tools.sm_exceptions import EstimationWarning, ValueWarning

DECIMAL_5 = 0.00001


class TestPCA:
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState()
        rs.seed(1234)
        k = 3
        n = 100
        t = 200
        lam = 2

        norm_rng = rs.standard_normal
        e = norm_rng((t, n))
        f = norm_rng((t, k))
        b = rs.standard_gamma(lam, size=(k, n)) / lam
        cls.x = f.dot(b) + e
        cls.x_copy = cls.x + 0.0
        cls.rs = rs

        k = 3
        n = 300
        t = 200
        lam = 2

        norm_rng = rs.standard_normal
        e = norm_rng((t, n))
        f = norm_rng((t, k))
        b = rs.standard_gamma(lam, size=(k, n)) / lam
        cls.x_wide = f.dot(b) + e

    @pytest.mark.smoke
    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_smoke_plot_and_repr(self, close_figures):
        pc = PCA(self.x)
        pc.plot_scree()
        pc.plot_scree(ncomp=10)
        pc.plot_scree(log_scale=False)
        pc.plot_scree(cumulative=True)
        pc.plot_rsquare()
        pc.plot_rsquare(ncomp=5)
        # Additional smoke test
        pc.__repr__()
        pc = PCA(self.x, standardize=False)
        pc.__repr__()
        pc = PCA(self.x, standardize=False, demean=False)
        pc.__repr__()
        pc = PCA(self.x, ncomp=2, gls=True)
        assert "GLS" in pc.__repr__()
        # Check data for no changes
        assert_equal(self.x, pc.data)

    def test_eig_svd_equiv(self):
        # Test leading components since the tail end can differ
        pc_eig = PCA(self.x)
        pc_svd = PCA(self.x, method="svd")

        assert_allclose(pc_eig.projection, pc_svd.projection)
        assert_allclose(np.abs(pc_eig.factors[:, :2]), np.abs(pc_svd.factors[:, :2]))
        assert_allclose(np.abs(pc_eig.coeff[:2, :]), np.abs(pc_svd.coeff[:2, :]))
        assert_allclose(pc_eig.eigenvals, pc_svd.eigenvals)
        assert_allclose(
            np.abs(pc_eig.eigenvecs[:, :2]), np.abs(pc_svd.eigenvecs[:, :2])
        )

        pc_svd = PCA(self.x, method="svd", ncomp=2)
        pc_nipals = PCA(self.x, method="nipals", ncomp=2)
        assert_allclose(
            np.abs(pc_nipals.factors), np.abs(pc_svd.factors), atol=DECIMAL_5
        )
        assert_allclose(np.abs(pc_nipals.coeff), np.abs(pc_svd.coeff), atol=DECIMAL_5)
        assert_allclose(pc_nipals.eigenvals, pc_svd.eigenvals, atol=DECIMAL_5)
        assert_allclose(
            np.abs(pc_nipals.eigenvecs), np.abs(pc_svd.eigenvecs), atol=DECIMAL_5
        )
        # Check data for no changes
        assert_equal(self.x, pc_svd.data)
        # Check data for no changes
        assert_equal(self.x, pc_eig.data)
        # Check data for no changes
        assert_equal(self.x, pc_nipals.data)

    def test_options(self):
        pc = PCA(self.x)
        pc_no_norm = PCA(self.x, normalize=False)
        assert_allclose(
            pc.factors.dot(pc.coeff), pc_no_norm.factors.dot(pc_no_norm.coeff)
        )
        princomp = pc.factors
        assert_allclose(princomp.T.dot(princomp), np.eye(100), atol=1e-5)
        weights = pc_no_norm.coeff
        assert_allclose(weights.T.dot(weights), np.eye(100), atol=1e-5)

        pc_10 = PCA(self.x, ncomp=10)
        assert_allclose(pc.factors[:, :10], pc_10.factors)
        assert_allclose(pc.coeff[:10, :], pc_10.coeff)
        assert_allclose(pc.rsquare[: (10 + 1)], pc_10.rsquare)
        assert_allclose(pc.eigenvals[:10], pc_10.eigenvals)
        assert_allclose(pc.eigenvecs[:, :10], pc_10.eigenvecs)

        pc = PCA(self.x, standardize=False, normalize=False)
        mu = self.x.mean(0)
        xdm = self.x - mu
        xpx = xdm.T.dot(xdm)
        val, vec = np.linalg.eigh(xpx)
        ind = np.argsort(val)
        ind = ind[::-1]
        val = val[ind]
        vec = vec[:, ind]
        assert_allclose(xdm, pc.transformed_data)
        assert_allclose(val, pc.eigenvals)
        assert_allclose(np.abs(vec), np.abs(pc.eigenvecs))
        assert_allclose(np.abs(pc.factors), np.abs(xdm.dot(vec)))
        assert_allclose(pc.projection, xdm + mu)

        pc = PCA(self.x, standardize=False, demean=False, normalize=False)
        x = self.x
        xpx = x.T.dot(x)
        val, vec = np.linalg.eigh(xpx)
        ind = np.argsort(val)
        ind = ind[::-1]
        val = val[ind]
        vec = vec[:, ind]
        assert_allclose(x, pc.transformed_data)
        assert_allclose(val, pc.eigenvals)
        assert_allclose(np.abs(vec), np.abs(pc.eigenvecs))
        assert_allclose(np.abs(pc.factors), np.abs(x.dot(vec)))

    def test_against_reference(self):
        # Test against MATLAB, which by default demeans but does not standardize
        x = data.xo / 1000.0
        pc = PCA(x, normalize=False, standardize=False)

        ref = princomp1
        assert_allclose(np.abs(pc.factors), np.abs(ref.factors))
        assert_allclose(pc.factors.dot(pc.coeff) + x.mean(0), x)
        assert_allclose(np.abs(pc.coeff), np.abs(ref.coef.T))
        assert_allclose(pc.factors.dot(pc.coeff), ref.factors.dot(ref.coef.T))

        pc = PCA(x[:20], normalize=False, standardize=False)
        mu = x[:20].mean(0)
        ref = princomp2
        assert_allclose(np.abs(pc.factors), np.abs(ref.factors))
        assert_allclose(pc.factors.dot(pc.coeff) + mu, x[:20])
        assert_allclose(np.abs(pc.coeff), np.abs(ref.coef.T))
        assert_allclose(pc.factors.dot(pc.coeff), ref.factors.dot(ref.coef.T))

    @pytest.mark.thread_unsafe(reason="Issues and checks warnings")
    def test_warnings(self):
        with pytest.warns(ValueWarning, match="The requested number of components"):
            PCA(self.x, ncomp=300)

        rs = self.rs
        x = rs.standard_normal((200, 1)) * np.ones(200)
        with pytest.warns(EstimationWarning, match="Only"):
            PCA(x, method="eig")

    def test_errors(self):
        with pytest.raises(ValueError):
            PCA(self.x, method="unknown")
        with pytest.raises(ValueError):
            PCA(self.x, missing="unknown")
        with pytest.raises(ValueError):
            PCA(self.x, tol=2.0)
        with pytest.raises(ValueError):
            PCA(np.nan * np.ones((200, 100)), tol=2.0)

    @pytest.mark.thread_unsafe(reason="Uses matplotlib")
    @pytest.mark.matplotlib
    def test_pandas(self, close_figures):
        pc = PCA(pd.DataFrame(self.x))
        pc1 = PCA(self.x)
        assert_allclose(pc.factors.values, pc1.factors)
        pc.plot_scree()
        pc.plot_scree(ncomp=10)
        pc.plot_scree(log_scale=False)
        pc.plot_rsquare()
        pc.plot_rsquare(ncomp=5)
        pc.project(2)
        PCA(pd.DataFrame(self.x), ncomp=4, gls=True)
        PCA(pd.DataFrame(self.x), ncomp=4, standardize=False)

    def test_gls_and_weights(self):
        with pytest.raises(ValueError):
            PCA(self.x, gls=True)
        with pytest.raises(ValueError):
            PCA(self.x, weights=np.array([1.0, 1.0]))

        # Pre-standardize to make comparison simple
        x = self.x - self.x.mean(0)
        x = x / (x**2.0).mean(0)
        pc_gls = PCA(x, ncomp=1, standardize=False, demean=False, gls=True)
        pc = PCA(x, ncomp=1, standardize=False, demean=False)
        errors = x - pc.projection
        var = (errors**2.0).mean(0)
        weights = 1.0 / var
        weights = weights / np.sqrt((weights**2.0).mean())

        assert_allclose(weights, pc_gls.weights)
        assert_equal(x, pc_gls.data)
        assert_equal(x, pc.data)

        # Checking against manual (2 steps) GLS calculation
        pc_gls_manual = PCA(x * np.sqrt(weights), ncomp=1, standardize=False, demean=False)
        assert_allclose(x * np.sqrt(weights), pc_gls.transformed_data)
        assert_allclose(np.abs(pc_gls_manual.factors), np.abs(pc_gls.factors))
        assert_allclose(np.abs(pc_gls_manual.loadings), np.abs(pc_gls.loadings))

        pc_weights = PCA(x, ncomp=1, standardize=False, demean=False, weights=weights)

        assert_allclose(weights, pc_weights.weights)
        assert_allclose(pc_gls.transformed_data, pc_weights.transformed_data)
        assert_allclose(np.abs(pc_weights.factors), np.abs(pc_gls.factors))
        assert_allclose(pc_gls.loadings, pc_weights.loadings)

    @pytest.mark.slow
    def test_wide(self):
        pc = PCA(self.x_wide)
        assert_equal(pc.factors.shape[1], self.x_wide.shape[0])
        assert_equal(pc.eigenvecs.shape[1], min(np.array(self.x_wide.shape)))

        pc = PCA(pd.DataFrame(self.x_wide))
        assert_equal(pc.factors.shape[1], self.x_wide.shape[0])
        assert_equal(pc.eigenvecs.shape[1], min(np.array(self.x_wide.shape)))

    def test_projection(self):
        pc = PCA(self.x, ncomp=5)
        mu = self.x.mean(0)
        demean_x = self.x - mu
        coef = np.linalg.pinv(pc.factors).dot(demean_x)
        direct = pc.factors.dot(coef)
        assert_allclose(pc.projection, direct + mu)

        pc = PCA(self.x, standardize=False, ncomp=5)
        coef = np.linalg.pinv(pc.factors).dot(demean_x)
        direct = pc.factors.dot(coef)
        assert_allclose(pc.projection, direct + mu)

        pc = PCA(self.x, standardize=False, demean=False, ncomp=5)
        coef = np.linalg.pinv(pc.factors).dot(self.x)
        direct = pc.factors.dot(coef)
        assert_allclose(pc.projection, direct)

        pc = PCA(self.x, ncomp=5, gls=True)
        mu = self.x.mean(0)
        demean_x = self.x - mu
        coef = np.linalg.pinv(pc.factors).dot(demean_x)
        direct = pc.factors.dot(coef)
        assert_allclose(pc.projection, direct + mu)

        pc = PCA(self.x, standardize=False, ncomp=5)
        coef = np.linalg.pinv(pc.factors).dot(demean_x)
        direct = pc.factors.dot(coef)
        assert_allclose(pc.projection, direct + mu)

        pc = PCA(self.x, standardize=False, demean=False, ncomp=5, gls=True)
        coef = np.linalg.pinv(pc.factors).dot(self.x)
        direct = pc.factors.dot(coef)
        assert_allclose(pc.projection, direct)

        # Test error for too many factors
        project = pc.project
        with pytest.raises(ValueError):
            project(6)

    @pytest.mark.skipif(PLATFORM_WIN32, reason="Windows 32-bit")
    def test_replace_missing(self):
        x = self.x.copy()
        x[::5, ::7] = np.nan

        pc = PCA(x, missing="drop-row")
        x_dropped_row = x[np.logical_not(np.any(np.isnan(x), 1))]
        pc_dropped = PCA(x_dropped_row)
        assert_allclose(pc.projection, pc_dropped.projection)
        assert_equal(x, pc.data)

        pc = PCA(x, missing="drop-col")
        x_dropped_col = x[:, np.logical_not(np.any(np.isnan(x), 0))]
        pc_dropped = PCA(x_dropped_col)
        assert_allclose(pc.projection, pc_dropped.projection)
        assert_equal(x, pc.data)

        pc = PCA(x, missing="drop-min")
        if x_dropped_row.size > x_dropped_col.size:
            x_dropped_min = x_dropped_row
        else:
            x_dropped_min = x_dropped_col
        pc_dropped = PCA(x_dropped_min)
        assert_allclose(pc.projection, pc_dropped.projection)
        assert_equal(x, pc.data)

        pc = PCA(x, ncomp=3, missing="fill-em")
        missing = np.isnan(x)
        mu = np.nanmean(x, axis=0)
        errors = x - mu
        sigma = np.sqrt(np.nanmean(errors**2, axis=0))
        x_std = errors / sigma
        x_std[missing] = 0.0
        last = x_std[missing]
        delta = 1.0
        count = 0
        while delta > 5e-8:
            pc_temp = PCA(x_std, ncomp=3, standardize=False, demean=False)
            x_std[missing] = pc_temp.projection[missing]
            current = x_std[missing]
            diff = current - last
            delta = np.sqrt(np.sum(diff**2)) / np.sqrt(np.sum(current**2))
            last = current
            count += 1
        x = self.x + 0.0
        projection = pc_temp.projection * sigma + mu
        x[missing] = projection[missing]
        assert_allclose(pc._adjusted_data, x)
        # Check data for no changes
        assert_equal(self.x, self.x_copy)

        x = self.x
        pc = PCA(x)
        pc_dropped = PCA(x, missing="drop-row")
        assert_allclose(pc.projection, pc_dropped.projection, atol=DECIMAL_5)

        pc_dropped = PCA(x, missing="drop-col")
        assert_allclose(pc.projection, pc_dropped.projection, atol=DECIMAL_5)

        pc_dropped = PCA(x, missing="drop-min")
        assert_allclose(pc.projection, pc_dropped.projection, atol=DECIMAL_5)

        pc = PCA(x, ncomp=3)
        pc_dropped = PCA(x, ncomp=3, missing="fill-em")
        assert_allclose(pc.projection, pc_dropped.projection, atol=DECIMAL_5)

        # Test too many missing for missing='fill-em'
        x = self.x.copy()
        x[:, :] = np.nan
        with pytest.raises(ValueError):
            PCA(x, missing="drop-row")
        with pytest.raises(ValueError):
            PCA(x, missing="drop-col")
        with pytest.raises(ValueError):
            PCA(x, missing="drop-min")
        with pytest.raises(ValueError):
            PCA(x, missing="fill-em")

    def test_rsquare(self):
        x = self.x + 0.0
        mu = x.mean(0)
        x_demean = x - mu
        std = np.std(x, 0)
        x_std = x_demean / std

        pc = PCA(self.x)
        nvar = x.shape[1]
        rsquare = np.zeros(nvar + 1)
        tss = np.sum(x_std**2)
        for i in range(nvar + 1):
            errors = x_std - pc.project(i, transform=False, unweight=False)
            rsquare[i] = 1.0 - np.sum(errors**2) / tss
        assert_allclose(rsquare, pc.rsquare)

        pc = PCA(self.x, standardize=False)
        tss = np.sum(x_demean**2)
        for i in range(nvar + 1):
            errors = x_demean - pc.project(i, transform=False, unweight=False)
            rsquare[i] = 1.0 - np.sum(errors**2) / tss
        assert_allclose(rsquare, pc.rsquare)

        pc = PCA(self.x, standardize=False, demean=False)
        tss = np.sum(x**2)
        for i in range(nvar + 1):
            errors = x - pc.project(i, transform=False, unweight=False)
            rsquare[i] = 1.0 - np.sum(errors**2) / tss
        assert_allclose(rsquare, pc.rsquare)

    @pytest.mark.slow
    def test_missing_dataframe(self):
        x = self.x.copy()
        x[::5, ::7] = np.nan
        pc = PCA(x, ncomp=3, missing="fill-em")

        x = pd.DataFrame(x)
        pc_df = PCA(x, ncomp=3, missing="fill-em")
        assert_allclose(pc.coeff, pc_df.coeff)
        assert_allclose(pc.factors, pc_df.factors)

        pc_df_nomissing = PCA(pd.DataFrame(self.x.copy()), ncomp=3)
        assert isinstance(pc_df.coeff, type(pc_df_nomissing.coeff))
        assert isinstance(pc_df.data, type(pc_df_nomissing.data))
        assert isinstance(pc_df.eigenvals, type(pc_df_nomissing.eigenvals))
        assert isinstance(pc_df.eigenvecs, type(pc_df_nomissing.eigenvecs))

        x = self.x.copy()
        x[::5, ::7] = np.nan
        x_df = pd.DataFrame(x)
        pc = PCA(x, missing="drop-row")
        pc_df = PCA(x_df, missing="drop-row")
        assert_allclose(pc.coeff, pc_df.coeff)
        assert_allclose(pc.factors, pc_df.factors)

        pc = PCA(x, missing="drop-col")
        pc_df = PCA(x_df, missing="drop-col")
        assert_allclose(pc.coeff, pc_df.coeff)
        assert_allclose(pc.factors, pc_df.factors)

        pc = PCA(x, missing="drop-min")
        pc_df = PCA(x_df, missing="drop-min")
        assert_allclose(pc.coeff, pc_df.coeff)
        assert_allclose(pc.factors, pc_df.factors)

    def test_equivalence(self):
        x = self.x.copy()
        assert_allclose(PCA(x).factors, pca(x)[0])

    def test_equivalence_full_matrices(self):
        x = self.x.copy()
        pca_true = PCA(x, svd_full_matrices=True)
        svd_full_matrices_true = pca_true.factors
        assert pca_true._svd_full_matrices
        pca_false = PCA(x)
        svd_full_matrices_false = pca_false.factors
        assert not pca_false._svd_full_matrices
        assert_allclose(svd_full_matrices_true, svd_full_matrices_false)


def test_missing():
    data = np.empty((200, 50))
    data[0, 0] = np.nan
    with pytest.raises(ValueError, match="data contains non-finite values"):
        PCA(data)


def test_too_many_missing():
    rs = np.random.RandomState(83429421)
    data = rs.standard_normal((200, 50))
    data[0, :-3] = np.nan
    with pytest.raises(ValueError):
        PCA(data, ncomp=5, missing="drop-col")
    p = PCA(data, missing="drop-min")
    assert max(p.factors.shape) == max(data.shape) - 1


def test_prepare_data_all_nan():
    # GH: _prepare_data's all-NaN branch did
    # `return np.empty(adj_data.shape[1]).fill(np.nan)`, but ndarray.fill()
    # mutates in place and returns None, so the branch returned None
    # instead of a NaN-filled array.
    rs = np.random.RandomState(0)
    data = rs.standard_normal((10, 4))
    p = PCA(data)
    p._adjusted_data = np.full_like(data, np.nan)

    result = p._prepare_data()
    assert result is not None
    assert result.shape == (4,)
    assert np.all(np.isnan(result))


def test_gls_warning():
    rs = np.random.RandomState(83429421)
    data = rs.standard_normal((400, 200))
    data[:, 1:] = data[:, :1] + 0.01 * data[:, 1:]
    with pytest.warns(EstimationWarning, match="Many series are being down weighted"):
        factors = PCA(data, ncomp=2, gls=True).factors
    assert factors.shape == (data.shape[0], 2)


def test_pca_ncomp_validation():
    # a non-positive ncomp used to slice silently, e.g. returning 4 factors
    # for ncomp=-1 on a 30x5 dataset
    rs = np.random.RandomState(12345)
    data = rs.standard_normal((30, 5))
    with pytest.raises(ValueError, match="ncomp must be a positive integer"):
        PCA(data, ncomp=-1)
    with pytest.raises(ValueError, match="ncomp must be a positive integer"):
        PCA(data, ncomp=0)
    with pytest.raises(TypeError, match="ncomp"):
        PCA(data, ncomp=2.5)
    # the over-maximum warning-and-clamp path is unchanged
    with pytest.warns(ValueWarning):
        res = PCA(data, ncomp=99)
    assert res.factors.shape == (30, 5)


@pytest.mark.parametrize(
    "standardize,demean", [(False, False), (False, True), (True, True)]
)
@pytest.mark.parametrize("method", ["svd", "eig", "nipals"])
def test_weighted_pca_rsquare_and_ic(standardize, demean, method):
    rng = np.random.default_rng(42)
    x = rng.standard_normal((50, 5))
    weights = np.array([10.0, 1.0, 2.5, 0.5, 1.0])
    ncomp = 3 if method == "nipals" else None

    pc_w = PCA(
        x,
        ncomp=ncomp,
        standardize=standardize,
        demean=demean,
        weights=weights,
        method=method,
    )

    if standardize:
        base = (x - x.mean(0)) / x.std(0)
    elif demean:
        base = x - x.mean(0)
    else:
        base = x
    pc_manual = PCA(
        base * np.sqrt(pc_w.weights),
        ncomp=ncomp,
        standardize=False,
        demean=False,
        method=method,
    )

    rtol = 1e-5 if method == "nipals" else 1e-12
    assert_allclose(pc_w.rsquare, pc_manual.rsquare, rtol=rtol)
    ic_rows = x.shape[1] if ncomp is None else ncomp + 1
    assert_allclose(pc_w.ic[:ic_rows], pc_manual.ic[:ic_rows], rtol=rtol)
    assert_allclose(
        pc_w._ess,
        pc_manual._ess,
        rtol=rtol,
        atol=1e-10,  # full-rank _ess[-1] rounding noise near 0 (<= 2.3e-13)
    )
    assert_allclose(
        pc_w._ess_indiv,
        pc_manual._ess_indiv,
        rtol=rtol,
        atol=1e-10,  # full-rank _ess_indiv[-1] rounding noise near 0 (<= 2.0e-13)
    )
    assert_allclose(pc_w._tss_indiv, pc_manual._tss_indiv, rtol=rtol)

    if ncomp is None:
        assert_allclose(pc_w.rsquare[-1], 1.0, rtol=1e-12)
        assert_allclose(
            pc_w._ess[-1],
            0.0,
            atol=1e-10,  # full-rank _ess[-1] rounding noise near 0 (<= 2.3e-13)
        )
    assert np.all(pc_w.rsquare >= -1e-12)  # allow rounding near rsquare[0] == 0.0
    assert np.all(pc_w.rsquare <= 1.0 + 1e-12)  # rsquare[-1] reaches 1.0 + 1.6e-15


def test_weighted_pca_rsquare_bounded_and_nonnegative_ess():
    rng = np.random.default_rng(42)
    x = rng.standard_normal((50, 5))
    x[:, 0] *= 10.0
    weights = np.array([0.01, 1.0, 1.0, 1.0, 1.0])

    pc = PCA(x, standardize=False, demean=False, weights=weights)
    pc_manual = PCA(
        x * np.sqrt(pc.weights), standardize=False, demean=False
    )

    assert_allclose(pc.rsquare, pc_manual.rsquare, rtol=1e-12)
    assert_allclose(pc.rsquare[-1], 1.0, rtol=1e-12)
    assert_allclose(
        pc._ess[-1],
        0.0,
        atol=1e-10,  # full-rank _ess[-1] rounding noise near 0 (~ -2.0e-13)
    )
    assert_allclose(
        pc.ic[: x.shape[1]], pc_manual.ic[: x.shape[1]], rtol=1e-12
    )
    assert_allclose(
        1.0 - pc._ess_indiv / pc._tss_indiv,
        1.0 - pc_manual._ess_indiv / pc_manual._tss_indiv,
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    "standardize,demean", [(True, True), (False, True), (False, False)]
)
def test_gls_pca_rsquare_and_ic(standardize, demean):
    rng = np.random.default_rng(123)
    x = rng.standard_normal((60, 6))

    pc_gls = PCA(x, ncomp=4, standardize=standardize, demean=demean, gls=True)
    if standardize:
        base = (x - x.mean(0)) / x.std(0)
    elif demean:
        base = x - x.mean(0)
    else:
        base = x
    pc_manual = PCA(
        base * np.sqrt(pc_gls.weights),
        ncomp=4,
        standardize=False,
        demean=False,
    )

    assert_allclose(pc_gls.rsquare, pc_manual.rsquare, rtol=1e-12)
    assert_allclose(pc_gls.ic, pc_manual.ic, rtol=1e-12)
    assert_allclose(pc_gls._ess, pc_manual._ess, rtol=1e-12)
    assert_allclose(
        1.0 - pc_gls._ess_indiv / pc_gls._tss_indiv,
        1.0 - pc_manual._ess_indiv / pc_manual._tss_indiv,
        rtol=1e-12,
    )


def test_gls_pca_with_initial_weights():
    rng = np.random.default_rng(7)
    factors = rng.standard_normal((100, 1))
    loadings = np.array([[1.0, 2.0, -1.5, 0.5, 1.2]])
    noise = rng.standard_normal((100, 5)) * np.array([0.1, 0.2, 0.5, 1.0, 2.0])
    x = factors @ loadings + noise
    init_weights = np.array([10.0, 1.0, 1.0, 1.0, 1.0])

    step1 = PCA(
        x, ncomp=1, standardize=False, demean=False, weights=init_weights
    )
    errors = x - step1.project(transform=False, unweight=True)
    var = (errors**2.0).mean(0)
    expected_weights = 1.0 / var
    expected_weights = expected_weights / np.sqrt((expected_weights**2.0).mean())
    expected = PCA(
        x * np.sqrt(expected_weights),
        ncomp=1,
        standardize=False,
        demean=False,
    )

    actual = PCA(
        x,
        ncomp=1,
        standardize=False,
        demean=False,
        weights=init_weights,
        gls=True,
    )

    assert_allclose(actual.weights, expected_weights, rtol=1e-12)
    assert_allclose(actual.rsquare, expected.rsquare, rtol=1e-12)
    assert_allclose(actual.ic, expected.ic, rtol=1e-12)
