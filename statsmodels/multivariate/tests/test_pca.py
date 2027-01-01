from statsmodels.compat.platform import PLATFORM_WIN32

import json
from pathlib import Path
import warnings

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

    @pytest.mark.parametrize(
        "method, label", [("svd", "SVD"), ("eig", "Eigenvalue"), ("nipals", "NIPALS")]
    )
    def test_str_method(self, method, label):
        # the "method: " label was dropped for "svd" and "nipals", and
        # "nipals" was shown as SVD
        pc = PCA(self.x, ncomp=2, method=method)
        assert str(pc).endswith(f"number of components: 2, method: {label})")
        assert repr(pc).endswith(f"method: {label}, id: {hex(id(pc))})")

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


# Reference values for x = data.xo / 1000 (100 x 4), computed with R 4.6.2:
#   prcomp(x, center = TRUE, scale. = FALSE)   -> "cov"
#   prcomp(x, center = TRUE, scale. = TRUE)    -> "cor" (sdev, rotation)
#   princomp(x, cor = TRUE)                    -> "cor" (scores, which use
#                                                 the 1/n standard deviation)
#   prcomp(x, center = FALSE, scale. = FALSE)  -> "raw"
# Scores are the first three rows. Columns are unique only up to sign.
PRCOMP_REFERENCE = {
    "cov": {
        "kwargs": {"standardize": False, "demean": True},
        "divisor": 99,
        "sdev": [
            1.13793360235950569,
            1.06170860122421429,
            0.97304893997251374,
            0.81172803998863241,
        ],
        "rotation": [
            [0.65989917631713513, 0.22621848650963150, -0.58828334724130682,
             -0.40899997165748259],
            [0.15824945056105200, 0.31894199488950004, 0.71689623797385094,
             -0.59941045976189866],
            [-0.34887663627849147, 0.90294049788531983, -0.17151017930575330,
             0.18321519678270431],
            [0.64635538301471351, 0.17832458477677571, 0.33251578268108023,
             0.66321815082224789],
        ],
        "scores": [
            [-0.83487832815383278, -1.75681522344644292, -0.50882660928948475,
             -0.596614665110449915],
            [-0.18695786699252692, -0.10732909330421916, 0.23971799542553474,
             -0.754682869468535023],
            [-0.57403949255604103, -0.39667006607543454, -0.79278380942170046,
             0.026526218813287206],
        ],
    },
    "cor": {
        "kwargs": {"standardize": True},
        "divisor": 100,
        "sdev": [
            1.13388365718642081,
            1.03728206115227528,
            0.97783507603502839,
            0.82594935780155787,
        ],
        "rotation": [
            [-0.56667917267336354, 0.294386848834576664, -0.572782728552619691,
             -0.51393680969871747],
            [-0.36063518043287901, -0.701011045747243378, 0.408942033592770926,
             -0.45966530599503586],
            [0.16161780145379229, -0.649026905051254044, -0.705020651863792813,
             0.23577456015945825],
            [-0.72297764014222476, -0.026152886899823979, 0.087362689280822747,
             0.68482634213558635],
        ],
        "scores": [
            [-1.33961974070410594, 1.25910960030858443, -0.67124996004330417,
             0.734501895782097347],
            [-0.15237942083665107, -0.27277383589529597, -0.32663622263861281,
             0.726279186735478310],
            [-0.82308384919162114, 0.63042728299445272, 0.39573042651635315,
             0.080679419102442029],
        ],
    },
    "raw": {
        "kwargs": {"standardize": False, "demean": False},
        "divisor": 99,
        "sdev": [
            1.13967482709774548,
            1.06187933008978064,
            0.97338223461317397,
            0.81897584856398831,
        ],
        "rotation": [
            [0.65431263343261215, 0.21813999508827844, -0.59591860366699689,
             -0.41130394853069779],
            [0.15722280272414713, 0.31703935329000649, 0.70938745612391174,
             -0.60953791995499662],
            [-0.34126981680039742, 0.90574512715967537, -0.17055664828928691,
             0.18458360298750981],
            [0.65627043219626091, 0.17755775295616716, 0.33550094578398271,
             0.65209008546990066],
        ],
        "scores": None,
    },
}


def _column_signs(actual, expected):
    """Signs that align the columns of actual with those of expected"""
    return np.sign(np.sum(np.asarray(actual) * np.asarray(expected), axis=0))


def _assert_close(actual, desired, rtol=1e-10):
    """Compare values that reach the result through another code path"""
    desired = np.asarray(desired)
    # another input form can reach BLAS with another memory layout, so the
    # values agree to rounding, not bit for bit: rtol set by the conditioning,
    # atol on the scale of the array for the elements near 0
    assert_allclose(actual, desired, rtol=rtol, atol=rtol * np.max(np.abs(desired)))


@pytest.mark.parametrize("method", ["svd", "eig", "nipals"])
@pytest.mark.parametrize("case", ["cov", "cor", "raw"])
def test_pca_against_prcomp(case, method):
    ref = PRCOMP_REFERENCE[case]
    x = data.xo / 1000.0
    # A tight NIPALS tolerance, so that all methods match to the same precision
    pc = PCA(
        x, normalize=False, method=method, tol=1e-13, max_iter=10000, **ref["kwargs"]
    )
    rotation = np.array(ref["rotation"])
    signs = _column_signs(pc.loadings, rotation)
    # unit-norm columns: atol on the scale of the norm, for elements near 0
    assert_allclose(pc.loadings * signs, rotation, rtol=1e-9, atol=1e-11)
    assert_allclose(pc.eigenvecs, pc.loadings, rtol=1e-14)
    # eigenvalues of X'X: prcomp's sdev ** 2 times n - 1 (n for the
    # correlation case, since PCA standardizes with the 1/n standard deviation)
    assert_allclose(
        pc.eigenvals, np.array(ref["sdev"]) ** 2 * ref["divisor"], rtol=1e-10
    )
    if ref["scores"] is not None:
        # princomp and prcomp choose different signs for some columns
        score_signs = _column_signs(pc.factors[:3], ref["scores"])
        assert_allclose(pc.factors[:3] * score_signs, ref["scores"], rtol=1e-9)
    # normalized factors have unit norm and the same projection
    pc_norm = PCA(
        x, normalize=True, method=method, tol=1e-13, max_iter=10000, **ref["kwargs"]
    )
    signs_norm = _column_signs(pc_norm.loadings, rotation)
    assert_allclose(
        pc_norm.factors * signs_norm,
        pc.factors * signs / np.sqrt(pc.eigenvals),
        rtol=1e-8,
        atol=1e-10,
    )
    assert_allclose(
        pc_norm.coeff * signs_norm[:, None],
        pc.coeff * signs[:, None] * np.sqrt(pc.eigenvals)[:, None],
        rtol=1e-8,
        atol=1e-10,
    )
    assert_allclose(pc_norm.projection, x, rtol=1e-10)


def _transform(x, standardize, demean):
    if standardize:
        return (x - x.mean(0)) / x.std(0)
    if demean:
        return x - x.mean(0)
    return x


def _bai_ng_ic(ssr, nobs, nvar):
    # Bai and Ng (2002) IC_p1, IC_p2, IC_p3, with ln(SSR) in place of
    # ln(SSR / (N T)), which only shifts every criterion by ln(N T)
    c = (nobs + nvar) / (nobs * nvar)
    min_dim = min(nobs, nvar)
    penalty = np.array(
        [c * np.log(1 / c), c * np.log(min_dim), np.log(min_dim) / min_dim]
    )
    k = np.arange(ssr.shape[0])[:, None]
    return np.log(ssr)[:, None] + k * penalty


@pytest.mark.parametrize("method", ["svd", "eig", "nipals"])
@pytest.mark.parametrize("ncomp", [1, 2, 4])
@pytest.mark.parametrize(
    "standardize, demean", [(True, True), (False, True), (False, False)]
)
def test_pca_closed_form(standardize, demean, ncomp, method):
    rng = np.random.default_rng(20261207)
    x = rng.standard_normal((40, 6))
    x += rng.standard_normal((40, 1)) * np.linspace(0.5, 2.0, 6) + 3.0
    x_orig = x.copy()
    z = _transform(x, standardize, demean)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    s2 = s**2

    pc = PCA(
        x,
        ncomp=ncomp,
        standardize=standardize,
        demean=demean,
        method=method,
        tol=1e-13,
        max_iter=10000,
    )
    assert_equal(x, x_orig)
    _assert_close(pc.transformed_data, z)
    assert_allclose(pc.eigenvals, s2[:ncomp], rtol=1e-10)
    vecs = vt[:ncomp].T
    signs = _column_signs(pc.loadings, vecs)
    # unit-norm columns: atol on the scale of the norm, for elements near 0
    assert_allclose(pc.loadings * signs, vecs, rtol=1e-9, atol=1e-11)
    assert_allclose(pc.eigenvecs, pc.loadings, rtol=1e-14)
    # normalize=True: factors are the left singular vectors
    assert_allclose(pc.factors * signs, u[:, :ncomp], rtol=1e-9, atol=1e-11)
    assert_allclose(
        pc.coeff * signs[:, None], s[:ncomp, None] * vt[:ncomp], rtol=1e-9, atol=1e-11
    )
    # projection: rank-ncomp approximation, then the transformation undone
    approx = (u[:, :ncomp] * s[:ncomp]) @ vt[:ncomp]
    assert_allclose(pc.project(transform=False), approx, rtol=1e-9, atol=1e-11)
    if standardize:
        expected = approx * x.std(0) + x.mean(0)
    elif demean:
        expected = approx + x.mean(0)
    else:
        expected = approx
    assert_allclose(pc.projection, expected, rtol=1e-9)
    assert_allclose(pc.project(), expected, rtol=1e-9)
    # rsquare and Bai-Ng criteria from the singular values
    ssr = np.array([s2[k:].sum() for k in range(ncomp + 1)])
    # atol on the scale 1 of rsquare: rsquare[0] is 0 up to rounding
    assert_allclose(pc.rsquare, 1 - ssr / s2.sum(), rtol=1e-10, atol=1e-10)
    assert_allclose(pc.ic, _bai_ng_ic(ssr, *x.shape), rtol=1e-10)


@pytest.mark.parametrize(
    "shape, method", [((40, 6), "svd"), ((40, 6), "eig"), ((10, 30), "svd")]
)
@pytest.mark.parametrize(
    "standardize, demean", [(True, True), (False, True), (False, False)]
)
def test_pca_ic_full_rank(shape, method, standardize, demean):
    # With as many components as the rank of the transformed data, the
    # residual sum of squares is 0 up to rounding (for a demeaned wide array
    # also with one component fewer, since its rank is nobs - 1). These rows
    # are omitted instead of holding the log of rounding noise, which made
    # them the minimum of every criterion.
    rng = np.random.default_rng(20261210)
    nobs, nvar = shape
    x = rng.standard_normal(shape)
    x += rng.standard_normal((nobs, 1)) * np.linspace(0.5, 2.0, nvar) + 3.0
    z = _transform(x, standardize, demean)
    s2 = np.linalg.svd(z, compute_uv=False) ** 2
    rank = min(nobs - 1 if demean else nobs, nvar)
    pc = PCA(x, standardize=standardize, demean=demean, method=method)
    ssr = np.array([s2[k:].sum() for k in range(rank)])
    assert pc.ic.shape == (rank, 3)
    assert_allclose(pc.ic, _bai_ng_ic(ssr, nobs, nvar), rtol=1e-10)
    # rsquare keeps every row and reaches 1
    assert pc.rsquare.shape == (min(shape) + 1,)
    assert_allclose(pc.rsquare[-1], 1.0, rtol=1e-12)


def test_pca_ic_small_residual_kept():
    # A residual sum of squares that is small (1e-10 of the total), but far
    # above rounding error, keeps its row
    rng = np.random.default_rng(20261211)
    x = rng.standard_normal((40, 5))
    last = x @ np.array([0.5, -1.0, 0.25, 2.0, 1.0]) + 1e-4 * rng.standard_normal(40)
    x = np.column_stack([x, last])
    z = x - x.mean(0)
    s2 = np.linalg.svd(z, compute_uv=False) ** 2
    assert 5e-11 < s2[-1] / s2.sum() < 5e-10
    pc = PCA(x, standardize=False)
    ssr = np.array([s2[k:].sum() for k in range(6)])
    assert pc.ic.shape == (6, 3)
    # the last residual sum of squares is a difference of sums of squares,
    # accurate to a few eps times the total, about 1e-5 of itself
    assert_allclose(pc.ic, _bai_ng_ic(ssr, 40, 6), rtol=1e-5)


@pytest.mark.parametrize("ncomp", [1, 3])
@pytest.mark.parametrize("standardize", [True, False])
def test_project_weights(standardize, ncomp):
    rng = np.random.default_rng(11)
    x = rng.standard_normal((50, 5)) + rng.standard_normal((50, 1)) + 1.0
    w = np.array([1.0, 2.0, 0.5, 4.0, 1.0])
    pc = PCA(x, ncomp=ncomp, standardize=standardize, weights=w.tolist())
    w_norm = w / np.sqrt(np.mean(w**2))
    assert_allclose(pc.weights, w_norm, rtol=1e-14)

    mu = x.mean(0)
    sigma = x.std(0) if standardize else np.ones(5)
    z = (x - mu) / sigma * np.sqrt(w_norm)
    _assert_close(pc.transformed_data, z)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    assert_allclose(pc.eigenvals, s[:ncomp] ** 2, rtol=1e-10)
    approx = (u[:, :ncomp] * s[:ncomp]) @ vt[:ncomp]
    unweighted = approx / np.sqrt(w_norm)
    assert_allclose(
        pc.project(transform=False, unweight=False), approx, rtol=1e-9, atol=1e-12
    )
    assert_allclose(
        pc.project(transform=False, unweight=True), unweighted, rtol=1e-9, atol=1e-12
    )
    # transform=True always removes the weights
    original = unweighted * sigma + mu
    assert_allclose(pc.project(transform=True, unweight=True), original, rtol=1e-9)
    assert_allclose(pc.project(transform=True, unweight=False), original, rtol=1e-9)
    assert_allclose(pc.projection, original, rtol=1e-9)
    # no components: the mean
    _assert_close(pc.project(0), np.ones((50, 1)) * mu)
    with pytest.raises(ValueError, match="ncomp must be smaller"):
        pc.project(ncomp + 1)


def test_eig_nonpositive_eigenvalues_beyond_ncomp():
    # X'X of a 5 x 60 array has 55 eigenvalues that are 0 in exact arithmetic;
    # eigh returns about half of them as negative rounding noise. They are
    # dropped silently when ncomp does not exceed the number of positive ones.
    rng = np.random.default_rng(20261207)
    x = rng.standard_normal((5, 60))
    assert np.any(np.linalg.eigh(x.T @ x)[0] <= 0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pc = PCA(x, ncomp=3, standardize=False, demean=False, method="eig")
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    assert_allclose(pc.eigenvals, s[:3] ** 2, rtol=1e-10)
    signs = _column_signs(pc.loadings, vt[:3].T)
    assert_allclose(pc.factors * signs, u[:, :3], rtol=1e-8, atol=1e-10)
    assert pc.factors.shape == (5, 3)


def _nipals_rank_data(case):
    rng = np.random.default_rng(20261208)
    if case == "wide":
        # demeaned 30 x 60: rank 29
        x = rng.standard_normal((30, 60)) + rng.standard_normal((30, 1))
        return x, {}, 29
    if case == "square":
        # demeaned 40 x 40 in small units: rank 39
        x = rng.standard_normal((40, 40)) + rng.standard_normal((40, 1))
        return 1e-6 * x, {"standardize": False}, 39
    x = rng.standard_normal((100, 6)) + rng.standard_normal((100, 1))
    if case == "collinear":
        # two columns are combinations of the others: rank 6
        extra = np.column_stack([x[:, 0] + x[:, 1], x[:, 2] - 2 * x[:, 3]])
        return np.column_stack([x, extra]), {}, 6
    if case == "small":
        # rank 7, with a smallest positive eigenvalue of about 3e-11 of the
        # total, which is not rounding noise
        small = x.sum(1) + 1e-4 * rng.standard_normal(100)
        extra = np.column_stack([small, x[:, 0] - x[:, 1]])
        return np.column_stack([x, extra]), {}, 7
    return x, {}, 6  # full rank


@pytest.mark.parametrize(
    "case", ["wide", "square", "collinear", "small", "full-rank"]
)
def test_pca_nipals_beyond_rank(case):
    # With ncomp = min(nobs, nvar) above the rank of the transformed data, the
    # components beyond the rank have eigenvalues that are 0 up to rounding.
    # Their eigenvectors are identified only as an orthonormal basis of part
    # of the null space of the data, the others as with any PCA.
    x, kwargs, rank = _nipals_rank_data(case)
    pc = PCA(x, method="nipals", tol=1e-13, max_iter=10000, **kwargs)
    z = pc.transformed_data
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    s2 = s**2
    ncomp = min(x.shape)
    assert pc.factors.shape == (x.shape[0], ncomp)
    # atol: the eigenvalues beyond the rank are 0 up to rounding of the total
    assert_allclose(pc.eigenvals, s2, rtol=1e-9, atol=1e-12 * s2.sum())
    vecs = np.asarray(pc.eigenvecs)
    # NIPALS stops at a relative change of 1e-13 in the factors, which leaves
    # errors up to about 1e-11 in the unit-norm columns and in their inner
    # products (atol for the elements near 0)
    assert_allclose(vecs.T @ vecs, np.eye(ncomp), rtol=0, atol=1e-10)
    signs = _column_signs(vecs[:, :rank], vt[:rank].T)
    assert_allclose(vecs[:, :rank] * signs, vt[:rank].T, rtol=1e-9, atol=1e-10)
    # the factors before normalization, which a small eigenvalue does not
    # amplify; atol relative to the largest singular value
    factors = pc.factors[:, :rank] * np.sqrt(pc.eigenvals[:rank]) * signs
    assert_allclose(factors, u[:, :rank] * s[:rank], rtol=1e-9, atol=1e-10 * s[0])
    # the other eigenvectors are in the null space of the data, and all
    # components reproduce the data; atol on the scale of the data
    scale = np.abs(z).max()
    assert_allclose(z @ vecs[:, rank:], 0, atol=1e-12 * scale)
    assert_allclose(pc.project(transform=False), z, rtol=1e-9, atol=1e-11 * scale)
    assert_allclose(pc.projection, x, rtol=1e-9)
    ssr = np.array([s2[k:].sum() for k in range(ncomp + 1)])
    # atol on the scale 1 of rsquare: rsquare[0] is 0 up to rounding
    assert_allclose(pc.rsquare, 1 - ssr / s2.sum(), rtol=1e-10, atol=1e-10)
    # the SSR is the total minus the explained sum of squares, with an error
    # of a few eps times the total: atol for its log when the SSR is small
    atol = 100 * np.finfo(float).eps * s2.sum() / ssr[rank - 1]
    ic = _bai_ng_ic(ssr[:rank], *x.shape)
    assert_allclose(pc.ic[:rank], ic, rtol=1e-9, atol=atol)


@pytest.mark.parametrize("ncomp", [1, 2])
def test_pca_pandas_labels(ncomp):
    rng = np.random.default_rng(3)
    x = rng.standard_normal((30, 4)) + rng.standard_normal((30, 1))
    index = pd.date_range("2000-01-01", periods=30, freq="D")
    columns = ["a", "b", "c", "d"]
    df = pd.DataFrame(x, index=index, columns=columns)
    pc_df = PCA(df, ncomp=ncomp)
    pc = PCA(x, ncomp=ncomp)
    comps = [f"comp_{i}" for i in range(ncomp)]

    frames = {
        "factors": (index, comps),
        "scores": (index, comps),
        "loadings": (columns, comps),
        "eigenvecs": (columns, comps),
        "coeff": (comps, columns),
        "projection": (index, columns),
    }
    for name, (idx, cols) in frames.items():
        value = getattr(pc_df, name)
        assert isinstance(value, pd.DataFrame)
        assert list(value.index) == list(idx)
        assert list(value.columns) == list(cols)
        assert isinstance(getattr(pc, name), np.ndarray)
        _assert_close(value, getattr(pc, name))
    pd.testing.assert_frame_equal(pc_df.eigenvecs, pc_df.loadings)
    assert isinstance(pc_df.eigenvals, pd.Series)
    assert pc_df.eigenvals.name == "eigenvals"
    _assert_close(pc_df.eigenvals, pc.eigenvals)
    assert isinstance(pc_df.rsquare, pd.Series)
    assert pc_df.rsquare.name == "rsquare"
    assert pc_df.rsquare.index.name == "ncomp"
    _assert_close(pc_df.rsquare, pc.rsquare)
    assert isinstance(pc_df.ic, pd.DataFrame)
    assert list(pc_df.ic.columns) == ["IC_p1", "IC_p2", "IC_p3"]
    assert pc_df.ic.index.name == "ncomp"
    _assert_close(pc_df.ic, pc.ic)
    assert isinstance(pc_df.transformed_data, np.ndarray)
    _assert_close(pc_df.transformed_data, pc.transformed_data)
    proj = pc_df.project(1)
    assert isinstance(proj, pd.DataFrame)
    assert list(proj.index) == list(index)
    assert list(proj.columns) == columns
    _assert_close(proj, pc.project(1))


def test_pca_pandas_zero_padded_names():
    rng = np.random.default_rng(4)
    df = pd.DataFrame(rng.standard_normal((30, 12)))
    pc = PCA(df, ncomp=11)
    assert list(pc.factors.columns) == [f"comp_{i:02d}" for i in range(11)]
    assert list(pc.eigenvecs.columns) == [f"comp_{i:02d}" for i in range(11)]
    assert list(pc.eigenvecs.index) == list(df.columns)


def test_pca_array_like_inputs():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((20, 3))
    pc = PCA(x)
    pc_list = PCA(x.tolist())
    _assert_close(pc_list.factors, pc.factors)
    xi = np.arange(60).reshape(20, 3) % 7 + np.arange(20)[:, None] % 3
    pc_int = PCA(xi)
    pc_float = PCA(xi.astype(float))
    _assert_close(pc_int.factors, pc_float.factors)
    # a Series is one variable
    pc_series = PCA(pd.Series(x[:, 0]))
    assert isinstance(pc_series.factors, np.ndarray)
    z = (x[:, :1] - x[:, 0].mean()) / x[:, 0].std()
    _assert_close(np.abs(pc_series.factors), np.abs(z) / np.sqrt(20))


@pytest.mark.parametrize(
    "missing, nan_rows, keep_rows, keep_cols",
    [
        ("drop-row", [3, 7], [i for i in range(40) if i not in (3, 7)], range(6)),
        ("drop-col", [3, 7], range(40), [0, 2, 3, 4, 5]),
        ("drop-min", [3, 7], [i for i in range(40) if i not in (3, 7)], range(6)),
        ("drop-min", list(range(10)), range(40), [0, 2, 3, 4, 5]),
    ],
)
def test_pca_pandas_missing_labels(missing, nan_rows, keep_rows, keep_cols):
    rng = np.random.default_rng(6)
    x = rng.standard_normal((40, 6)) + rng.standard_normal((40, 1))
    x[nan_rows, 1] = np.nan
    columns = [f"x{i}" for i in range(6)]
    index = [f"r{i}" for i in range(40)]
    df = pd.DataFrame(x, index=index, columns=columns)
    pc = PCA(df, ncomp=2, missing=missing)
    keep_rows, keep_cols = list(keep_rows), list(keep_cols)
    assert_equal(pc.rows, keep_rows)
    assert_equal(pc.cols, keep_cols)
    expected = PCA(df.iloc[keep_rows, keep_cols], ncomp=2)
    assert list(pc.factors.index) == [index[i] for i in keep_rows]
    assert list(pc.loadings.index) == [columns[i] for i in keep_cols]
    assert list(pc.eigenvecs.index) == [columns[i] for i in keep_cols]
    assert list(pc.projection.columns) == [columns[i] for i in keep_cols]
    _assert_close(pc.factors, expected.factors)
    _assert_close(pc.projection, expected.projection)
    _assert_close(pc.eigenvals, expected.eigenvals)


def test_pca_pandas_fill_em_labels():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((40, 6)) + rng.standard_normal((40, 1))
    x[[3, 7], 1] = np.nan
    df = pd.DataFrame(x, columns=[f"x{i}" for i in range(6)])
    pc_df = PCA(df, ncomp=2, missing="fill-em", tol_em=1e-13, max_em_iter=1000)
    pc = PCA(x, ncomp=2, missing="fill-em", tol_em=1e-13, max_em_iter=1000)
    assert list(pc_df.projection.columns) == list(df.columns)
    assert list(pc_df.factors.index) == list(df.index)
    _assert_close(pc_df.projection, pc.projection)
    # EM fixed point: with the data standardized by the moments of the
    # observed values, the filled values are reproduced by the rank-2
    # approximation of the completed data; observed values are kept
    filled = pc._adjusted_data
    observed = ~np.isnan(x)
    assert_equal(filled[observed], x[observed])
    mu = np.nanmean(x, 0)
    sigma = np.sqrt(np.nanmean((x - mu) ** 2, 0))
    z = (filled - mu) / sigma
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    approx = (u[:, :2] * s[:2]) @ vt[:2]
    assert_allclose(z[~observed], approx[~observed], rtol=1e-9)


@pytest.mark.parametrize("method", ["svd", "eig", "nipals"])
def test_fill_em_methods_agree(method):
    rng = np.random.default_rng(8)
    x = rng.standard_normal((60, 5)) + rng.standard_normal((60, 1)) * 2
    x[[1, 9, 20], [0, 2, 4]] = np.nan
    ref = PCA(x, ncomp=1, missing="fill-em", tol_em=1e-12, max_em_iter=1000)
    pc = PCA(
        x,
        ncomp=1,
        missing="fill-em",
        method=method,
        tol=1e-13,
        max_iter=10000,
        tol_em=1e-12,
        max_em_iter=1000,
    )
    assert_allclose(pc._adjusted_data, ref._adjusted_data, rtol=1e-8)
    assert_allclose(np.abs(pc.factors), np.abs(ref.factors), rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"ncomp": 2, "standardize": False},
        {"ncomp": 3, "standardize": False, "demean": False, "normalize": False},
        {"ncomp": 2, "gls": True},
        {"ncomp": 2, "weights": [1.0, 2.0, 1.0, 0.5, 3.0], "method": "eig"},
        {"ncomp": 2, "method": "nipals"},
    ],
)
def test_pca_function(kwargs):
    rng = np.random.default_rng(9)
    x = pd.DataFrame(rng.standard_normal((30, 5)) + rng.standard_normal((30, 1)))
    out = pca(x, **kwargs)
    pc = PCA(x, **kwargs)
    names = (
        "factors",
        "loadings",
        "projection",
        "rsquare",
        "ic",
        "eigenvals",
        "eigenvecs",
    )
    for value, name in zip(out, names, strict=True):
        expected = getattr(pc, name)
        assert type(value) is type(expected)
        assert_allclose(value, expected, rtol=1e-12, atol=1e-14)
    # eigenvecs is identical to loadings, labels included
    pd.testing.assert_frame_equal(out[6], out[1])


@pytest.mark.parametrize(
    "kwargs, kind",
    [
        ({}, "Standardize (Correlation)"),
        ({"standardize": False}, "Demean (Covariance)"),
        ({"standardize": False, "demean": False}, "None"),
    ],
)
def test_pca_str(kwargs, kind):
    rng = np.random.default_rng(10)
    x = rng.standard_normal((25, 4))
    pc = PCA(x, ncomp=2, method="eig", **kwargs)
    text = str(pc)
    assert text.startswith("Principal Component Analysis(nobs: 25, nvar: 4, ")
    assert f"transformation: {kind}, " in text
    assert "normalization: True, number of components: 2, " in text
    assert "method: Eigenvalue)" in text
    assert "GLS" not in text
    assert repr(pc) == text[:-1] + ", id: " + hex(id(pc)) + ")"
    assert "GLS, " in str(PCA(x, ncomp=2, gls=True, method="eig"))


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("cumulative", [False, True])
@pytest.mark.parametrize("log_scale", [True, False])
@pytest.mark.parametrize("ncomp", [None, 3])
def test_plot_scree_values(close_figures, ncomp, log_scale, cumulative):
    rng = np.random.default_rng(12)
    x = rng.standard_normal((50, 6)) + rng.standard_normal((50, 1))
    pc = PCA(pd.DataFrame(x))
    z = (x - x.mean(0)) / x.std(0)
    vals = np.linalg.svd(z, compute_uv=False) ** 2
    if cumulative:
        vals = np.cumsum(vals)
    n = 6 if ncomp is None else ncomp

    fig = pc.plot_scree(ncomp=ncomp, log_scale=log_scale, cumulative=cumulative)
    ax = fig.axes[0]
    xy = ax.lines[0].get_xydata()
    assert_allclose(xy[:, 0], np.arange(n))
    assert_allclose(xy[:, 1], vals[:n], rtol=1e-10)
    assert ax.get_yscale() == ("log" if log_scale else "linear")
    assert ax.get_title() == "Scree Plot"
    assert ax.get_ylabel() == "Eigenvalue"
    assert ax.get_xlabel() == "Component Number"
    # limits: the data range widened by 2% on each side (log scale for y)
    assert_allclose(ax.get_xlim(), [-0.02 * (n - 1), (n - 1) * 1.02], rtol=1e-10)
    lo, hi = vals[:n].min(), vals[:n].max()
    if log_scale:
        sp = np.log(hi / lo)
        expected = np.exp([np.log(lo) - 0.02 * sp, np.log(hi) + 0.02 * sp])
    else:
        expected = [lo - 0.02 * (hi - lo), hi + 0.02 * (hi - lo)]
    assert_allclose(ax.get_ylim(), expected, rtol=1e-10)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
@pytest.mark.parametrize("ncomp, nbox", [(None, 6), (2, 2), (20, 6)])
def test_plot_rsquare_values(close_figures, ncomp, nbox):
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(13)
    x = rng.standard_normal((50, 6)) + rng.standard_normal((50, 1))
    pc = PCA(x)
    z = (x - x.mean(0)) / x.std(0)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    # R-squared of each series using the first k components
    r2 = np.array(
        [
            1 - ((z - (u[:, :k] * s[:k]) @ vt[:k]) ** 2).sum(0) / (z**2).sum(0)
            for k in range(1, 7)
        ]
    )

    fig, ax = plt.subplots()
    out = pc.plot_rsquare(ncomp=ncomp, ax=ax)
    assert out is fig
    assert ax.get_title() == "Individual Input $R^2$"
    assert ax.get_ylabel() == "$R^2$"
    assert ax.get_xlabel() == "Number of Included Principal Components"
    # one box per number of components, at x = 1, ..., nbox
    medians = {}
    for line in ax.lines:
        xd, yd = line.get_xdata(), line.get_ydata()
        if len(xd) == 2 and yd[0] == yd[1] and xd[0] != xd[1]:
            pos = int(np.round(np.mean(xd)))
            medians.setdefault(pos, []).append(yd[0])
    assert sorted(medians) == list(range(1, nbox + 1))
    for k in range(1, nbox + 1):
        # the horizontal lines at a box are its two caps and its median
        assert len(medians[k]) == 3
        assert np.any(np.isclose(medians[k], np.median(r2[k - 1]), rtol=1e-10))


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
    # a DataFrame with ncomp=0 did not work before either
    with pytest.raises(ValueError, match="ncomp must be a positive integer"):
        PCA(pd.DataFrame(data), ncomp=0)
    with pytest.raises(TypeError, match="ncomp"):
        PCA(data, ncomp=2.5)
    # the over-maximum warning-and-clamp path is unchanged
    with pytest.warns(ValueWarning):
        res = PCA(data, ncomp=99)
    assert res.factors.shape == (30, 5)


@pytest.mark.parametrize("ncomp", [True, np.True_])
def test_pca_ncomp_bool_deprecated(ncomp):
    data = np.random.default_rng(12345).standard_normal((30, 5))
    with pytest.warns(FutureWarning, match="Passing ncomp of type bool") as record:
        res = PCA(data, ncomp=ncomp)
    assert record[0].filename == __file__
    expected = PCA(data, ncomp=1)
    assert_allclose(res.factors, expected.factors, rtol=1e-12)
    assert_allclose(res.loadings, expected.loadings, rtol=1e-12)


@pytest.mark.parametrize("method", ["svd", "eig", "nipals"])
@pytest.mark.parametrize("demean", [False, True])
def test_pca_ncomp_zero_deprecated(method, demean):
    # Without components the projection is the column means, or 0 if the
    # data are not demeaned, and rsquare and ic are their first rows
    data = np.random.default_rng(12345).standard_normal((30, 5)) + 1.0
    kwds = {"method": method, "standardize": False, "demean": demean}
    full = PCA(data, **kwds)
    with pytest.warns(FutureWarning, match="ncomp=0 is deprecated") as record:
        res = PCA(data, ncomp=0, **kwds)
    assert record[0].filename == __file__
    assert res.factors.shape == (30, 0)
    assert res.loadings.shape == (5, 0)
    assert res.eigenvals.shape == (0,)
    mean = data.mean(0) if demean else np.zeros(5)
    assert_allclose(res.projection, np.tile(mean, (30, 1)), rtol=1e-12)
    assert_allclose(res.rsquare, full.rsquare[:1], rtol=1e-12)
    assert_allclose(res.ic, full.ic[:1], rtol=1e-12)


@pytest.mark.filterwarnings("ignore:invalid value:RuntimeWarning")
@pytest.mark.parametrize("column, missing", [(7.0, None), (np.nan, "fill-em")])
def test_pca_ncomp_zero_not_finite_raises(column, missing):
    # a constant or an all-nan column gave nan rsquare and ic with nipals
    data = np.random.default_rng(9).standard_normal((20, 4))
    data[:, 1] = column
    with pytest.raises(ValueError, match="ncomp must be a positive integer"):
        PCA(data, ncomp=0, method="nipals", missing=missing)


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
    assert np.all(pc_w.rsquare >= 0.0)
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
    # rsquare of 1.1 and an ESS of -23 here before the fix
    assert np.all(pc.rsquare <= 1.0 + 1e-12)  # rsquare[-1] reaches 1.0 + 1.6e-15
    assert np.all(pc._ess >= -1e-10)  # the same rounding noise
    assert_allclose(
        pc.ic[: x.shape[1]], pc_manual.ic[: x.shape[1]], rtol=1e-12
    )
    assert_allclose(
        1.0 - pc._ess_indiv / pc._tss_indiv,
        1.0 - pc_manual._ess_indiv / pc_manual._tss_indiv,
        rtol=1e-12,
    )


@pytest.mark.parametrize("gls", [False, True])
@pytest.mark.parametrize(
    "standardize,demean", [(True, True), (False, True), (False, False)]
)
def test_weighted_pca_rsquare_and_ic_singular_values(standardize, demean, gls):
    # rsquare and ic from the singular values of the weighted data, as the
    # unweighted fits do in test_pca_ic_full_rank, and not from a PCA fit
    rng = np.random.default_rng(20261209)
    x = rng.standard_normal((50, 5))
    ncomp = 3
    weights = None if gls else np.array([10.0, 1.0, 2.5, 0.5, 1.0])
    pc = PCA(
        x, ncomp=ncomp, standardize=standardize, demean=demean, weights=weights,
        gls=gls,
    )
    if not gls:
        # normalized to a root mean square of 1
        assert_allclose(pc.weights, weights / np.sqrt(np.mean(weights**2)))

    z = _transform(x, standardize, demean) * np.sqrt(pc.weights)
    s2 = np.linalg.svd(z, compute_uv=False) ** 2
    ssr = np.array([s2[k:].sum() for k in range(ncomp + 1)])
    # atol on the scale 1 of rsquare: rsquare[0] is 0 up to rounding
    assert_allclose(pc.rsquare, 1 - ssr / s2.sum(), rtol=1e-10, atol=1e-10)
    assert_allclose(pc.ic, _bai_ng_ic(ssr, *x.shape), rtol=1e-10)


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


def _results_r():
    # tests/results/generate_results_multivariate.R
    path = Path(__file__).resolve().parent / "results"
    text = (path / "results_multivariate_r.json").read_text(encoding="utf-8")
    x = pd.read_csv(path / "ridge_cca" / "classical" / "x.csv", header=None)
    return json.loads(text)["pca"], x.to_numpy(), path


@pytest.mark.parametrize("case", ["wide", "factor_data"])
def test_ic_against_dfms(case):
    # R 4.6.2: dfms::ICr, Bai and Ng (2002) IC_p1, IC_p2 and IC_p3
    results, _, path = _results_r()
    ref = results["ic"][case]
    if case == "wide":
        x = pd.read_csv(path / "ridge_cca" / "ridge_wide" / "x.csv", header=None)
    else:
        x = pd.read_csv(path / "factor_data.csv")
    nobs, nvar = x.shape
    expected = np.array(ref["ic"])
    ic = PCA(x.to_numpy(), ncomp=expected.shape[0]).ic
    # ICr has no row for 0 factors. It uses the log of the mean, not of the sum,
    # of the squared residuals, of data standardized with the 1 / (n - 1)
    # instead of the 1 / n standard deviation
    shift = np.log(nobs * nvar) + np.log(nobs / (nobs - 1))
    assert_allclose(ic[1:], expected + shift, rtol=1e-10)
    # the criteria select the same number of factors among 1, 2, ...
    assert_equal(ic[1:].argmin(0) + 1, ref["ncomp"])


def test_fill_em_against_softimpute():
    # R 4.6.2: softImpute with lambda=0 and rank.max=2 on the standardized data
    results, x, _ = _results_r()
    ref = results["em"]
    missing = np.array(ref["missing"])
    x.flat[missing] = np.nan
    pc = PCA(x, ncomp=2, missing="fill-em", tol_em=1e-13, max_em_iter=5000)
    # a linearly convergent algorithm, stopped at a relative change of 1e-13
    assert_allclose(pc._adjusted_data.flat[missing], ref["filled"], rtol=1e-9)


@pytest.mark.parametrize(
    "case, kwargs",
    [
        ("unweighted", {}),
        ("weights", {"weights": [1, 2, 0.5, 3, 1, 0.25]}),
        ("gls", {"gls": True}),
    ],
)
def test_weights_and_rsquare_against_factominer(case, kwargs):
    # R 4.6.2: FactoMineR::PCA with the weights as col.w. For gls they are the
    # inverse residual variances of a first PCA without weights
    results, x, _ = _results_r()
    ref = results[case]
    factors = np.array(ref["factors"])
    pc = PCA(x, ncomp=factors.shape[1], normalize=False, **kwargs)
    assert_allclose(pc.weights, ref["weights"], rtol=1e-10)
    assert_allclose(pc.eigenvals, ref["eigenvals"], rtol=1e-10)
    assert_allclose(pc.rsquare[1:], ref["rsquare"], rtol=1e-10)
    signs = _column_signs(pc.factors[:5], factors)
    assert_allclose(pc.factors[:5] * signs, factors, rtol=1e-9)
