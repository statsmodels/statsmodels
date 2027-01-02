"""
Tests for LocalProjections (Jordà 2005) impulse response estimator.

Reference
---------
Jordà, Ò. (2005). Estimation and Inference of Impulse Responses by Local
Projections. American Economic Review, 95(1), 161-182.
"""

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import stats

import statsmodels.api as sm
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.sm_exceptions import SingularMatrixWarning
from statsmodels.tsa.vector_ar.local_proj import (
    LocalProjections,
    LocalProjectionsResults,
    _hac_bandwidth,
    _nw_cov,
)

# ---------------------------------------------------------------------------
# DGP helpers
# ---------------------------------------------------------------------------


def _make_var1(T=300, n=2, seed=42):
    """Simulate a stable VAR(1) with known coefficient matrix A."""
    rng = np.random.default_rng(seed)
    if n == 2:
        A = np.array([[0.5, 0.2], [0.0, 0.4]])  # lower-triangular, stable
    else:
        A = np.tril(rng.uniform(0, 1 / (n + 1), size=(n, n)))
        max_eig = np.linalg.eigvalsh(A).max()
        # scale to ensure stability
        A *= 0.9 / max_eig
    y = np.zeros((T, n))
    e = rng.standard_normal((T, n))
    for t in range(1, T):
        y[t] = A @ y[t - 1] + e[t]
    return y, A


def _make_ar1(T=500, phi=0.6, seed=0):
    """Simulate a univariate AR(1): y_t = phi * y_{t-1} + e_t."""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(T)
    y = np.zeros(T)
    for t in range(1, T):
        y[t] = phi * y[t - 1] + e[t]
    return y


# ---------------------------------------------------------------------------
# Unit tests: helper functions
# ---------------------------------------------------------------------------


def test_hac_bandwidth_zero_horizon():
    bw = _hac_bandwidth(0)
    assert bw >= 1


def test_hac_bandwidth_positive_horizon():
    bw = _hac_bandwidth(5)
    assert bw >= 5


def test_hac_bandwidth_override():
    assert _hac_bandwidth(10, nw_lags=3) == 3


def test_nw_cov_shape():
    rng = np.random.default_rng(0)
    T, k = 100, 4
    X = rng.standard_normal((T, k))
    resid = rng.standard_normal(T)
    V = _nw_cov(X, resid, nlags=3)
    assert V.shape == (k, k)


def test_nw_cov_symmetric():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((80, 3))
    resid = rng.standard_normal(80)
    V = _nw_cov(X, resid, nlags=4)
    assert_allclose(V, V.T, atol=1e-12)


def test_nw_cov_psd():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((100, 3))
    resid = rng.standard_normal(100)
    V = _nw_cov(X, resid, nlags=5)
    eigvals = np.linalg.eigvalsh(V)
    assert np.all(eigvals >= -1e-10)


# ---------------------------------------------------------------------------
# Constructor validation
# ---------------------------------------------------------------------------


def test_init_1d_endog():
    rs = np.random.default_rng(238291)
    y = rs.standard_normal(100)
    lp = LocalProjections(y)
    assert lp.endog.shape == (100, 1)


def test_init_2d_endog():
    rs = np.random.default_rng(238291)
    y = rs.standard_normal((150, 3))
    lp = LocalProjections(y, shock_idx=1)
    assert lp.endog.shape == (150, 3)


def test_init_default_shock_idx():
    rs = np.random.default_rng(238291)
    lp = LocalProjections(rs.standard_normal((100, 2)))
    assert lp.shock_idx == [0]


def test_init_multiple_shocks():
    rs = np.random.default_rng(238291)
    lp = LocalProjections(rs.standard_normal((100, 3)), shock_idx=[0, 2])
    assert lp.shock_idx == [0, 2]


def test_init_int_shock_idx():
    rs = np.random.default_rng(238291)
    lp = LocalProjections(rs.standard_normal((100, 3)), shock_idx=2)
    assert lp.shock_idx == [2]


def test_init_bad_shock_idx_raises():
    rs = np.random.default_rng(238291)
    with pytest.raises(ValueError, match="out of range"):
        LocalProjections(rs.standard_normal((100, 2)), shock_idx=5)


def test_init_negative_lags_raises():
    rs = np.random.default_rng(238291)
    with pytest.raises(ValueError, match="lags"):
        LocalProjections(rs.standard_normal((100, 2)), lags=-1)


def test_init_negative_horizons_raises():
    rs = np.random.default_rng(238291)
    with pytest.raises(ValueError, match="horizons"):
        LocalProjections(rs.standard_normal((100, 2)), horizons=-1)


def test_init_bad_trend_raises():
    rs = np.random.default_rng(238291)
    with pytest.raises(ValueError, match="trend"):
        LocalProjections(rs.standard_normal((100, 2)), trend="x")


def test_init_exog_wrong_length_raises():
    rs = np.random.default_rng(238291)
    with pytest.raises(ValueError, match="exog"):
        LocalProjections(rs.standard_normal((100, 2)), exog=rs.standard_normal((50, 2)))


def test_init_too_few_obs_raises():
    rs = np.random.default_rng(238291)
    y = rs.standard_normal((10, 2))
    with pytest.raises(ValueError, match="Not enough"):
        LocalProjections(y, lags=5, horizons=10).fit()


def test_nobs_computed_correctly():
    T, lags, horizons = 200, 4, 8
    rs = np.random.default_rng(238291)
    lp = LocalProjections(rs.standard_normal((T, 2)), lags=lags, horizons=horizons)
    assert lp._nobs == T - lags - horizons


# ---------------------------------------------------------------------------
# IRF shape and basic properties
# ---------------------------------------------------------------------------


def test_fit_returns_results_object():
    y, _ = _make_var1()
    res = LocalProjections(y, lags=1, horizons=5).fit()
    assert isinstance(res, LocalProjectionsResults)


def test_irfs_shape_univariate():
    y = _make_ar1()
    res = LocalProjections(y, lags=2, horizons=8).fit()
    assert res.irfs.shape == (9, 1, 1)


def test_irfs_shape_multivariate():
    rng = np.random.default_rng(7)
    y = rng.standard_normal((200, 3))
    res = LocalProjections(y, lags=1, horizons=6).fit()
    assert res.irfs.shape == (7, 3, 1)


def test_irfs_shape_multiple_shocks():
    y, _ = _make_var1(T=300, n=2)
    res = LocalProjections(y, shock_idx=[0, 1], lags=1, horizons=5).fit()
    assert res.irfs.shape == (6, 2, 2)


def test_stderr_shape_matches_irfs():
    y, _ = _make_var1()
    res = LocalProjections(y, lags=2, horizons=6).fit()
    assert res.stderr.shape == res.irfs.shape


def test_stderr_nonnegative():
    y, _ = _make_var1()
    res = LocalProjections(y, lags=2, horizons=6).fit()
    assert np.all(res.stderr >= 0)


# ---------------------------------------------------------------------------
# Accuracy: LP-IRF vs. true VAR(1) MA representation
# ---------------------------------------------------------------------------


def test_h0_response_equals_one_by_construction():
    """At horizon 0, response of variable i to its own shock is 1
    because the shock IS the contemporaneous value."""
    y, _ = _make_var1(T=500)
    res = LocalProjections(y, shock_idx=0, lags=2, horizons=0).fit()
    # y0's response to shock in y0 at h=0 must be 1 (OLS on current value).
    assert_allclose(res.irfs[0, 0, 0], 1.0, atol=1e-10)


def test_ar1_irfs_match_phi_powers():
    """LP-IRF for AR(1) at horizon h should be close to phi^h.

    LP estimators are consistent but have higher variance than the indirect
    VAR-based IRF, so we use a large sample and a generous tolerance.
    """
    phi = 0.6
    y = _make_ar1(T=5000, phi=phi, seed=7)
    res = LocalProjections(y, shock_idx=0, lags=1, horizons=6).fit()
    true_irfs = phi ** np.arange(7)
    assert_allclose(res.irfs[:, 0, 0], true_irfs, atol=0.08)


def test_var1_irfs_match_ma_coefficients():
    """LP-IRF at h should be close to A^h[:, shock_idx] for a VAR(1)."""
    y, A = _make_var1(T=2000, seed=123)
    res = LocalProjections(y, shock_idx=0, lags=1, horizons=6).fit()
    Ah = np.eye(2)
    for h in range(7):
        assert_allclose(res.irfs[h, :, 0], Ah[:, 0], atol=0.08)
        Ah = A @ Ah


# ---------------------------------------------------------------------------
# Confidence intervals
# ---------------------------------------------------------------------------


def test_conf_int_shape():
    y, _ = _make_var1()
    res = LocalProjections(y, lags=1, horizons=5).fit()
    ci = res.conf_int(alpha=0.05)
    assert ci.shape == (6, 2, 1, 2)


def test_conf_int_lower_le_irf_le_upper():
    y, _ = _make_var1()
    res = LocalProjections(y, lags=1, horizons=5).fit()
    ci = res.conf_int(alpha=0.05)
    assert np.all(ci[..., 0] <= res.irfs)
    assert np.all(res.irfs <= ci[..., 1])


def test_conf_int_width_increases_with_alpha():
    y, _ = _make_var1()
    res = LocalProjections(y, lags=1, horizons=5).fit()
    width_90 = res.conf_int(alpha=0.10)[..., 1] - res.conf_int(alpha=0.10)[..., 0]
    width_95 = res.conf_int(alpha=0.05)[..., 1] - res.conf_int(alpha=0.05)[..., 0]
    assert np.all(width_95 >= width_90)


# ---------------------------------------------------------------------------
# Cumulative effects
# ---------------------------------------------------------------------------


def test_cumulative_effects_shape():
    y, _ = _make_var1()
    res = LocalProjections(y, lags=1, horizons=6).fit()
    ce = res.cumulative_effects()
    assert ce.shape == res.irfs.shape


def test_cumulative_effects_h0_equals_irf_h0():
    y, _ = _make_var1()
    res = LocalProjections(y, lags=1, horizons=6).fit()
    assert_allclose(res.cumulative_effects()[0], res.irfs[0], atol=1e-12)


def test_cumulative_effects_monotone_for_positive_irf():
    """If all IRFs are positive, cumsum must be non-decreasing."""
    # Use an AR(1) with positive phi so all IRFs are positive.
    y = _make_ar1(T=1000, phi=0.7, seed=5)
    res = LocalProjections(y, shock_idx=0, lags=1, horizons=6).fit()
    if np.all(res.irfs >= 0):
        ce = res.cumulative_effects()
        assert np.all(np.diff(ce[:, 0, 0]) >= -1e-10)


# ---------------------------------------------------------------------------
# Trend specifications
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("trend", ["n", "c", "ct"])
def test_fit_with_all_trend_types(trend):
    y, _ = _make_var1(T=250)
    res = LocalProjections(y, lags=1, horizons=5, trend=trend).fit()
    assert res.irfs.shape == (6, 2, 1)
    assert np.all(np.isfinite(res.irfs))


# ---------------------------------------------------------------------------
# Exogenous controls
# ---------------------------------------------------------------------------


def test_fit_with_exog():
    rng = np.random.default_rng(10)
    T = 200
    y = rng.standard_normal((T, 2))
    exog = rng.standard_normal((T, 2))
    res = LocalProjections(y, lags=1, horizons=4, exog=exog).fit()
    assert res.irfs.shape == (5, 2, 1)
    assert np.all(np.isfinite(res.irfs))


# ---------------------------------------------------------------------------
# 1-D vs. 2-D-single-column input equivalence
#
# endog and exog can each be supplied as a 1-D array or as a 2-D array with
# a single column; both must be accepted, normalized to shape (T, 1), and
# -- for a given underlying dataset -- must produce numerically identical
# fitted results regardless of which encoding was used.
# ---------------------------------------------------------------------------


def _shape_variants(rng, T):
    """A single-variable dataset in both its 1-D and 2-D(1 col) encodings."""
    x_1d = rng.standard_normal(T)
    return {"1d": x_1d, "2d": x_1d[:, None]}


@pytest.mark.parametrize("endog_kind", ["1d", "2d"])
@pytest.mark.parametrize("exog_kind", ["none", "1d", "2d"])
def test_single_column_shape_combinations(endog_kind, exog_kind):
    rng = np.random.default_rng(20240917)
    T = 150
    endog_variants = _shape_variants(rng, T)
    exog_variants = _shape_variants(rng, T)

    endog = endog_variants[endog_kind]
    exog = None if exog_kind == "none" else exog_variants[exog_kind]

    lp = LocalProjections(endog, lags=1, horizons=4, exog=exog)
    assert lp.endog.shape == (T, 1)
    if exog is None:
        assert lp.exog is None
    else:
        assert lp.exog.shape == (T, 1)

    res = lp.fit()
    assert res.irfs.shape == (5, 1, 1)
    assert res.stderr.shape == (5, 1, 1)
    assert np.all(np.isfinite(res.irfs))
    assert np.all(np.isfinite(res.stderr))


def test_single_column_shape_combinations_agree():
    """The 1-D/2-D(1 col) distinction must be purely cosmetic: reshaping
    either endog or exog from 1-D to 2-D(1 col) -- with the underlying data
    held fixed -- must not change the fitted result. (Comparing across
    different *exog* content, e.g. "none" vs. "1d", is intentionally not
    done here: including exog is a genuinely different regression and is
    not expected to agree with excluding it.)"""
    rng = np.random.default_rng(20240917)
    T = 150
    endog_variants = _shape_variants(rng, T)
    exog_variants = _shape_variants(rng, T)

    results = {}
    for endog_kind in ("1d", "2d"):
        for exog_kind in ("none", "1d", "2d"):
            exog = None if exog_kind == "none" else exog_variants[exog_kind]
            lp = LocalProjections(
                endog_variants[endog_kind], lags=1, horizons=4, exog=exog
            )
            results[(endog_kind, exog_kind)] = lp.fit()

    # Reshaping endog (1d vs. 2d) must not matter, for each fixed exog.
    for exog_kind in ("none", "1d", "2d"):
        assert_allclose(
            results[("1d", exog_kind)].irfs,
            results[("2d", exog_kind)].irfs,
            atol=1e-10,
        )
        assert_allclose(
            results[("1d", exog_kind)].stderr,
            results[("2d", exog_kind)].stderr,
            atol=1e-10,
        )

    # Reshaping exog (1d vs. 2d) must not matter, for each fixed endog.
    for endog_kind in ("1d", "2d"):
        assert_allclose(
            results[(endog_kind, "1d")].irfs,
            results[(endog_kind, "2d")].irfs,
            atol=1e-10,
        )
        assert_allclose(
            results[(endog_kind, "1d")].stderr,
            results[(endog_kind, "2d")].stderr,
            atol=1e-10,
        )


# ---------------------------------------------------------------------------
# nw_lags override
# ---------------------------------------------------------------------------


def test_nw_lags_override():
    y, _ = _make_var1(T=300)
    res1 = LocalProjections(y, lags=1, horizons=5, nw_lags=3).fit()
    res2 = LocalProjections(y, lags=1, horizons=5, nw_lags=6).fit()
    # IRF point estimates must be identical (same OLS).
    assert_allclose(res1.irfs, res2.irfs, atol=1e-12)
    # SEs will differ.
    assert not np.allclose(res1.stderr, res2.stderr)


# ---------------------------------------------------------------------------
# Zero-lag model
# ---------------------------------------------------------------------------


def test_zero_lags():
    y, _ = _make_var1(T=200)
    res = LocalProjections(y, lags=0, horizons=4).fit()
    assert res.irfs.shape == (5, 2, 1)
    assert np.all(np.isfinite(res.irfs))


# ---------------------------------------------------------------------------
# Pandas input
# ---------------------------------------------------------------------------


def test_pandas_dataframe_input():
    import pandas as pd

    y, _ = _make_var1(T=200)
    df = pd.DataFrame(y, columns=["gdp", "infl"])
    lp = LocalProjections(df, shock_idx=0, lags=1, horizons=4)
    assert lp.endog_names == ["gdp", "infl"]
    assert lp.shock_names == ["gdp"]
    res = lp.fit()
    assert res.irfs.shape == (5, 2, 1)


# ---------------------------------------------------------------------------
# Repr
# ---------------------------------------------------------------------------


def test_repr():
    y, _ = _make_var1(T=200)
    res = LocalProjections(y, lags=1, horizons=6).fit()
    r = repr(res)
    assert "LocalProjectionsResults" in r
    assert "horizons=6" in r


@pytest.mark.matplotlib
def test_plot_irfs(close_figures):
    import matplotlib.figure

    y, _ = _make_var1(T=200, n=4)
    res = LocalProjections(y, lags=1, horizons=6).fit()
    fig = res.plot_irfs()
    assert isinstance(fig, matplotlib.figure.Figure)

    res = LocalProjections(y, lags=1, shock_idx=[0, 1], horizons=6).fit()
    fig = res.plot_irfs()
    assert isinstance(fig, matplotlib.figure.Figure)


# ---------------------------------------------------------------------------
# Cross-check against an independent R implementation.
#
# statsmodels/tsa/vector_ar/tests/results/results_local_proj.R replicates
# the LocalProjections regression construction (_build_regressors / fit)
# using base R's lm() for OLS and sandwich::NeweyWest() for the HAC
# covariance, on the real macrodata series already used in
# docs/source/vector_ar.rst. The R script also cross-checks its own
# hand-rolled Newey-West formula against sandwich::NeweyWest directly and
# confirms they agree exactly, so this is a genuine independent check of
# both the OLS point estimates and the HAC standard errors, not just two
# copies of the same formula.
# ---------------------------------------------------------------------------


def _macrodata_log_diff(columns):
    mdata = sm.datasets.macrodata.load_pandas().data
    return np.log(mdata[columns]).diff().dropna()


def test_against_r_base_case():
    endog = _macrodata_log_diff(["realgdp", "realcons", "realinv"])
    res = LocalProjections(
        endog.values, shock_idx=0, lags=2, horizons=4, trend="c", nw_lags=4
    ).fit()

    # From results_local_proj.R, "Base case irfs"/"Base case stderr"
    # (rows: horizon 0..4; columns: realgdp, realcons, realinv).
    r_irfs = np.array(
        [
            [1.00000000000, 0.52364991703, 3.8482300128],
            [0.17178466121, 0.09970743380, 1.1253122078],
            [0.18322583380, 0.07627130443, 0.7568887880],
            [-0.03403189708, 0.07068916493, -0.5903675451],
            [0.08371270402, -0.05310649472, 0.6617451473],
        ]
    )
    r_stderr = np.array(
        [
            [0.0, 0.06609432437, 0.3147000764],
            [0.08948095300, 0.06672041817, 0.5282957309],
            [0.07638810462, 0.05843115593, 0.4409788183],
            [0.08192150214, 0.06149871824, 0.4797675369],
            [0.07948064894, 0.06632669683, 0.3442574755],
        ]
    )

    assert_allclose(res.irfs[:, :, 0], r_irfs, atol=1e-6)
    # h=0 own-response stderr is ~0 by construction (perfect fit, see
    # test_h0_response_equals_one_by_construction); both R and Python only
    # agree on that entry up to floating-point noise, not to atol=1e-6.
    assert_allclose(res.stderr[1:, :, 0], r_stderr[1:], atol=1e-6)
    assert res.stderr[0, 0, 0] < 1e-8


def test_against_r_with_exog():
    endog = _macrodata_log_diff(["realgdp"])
    exog = _macrodata_log_diff(["realgovt"])
    res = LocalProjections(
        endog.values,
        shock_idx=0,
        lags=1,
        horizons=3,
        trend="c",
        nw_lags=3,
        exog=exog.values,
    ).fit()

    # From results_local_proj.R, "Exog case irfs"/"Exog case stderr".
    r_irfs = np.array(
        [
            [1.00000000000],
            [0.28437561944],
            [0.25751285158],
            [0.07016128423],
        ]
    )
    r_stderr = np.array(
        [
            [0.0],
            [0.07910772625],
            [0.08614744242],
            [0.08139100144],
        ]
    )

    assert_allclose(res.irfs[:, :, 0], r_irfs, atol=1e-6)
    assert_allclose(res.stderr[1:, :, 0], r_stderr[1:], atol=1e-6)
    assert res.stderr[0, 0, 0] < 1e-8


@pytest.mark.parametrize("trend", ["n", "c", "ct"])
def test_against_r_trend_bandwidth(trend):
    # From results_local_proj.R: lm and sandwich::NeweyWest for two shocks and
    # the default bandwidth
    endog = _macrodata_log_diff(["realgdp", "realcons", "realinv"])
    res = LocalProjections(
        endog.values, shock_idx=[0, 2], lags=2, horizons=6, trend=trend
    ).fit()
    ref = pd.read_csv(Path(__file__).parent / "results" / "results_local_proj_trend.csv")
    ref = ref[ref.trend == trend]
    # R's lm and OLS both lose some digits to the scaling of the regressors
    idx = (ref.horizon, ref.response, ref.shock)
    assert_allclose(res.irfs[idx], ref.irf, rtol=1e-8)
    assert_allclose(res.stderr[idx], ref.stderr, rtol=1e-8)
    ci = res.conf_int(alpha=0.1)
    assert_allclose(ci[(*idx, 0)], ref.lower, rtol=1e-7)
    assert_allclose(ci[(*idx, 1)], ref.upper, rtol=1e-7)
    # response of realcons, which has all horizons in the file
    ref = ref[ref.response == 1].pivot(index="horizon", columns="shock", values="irf")
    assert_allclose(res.cumulative_effects()[:, 1], ref.cumsum(), rtol=1e-8)


@pytest.mark.parametrize(
    "shock_idx",
    [np.int64(1), np.int32(1), np.array(1)],
    ids=["int64", "int32", "0d-array"],
)
def test_int_like_shock_idx(shock_idx):
    # A NumPy integer or a 0-d integer array is a column index, as an int
    # is. A 0-d array raised a TypeError. The list form, which takes the
    # other branch, is the reference.
    y = np.random.default_rng(20261126).standard_normal((80, 3))
    res = LocalProjections(y, shock_idx=shock_idx, lags=1, horizons=2).fit()
    expected = LocalProjections(y, shock_idx=[1], lags=1, horizons=2).fit()
    assert res.model.shock_idx == [1]
    assert_allclose(res.irfs, expected.irfs, rtol=1e-12)


@pytest.mark.parametrize(
    "shock_idx",
    [True, np.True_, 1.0, 1.5, np.float64(1.0), np.array(1.5), np.array(True), None],
    ids=["True", "np.True_", "1.0", "1.5", "float64", "0d-float", "0d-bool", "None"],
)
def test_bool_float_shock_idx(shock_idx):
    # A bool or a float is not a column index: True was column 1. These
    # scalars raised "'float' object is not iterable" and the like
    y = np.random.default_rng(20261126).standard_normal((80, 3))
    msg = r"shock_idx must be an int or a sequence of int, but it is "
    with pytest.raises(TypeError, match=msg):
        LocalProjections(y, shock_idx=shock_idx, lags=1, horizons=2)


@pytest.mark.parametrize("shock_idx", ["12", "01", b"1"], ids=["12", "01", "bytes"])
def test_str_shock_idx(shock_idx):
    # A str was iterated by character, so the error said that it contained
    # "1" (and "0" for "01") rather than that it is not an int
    y = np.random.default_rng(20261126).standard_normal((80, 3))
    msg = rf"shock_idx must be an int or a sequence of int, but it is {shock_idx!r}"
    with pytest.raises(TypeError, match=msg):
        LocalProjections(y, shock_idx=shock_idx, lags=1, horizons=2)


@pytest.mark.parametrize(
    "shock_idx",
    [np.array([0, 2]), [np.int64(0), np.int32(2)], [np.array(0), 2], range(0, 3, 2)],
    ids=["array", "numpy-ints", "0d-array", "range"],
)
def test_shock_idx_sequence_int_like(shock_idx):
    # Integers in any sequence are column indices. The list of ints is the
    # reference.
    y = np.random.default_rng(20261126).standard_normal((80, 3))
    res = LocalProjections(y, shock_idx=shock_idx, lags=1, horizons=2).fit()
    expected = LocalProjections(y, shock_idx=[0, 2], lags=1, horizons=2).fit()
    assert res.model.shock_idx == [0, 2]
    assert_allclose(res.irfs, expected.irfs, rtol=1e-12)


@pytest.mark.parametrize(
    "shock_idx",
    [[1.5], [np.nan], [True], [0, np.True_], ["a"], [" 1"], [b"1"]],
    ids=["1.5", "nan", "True", "np.True_", "name", "space", "bytes"],
)
def test_shock_idx_sequence_not_int(shock_idx):
    # The values were passed to int(), so [1.5] and [True] were both the
    # column index 1
    y = np.random.default_rng(20261126).standard_normal((80, 3))
    with pytest.raises(TypeError, match="shock_idx must be an int or a sequence"):
        LocalProjections(y, shock_idx=shock_idx, lags=1, horizons=2)


@pytest.mark.parametrize(
    "shock_idx, equivalent",
    [
        ("1", [1]),
        (["1"], [1]),
        ([1.0], [1]),
        (np.array([0.0, 2.0]), [0, 2]),
        ([0, "2"], [0, 2]),
    ],
    ids=["str", "str-list", "float", "float-array", "mixed"],
)
def test_shock_idx_deprecated_forms(shock_idx, equivalent):
    y = np.random.default_rng(20261126).standard_normal((80, 3))
    expected = LocalProjections(y, shock_idx=equivalent, horizons=2).fit()
    with pytest.warns(FutureWarning, match="A float or str in shock_idx"):
        lp = LocalProjections(y, shock_idx=shock_idx, horizons=2)
    assert lp.shock_idx == equivalent
    assert_allclose(lp.fit().irfs, expected.irfs, rtol=1e-12)


@pytest.mark.parametrize("shock_idx", ["0", ["0"]], ids=["str", "list"])
def test_shock_idx_str_that_names_another_column(shock_idx):
    # "0" is the name of column 1, so the column it means is not known
    rng = np.random.default_rng(20261126)
    y = pd.DataFrame(rng.standard_normal((80, 2)), columns=["1", "0"])
    with pytest.raises(TypeError, match="shock_idx must be an int"):
        LocalProjections(y, shock_idx=shock_idx, horizons=2)


# ---------------------------------------------------------------------------
# Contracts of the documented parameters, attributes and methods
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("form", ["list", "dataframe", "int"])
def test_endog_input_forms(form):
    rng = np.random.default_rng(1121)
    y = rng.standard_normal((120, 3))
    if form == "int":
        y = np.round(10 * y)
    index = pd.date_range("2000-01-01", periods=120, freq="MS")
    endog = {
        "list": y.tolist(),
        "dataframe": pd.DataFrame(y, index=index, columns=["a", "b", "c"]),
        "int": y.astype(np.int64),
    }[form]
    expected = LocalProjections(y, shock_idx=1, lags=2, horizons=4).fit()
    lp = LocalProjections(endog, shock_idx=1, lags=2, horizons=4)
    res = lp.fit()
    names = ["a", "b", "c"] if form == "dataframe" else ["y0", "y1", "y2"]
    assert lp.endog_names == names
    assert lp.shock_names == [names[1]]
    assert isinstance(lp.endog, np.ndarray)
    assert lp.endog.dtype == np.float64
    assert_allclose(res.irfs, expected.irfs, rtol=1e-10)
    # atol: the h = 0 own response is an exact fit, its standard error is
    # zero up to rounding
    atol = 1e-12 * expected.stderr.max()
    assert_allclose(res.stderr, expected.stderr, rtol=1e-10, atol=atol)


def test_endog_series_matches_1d():
    rng = np.random.default_rng(1122)
    y = rng.standard_normal(150)
    index = pd.date_range("2000-01-01", periods=150, freq="MS")
    expected = LocalProjections(y, lags=1, horizons=3).fit()
    lp = LocalProjections(pd.Series(y, index=index, name="gdp"), lags=1, horizons=3)
    res = lp.fit()
    assert lp.endog.shape == (150, 1)
    assert lp.endog_names == ["y0"]
    assert_allclose(res.irfs, expected.irfs, rtol=1e-10)
    # atol: the h = 0 response is an exact fit, see test_endog_input_forms
    atol = 1e-12 * expected.stderr.max()
    assert_allclose(res.stderr, expected.stderr, rtol=1e-10, atol=atol)


@pytest.mark.parametrize(
    "shock_idx",
    [2, np.int64(2), [2], (2,), np.array([2])],
    ids=["int", "int64", "list", "tuple", "ndarray"],
)
def test_shock_idx_forms(shock_idx):
    rng = np.random.default_rng(1123)
    y = rng.standard_normal((100, 3))
    expected = LocalProjections(y, shock_idx=2, lags=1, horizons=3).fit()
    lp = LocalProjections(y, shock_idx=shock_idx, lags=1, horizons=3)
    assert lp.shock_idx == [2]
    assert_allclose(lp.fit().irfs, expected.irfs, rtol=1e-12)


def _lp_by_hand(y, exog, shock_idx, lags, horizons, trend):
    # Direct construction of the h-step regressions, with an uncentered
    # trend: the centering of the trend in the code changes only the
    # constant, not the coefficient on the shock or its standard error
    nobs = y.shape[0]
    t = np.arange(lags, nobs - horizons)
    irfs = np.empty((horizons + 1, y.shape[1]))
    stderr = np.empty_like(irfs)
    cols = [y[t, shock_idx]] + [
        y[t - lag, i] for lag in range(1, lags + 1) for i in range(y.shape[1])
    ]
    if exog is not None:
        cols.append(exog[t])
    if trend in ("c", "ct"):
        cols.append(np.ones(t.shape[0]))
    if trend == "ct":
        cols.append(t.astype(float))
    x = np.column_stack(cols)
    for h in range(horizons + 1):
        # documented automatic bandwidth
        nlags = max(h, int(np.ceil(4 * (max(h, 1) / 100) ** (2 / 9))))
        for i in range(y.shape[1]):
            res = OLS(y[t + h, i], x).fit(
                cov_type="HAC", cov_kwds={"maxlags": nlags, "use_correction": False}
            )
            irfs[h, i] = res.params[0]
            stderr[h, i] = res.bse[0]
    return irfs, stderr


@pytest.mark.parametrize("trend", ["n", "c", "ct"])
@pytest.mark.parametrize("with_exog", [False, True])
def test_trend_exog_and_bandwidth_by_hand(trend, with_exog):
    y, _ = _make_var1(T=160, n=2, seed=1124)
    rng = np.random.default_rng(1125)
    exog = rng.standard_normal(160) if with_exog else None
    res = LocalProjections(
        y, shock_idx=1, lags=2, horizons=5, exog=exog, trend=trend
    ).fit()
    irfs, stderr = _lp_by_hand(y, exog, 1, 2, 5, trend)
    assert_allclose(res.irfs[:, :, 0], irfs, rtol=1e-8)
    # h = 0 own response is an exact fit with a zero standard error
    assert_allclose(res.stderr[1:, :, 0], stderr[1:], rtol=1e-6)
    assert_allclose(res.stderr[0, 0, 0], stderr[0, 0], rtol=1e-6)


@pytest.mark.parametrize("redundant", ["repeated", "sum", "constant"])
def test_collinear_controls_stderr(redundant):
    # A redundant control changes neither the effects of the shock nor their
    # standard errors
    y, _ = _make_var1(T=120, n=2, seed=977)
    x = np.random.default_rng(978).standard_normal((120, 2))
    extra = {"repeated": x[:, 0], "sum": x.sum(1), "constant": np.ones(120)}
    kwargs = {"shock_idx": 1, "lags": 1, "horizons": 3}
    model = LocalProjections(y, exog=np.column_stack((x, extra[redundant])), **kwargs)
    with pytest.warns(SingularMatrixWarning):
        res = model.fit()
    expected = LocalProjections(y, exog=x, **kwargs).fit()
    # the response of the shock at h = 0 is an exact fit with a zero error,
    # up to rounding, which atol covers
    assert_allclose(res.irfs, expected.irfs, rtol=1e-8, atol=1e-12)
    assert_allclose(res.stderr, expected.stderr, rtol=1e-8, atol=1e-12)


def test_stderr_does_not_depend_on_units():
    # Levels of the order of 1e14 next to the constant and the trend
    rng = np.random.default_rng(7)
    y = 10 + 0.02 * rng.standard_normal((200, 2)).cumsum(0)
    base = LocalProjections(y, horizons=3, lags=2, trend="ct").fit()
    res = LocalProjections(1e13 * y, horizons=3, lags=2, trend="ct").fit()
    assert_allclose(res.irfs, base.irfs, rtol=1e-8, atol=1e-12)
    assert_allclose(res.stderr, base.stderr, rtol=1e-8, atol=1e-12)


def test_no_residual_degrees_of_freedom_raises():
    # The regressors are the shock, one lag of both variables and a constant
    y, _ = _make_var1(T=20, n=2, seed=979)
    res = LocalProjections(y, lags=1, horizons=14).fit()
    assert res.nobs == 5
    assert np.all(res.stderr[1:] > 0)
    with pytest.raises(ValueError, match="4 observations and 4 regressors"):
        LocalProjections(y, lags=1, horizons=15).fit()


@pytest.mark.parametrize("shocks", ["in_exog", "twice"])
def test_unidentified_shock_raises(shocks):
    y, _ = _make_var1(T=100, n=2, seed=980)
    if shocks == "in_exog":
        model = LocalProjections(y, exog=y[:, 0])
    else:
        model = LocalProjections(y, shock_idx=[0, 0])
    with pytest.raises(ValueError, match="not identified"):
        model.fit()


@pytest.mark.parametrize("alpha", [0.05, 0.32])
def test_conf_int_closed_form(alpha):
    y, _ = _make_var1(T=200)
    res = LocalProjections(y, shock_idx=[0, 1], lags=1, horizons=4).fit()
    q = stats.norm.ppf(1 - alpha / 2)
    ci = res.conf_int(alpha=alpha)
    assert_allclose(ci[..., 0], res.irfs - q * res.stderr, rtol=1e-12)
    assert_allclose(ci[..., 1], res.irfs + q * res.stderr, rtol=1e-12)


def test_cumulative_effects_and_attributes():
    y, _ = _make_var1(T=200)
    lp = LocalProjections(y, shock_idx=[0, 1], lags=3, horizons=6)
    res = lp.fit()
    assert_allclose(res.cumulative_effects(), np.cumsum(res.irfs, axis=0), rtol=1e-12)
    assert res.model is lp
    assert res.horizons == 6
    assert res.nobs == 200 - 3 - 6
    assert res.irfs.shape == res.stderr.shape == (7, 2, 2)
    assert repr(res) == (
        "LocalProjectionsResults(n_endog=2, n_shock=2, horizons=6, nobs=191)"
    )


@pytest.mark.thread_unsafe(reason="uses matplotlib")
@pytest.mark.matplotlib
def test_plot_irfs_drawn(close_figures):
    rng = np.random.default_rng(1126)
    y = pd.DataFrame(rng.standard_normal((150, 3)), columns=["a", "b", "c"])
    res = LocalProjections(y, shock_idx=[0, 2], lags=1, horizons=3).fit()
    alpha = 0.2
    ci = res.conf_int(alpha=alpha)

    def check(ax, i, j):
        shock = ["a", "c"][j]
        assert ax.get_title() == f"{shock} → {['a', 'b', 'c'][i]}"
        assert_allclose(ax.lines[0].get_ydata(), res.irfs[:, i, j], rtol=1e-12)
        vertices = ax.collections[0].get_paths()[0].vertices
        for h in range(4):
            band = vertices[np.isclose(vertices[:, 0], h), 1]
            assert_allclose(band.min(), ci[h, i, j, 0], rtol=1e-12)
            assert_allclose(band.max(), ci[h, i, j, 1], rtol=1e-12)

    fig = res.plot_irfs(alpha=alpha, n_cols=4)
    assert len(fig.axes) == 8
    assert [ax.get_visible() for ax in fig.axes] == [True] * 6 + [False] * 2
    assert_allclose(fig.get_size_inches(), [16, 6])
    pairs = [(i, j) for j in range(2) for i in range(3)]
    for ax, (i, j) in zip(fig.axes, pairs, strict=False):
        check(ax, i, j)

    # An int impulse is the position in shock_idx, a str one the name
    for impulse in (1, "c"):
        fig = res.plot_irfs(impulse=impulse, alpha=alpha, figsize=(5, 4))
        assert len(fig.axes) == 3
        assert_allclose(fig.get_size_inches(), [5, 4])
        for i, ax in enumerate(fig.axes):
            check(ax, i, 1)
    for response in (1, "b"):
        fig = res.plot_irfs(response=response, alpha=alpha)
        assert len(fig.axes) == 2
        for j, ax in enumerate(fig.axes):
            check(ax, 1, j)


@pytest.mark.parametrize(
    "convert",
    [lambda a: a, lambda a: a.astype(np.int64), lambda a: a.tolist()],
    ids=["float", "int64", "list"],
)
def test_exog_is_2d_float(convert):
    # array_like converts exog to a 2-d float array, so an integer array or a
    # list gives the same exog and fit as the float array
    rng = np.random.default_rng(20261127)
    y = rng.standard_normal((80, 2))
    exog = rng.integers(0, 5, size=(80, 2)).astype(float)
    lp = LocalProjections(y, lags=1, horizons=2, exog=convert(exog))
    assert lp.exog.dtype == np.float64
    assert_allclose(lp.exog, exog, rtol=0)
    expected = LocalProjections(y, lags=1, horizons=2, exog=exog).fit()
    assert_allclose(lp.fit().irfs, expected.irfs, rtol=1e-12)
