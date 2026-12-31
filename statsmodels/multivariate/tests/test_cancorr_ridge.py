"""Ridge extension of CanCorr, including independent R reference values."""

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pandas as pd
import pytest

from statsmodels.multivariate.cancorr import CanCorr


def paired_data(n=45, p=7, q=5):
    rng = np.random.default_rng(148)
    x = rng.normal(size=(n, p))
    y = x[:, :2] @ rng.normal(size=(2, q)) + rng.normal(size=(n, q))
    return x, y


def test_explicit_zero_penalty_preserves_classical_outputs():
    x, y = paired_data()
    old = CanCorr(y, x)
    zero = CanCorr(y, x, penalty=(0, 0))
    assert_array_equal(zero.cancorr, old.cancorr)
    assert_array_equal(zero.x_cancoef, old.x_cancoef)
    assert_array_equal(zero.y_cancoef, old.y_cancoef)
    pd.testing.assert_frame_equal(zero.corr_test().stats, old.corr_test().stats)
    u, _ = zero.transform(x, y)
    # Off-diagonal elements of a Gram matrix near the identity are
    # compared against zero, so an absolute tolerance is required.
    assert_allclose(u.T @ u, np.eye(len(zero.cancorr)), atol=1e-12)


@pytest.mark.parametrize("case,penalty", [
    ("classical", (0, 0)), ("ridge_lowdim", (0.3, 1.2)), ("ridge_wide", (0.3, 1.2)),
])
def test_ridge_matches_independent_r_reference(case, penalty):
    fixture = Path(__file__).parent / "results/ridge_cca" / case
    x = np.loadtxt(fixture / "x.csv", delimiter=",")
    y = np.loadtxt(fixture / "y.csv", delimiter=",")
    ref = np.loadtxt(fixture / "r_results.csv", delimiter=",", skiprows=1)
    model = CanCorr(y, x, penalty=penalty)
    assert_allclose(model.penalized_roots[:3], ref[:, 0], rtol=1e-6)
    assert_allclose(model.cancorr[:3], ref[:, 1], rtol=1e-6)
    for view, coefs in [("x", model.x_cancoef), ("y", model.y_cancoef)]:
        expected = np.loadtxt(fixture / f"r_{view}_weights.csv", delimiter=",")
        q1 = np.linalg.qr(coefs[:, :3], mode="reduced")[0]
        q2 = np.linalg.qr(expected, mode="reduced")[0]
        # Singular values are near one, so a relative tolerance is appropriate.
        assert_allclose(
            np.linalg.svd(q1.T @ q2, compute_uv=False), np.ones(3), rtol=1e-8
        )


def test_penalized_gram_constraints_and_separate_score_correlations():
    x, y = paired_data(n=18, p=32, q=25)
    model = CanCorr(y, x, penalty=(0.3, 1.2))
    xc, yc = x - x.mean(0), y - y.mean(0)
    gx = xc.T @ xc + (len(x) - 1) * model.lambda_x * np.eye(x.shape[1])
    gy = yc.T @ yc + (len(y) - 1) * model.lambda_y * np.eye(y.shape[1])
    k = len(model.cancorr)
    # Off-diagonal elements are compared to zero, so an absolute tolerance is
    # required.
    assert_allclose(model.x_cancoef.T @ gx @ model.x_cancoef, np.eye(k), atol=1e-10)
    assert_allclose(model.y_cancoef.T @ gy @ model.y_cancoef, np.eye(k), atol=1e-10)
    assert np.max(abs(model.cancorr - model.penalized_roots)) > 0.01


def test_transform_uses_training_preprocessing_and_accepts_one_row():
    x, y = paired_data()
    model = CanCorr(y, x, penalty=(0.1, 1), standardize=True)
    u, v = model.transform(x[:1] + 100, y[:1] - 100)
    assert_allclose(u, (x[:1] + 100 - model.x_mean) @ model.x_cancoef)
    assert_allclose(v, (y[:1] - 100 - model.y_mean) @ model.y_cancoef)
    assert_allclose(model.x_mean, x.mean(0))
    assert_allclose(model.y_mean, y.mean(0))


def test_negative_heldout_correlation_is_preserved():
    x = np.arange(8.)[:, None]
    model = CanCorr(x, x, penalty=1)
    u, v = model.transform(x, -x)
    # Target is -1, so a relative tolerance is appropriate.
    assert_allclose(np.corrcoef(u[:, 0], v[:, 0])[0, 1], -1, rtol=1e-12)


def test_legacy_f_test_is_not_available_for_ridge():
    x, y = paired_data()
    model = CanCorr(y, x, penalty=(1, 0))
    with pytest.raises(NotImplementedError, match=r"regulariz|penal"):
        model.corr_test()


def test_only_the_unpenalized_view_requires_full_column_rank():
    x, y = paired_data()
    x = np.column_stack([x, x[:, 0]])
    model = CanCorr(y, x, penalty=(1, 0))
    assert np.isfinite(model.cancorr).all()
    with pytest.raises(ValueError, match=r"rank|collinear"):
        CanCorr(y, x, penalty=(0, 1))


@pytest.mark.parametrize("penalty", [-1, (0, -1), (1, 2, 3), np.nan, (np.inf, 1)])
def test_invalid_penalties_are_rejected(penalty):
    x, y = paired_data()
    with pytest.raises(ValueError):
        CanCorr(y, x, penalty=penalty)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
@pytest.mark.parametrize("penalty", [(0.3, 1.2), (0, 1)])
def test_trace_relative_penalties_are_invariant_to_view_units(scale, penalty):
    x, y = paired_data()
    expected = CanCorr(y, x, penalty=penalty)
    actual = CanCorr(y / scale, x * scale, penalty=penalty)
    assert_allclose(actual.cancorr, expected.cancorr, rtol=1e-9)
    assert_allclose(actual.penalized_roots, expected.penalized_roots, rtol=1e-9)


def test_ridge_missing_drop_matches_explicit_complete_rows():
    x, y = paired_data()
    x[0, 0], y[1, 0] = np.nan, np.nan
    actual = CanCorr(y, x, penalty=1, standardize=True, missing="drop")
    expected = CanCorr(y[2:], x[2:], penalty=1, standardize=True)
    assert_allclose(actual.cancorr, expected.cancorr, rtol=1e-12)
    assert_allclose(actual.x_mean, expected.x_mean, rtol=1e-12)


def test_ridge_accepts_single_endog_and_preserves_input_data():
    x, y = paired_data()
    y = pd.Series(y[:, 0])
    before_x, before_y = x.copy(), y.copy()
    model = CanCorr(y, x, penalty=1, standardize=True)
    u, v = model.transform(x[:4], y.iloc[:4])
    assert u.shape == v.shape == (4, 1)
    assert_allclose(
        v, (np.asarray(y.iloc[:4])[:, None] - model.y_mean) @ model.y_cancoef
    )
    assert_array_equal(x, before_x)
    pd.testing.assert_series_equal(y, before_y)
