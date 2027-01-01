import json
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pandas as pd
import pytest

import statsmodels
from statsmodels.multivariate.cancorr import CanCorr, select_cancorr_penalty
from statsmodels.tools.sm_exceptions import LabelMatchingWarning


def correlation(model, x, y):
    u, v = model.transform(x, y)
    return np.corrcoef(u[:, 0], v[:, 0])[0, 1]


def test_cv_matches_train_only_preprocessing_and_manual_fold_scores():
    rng = np.random.default_rng(93)
    x = rng.normal(size=(30, 6))
    y = x[:, :2] @ rng.normal(size=(2, 4)) + rng.normal(size=(30, 4))
    x[::3] *= 100
    y[1::3] += 100
    grid = [(0.1, 1), (1, 0.1), (1, 1)]
    result = select_cancorr_penalty(y, x, grid, cv=3, standardize=True, rng=72)
    expected = np.empty((len(grid), 3))
    for i, penalty in enumerate(grid):
        for j, (train, validation) in enumerate(result.folds):
            model = CanCorr(y[train], x[train], penalty=penalty, standardize=True)
            expected[i, j] = correlation(model, x[validation], y[validation])
    # Fold scores are correlations in [-1, 1]; some folds can give values
    # near zero, so an absolute tolerance is needed. The reference and the
    # implementation use the same data and the same fold splits.
    assert_allclose(result.cv_scores, expected, atol=1e-12, rtol=1e-12)
    # Mean scores can also be near zero for the same reason.
    assert_allclose(result.mean_scores, expected.mean(1), atol=1e-12, rtol=1e-12)
    assert result.penalty == grid[np.argmax(expected.mean(1))]
    assert_allclose(result.model.x_mean, x.mean(0))
    assert_allclose(result.model.y_mean, y.mean(0))
    # Standardizing before splitting would change the fitted directions here.
    train, validation = result.folds[0]
    x_global, y_global = x / x.std(0, ddof=1), y / y.std(0, ddof=1)
    leaked = CanCorr(y_global[train], x_global[train], penalty=grid[0])
    leaked_score = correlation(leaked, x_global[validation], y_global[validation])
    assert abs(leaked_score - expected[0, 0]) > 1e-6


def test_cv_keeps_negative_validation_correlations():
    x = np.random.default_rng(8).normal(size=(30, 3))
    y = x[:, :1].copy()
    first_validation = np.random.default_rng(31).permutation(len(x))[:10]
    y[first_validation] *= -1
    result = select_cancorr_penalty(y, x, [(1, 1)], cv=3, rng=31)
    assert result.cv_scores[0, 0] < -0.9


def test_cv_ties_prefer_larger_total_penalty():
    x = np.arange(30.)[:, None]
    result = select_cancorr_penalty(x, x, [(0.1, 0.1), (10, 1)], cv=3, rng=2)
    assert result.penalty == (10, 1)


def test_cv_reproducibility_without_modifying_global_rng():
    x = np.random.default_rng(9).normal(size=(30, 3))
    y = np.random.default_rng(10).normal(size=(30, 2))
    state = np.random.get_state()[1].copy()
    a = select_cancorr_penalty(y, x, [(0.1, 1), (1, 1)], cv=3, rng=14)
    b = select_cancorr_penalty(y, x, [(0.1, 1), (1, 1)], cv=3, rng=14)
    assert_array_equal(a.cv_scores, b.cv_scores)
    assert_array_equal(np.random.get_state()[1], state)
    validation_rows = np.concatenate([test for _, test in a.folds])
    assert_array_equal(np.sort(validation_rows), np.arange(len(x)))
    for train, test in a.folds:
        assert len(np.intersect1d(train, test)) == 0


def test_inapplicable_zero_penalty_is_recorded_and_not_selected():
    x = np.random.default_rng(1).normal(size=(18, 25))
    y = np.random.default_rng(2).normal(size=(18, 20))
    result = select_cancorr_penalty(y, x, [(0, 0), (1, 1)], cv=3, rng=1)
    assert result.penalty == (1, 1)
    assert np.isnan(result.mean_scores[0])
    assert len(result.failures) == 3
    with pytest.raises(ValueError, match=r"candidate|penalt"):
        select_cancorr_penalty(y, x, [(0, 0)], cv=3, rng=1)


@pytest.mark.parametrize("grid,cv", [([], 3), ([(1, -1)], 3), ([(1, 1)], 1),
                                    ([(1, 1)], 11), ([(1, 1)], 1.5)])
def test_invalid_cv_configuration(grid, cv):
    x = np.random.default_rng(1).normal(size=(20, 3))
    with pytest.raises((TypeError, ValueError)):
        select_cancorr_penalty(x, x, grid, cv=cv, rng=1)


@pytest.mark.parametrize("standardize", [True, False])
def test_positive_grid_wide_collinear_matches_full_fold_refits(standardize):
    rng = np.random.default_rng(515)
    x, y = rng.normal(size=(30, 45)), rng.normal(size=(30, 35))
    x[:, -1], y[:, -1] = 4., y[:, 0]
    grid = [(a, b) for a in (.01, 1, 10) for b in (.01, 1, 10)]
    result = select_cancorr_penalty(y, x, grid, cv=3, standardize=standardize, rng=5)
    manual = np.empty((len(grid), 3))
    for i, penalty in enumerate(grid):
        for j, (train, validation) in enumerate(result.folds):
            fit = CanCorr(y[train], x[train], penalty=penalty,
                          standardize=standardize)
            manual[i, j] = correlation(fit, x[validation], y[validation])
    # Correlation entries can be near zero, so both tolerances are kept.
    assert_allclose(result.cv_scores, manual, atol=1e-12, rtol=1e-12)
    assert result.penalty == grid[np.argmax(manual.mean(1))]


def test_selector_is_available_from_multivariate_api():
    from statsmodels.multivariate import api

    assert api.select_cancorr_penalty is select_cancorr_penalty


@pytest.mark.parametrize("option", [False, True])
def test_select_cancorr_penalty_matches_labels(option):
    rng = np.random.default_rng(7)
    n = 30
    labels = [f"r{i}" for i in range(n)]
    base_x = pd.DataFrame(rng.normal(size=(n, 3)), index=labels)
    base_y = pd.DataFrame(rng.normal(size=(n, 2)), index=labels)
    permuted_y = base_y.iloc[rng.permutation(n)].copy()
    grid = [(0.1, 1), (1, 1)]

    ordered = select_cancorr_penalty(base_y.to_numpy(), base_x.to_numpy(), grid, cv=3, rng=11)
    positional = select_cancorr_penalty(
        permuted_y.to_numpy(), base_x.to_numpy(), grid, cv=3, rng=11
    )
    assert not np.allclose(positional.cv_scores, ordered.cv_scores)

    with statsmodels.option_context("future.match_labels", option):
        if option:
            with warnings.catch_warnings():
                warnings.simplefilter("error", LabelMatchingWarning)
                matched = select_cancorr_penalty(permuted_y, base_x, grid, cv=3, rng=11)
            # Fold correlations can be near zero, so atol is included.
            assert_allclose(matched.cv_scores, ordered.cv_scores, atol=1e-12, rtol=1e-12)
        else:
            with pytest.warns(LabelMatchingWarning, match="select_cancorr_penalty"):
                res_pos = select_cancorr_penalty(permuted_y, base_x, grid, cv=3, rng=11)
            # Fold correlations can be near zero, so atol is included.
            assert_allclose(res_pos.cv_scores, positional.cv_scores, atol=1e-12, rtol=1e-12)

        # Different labels raise when matching is enabled, and warn when disabled.
        different_y = base_y.set_axis([f"other_{i}" for i in range(n)])
        if option:
            with pytest.raises(ValueError, match="different labels"):
                select_cancorr_penalty(different_y, base_x, grid, cv=3, rng=11)
        else:
            with pytest.warns(LabelMatchingWarning, match="will raise"):
                select_cancorr_penalty(different_y, base_x, grid, cv=3, rng=11)

        # Default RangeIndex: paired without LabelMatchingWarning in either mode.
        default_x = base_x.reset_index(drop=True)
        default_y = base_y.reset_index(drop=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error", LabelMatchingWarning)
            res_def = select_cancorr_penalty(default_y, default_x, grid, cv=3, rng=11)
        # Fold correlations can be near zero, so atol is included.
        assert_allclose(res_def.cv_scores, ordered.cv_scores, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("option", [False, True])
def test_transform_matches_labels(option):
    rng = np.random.default_rng(8)
    n = 40
    labels = [f"r{i}" for i in range(n)]
    x = pd.DataFrame(rng.normal(size=(n, 3)), index=labels)
    y = pd.DataFrame(rng.normal(size=(n, 2)), index=labels)
    model = CanCorr(y.to_numpy(), x.to_numpy(), penalty=(0.1, 1))
    u_ordered, v_ordered = model.transform(x.to_numpy(), y.to_numpy())
    permuted_y = y.iloc[rng.permutation(n)].copy()
    _, v_pos_expected = model.transform(x.to_numpy(), permuted_y.to_numpy())
    assert not np.allclose(v_pos_expected, v_ordered)

    with statsmodels.option_context("future.match_labels", option):
        if option:
            with warnings.catch_warnings():
                warnings.simplefilter("error", LabelMatchingWarning)
                u_matched, v_matched = model.transform(x, permuted_y)
            # Row reordering can introduce floating-point rounding near zero.
            assert_allclose(u_matched, u_ordered, rtol=1e-12, atol=1e-14)
            assert_allclose(v_matched, v_ordered, rtol=1e-12, atol=1e-14)
        else:
            with pytest.warns(LabelMatchingWarning, match="CanCorr.transform"):
                u_pos, v_pos = model.transform(x, permuted_y)
            # Row reordering can introduce floating-point rounding near zero.
            assert_allclose(u_pos, u_ordered, rtol=1e-12, atol=1e-14)
            assert_allclose(v_pos, v_pos_expected, rtol=1e-12, atol=1e-14)

        # Different labels raise when matching is enabled, and warn when disabled.
        different_y = y.set_axis([f"other_{i}" for i in range(n)])
        if option:
            with pytest.raises(ValueError, match="different labels"):
                model.transform(x, different_y)
        else:
            with pytest.warns(LabelMatchingWarning, match="will raise"):
                model.transform(x, different_y)

        # Default RangeIndex: paired without LabelMatchingWarning in either mode.
        default_x = x.reset_index(drop=True)
        default_y = y.reset_index(drop=True)
        with warnings.catch_warnings():
            warnings.simplefilter("error", LabelMatchingWarning)
            u_def, v_def = model.transform(default_x, default_y)
        # Row reordering can introduce floating-point rounding near zero.
        assert_allclose(u_def, u_ordered, rtol=1e-12, atol=1e-14)
        assert_allclose(v_def, v_ordered, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("case", [0, 1, 2])
def test_cv_scores_against_r(case):
    # R 4.6.2: CCA::rcc on each training fold with lambda = penalty times the mean
    # variance of the training data, and cor of the first pair of held-out scores
    # tests/results/generate_results_multivariate.R
    path = Path(__file__).resolve().parent / "results"
    text = (path / "results_multivariate_r.json").read_text(encoding="utf-8")
    ref = json.loads(text)["cv"][case]
    x, y = (
        pd.read_csv(path / "ridge_cca" / "ridge_lowdim" / name, header=None).to_numpy()
        for name in ("x.csv", "y.csv")
    )
    # the stream of RandomState does not change between NumPy versions
    result = select_cancorr_penalty(
        y, x, ref["grid"], cv=3, standardize=ref["standardize"],
        rng=np.random.RandomState(0),
    )
    rows = np.concatenate([validation for _, validation in result.folds])
    assert_array_equal(rows, ref["permutation"])
    assert_allclose(result.cv_scores, ref["scores"], rtol=1e-10)
    assert_allclose(result.mean_scores, np.mean(ref["scores"], 1), rtol=1e-10)
    best = np.argmax(np.mean(ref["scores"], 1))
    assert result.penalty == tuple(ref["grid"][best])
