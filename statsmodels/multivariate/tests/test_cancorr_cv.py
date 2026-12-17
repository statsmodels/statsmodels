import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from statsmodels.multivariate.cancorr import CanCorr, select_cancorr_penalty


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
    assert_allclose(result.cv_scores, expected, atol=1e-12)
    assert_allclose(result.mean_scores, expected.mean(1), atol=1e-12)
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
    assert_allclose(result.cv_scores, manual, atol=1e-12, rtol=1e-12)
    assert result.penalty == grid[np.argmax(manual.mean(1))]


def test_selector_is_available_from_multivariate_api():
    from statsmodels.multivariate import api

    assert api.select_cancorr_penalty is select_cancorr_penalty
