"""Permutation rank inference: external references and inferential safeguards."""

import json
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from statsmodels.multivariate.cancorr import CanCorr
from statsmodels.tools.sm_exceptions import HypothesisTestWarning

pytestmark = pytest.mark.filterwarnings(
    "ignore:Later canonical rank permutation tests:"
    "statsmodels.tools.sm_exceptions.HypothesisTestWarning"
)


@pytest.mark.parametrize("n", [8, 100])
def test_later_roots_warn_without_claiming_a_safe_sample_size(n):
    rng = np.random.default_rng(815)
    fit = CanCorr(rng.normal(size=(n, 3)), rng.normal(size=(n, 3)))
    with pytest.warns(HypothesisTestWarning, match=f"n={n}, p=3, q=3"):
        result = fit.permutation_test(n_components=3, n_resamples=19, rng=87)
    assert "finite-sample" in result.summary().as_text()


def test_first_root_does_not_warn_about_later_permutations():
    import warnings

    rng = np.random.default_rng(816)
    fit = CanCorr(rng.normal(size=(8, 3)), rng.normal(size=(8, 3)))
    with warnings.catch_warnings():
        warnings.simplefilter("error", HypothesisTestWarning)
        first = fit.permutation_test(n_components=1, n_resamples=19, rng=87)
    assert "finite-sample" not in first.summary().as_text()


def test_base_r_cancor_reference_for_each_tail_and_complement():
    from statsmodels.multivariate.cancorr import (
        _permutation_cca_basis,
        _permutation_cca_distribution,
    )

    path = Path(__file__).parent / "results" / "cancorr_permutation.json"
    for case in json.loads(path.read_text())["cases"]:
        x, y = np.asarray(case["x"]), np.asarray(case["y"])
        u, v, roots = _permutation_cca_basis(x, y)
        distribution = _permutation_cca_distribution(
            u, v, np.asarray(case["permutations"]), len(roots)
        )
        assert_allclose(roots, case["roots"], rtol=1e-12)
        assert_allclose(distribution, case["null_distribution"], rtol=1e-12)
        observed = np.asarray(case["statistic"])
        raw = (1 + (distribution >= observed).sum(0)) / (len(distribution) + 1)
        assert_allclose(raw, case["pvalues_raw"])
        assert_allclose(np.maximum.accumulate(raw), case["pvalues"])

        class FixedPermutations(np.random.RandomState):
            def permutation(self, n):
                return np.asarray(next(self.orders), dtype=np.intp)

        rng = FixedPermutations(3)
        rng.orders = iter(case["permutations"])
        result = CanCorr(y, x).permutation_test(
            n_resamples=len(distribution), rng=rng)
        assert_allclose(result.statistic, observed, rtol=1e-12)
        assert_allclose(result.cancorr, case["roots"], rtol=1e-12)
        assert_allclose(result.null_distribution, distribution, rtol=1e-12)
        assert_allclose(result.pvalues_raw, case["pvalues_raw"])
        assert_allclose(result.pvalues, case["pvalues"])
        assert result.nobs == len(x)
        assert str(result) == result.summary().as_text()


def test_scalar_matches_explicit_absolute_correlation_permutations():
    x = np.array([0., 1., 2., 4., 7., 8., 12., 13.])[:, None]
    y = np.array([4., 2., 1., 8., 3., 9., 7., 6.])[:, None]
    result = CanCorr(y, x).permutation_test(n_resamples=99, rng=81)
    rng = np.random.default_rng(81)
    observed = abs(np.corrcoef(x[:, 0], y[:, 0])[0, 1])
    permuted = [abs(np.corrcoef(x[rng.permutation(len(x)), 0], y[:, 0])[0, 1])
                for _ in range(99)]
    expected = (1 + np.sum(np.asarray(permuted) >= observed)) / 100
    assert_allclose(result.pvalues, [expected])
    assert_allclose(result.cancorr, [observed])


def test_identity_permutations_remain_ties_for_almost_perfect_links():
    class IdentityPermutations(np.random.RandomState):
        def permutation(self, n):
            return np.arange(n)

    rng = np.random.default_rng(1799716364)
    x, y = rng.normal(size=(8, 3)), rng.normal(size=(8, 3))
    y[:, :2] = .99999 * x[:, :2] + np.sqrt(1 - .99999 ** 2) * y[:, :2]
    result = CanCorr(y, x).permutation_test(
        n_resamples=9, rng=IdentityPermutations(1))
    assert_array_equal(result.pvalues_raw, np.ones(3))


def test_unequal_dimensions_preserve_complements_and_determinism():
    rng = np.random.default_rng(711)
    x, y = rng.normal(size=(40, 5)), rng.normal(size=(40, 2))
    model = CanCorr(y, x)
    a = model.permutation_test(n_resamples=49, rng=17)
    b = model.permutation_test(n_resamples=49, rng=17)
    assert_array_equal(a.null_distribution, b.null_distribution)
    assert a.null_distribution.shape == (49, 2)
    # Invertible within-view transformations cannot change rank inference.
    transformed = CanCorr(y @ np.array([[2., 1.], [0., 3.]]), x * np.arange(1, 6))
    c = transformed.permutation_test(n_resamples=49, rng=17)
    # Wilks statistics can be small, so an absolute tolerance is kept.
    assert_allclose(a.null_distribution, c.null_distribution, atol=1e-12, rtol=1e-12)
    assert_array_equal(a.pvalues, c.pvalues)


@pytest.mark.parametrize("options,match", [
    ({"n_resamples": 0}, "n_resamples"),
    ({"n_resamples": True}, "n_resamples"),
    ({"n_components": 0}, "n_components"),
    ({"n_components": 1.5}, "n_components"),
    ({"n_components": 4}, "n_components"),
])
def test_invalid_arguments(options, match):
    rng = np.random.default_rng(90)
    model = CanCorr(rng.normal(size=(30, 2)), rng.normal(size=(30, 3)))
    with pytest.raises((TypeError, ValueError), match=match):
        model.permutation_test(**options)


def test_reporting_fewer_hypotheses_keeps_full_original_tails():
    rng = np.random.default_rng(1)
    model = CanCorr(rng.normal(size=(40, 3)), rng.normal(size=(40, 5)))
    full = model.permutation_test(n_resamples=29, rng=3)
    first = model.permutation_test(n_components=1, n_resamples=29, rng=3)
    assert_array_equal(first.null_distribution, full.null_distribution[:, :1])
    assert_array_equal(first.pvalues, full.pvalues[:1])


def test_perfect_link_no_zero_pvalue_or_nan_statistic():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(30, 1))
    result = CanCorr(x, x).permutation_test(n_resamples=19, rng=16)
    assert result.pvalues[0] == 1 / 20
    assert not np.isnan(result.statistic).any()


@pytest.mark.parametrize("values", [
    np.arange(5.),
    np.array([-.1446474842707254, -.49230671566860407, 0.,
              .49230671566860407, .1446474842707254]),
])
def test_full_scalar_permutation_group_matches_exact_probability(values):
    from itertools import permutations

    class EnumeratedPermutations(np.random.RandomState):
        def permutation(self, n):
            return np.asarray(next(self.orders), dtype=np.intp)

    rng = EnumeratedPermutations(3)
    rng.orders = iter(list(permutations(range(5)))[1:])
    x = values[:, None]
    result = CanCorr(x, x).permutation_test(n_resamples=119, rng=rng)
    # Identity and reversal are the two arrangements with absolute r = 1.
    assert_allclose(result.pvalues_raw, [2 / 120], rtol=1e-12)


def test_rejects_geometrically_degenerate_sample_size():
    rng = np.random.default_rng(10)
    fit = CanCorr(rng.normal(size=(8, 4)), rng.normal(size=(8, 5)))
    with pytest.raises(ValueError, match="observations"):
        fit.permutation_test(n_resamples=9, rng=87)


def test_reference_is_reproducible_without_global_random_state_changes():
    rng = np.random.default_rng(881)
    fit = CanCorr(rng.normal(size=(30, 2)), rng.normal(size=(30, 3)))
    a = fit.permutation_test(n_resamples=31, rng=8)
    b = fit.permutation_test(n_resamples=31, rng=8)
    assert_array_equal(a.null_distribution, b.null_distribution)
    assert_array_equal(a.pvalues, b.pvalues)


def test_permutation_inference_is_invariant_to_variable_units():
    rng = np.random.default_rng(212)
    x, y = rng.normal(size=(40, 3)), rng.normal(size=(40, 2))
    original = CanCorr(y, x).permutation_test(n_resamples=39, rng=9)
    scaled = CanCorr(y * [1e-8, 1e8], x * [1e8, 1, 1e-8]).permutation_test(
        n_resamples=39, rng=9)
    assert_allclose(original.null_distribution, scaled.null_distribution, rtol=1e-10)
    assert_array_equal(original.pvalues, scaled.pvalues)


def test_result_class_is_exported_from_multivariate_api():
    from statsmodels.multivariate import api
    from statsmodels.multivariate.cancorr import CanCorrRankTestResults

    assert api.CanCorrRankTestResults is CanCorrRankTestResults


def test_check_random_state_rejects_float_and_accepts_true():
    rng = np.random.default_rng(3)
    model = CanCorr(rng.normal(size=(30, 2)), rng.normal(size=(30, 3)))
    # True and float seeds emit FutureWarning via check_random_state.
    with pytest.warns(FutureWarning, match="Passing seed of type bool is deprecated"):
        first = model.permutation_test(n_resamples=9, rng=True)
    with pytest.warns(FutureWarning, match="Passing seed of type bool is deprecated"):
        second = model.permutation_test(n_resamples=9, rng=True)
    assert_array_equal(first.null_distribution, second.null_distribution)
    with pytest.warns(FutureWarning, match="Passing seed of type float is deprecated"):
        model.permutation_test(n_resamples=9, rng=2.5)
