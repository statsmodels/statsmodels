"""

Created on Fri Mar 01 14:56:56 2013

Author: Josef Perktold
"""

import copy
import dataclasses
from pathlib import Path
import pickle
import warnings

import numpy as np
from numpy.testing import (
    assert_allclose,
    assert_almost_equal,
    assert_array_less,
    assert_equal,
)
import pandas as pd
import pytest
from scipy import stats

from statsmodels import option_context
import statsmodels.stats.proportion as smprop
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    multinomial_proportions_confint,
    power_proportions_2indep,
    proportion_confint,
    samplesize_proportions_2indep_onetail,
    score_test_proportions_2indep,
)
from statsmodels.stats.rates import nonequivalence_poisson_2indep
from statsmodels.stats.tests.results.results_proportion import (
    res_binom,
    res_binom_methods,
)
from statsmodels.tools.sm_exceptions import (
    HypothesisTestWarning,
    LabelMatchingWarning,
)
from statsmodels.tools.testing import Holder

probci_methods = {
    "agresti_coull": "agresti-coull",
    "normal": "asymptotic",
    "beta": "exact",
    "wilson": "wilson",
    "jeffreys": "bayes",
}
confint_methods = [*probci_methods, "binom_test"]


def _wilson_confint_oracle(count, nobs, alpha, alternative):
    """Independent NumPy evaluation of the closed-form Wilson interval."""
    count, nobs = np.broadcast_arrays(
        np.asarray(count, dtype=float), np.asarray(nobs, dtype=float)
    )
    tail_probability = alpha if alternative != "two-sided" else alpha / 2
    z = stats.norm.isf(tail_probability)
    z2 = z**2
    denominator = nobs + z2
    center = (count + z2 / 2) / denominator
    half_width = z * np.sqrt(count * (nobs - count) / nobs + z2 / 4) / denominator
    lower = np.clip(center - half_width, 0, 1)
    upper = np.clip(center + half_width, 0, 1)
    if alternative == "larger":
        upper = np.ones_like(upper)
    elif alternative == "smaller":
        lower = np.zeros_like(lower)
    return lower, upper


@pytest.mark.parametrize("case", res_binom)
@pytest.mark.parametrize("method", probci_methods)
def test_confint_proportion(method, case):
    count, nobs = case
    idx = res_binom_methods.index(probci_methods[method])
    res_low = res_binom[case].ci_low[idx]
    res_upp = res_binom[case].ci_upp[idx]
    if method == "jeffreys" and (nobs == 30 or np.isnan(res_low)):
        # The reference is the highest density interval if nobs is 30, and nan
        # for 190 of 200. Compare with the equal-tailed interval, whose limit is
        # 0 or 1 if count is 0 or nobs.
        beta = stats.beta(count + 0.5, nobs - count + 0.5)
        res_low = 0 if count == 0 else beta.ppf(0.025)
        res_upp = 1 if count == nobs else beta.ppf(0.975)
    ci = proportion_confint(count, nobs, alpha=0.05, method=method)
    # we impose that confint is in [0, 1]
    res_low = max(res_low, 0)
    res_upp = min(res_upp, 1)
    assert_almost_equal(ci, [res_low, res_upp], decimal=6, err_msg=repr(case) + method)


@pytest.mark.parametrize("nobs", [1, 10, 30, 200])
def test_confint_proportion_jeffreys_boundary(nobs):
    # When count is 0 or nobs, the Jeffreys interval contains the estimate,
    # as in DescTools::BinomCI and astropy.stats.binom_conf_interval. The
    # other limit still uses alpha / 2.
    alpha = 0.05
    upp0 = stats.beta.isf(alpha / 2, 0.5, nobs + 0.5)
    low1 = stats.beta.ppf(alpha / 2, nobs + 0.5, 0.5)

    low, upp = proportion_confint(0, nobs, alpha=alpha, method="jeffreys")
    assert low == 0
    assert_allclose(upp, upp0, rtol=1e-13)
    low, upp = proportion_confint(nobs, nobs, alpha=alpha, method="jeffreys")
    assert upp == 1
    assert_allclose(low, low1, rtol=1e-13)

    count = np.array([0, nobs // 2, nobs])
    mid = count[1] + 0.5, nobs - count[1] + 0.5
    expected_low = [0, stats.beta.ppf(alpha / 2, *mid), low1]
    expected_upp = [upp0, stats.beta.isf(alpha / 2, *mid), 1]
    if nobs == 1:
        # count[1] is 0
        expected_low[1] = 0
    for cnt in (count, pd.Series(count)):
        low, upp = proportion_confint(cnt, nobs, alpha=alpha, method="jeffreys")
        assert_allclose(low, expected_low, rtol=1e-13)
        assert_allclose(upp, expected_upp, rtol=1e-13)

    ci = proportion_confint(
        0, nobs, alpha=alpha, method="jeffreys", alternative="larger"
    )
    assert_allclose(ci, [0, 1])
    ci = proportion_confint(
        nobs, nobs, alpha=alpha, method="jeffreys", alternative="smaller"
    )
    assert_allclose(ci, [0, 1])


@pytest.mark.parametrize("method", probci_methods)
def test_confint_proportion_ndim(method):
    # check that it works with 1-D, 2-D and pandas

    count = np.arange(6).reshape(2, 3)
    nobs = 10 * np.ones((2, 3))

    count_pd = pd.DataFrame(count)
    nobs_pd = pd.DataFrame(nobs)

    ci_arr = proportion_confint(count, nobs, alpha=0.05, method=method)
    ci_pd = proportion_confint(count_pd, nobs_pd, alpha=0.05, method=method)
    assert_allclose(ci_arr, (ci_pd[0].values, ci_pd[1].values), rtol=1e-13)
    # spot checking one value
    ci12 = proportion_confint(count[1, 2], nobs[1, 2], alpha=0.05, method=method)
    assert_allclose((ci_pd[0].values[1, 2], ci_pd[1].values[1, 2]), ci12, rtol=1e-13)
    assert_allclose((ci_arr[0][1, 2], ci_arr[1][1, 2]), ci12, rtol=1e-13)

    # check that lists work as input
    ci_li = proportion_confint(count.tolist(), nobs.tolist(), alpha=0.05, method=method)
    assert_allclose(ci_arr, (ci_li[0], ci_li[1]), rtol=1e-13)

    # check pandas Series, 1-D
    ci_pds = proportion_confint(
        count_pd.iloc[0], nobs_pd.iloc[0], alpha=0.05, method=method
    )
    assert_allclose(
        (ci_pds[0].values, ci_pds[1].values),
        (ci_pd[0].values[0], ci_pd[1].values[0]),
        rtol=1e-13,
    )

    # check scalar nobs, verifying one value
    ci_arr2 = proportion_confint(count, nobs[1, 2], alpha=0.05, method=method)
    assert_allclose((ci_arr2[0][1, 2], ci_arr[1][1, 2]), ci12, rtol=1e-13)

    # check floating point values
    ci_arr2 = proportion_confint(count + 1e-4, nobs[1, 2], alpha=0.05, method=method)
    # should be close to values with integer values
    assert_allclose((ci_arr2[0][1, 2], ci_arr[1][1, 2]), ci12, rtol=1e-4)


@pytest.mark.parametrize("method", confint_methods)
@pytest.mark.parametrize("scalar_nobs", [False, True])
@pytest.mark.parametrize("columns", [["z_bound", "a_bound"], [17, 3]])
def test_confint_proportion_dataframe_columns(method, scalar_nobs, columns):
    count = pd.DataFrame(
        [[1, 7], [12, 19], [39, 0]],
        index=pd.Index(["third", "first", "second"], name="observation"),
        columns=pd.Index(columns, name="bound"),
    )
    nobs = 40 if scalar_nobs else np.array([[40, 50], [60, 70], [80, 90]])
    actual = proportion_confint(count, nobs, method=method)

    # The old wrapper assigned only count.index. Its numerical results are
    # recovered here by wrapping the unchanged ndarray calculation.
    expected_arrays = proportion_confint(count.to_numpy(), nobs, method=method)
    for result, expected in zip(actual, expected_arrays, strict=True):
        assert isinstance(result, pd.DataFrame)
        pd.testing.assert_index_equal(result.index, count.index)
        pd.testing.assert_index_equal(result.columns, count.columns)
        assert_allclose(result.to_numpy(), expected, rtol=1e-13)


@pytest.mark.parametrize("method", confint_methods)
def test_confint_proportion_dataframe_width_changing_broadcast(method):
    count = pd.DataFrame(
        [[1], [12], [19]],
        index=pd.Index(["c", "a", "b"], name="observation"),
        columns=["source"],
    )
    # Broadcasting (3, 1) with (3,) produces three columns, so source cannot
    # label the output. The custom row index must still be retained.
    nobs = np.array([20, 60, 80])
    actual = proportion_confint(count, nobs, method=method)
    expected = proportion_confint(count.to_numpy(), nobs, method=method)
    for result, expected_bound in zip(actual, expected, strict=True):
        assert result.shape == (3, 3)
        pd.testing.assert_index_equal(result.index, count.index)
        pd.testing.assert_index_equal(result.columns, pd.RangeIndex(3))
        assert_allclose(result.to_numpy(), expected_bound, rtol=1e-13)


@pytest.mark.parametrize("alternative", ["two-sided", "larger", "smaller"])
@pytest.mark.parametrize("scalar_nobs", [False, True])
def test_confint_proportion_wilson_numpy_oracle(alternative, scalar_nobs):
    count = pd.DataFrame([[1, 7], [12, 19], [39, 0]], columns=["z", "a"])
    nobs = 40 if scalar_nobs else np.array([[40, 50], [60, 70], [80, 90]])
    actual = proportion_confint(
        count, nobs, alpha=0.1, method="wilson", alternative=alternative
    )
    expected = _wilson_confint_oracle(count.to_numpy(), nobs, 0.1, alternative)
    for result, expected_bound in zip(actual, expected, strict=True):
        assert_allclose(np.asarray(result), expected_bound, rtol=1e-13)


def test_confint_proportion_wilson_clip():
    # GH 7386, floating point error could push wilson bounds outside [0, 1]
    ci_low, ci_upp = proportion_confint(38, 38, alpha=0.05, method="wilson")
    assert 0 <= ci_low <= ci_upp <= 1

    ci_low, ci_upp = proportion_confint(0, 77, alpha=0.05, method="wilson")
    assert 0 <= ci_low <= ci_upp <= 1

    # clipping must not alter bounds that are already inside [0, 1]
    ci = proportion_confint(19, 38, alpha=0.05, method="wilson")
    assert_allclose(ci, (0.348499283643951, 0.651500716356049), rtol=1e-12)


def test_samplesize_confidenceinterval_prop():
    # round trip: the interval half-width at the estimate gives nobs
    nobs = 20
    ci = smprop.proportion_confint(12, nobs, alpha=0.05, method="normal")
    res = smprop.samplesize_confint_proportion(12.0 / nobs, (ci[1] - ci[0]) / 2)
    assert_almost_equal(res, nobs, decimal=13)


def test_proportion_effect_size():
    # example from blog
    es = smprop.proportion_effectsize(0.5, 0.4)
    assert_almost_equal(es, 0.2013579207903309, decimal=13)


@pytest.mark.parametrize("convert", [list, tuple, np.asarray])
def test_std_prop_array_like(convert):
    # prop and nobs are array_like; lists and tuples raised a TypeError
    prop, nobs = [0.2, 0.5], [10, 40]
    expected = [np.sqrt(0.2 * 0.8 / 10), np.sqrt(0.25 / 40)]
    assert_allclose(smprop.std_prop(convert(prop), convert(nobs)), expected, rtol=1e-14)
    std = smprop.std_prop(convert(prop), 10)
    assert_allclose(std, [np.sqrt(0.2 * 0.8 / 10), np.sqrt(0.25 / 10)], rtol=1e-14)
    std = smprop.std_prop(0.2, convert(nobs))
    assert_allclose(std, [np.sqrt(0.16 / 10), np.sqrt(0.16 / 40)], rtol=1e-14)
    # a Series is kept
    res = smprop.std_prop(pd.Series(prop, index=["a", "b"]), convert(nobs))
    assert isinstance(res, pd.Series)
    assert_allclose(res, expected, rtol=1e-14)
    # power_ztost_prop computes the variances with std_prop
    res = smprop.power_ztost_prop(convert([0.4, 0.3]), 0.6, 100, 0.5, discrete=False)
    expected = [
        smprop.power_ztost_prop(low, 0.6, 100, 0.5, discrete=False)[0]
        for low in [0.4, 0.3]
    ]
    assert_allclose(res[0], expected, rtol=1e-13)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_std_prop_float_dtypes(dtype):
    # float16 proportions are converted to double; their standard error was
    # half precision
    prop = np.array([0.15, 0.55], dtype=dtype)
    p = prop.astype(np.float64)
    expected = np.sqrt(p * (1 - p) / 40)
    # float32 proportions keep their dtype, so p * (1 - p) is single precision
    rtol = 1e-6 if dtype == np.float32 else 1e-13
    assert_allclose(smprop.std_prop(prop, 40), expected, rtol=rtol)
    assert_allclose(smprop.std_prop(prop[0], 40), expected[0], rtol=rtol)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.intp, np.float32, np.float64])
def test_std_prop_nobs_dtypes(dtype):
    nobs = np.array([10, 40]).astype(dtype)
    expected = [np.sqrt(0.2 * 0.8 / 10), np.sqrt(0.2 * 0.8 / 40)]
    rtol = 1e-6 if dtype == np.float32 else 1e-14
    assert_allclose(smprop.std_prop(0.2, nobs), expected, rtol=rtol)


def test_std_prop_nullable(nullable_dtype):
    # a Series of a nullable dtype gives the result of the float64 Series, with
    # nan for the missing value, as a Series of a NumPy dtype
    nobs = pd.Series([10.0, np.nan, 40.0], index=["a", "b", "c"])
    res = smprop.std_prop(0.2, nobs.astype(nullable_dtype))
    assert isinstance(res, pd.Series)
    assert isinstance(res.dtype, np.dtype)
    assert list(res.index) == ["a", "b", "c"]
    expected = [np.sqrt(0.2 * 0.8 / 10), np.nan, np.sqrt(0.2 * 0.8 / 40)]
    # Float32 is single precision
    rtol = 1e-6 if nullable_dtype == "Float32" else 1e-14
    assert_allclose(res, expected, rtol=rtol)


def test_confint_multinomial_proportions():
    from .results.results_multinomial_proportions import res_multinomial

    for (method, description), values in res_multinomial.items():
        cis = multinomial_proportions_confint(values.proportions, 0.05, method=method)
        assert_almost_equal(
            values.cis,
            cis,
            decimal=values.precision,
            err_msg=f'"{method}" method, {description}',
        )


@pytest.mark.parametrize("method", ["goodman", "sison"])
@pytest.mark.parametrize("as_frame", [False, True], ids=["column", "DataFrame"])
def test_confint_multinomial_proportions_column(method, as_frame):
    # A (k, 1) column of counts gave the right values with shape (1, k, 2)
    from .results.results_multinomial_proportions import res_multinomial

    values = res_multinomial[(method, "Sison-Glaz example 1")]
    counts = np.asarray(values.proportions).reshape(-1, 1)
    if as_frame:
        counts = pd.DataFrame(counts, columns=["count"])
    cis = multinomial_proportions_confint(counts, 0.05, method=method)
    assert cis.shape == (7, 2)
    assert_almost_equal(cis, values.cis, decimal=values.precision)
    cis_1d = multinomial_proportions_confint(values.proportions, 0.05, method=method)
    assert_allclose(cis, cis_1d, rtol=1e-13)


def test_multinomial_proportions_errors():
    # Out-of-bounds values for alpha raise a ValueError
    for alpha in [-0.1, 0, 1, 1.1]:
        with pytest.raises(ValueError):
            multinomial_proportions_confint([5] * 50, alpha=alpha)

    with pytest.raises(ValueError):
        multinomial_proportions_confint(np.arange(50) - 1)
    # Any unknown method is reported.
    for method in ["unknown_method", "sisok_method", "unknown-glaz"]:
        with pytest.raises(NotImplementedError):
            (multinomial_proportions_confint([5] * 50, method=method))


# Reference values: R 4.6.2, Goodman (1965) with the quantile
# ``qchisq(alpha / k, 1, lower.tail = FALSE)``, counts (50, 60, 700)
GOODMAN_R = {
    0.05: (
        [0.044401709308600136, 0.054911802462478655, 0.83281008329939066],
        [0.085213471711718239, 0.099221260782619489, 0.89046744233161235],
    ),
    1e-16: (
        [0.020118884574858987, 0.026486869961493437, 0.73311239572372999],
        [0.17410364462361802, 0.1904336161609701, 0.93647733353387352],
    ),
    1e-18: (
        [0.018886894899730399, 0.024968522709326736, 0.72342109698618862],
        [0.18356606045617266, 0.19995054658021288, 0.93932926405608885],
    ),
}


@pytest.mark.parametrize("alpha", list(GOODMAN_R))
def test_confint_multinomial_proportions_goodman_small_alpha(alpha):
    # gh-11772: chi2.ppf(1 - alpha / k, 1) is inf when alpha / k is below the
    # resolution of 1 - alpha / k, which made every bound nan, and it loses
    # digits for alpha below about 1e-8
    cis = multinomial_proportions_confint([50, 60, 700], alpha=alpha, method="goodman")
    lower, upper = GOODMAN_R[alpha]
    assert_allclose(cis[:, 0], lower, rtol=1e-12)
    assert_allclose(cis[:, 1], upper, rtol=1e-12)


def test_confint_multinomial_proportions_zeros():
    # test when a count is zero or close to zero
    # values from R MultinomialCI
    ci01 = np.array(
        [
            0.09364718,
            0.1898413,
            0.00000000,
            0.0483581,
            0.13667426,
            0.2328684,
            0.10124019,
            0.1974343,
            0.10883321,
            0.2050273,
            0.17210833,
            0.2683024,
            0.09870919,
            0.1949033,
        ]
    ).reshape(-1, 2)

    ci0 = np.array(
        [
            0.09620253,
            0.19238867,
            0.00000000,
            0.05061652,
            0.13924051,
            0.23542664,
            0.10379747,
            0.19998360,
            0.11139241,
            0.20757854,
            0.17468354,
            0.27086968,
            0.10126582,
            0.19745196,
        ]
    ).reshape(-1, 2)

    # the shifts are the differences between "LOWER(SG)"  "UPPER(SG)" and
    # "LOWER(C+1)" "UPPER(C+1)" in verbose printout
    # ci01_shift = np.array([0.002531008, -0.002515122])  # not needed
    ci0_shift = np.array([0.002531642, 0.002515247])

    p = [56, 0.1, 73, 59, 62, 87, 58]
    ci_01 = smprop.multinomial_proportions_confint(p, 0.05, method="sison_glaz")
    p = [56, 0, 73, 59, 62, 87, 58]
    ci_0 = smprop.multinomial_proportions_confint(p, 0.05, method="sison_glaz")

    assert_allclose(ci_01, ci01, atol=1e-5)
    assert_allclose(ci_0, np.maximum(ci0 - ci0_shift, 0), atol=1e-5)
    assert_allclose(ci_01, ci_0, atol=5e-4)


@pytest.mark.parametrize(
    "counts",
    [
        [6, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        [4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
        [2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
    ],
)
def test_confint_multinomial_proportions_sison_glaz_sparse(counts):
    # GH#9587: the search for `c` used to fail for small or sparse counts,
    # for which the approximated coverage nu(c) either exceeds 1 - alpha
    # already at c = 1 or plateaus below 1 - alpha.
    counts = np.asarray(counts)
    cis = multinomial_proportions_confint(counts, 0.05, method="sison-glaz")
    proportions = counts / counts.sum()
    assert cis.shape == (len(counts), 2)
    assert np.all(cis >= 0)
    assert np.all(cis <= 1)
    # intervals must contain the point estimates
    assert np.all(cis[:, 0] <= proportions)
    assert np.all(proportions <= cis[:, 1])


def test_confint_multinomial_proportions_sison_glaz_sparse_r_reference():
    # GH#9587: check the fixed sison-glaz output for a sparse case against
    # reference values computed from R's MultinomialCI (Sison-Glaz)
    # algorithm.  For this vector nu(1) already exceeds 1 - alpha, so the
    # search terminates at c = 0 (the branch added by the fix); R reaches
    # the same solution by initialising pold = 0 before testing cc = 1.
    # The counts are kept small enough that count + c never exceeds n, so
    # the box upper bounds are not truncated and the two implementations
    # are directly comparable.
    ci_r = np.array(
        [
            0.5, 1.0,
            0.5, 1.0,
            0.0, 0.9655815875,
            0.0, 0.9655815875,
            0.0, 0.9655815875,
            0.0, 0.9655815875,
            0.0, 0.9655815875,
        ]
    ).reshape(-1, 2)
    counts = [1, 1, 0, 0, 0, 0, 0]
    cis = multinomial_proportions_confint(counts, 0.05, method="sison-glaz")
    assert_allclose(cis, ci_r, atol=1e-6)


class CheckProportionMixin:
    def test_proptest(self):
        # equality of k-samples
        pt = smprop.proportions_chisquare(self.n_success, self.nobs, value=None)
        assert_almost_equal(pt[0], self.res_prop_test.statistic, decimal=13)
        assert_almost_equal(pt[1], self.res_prop_test.p_value, decimal=13)

        # several against value
        pt = smprop.proportions_chisquare(
            self.n_success, self.nobs, value=self.res_prop_test_val.null_value[0]
        )
        assert_almost_equal(pt[0], self.res_prop_test_val.statistic, decimal=13)
        assert_almost_equal(pt[1], self.res_prop_test_val.p_value, decimal=13)

        # one proportion against value
        pt = smprop.proportions_chisquare(
            self.n_success[0], self.nobs[0], value=self.res_prop_test_1.null_value
        )
        assert_almost_equal(pt[0], self.res_prop_test_1.statistic, decimal=13)
        assert_almost_equal(pt[1], self.res_prop_test_1.p_value, decimal=13)

    def test_pairwiseproptest(self):
        ppt = smprop.proportions_chisquare_allpairs(
            self.n_success, self.nobs, multitest_method=None
        )
        assert_almost_equal(ppt.pvals_raw, self.res_ppt_pvals_raw)
        ppt = smprop.proportions_chisquare_allpairs(
            self.n_success, self.nobs, multitest_method="h"
        )
        assert_almost_equal(ppt.pval_corrected(), self.res_ppt_pvals_holm)

        pptd = smprop.proportions_chisquare_pairscontrol(
            self.n_success, self.nobs, multitest_method="hommel"
        )
        assert_almost_equal(
            pptd.pvals_raw, ppt.pvals_raw[: len(self.nobs) - 1], decimal=13
        )

    def test_number_pairs_1493(self):
        ppt = smprop.proportions_chisquare_allpairs(
            self.n_success[:3], self.nobs[:3], multitest_method=None
        )

        assert_equal(len(ppt.pvals_raw), 3)
        idx = [0, 1, 3]
        assert_almost_equal(ppt.pvals_raw, self.res_ppt_pvals_raw[idx])


class TestProportion(CheckProportionMixin):
    def setup_method(self):
        self.n_success = np.array([73, 90, 114, 75])
        self.nobs = np.array([86, 93, 136, 82])

        self.res_ppt_pvals_raw = np.array(
            [
                0.00533824886503131,
                0.8327574849753566,
                0.1880573726722516,
                0.002026764254350234,
                0.1309487516334318,
                0.1076118730631731,
            ]
        )
        self.res_ppt_pvals_holm = np.array(
            [
                0.02669124432515654,
                0.8327574849753566,
                0.4304474922526926,
                0.0121605855261014,
                0.4304474922526926,
                0.4304474922526926,
            ]
        )

        res_prop_test = Holder()
        res_prop_test.statistic = 11.11938768628861
        res_prop_test.parameter = 3
        res_prop_test.p_value = 0.011097511366581344
        res_prop_test.estimate = np.array(
            [
                0.848837209302326,
                0.967741935483871,
                0.838235294117647,
                0.9146341463414634,
            ]
        ).reshape(4, 1, order="F")
        res_prop_test.null_value = """NULL"""
        res_prop_test.conf_int = """NULL"""
        res_prop_test.alternative = "two.sided"
        res_prop_test.method = (
            "4-sample test for equality of proportions without continuity correction"
        )
        res_prop_test.data_name = "smokers2 out of patients"
        self.res_prop_test = res_prop_test

        # > pt = prop.test(smokers2, patients, p=rep(c(0.9), 4), correct=FALSE)
        # > cat_items(pt, "res_prop_test_val.")
        res_prop_test_val = Holder()
        res_prop_test_val.statistic = np.array([13.20305530710751]).reshape(
            1, 1, order="F"
        )
        res_prop_test_val.parameter = np.array([4]).reshape(1, 1, order="F")
        res_prop_test_val.p_value = 0.010325090041836
        res_prop_test_val.estimate = np.array(
            [
                0.848837209302326,
                0.967741935483871,
                0.838235294117647,
                0.9146341463414634,
            ]
        ).reshape(4, 1, order="F")
        res_prop_test_val.null_value = np.array([0.9, 0.9, 0.9, 0.9]).reshape(
            4, 1, order="F"
        )
        res_prop_test_val.conf_int = """NULL"""
        res_prop_test_val.alternative = "two.sided"
        res_prop_test_val.method = (
            "4-sample test for given proportions without continuity correction"
        )
        res_prop_test_val.data_name = (
            "smokers2 out of patients, null probabilities rep(c(0.9), 4)"
        )
        self.res_prop_test_val = res_prop_test_val

        # > pt = prop.test(smokers2[1], patients[1], p=0.9, correct=FALSE)
        # > cat_items(pt, "res_prop_test_1.")
        res_prop_test_1 = Holder()
        res_prop_test_1.statistic = 2.501291989664086
        res_prop_test_1.parameter = 1
        res_prop_test_1.p_value = 0.113752943640092
        res_prop_test_1.estimate = 0.848837209302326
        res_prop_test_1.null_value = 0.9
        res_prop_test_1.conf_int = np.array([0.758364348004061, 0.9094787701686766])
        res_prop_test_1.alternative = "two.sided"
        res_prop_test_1.method = (
            "1-sample proportions test without continuity correction"
        )
        res_prop_test_1.data_name = (
            "smokers2[1] out of patients[1], null probability 0.9"
        )
        self.res_prop_test_1 = res_prop_test_1

    # GH 2969
    def test_default_values(self):
        count = np.array([5, 12])
        nobs = np.array([83, 99])
        stat, pval = smprop.proportions_ztest(count, nobs, value=None)
        assert_almost_equal(stat, -1.4078304151258787)
        assert_almost_equal(pval, 0.15918129181156992)

    # GH 2779
    def test_scalar(self):
        count = 5
        nobs = 83
        value = 0.05
        stat, pval = smprop.proportions_ztest(count, nobs, value=value)
        assert_almost_equal(stat, 0.392126026314)
        assert_almost_equal(pval, 0.694965098115)

        with pytest.raises(ValueError):
            smprop.proportions_ztest(count, nobs, value=None)


def test_binom_test():
    # > bt = binom.test(51,235,(1/6),alternative="less")
    # > cat_items(bt, "binom_test_less.")
    binom_test_less = Holder()
    binom_test_less.statistic = 51
    binom_test_less.parameter = 235
    binom_test_less.p_value = 0.982022657605858
    binom_test_less.conf_int = [0, 0.2659460862574313]
    binom_test_less.estimate = 0.2170212765957447
    binom_test_less.null_value = 1.0 / 6
    binom_test_less.alternative = "less"
    binom_test_less.method = "Exact binomial test"
    binom_test_less.data_name = "51 and 235"

    # > bt = binom.test(51,235,(1/6),alternative="greater")
    # > cat_items(bt, "binom_test_greater.")
    binom_test_greater = Holder()
    binom_test_greater.statistic = 51
    binom_test_greater.parameter = 235
    binom_test_greater.p_value = 0.02654424571169085
    binom_test_greater.conf_int = [0.1735252778065201, 1]
    binom_test_greater.estimate = 0.2170212765957447
    binom_test_greater.null_value = 1.0 / 6
    binom_test_greater.alternative = "greater"
    binom_test_greater.method = "Exact binomial test"
    binom_test_greater.data_name = "51 and 235"

    # > bt = binom.test(51,235,(1/6),alternative="t")
    # > cat_items(bt, "binom_test_2sided.")
    binom_test_2sided = Holder()
    binom_test_2sided.statistic = 51
    binom_test_2sided.parameter = 235
    binom_test_2sided.p_value = 0.0437479701823997
    binom_test_2sided.conf_int = [0.1660633298083073, 0.2752683640289254]
    binom_test_2sided.estimate = 0.2170212765957447
    binom_test_2sided.null_value = 1.0 / 6
    binom_test_2sided.alternative = "two.sided"
    binom_test_2sided.method = "Exact binomial test"
    binom_test_2sided.data_name = "51 and 235"

    alltests = [
        ("larger", binom_test_greater),
        ("smaller", binom_test_less),
        ("two-sided", binom_test_2sided),
    ]

    for alt, res0 in alltests:
        # only p-value is returned
        res = smprop.binom_test(51, 235, prop=1.0 / 6, alternative=alt)
        # assert_almost_equal(res[0], res0.statistic)
        assert_almost_equal(res, res0.p_value, decimal=13)

    # R binom_test returns Copper-Pearson confint
    ci_2s = smprop.proportion_confint(51, 235, alpha=0.05, method="beta")
    ci_low, ci_upp = smprop.proportion_confint(51, 235, alpha=0.1, method="beta")
    assert_almost_equal(ci_2s, binom_test_2sided.conf_int, decimal=13)
    assert_almost_equal(ci_upp, binom_test_less.conf_int[1], decimal=13)
    assert_almost_equal(ci_low, binom_test_greater.conf_int[0], decimal=13)


@pytest.mark.parametrize(
    "count, nobs",
    [(51.0, 235), (51, 235.0), (np.float64(51.0), np.float64(235.0))],
)
def test_binom_test_two_sided_integral_float(count, nobs):
    # binomtest in SciPy 1.15 and older raised a TypeError for a float k or n,
    # also with an integral value. R binom.test(51, 235, 1/6), as in test_binom_test
    pval = smprop.binom_test(count, nobs, prop=1.0 / 6)
    assert_allclose(pval, 0.0437479701823997, rtol=1e-12)


@pytest.mark.parametrize("convert", [list, tuple, np.asarray, pd.Series])
@pytest.mark.parametrize("dtype", [int, float])
def test_binom_test_two_sided_array_like(convert, dtype):
    # binomtest in SciPy 1.17 and older raised a TypeError for arrays.
    # R binom.test(51, 235, 1/6), as in test_binom_test, and binom.test(40, 235, 1/6)
    count = convert(np.array([51, 40], dtype=dtype))
    pval = smprop.binom_test(count, 235, prop=1.0 / 6)
    assert_allclose(pval, [0.0437479701823997, 0.861177494257064], rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_binom_test_two_sided_low_precision(dtype):
    # SciPy 1.18 computes binomtest in the common dtype of its arguments, so
    # in single precision if count, nobs and prop all are: 0.6636 instead of
    # 0.8238 for 9 of 20. R binom.test(k, 20, 0.5) for k = 1, 5 and 9
    count = np.array([1, 5, 9], dtype=dtype)
    pval = smprop.binom_test(count, dtype(20), prop=dtype(0.5))
    expected = [4.0054321289062493e-05, 0.041389465332031285, 0.82380294799804732]
    assert_allclose(pval, expected, rtol=1e-12)


def test_binom_test_two_sided_broadcasts():
    count = np.array([[5], [10]])
    prop = np.array([0.2, 0.5, 0.7])
    pval = smprop.binom_test(count, 20, prop=prop)
    expected = [[smprop.binom_test(c, 20, prop=p) for p in prop] for c in (5, 10)]
    assert pval.shape == (2, 3)
    assert_allclose(pval, expected, rtol=1e-13)


def test_binom_test_two_sided_not_integral():
    pval = smprop.binom_test(np.array([5.5, 10, np.nan]), 20)
    assert_equal(pval, [np.nan, 1, np.nan])
    assert np.isnan(smprop.binom_test(5.5, 20))
    assert np.isnan(smprop.binom_test(5, 20.5))


@pytest.mark.parametrize("convert", [list, tuple, np.asarray])
def test_binom_test_one_sided_array_like(convert):
    # The one-sided tests broadcast over count; a list or tuple raised a
    # TypeError for "larger" (count - 1). R binom.test(51, 235, 1/6, "greater")
    # and binom.test(40, 235, 1/6, "greater"), and the same with "less"
    count = convert([51, 40])
    pval = smprop.binom_test(count, 235, prop=1.0 / 6, alternative="larger")
    expected = [stats.binom.sf(50, 235, 1 / 6), stats.binom.sf(39, 235, 1 / 6)]
    assert_allclose(pval[0], 0.02654424571169085, rtol=1e-12)
    assert_allclose(pval, expected, rtol=1e-13)
    pval = smprop.binom_test(count, 235, prop=1.0 / 6, alternative="smaller")
    assert_allclose(pval[0], 0.982022657605858, rtol=1e-12)
    # binom_tost uses the one-sided tests at the limits
    pval, pval_low, pval_upp = smprop.binom_tost(count, 235, 0.1, 0.3)
    assert_allclose(pval_low, stats.binom.sf([50, 39], 235, 0.1), rtol=1e-13)
    assert_allclose(pval_upp, stats.binom.cdf([51, 40], 235, 0.3), rtol=1e-13)
    assert_allclose(pval, np.maximum(pval_low, pval_upp), rtol=1e-15)


def test_binom_rejection_interval():
    # consistency check with binom_test
    # some code duplication but limit checks are different
    alpha = 0.05
    nobs = 200
    prop = 12.0 / 20
    alternative = "smaller"
    ci_low, ci_upp = smprop.binom_test_reject_interval(
        prop, nobs, alpha=alpha, alternative=alternative
    )
    assert_equal(ci_upp, nobs)
    pval = smprop.binom_test(ci_low, nobs, prop=prop, alternative=alternative)
    assert_array_less(pval, alpha)
    pval = smprop.binom_test(ci_low + 1, nobs, prop=prop, alternative=alternative)
    assert_array_less(alpha, pval)

    alternative = "larger"
    ci_low, ci_upp = smprop.binom_test_reject_interval(
        prop, nobs, alpha=alpha, alternative=alternative
    )
    assert_equal(ci_low, 0)
    pval = smprop.binom_test(ci_upp, nobs, prop=prop, alternative=alternative)
    assert_array_less(pval, alpha)
    pval = smprop.binom_test(ci_upp - 1, nobs, prop=prop, alternative=alternative)
    assert_array_less(alpha, pval)

    alternative = "two-sided"
    ci_low, ci_upp = smprop.binom_test_reject_interval(
        prop, nobs, alpha=alpha, alternative=alternative
    )
    pval = smprop.binom_test(ci_upp, nobs, prop=prop, alternative=alternative)
    assert_array_less(pval, alpha)
    pval = smprop.binom_test(ci_upp - 1, nobs, prop=prop, alternative=alternative)
    assert_array_less(alpha, pval)
    pval = smprop.binom_test(ci_upp, nobs, prop=prop, alternative=alternative)
    assert_array_less(pval, alpha)

    pval = smprop.binom_test(ci_upp - 1, nobs, prop=prop, alternative=alternative)
    assert_array_less(alpha, pval)


def test_binom_tost():
    # consistency check with two different implementation,
    # proportion_confint is tested against R
    # no reference case from other package available
    ci = smprop.proportion_confint(10, 20, method="beta", alpha=0.1)
    bt = smprop.binom_tost(10, 20, *ci)
    assert_almost_equal(bt, [0.05] * 3, decimal=12)

    ci = smprop.proportion_confint(5, 20, method="beta", alpha=0.1)
    bt = smprop.binom_tost(5, 20, *ci)
    assert_almost_equal(bt, [0.05] * 3, decimal=12)

    # vectorized, TODO: observed proportion = 0 returns nan
    ci = smprop.proportion_confint(np.arange(1, 20), 20, method="beta", alpha=0.05)
    bt = smprop.binom_tost(np.arange(1, 20), 20, ci[0], ci[1])
    bt = np.asarray(bt)
    assert_almost_equal(bt, 0.025 * np.ones(bt.shape), decimal=12)


def test_power_binom_tost():
    # comparison numbers from PASS manual
    p_alt = 0.6 + np.linspace(0, 0.09, 10)
    power = smprop.power_binom_tost(0.5, 0.7, 500, p_alt=p_alt, alpha=0.05)
    res_power = np.array(
        [0.9965, 0.9940, 0.9815, 0.9482, 0.8783, 0.7583, 0.5914, 0.4041, 0.2352, 0.1139]
    )
    assert_almost_equal(power, res_power, decimal=4)

    rej_int = smprop.binom_tost_reject_interval(0.5, 0.7, 500)
    res_rej_int = (269, 332)
    assert_equal(rej_int, res_rej_int)

    # TODO: actual alpha=0.0489  for all p_alt above

    # another case
    nobs = np.arange(20, 210, 20)
    power = smprop.power_binom_tost(0.4, 0.6, nobs, p_alt=0.5, alpha=0.05)
    res_power = np.array(
        [0.0, 0.0, 0.0, 0.0889, 0.2356, 0.3517, 0.4457, 0.6154, 0.6674, 0.7708]
    )
    assert_almost_equal(power, res_power, decimal=4)

    # the rejection region (27, 23) is empty, so the power is zero
    assert_equal(smprop.power_binom_tost(0.4, 0.6, 50, p_alt=0.5), 0)


@pytest.mark.parametrize(
    "nobs, low, upp, alpha",
    [
        (1, 0.4, 0.6, 0.05),  # empty rejection region
        (20, 0.4, 0.6, 0.05),  # empty
        (50, 0.4, 0.6, 0.05),  # empty
        (100, 0.4, 0.6, 0.05),
        (200, 0.4, 0.6, 0.05),
        (30, 0.3, 0.7, 0.05),
        (10, 0.2, 0.8, 0.10),
        (500, 0.5, 0.7, 0.05),
    ],
)
def test_power_binom_tost_exact(nobs, low, upp, alpha):
    # The exact power is the probability of the counts at which both one-sided
    # exact tests reject. This covers empty and non-empty rejection regions.
    p_alt = np.array([0.35, 0.5, 0.55, 0.7])
    x = np.arange(nobs + 1)
    reject = smprop.binom_tost(x, nobs, low, upp)[0] <= alpha
    expected = [stats.binom.pmf(x[reject], nobs, p).sum() for p in p_alt]
    power = smprop.power_binom_tost(low, upp, nobs, p_alt=p_alt, alpha=alpha)
    assert_allclose(power, expected, atol=1e-12)
    assert np.all(power >= 0)


def test_power_binom_tost_empty_region_array_inputs():
    # array_like p_alt with an empty rejection region
    power = smprop.power_binom_tost(0.4, 0.6, 20, p_alt=[0.4, 0.5, 0.9])
    assert_equal(power, np.zeros(3))
    # a single observation can never reject
    assert_equal(smprop.power_binom_tost(0.4, 0.6, 1), 0)
    # array_like equivalence limits with the default p_alt
    power = smprop.power_binom_tost([0.4, 0.3], [0.6, 0.7], 100)
    assert_allclose(
        power,
        [
            smprop.power_binom_tost(0.4, 0.6, 100),
            smprop.power_binom_tost(0.3, 0.7, 100),
        ],
    )


@pytest.mark.parametrize("p_alt", [-0.1, 1.1, np.nan])
def test_power_binom_tost_p_alt_invalid(p_alt):
    with pytest.raises(ValueError, match="p_alt must be in the range"):
        smprop.power_binom_tost(0.4, 0.6, 50, p_alt=p_alt)


def test_power_ztost_prop():
    power = smprop.power_ztost_prop(
        0.1, 0.9, 10, p_alt=0.6, alpha=0.05, discrete=True, dist="binom"
    )[0]
    assert_almost_equal(power, 0.8204, decimal=4)  # PASS example

    with warnings.catch_warnings():  # python >= 2.6
        warnings.simplefilter("ignore", HypothesisTestWarning)
        power = smprop.power_ztost_prop(
            0.4,
            0.6,
            np.arange(20, 210, 20),
            p_alt=0.5,
            alpha=0.05,
            discrete=False,
            dist="binom",
        )[0]

        res_power = np.array(
            [0.0, 0.0, 0.0, 0.0889, 0.2356, 0.4770, 0.5530, 0.6154, 0.7365, 0.7708]
        )
        # TODO: I currently do not impose power>=0, i.e np.maximum(power, 0)
        assert_almost_equal(np.maximum(power, 0), res_power, decimal=4)

        # with critval_continuity correction
        power = smprop.power_ztost_prop(
            0.4,
            0.6,
            np.arange(20, 210, 20),
            p_alt=0.5,
            alpha=0.05,
            discrete=False,
            dist="binom",
            variance_prop=None,
            continuity=2,
            critval_continuity=1,
        )[0]

        res_power = np.array(
            [0.0, 0.0, 0.0, 0.0889, 0.2356, 0.3517, 0.4457, 0.6154, 0.6674, 0.7708]
        )
        # TODO: I currently do not impose power>=0, i.e np.maximum(power, 0)
        assert_almost_equal(np.maximum(power, 0), res_power, decimal=4)

        power = smprop.power_ztost_prop(
            0.4,
            0.6,
            np.arange(20, 210, 20),
            p_alt=0.5,
            alpha=0.05,
            discrete=False,
            dist="binom",
            variance_prop=0.5,
            critval_continuity=1,
        )[0]

        res_power = np.array(
            [0.0, 0.0, 0.0, 0.0889, 0.2356, 0.3517, 0.4457, 0.6154, 0.6674, 0.7112]
        )
        # TODO: I currently do not impose power>=0, i.e np.maximum(power, 0)
        assert_almost_equal(np.maximum(power, 0), res_power, decimal=4)


@pytest.mark.parametrize("p_alt", [-0.1, 1.1])
def test_power_ztost_prop_p_alt_invalid(p_alt):
    with pytest.raises(ValueError, match="p_alt must be in the range"):
        smprop.power_ztost_prop(0.4, 0.6, 50, p_alt=p_alt)


@pytest.mark.parametrize("continuity", [0, 1, (1, 1), (1, 0), (0, 2)])
def test_power_ztost_prop_continuity(continuity):
    # Closed form of the normal power without discretization: the rejection
    # region k_low <= p <= k_upp of the TOST, with k_low = low + z * se(low)
    # and k_upp = upp - z * se(upp), shifted by continuity * 0.5 / nobs, a
    # tuple sets the shift of the lower and the upper limit separately
    low, upp, nobs, p_alt, alpha = 0.4, 0.6, 100, 0.52, 0.05
    c_low, c_upp = continuity if isinstance(continuity, tuple) else (continuity,) * 2
    crit = stats.norm.isf(alpha)
    k_low = low + crit * np.sqrt(low * (1 - low) / nobs)
    k_upp = upp - crit * np.sqrt(upp * (1 - upp) / nobs)
    sd_alt = np.sqrt(p_alt * (1 - p_alt) / nobs)
    z_low = (k_low - p_alt - c_low * 0.5 / nobs) / sd_alt
    z_upp = (k_upp - p_alt + c_upp * 0.5 / nobs) / sd_alt
    power = stats.norm.cdf(z_upp) - stats.norm.cdf(z_low)

    res = smprop.power_ztost_prop(
        low,
        upp,
        nobs,
        p_alt,
        alpha=alpha,
        discrete=False,
        continuity=continuity,
        nested_limits=False,
    )
    assert_allclose(res[0], power, rtol=1e-12)
    assert_allclose(res[1], (k_low, k_upp, z_low, z_upp), rtol=1e-12)


def test_power_ztost_prop_continuity_default():
    # the default for limits that are rounded to counts changes from 0 to 1
    args = (0.4, 0.6, np.array([100, 160, 200]), 0.5)
    with pytest.warns(FutureWarning, match="default of continuity will change"):
        res = smprop.power_ztost_prop(*args, nested_limits=False)
    expected = smprop.power_ztost_prop(*args, continuity=0, nested_limits=False)
    assert_allclose(res[0], expected[0], rtol=1e-12)
    assert_allclose(res[1], expected[1], rtol=1e-12)


@pytest.mark.parametrize(
    "kwds",
    [
        {"continuity": 0},
        {"continuity": 1},
        {"continuity": (1, 0)},
        {"discrete": False},
        {"dist": "binom"},
    ],
)
def test_power_ztost_prop_continuity_no_warning(kwds):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = smprop.power_ztost_prop(0.4, 0.6, 100, 0.5, nested_limits=False, **kwds)
    if "continuity" not in kwds:
        # the default has no correction if the limits are not rounded
        expected = smprop.power_ztost_prop(
            0.4, 0.6, 100, 0.5, continuity=0, nested_limits=False, **kwds
        )
        assert_allclose(res[0], expected[0], rtol=1e-12)


@pytest.mark.parametrize(
    "low, upp, p_alt, atol", [(0.4, 0.6, 0.5, 5e-4), (0.2, 0.4, 0.3, 5e-3)]
)
def test_power_ztost_prop_continuity_exact(low, upp, p_alt, atol):
    # the continuity correction is close to the exact power, and closer than
    # the power without a correction and without rounding
    nobs = np.arange(120, 401, 20)
    exact = smprop.power_ztost_prop(low, upp, nobs, p_alt, dist="binom")[0]
    corrected = smprop.power_ztost_prop(low, upp, nobs, p_alt, continuity=1)[0]
    assert_allclose(corrected, exact, rtol=0, atol=atol)
    for kwds in ({"continuity": 0}, {"discrete": False}):
        power = smprop.power_ztost_prop(low, upp, nobs, p_alt, **kwds)[0]
        assert np.max(np.abs(power - exact)) > 2 * atol


def _ztost_prop_closed_form(low, upp, nobs, p_alt, alpha):
    # closed form of the TOST rejection region, its z-values and the power
    crit_z = stats.norm.isf(alpha)
    k_low = low + crit_z * np.sqrt(low * (1 - low) / nobs)
    k_upp = upp - crit_z * np.sqrt(upp * (1 - upp) / nobs)
    sd_alt = np.sqrt(p_alt * (1 - p_alt) / nobs)
    limits = (k_low, k_upp, (k_low - p_alt) / sd_alt, (k_upp - p_alt) / sd_alt)
    power = stats.norm.cdf(limits[3]) - stats.norm.cdf(limits[2])
    return power, limits


@pytest.mark.parametrize("nested_limits", [True, False])
def test_power_ztost_prop_nested_limits(nested_limits):
    # True keeps the tuple of length one, False gives the tuple of the
    # critical limits, both without a warning
    low, upp, nobs, p_alt, alpha = 0.4, 0.6, 100, 0.52, 0.05
    power_cf, limits_cf = _ztost_prop_closed_form(low, upp, nobs, p_alt, alpha)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        power, crit = smprop.power_ztost_prop(
            low,
            upp,
            nobs,
            p_alt,
            alpha=alpha,
            discrete=False,
            nested_limits=nested_limits,
        )
        assert type(crit) is tuple
        if nested_limits:
            assert len(crit) == 1
            (limits,) = crit
        else:
            limits = crit
        assert len(limits) == 4
        assert_allclose(limits, limits_cf, rtol=1e-12)
        assert_allclose(power, power_cf, rtol=1e-12)


@pytest.mark.parametrize(
    "use, expected",
    [
        (lambda crit: crit[0], "limits"),
        (lambda crit: crit[:1], "limits"),
        (list, "limits"),
        (lambda crit: next(iter(crit)), "limits"),
        (np.asarray, "limits"),
        (len, 1),
        (bool, True),
    ],
    ids=["index", "slice", "list", "iterate", "asarray", "len", "bool"],
)
def test_power_ztost_prop_crit_limits_deprecated(use, expected):
    # Without nested_limits, the second return value is a tuple of length
    # one that contains the critical limits, and using it warns because the
    # default of nested_limits changes to False after statsmodels 0.18
    low, upp, nobs, p_alt, alpha = 0.4, 0.6, 100, 0.52, 0.05
    power_cf, limits_cf = _ztost_prop_closed_form(low, upp, nobs, p_alt, alpha)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # using only the power does not warn
        power, crit = smprop.power_ztost_prop(
            low, upp, nobs, p_alt, alpha=alpha, discrete=False
        )
        assert_allclose(power, power_cf, rtol=1e-12)
        # neither do equality, repr, copies and pickling
        nested = smprop.power_ztost_prop(
            low, upp, nobs, p_alt, alpha=alpha, discrete=False, nested_limits=True
        )[1]
        assert crit == nested
        assert repr(crit) == repr(nested)
        assert copy.deepcopy(crit) == nested
        assert pickle.loads(pickle.dumps(crit)) == nested
    with pytest.warns(FutureWarning, match="nested_limits=False to get it now"):
        value = use(crit)
    if expected == "limits":
        assert_allclose(np.squeeze(value), limits_cf, rtol=1e-12)
    else:
        # len and bool of the tuple of length one
        assert value == expected


def test_power_ztost_prop_crit_limits_unpack_deprecated():
    low, upp, nobs, p_alt, alpha = 0.4, 0.6, 100, 0.52, 0.05
    _, limits_cf = _ztost_prop_closed_form(low, upp, nobs, p_alt, alpha)
    res = smprop.power_ztost_prop(low, upp, nobs, p_alt, alpha=alpha, discrete=False)
    with pytest.warns(FutureWarning, match="nested_limits=True to keep"):
        (limits,) = res[1]
    assert_allclose(limits, limits_cf, rtol=1e-12)


@pytest.mark.parametrize("nested_limits", ["False", 0, np.array([True])])
def test_power_ztost_prop_nested_limits_invalid(nested_limits):
    with pytest.raises(TypeError, match="nested_limits must be a bool"):
        smprop.power_ztost_prop(0.4, 0.6, 100, 0.5, nested_limits=nested_limits)


def test_ztost():
    xfair = np.repeat([1, 0], [228, 762 - 228])

    # comparing to SAS last output at
    # http://support.sas.com/documentation/cdl/en/procstat/63104/HTML/default/viewer.htm#procstat_freq_sect028.htm
    # confidence interval for tost
    # generic ztost is moved to weightstats
    from statsmodels.stats.weightstats import zconfint, ztost

    ci01 = zconfint(xfair, alpha=0.1, ddof=0)
    assert_almost_equal(ci01, [0.2719, 0.3265], 4)
    res = ztost(xfair, 0.18, 0.38, ddof=0)

    assert_almost_equal(res[1][0], 7.1865, 4)
    assert_almost_equal(res[2][0], -4.8701, 4)
    assert_array_less(res[0], 0.0001)


def test_power_ztost_prop_norm():
    # regression test for normal distribution
    # from a rough comparison, the results and variations look reasonable
    with pytest.warns(HypothesisTestWarning):
        power = smprop.power_ztost_prop(
            0.4,
            0.6,
            np.arange(20, 210, 20),
            p_alt=0.5,
            alpha=0.05,
            discrete=False,
            dist="norm",
            variance_prop=0.5,
            continuity=0,
            critval_continuity=0,
        )[0]

    res_power = np.array(
        [
            0.0,
            0.0,
            0.0,
            0.11450013,
            0.27752006,
            0.41495922,
            0.52944621,
            0.62382638,
            0.70092914,
            0.76341806,
        ]
    )
    # TODO: I currently do not impose power>=0, i.e np.maximum(power, 0)
    assert_almost_equal(np.maximum(power, 0), res_power, decimal=4)

    # regression test for normal distribution
    with pytest.warns(HypothesisTestWarning):
        power = smprop.power_ztost_prop(
            0.4,
            0.6,
            np.arange(20, 210, 20),
            p_alt=0.5,
            alpha=0.05,
            discrete=False,
            dist="norm",
            variance_prop=0.5,
            continuity=1,
            critval_continuity=0,
        )[0]

    res_power = np.array(
        [
            0.0,
            0.0,
            0.02667562,
            0.20189793,
            0.35099606,
            0.47608598,
            0.57981118,
            0.66496683,
            0.73427591,
            0.79026127,
        ]
    )
    # TODO: I currently do not impose power>=0, i.e np.maximum(power, 0)
    assert_almost_equal(np.maximum(power, 0), res_power, decimal=4)

    # regression test for normal distribution
    with pytest.warns(HypothesisTestWarning):
        power = smprop.power_ztost_prop(
            0.4,
            0.6,
            np.arange(20, 210, 20),
            p_alt=0.5,
            alpha=0.05,
            discrete=True,
            dist="norm",
            variance_prop=0.5,
            continuity=1,
            critval_continuity=0,
        )[0]

    res_power = np.array(
        [
            0.0,
            0.0,
            0.0,
            0.08902071,
            0.23582284,
            0.35192313,
            0.55312718,
            0.61549537,
            0.66743625,
            0.77066806,
        ]
    )
    # TODO: I currently do not impose power>=0, i.e np.maximum(power, 0)
    assert_almost_equal(np.maximum(power, 0), res_power, decimal=4)

    # regression test for normal distribution
    with pytest.warns(HypothesisTestWarning):
        power = smprop.power_ztost_prop(
            0.4,
            0.6,
            np.arange(20, 210, 20),
            p_alt=0.5,
            alpha=0.05,
            discrete=True,
            dist="norm",
            variance_prop=0.5,
            continuity=1,
            critval_continuity=1,
        )[0]

    res_power = np.array(
        [
            0.0,
            0.0,
            0.0,
            0.08902071,
            0.23582284,
            0.35192313,
            0.44588687,
            0.61549537,
            0.66743625,
            0.71115563,
        ]
    )
    # TODO: I currently do not impose power>=0, i.e np.maximum(power, 0)
    assert_almost_equal(np.maximum(power, 0), res_power, decimal=4)

    # regression test for normal distribution
    with pytest.warns(HypothesisTestWarning):
        power = smprop.power_ztost_prop(
            0.4,
            0.6,
            np.arange(20, 210, 20),
            p_alt=0.5,
            alpha=0.05,
            discrete=True,
            dist="norm",
            variance_prop=None,
            continuity=0,
            critval_continuity=0,
        )[0]

    res_power = np.array(
        [
            0.0,
            0.0,
            0.0,
            0.0,
            0.15851942,
            0.41611758,
            0.5010377,
            0.5708047,
            0.70328247,
            0.74210096,
        ]
    )
    # TODO: I currently do not impose power>=0, i.e np.maximum(power, 0)
    assert_almost_equal(np.maximum(power, 0), res_power, decimal=4)


@pytest.mark.parametrize(
    "dist, exc", [("normal", ValueError), ("Binom", ValueError), (None, TypeError)]
)
def test_power_ztost_prop_invalid_dist(dist, exc):
    # an unknown dist raised an UnboundLocalError after the computation
    with pytest.raises(exc, match="dist must be"):
        smprop.power_ztost_prop(0.4, 0.6, 50, 0.5, dist=dist)


def test_proportion_ztests():
    # currently only consistency test with proportions chisquare
    # Note: alternative handling is generic

    res1 = smprop.proportions_ztest(15, 20.0, value=0.5, prop_var=0.5)
    res2 = smprop.proportions_chisquare(15, 20.0, value=0.5)
    assert_almost_equal(res1[1], res2[1], decimal=13)

    res1 = smprop.proportions_ztest(
        np.asarray([15, 10]), np.asarray([20.0, 20]), value=0, prop_var=None
    )
    res2 = smprop.proportions_chisquare(np.asarray([15, 10]), np.asarray([20.0, 20]))
    # test only p-value
    assert_almost_equal(res1[1], res2[1], decimal=13)

    # test with integers, issue #7603
    res1 = smprop.proportions_ztest(
        np.asarray([15, 10]), np.asarray([20, 50000]), value=0, prop_var=None
    )
    res2 = smprop.proportions_chisquare(np.asarray([15, 10]), np.asarray([20, 50000]))
    # test only p-value
    assert_almost_equal(res1[1], res2[1], decimal=13)
    assert_array_less(0, res2[-1][1])  # expected should be positive


@pytest.mark.parametrize("alternative", ["two-sided", "larger", "smaller"])
@pytest.mark.parametrize(
    "count, nobs, value",
    [
        ([40, 60], [100, 100], 0.1),
        ([25, 50], [50, 500], 0.1),
        ([50, 25], [500, 50], -0.3),
    ],
)
def test_proportions_ztest_nonzero_value(count, nobs, value, alternative):
    # The null p1 - p2 = value does not imply equal proportions, so the two
    # samples have separate variances, as in the Wald test
    stat, pvalue = smprop.proportions_ztest(
        count, nobs, value=value, alternative=alternative
    )
    p1, p2 = np.array(count) / nobs
    var = p1 * (1 - p1) / nobs[0] + p2 * (1 - p2) / nobs[1]
    assert_allclose(stat, (p1 - p2 - value) / np.sqrt(var), rtol=1e-12)
    wald = smprop.test_proportions_2indep(
        count[0],
        nobs[0],
        count[1],
        nobs[1],
        value=value,
        method="wald",
        alternative=alternative,
    )
    assert_allclose(stat, wald.statistic, rtol=1e-12)
    assert_allclose(pvalue, wald.pvalue, rtol=1e-10)


def test_proportions_ztest_two_sample_pooled():
    # A null of equal proportions uses the pooled samples, and prop_var
    # replaces the estimate for any value
    count, nobs = np.array([25, 50]), np.array([50, 500])
    diff = 0.5 - 0.1
    pooled = 75 / 550
    std = np.sqrt(pooled * (1 - pooled) * (1 / 50 + 1 / 500))
    for value in (None, 0, 0.0):
        stat = smprop.proportions_ztest(count, nobs, value=value)[0]
        assert_allclose(stat, diff / std, rtol=1e-12)
    std = np.sqrt(0.3 * 0.7 * (1 / 50 + 1 / 500))
    stat = smprop.proportions_ztest(count, nobs, value=0.1, prop_var=0.3)[0]
    assert_allclose(stat, (diff - 0.1) / std, rtol=1e-12)
    # several null values
    stat = smprop.proportions_ztest(count, nobs, value=np.array([0, 0.1]))[0]
    expected = [smprop.proportions_ztest(count, nobs, value=v)[0] for v in (0, 0.1)]
    assert_allclose(stat, expected, rtol=1e-12)


def test_proportions_ztest_nonzero_value_size():
    # exact size of the 5% test at p1 = 0.5 and p2 = 0.1; it was 0.17
    x = np.arange(51)[:, None]
    y = np.arange(501)
    prob = stats.binom.pmf(x, 50, 0.5) * stats.binom.pmf(y, 500, 0.1)
    # outcomes of negligible probability include those with zero variance
    size = sum(
        prob[i, j]
        for i, j in np.argwhere(prob > 1e-7)
        if smprop.proportions_ztest([i, j], [50, 500], value=0.4)[1] < 0.05
    )
    assert 0.04 < size < 0.07


def test_proportions_ztest_more_than_two_samples():
    with pytest.raises(NotImplementedError, match="more than two samples"):
        smprop.proportions_ztest([3, 5, 7], [10, 10, 10])


def test_confint_2indep():
    # alpha = 0.05
    count1, nobs1 = 7, 34
    count2, nobs2 = 1, 34

    # result tables from Fagerland et al 2015
    """
    diff:
    Wald 0.029 0.32 0.29
    Agresti-Caffo 0.012 0.32 0.31
    Newcombe hybrid score 0.019 0.34 0.32
    Miettinen-Nurminen asymptotic score 0.028 0.34 0.31
    Santner-Snell exact unconditional -0.069 0.41 0.48
    Chan-Zhang exact unconditional 0.019 0.36 0.34
    Agresti-Min exact unconditional 0.024 0.35 0.33

    ratio:
    Katz log 0.91 54 4.08
    Adjusted log 0.92 27 3.38
    Inverse sinh 1.17 42 3.58
    Koopman asymptotic score 1.21 43 3.57
    Chan-Zhang 1.22 181 5.00
    Agresti-Min 1.15 89 4.35

    odds-ratio
    Woolf logit 0.99 74 4.31
    Gart adjusted logit 0.98 38 3.65
    Independence-smoothed logit 0.99 60 4.11
    Cornfield exact conditional 0.97 397 6.01
    Cornfield mid-p 1.19 200 5.12
    Baptista-Pike exact conditional 1.00 195 5.28
    Baptista-Pike mid-p 1.33 99 4.31
    Agresti-Min exact unconditional 1.19 72 4.10
    """  # pylint: disable=W0105
    ci = confint_proportions_2indep(
        count1, nobs1, count2, nobs2, method="newcomb", compare="diff", alpha=0.05
    )
    # one decimal to upp added from regression result
    assert_allclose(ci, [0.019, 0.340], atol=0.005)
    ci = confint_proportions_2indep(
        count1, nobs1, count2, nobs2, method="wald", compare="diff", alpha=0.05
    )
    assert_allclose(ci, [0.029, 0.324], atol=0.005)
    ci = confint_proportions_2indep(
        count1, nobs1, count2, nobs2, method="agresti-caffo", compare="diff", alpha=0.05
    )
    assert_allclose(ci, [0.012, 0.322], atol=0.005)
    # the published MN values agree with the interval without the N / (N - 1)
    # variance factor, see #10269
    ci = confint_proportions_2indep(
        count1, nobs1, count2, nobs2, compare="diff", method="score", correction=False
    )
    assert_allclose(ci, [0.028, 0.340], atol=0.005)

    # ratio
    ci = confint_proportions_2indep(
        count1, nobs1, count2, nobs2, compare="ratio", method="log"
    )
    assert_allclose(ci, [0.91, 54], rtol=0.01)
    ci = confint_proportions_2indep(
        count1, nobs1, count2, nobs2, compare="ratio", method="log-adjusted"
    )
    assert_allclose(ci, [0.92, 27], rtol=0.01)
    ci = confint_proportions_2indep(
        count1, nobs1, count2, nobs2, compare="ratio", method="score", correction=False
    )
    assert_allclose(ci, [1.21, 43], rtol=0.01)

    # odds-ratio
    ci = confint_proportions_2indep(
        count1, nobs1, count2, nobs2, compare="or", method="logit"
    )
    assert_allclose(ci, [0.99, 74], rtol=0.01)
    ci = confint_proportions_2indep(
        count1, nobs1, count2, nobs2, compare="or", method="logit-adjusted"
    )
    assert_allclose(ci, [0.98, 38], rtol=0.01)
    ci = confint_proportions_2indep(
        count1, nobs1, count2, nobs2, compare="or", method="logit-smoothed"
    )
    assert_allclose(ci, [0.99, 60], rtol=0.01)
    ci = confint_proportions_2indep(
        count1,
        nobs1,
        count2,
        nobs2,
        compare="odds-ratio",
        method="score",
        correction=True,
    )
    # regression test
    assert_allclose(ci, [1.246622, 56.461576], rtol=0.01)


@pytest.mark.parametrize("int_type", [int, np.int64], ids=["python", "numpy"])
@pytest.mark.parametrize(
    "method, counts",
    [
        ("logit", (0, 10, 5, 10)),
        ("logit", (5, 10, 0, 10)),
        ("logit", (10, 10, 5, 10)),
        ("logit", (5, 10, 10, 10)),
        ("logit", (0, 10, 10, 10)),
        ("logit-smoothed", (0, 10, 0, 10)),
        ("logit-smoothed", (10, 10, 10, 10)),
    ],
)
def test_confint_2indep_odds_ratio_logit_boundary_raises(method, counts, int_type):
    # With a count of 0 or nobs, the logit interval divides by zero: Python
    # ints raised a ZeroDivisionError, NumPy ints gave limits of nan, 0 or inf
    # with RuntimeWarnings. The smoothed counts are 0 only if both counts are 0
    # or both are equal to nobs.
    counts = [int_type(c) for c in counts]
    with pytest.raises(ValueError, match=f'method "{method}" needs counts'):
        confint_proportions_2indep(*counts, compare="odds-ratio", method=method)


@pytest.mark.parametrize("int_type", [int, np.int64], ids=["python", "numpy"])
def test_confint_2indep_odds_ratio_logit_smoothed_one_zero(int_type):
    # One count of 0 is smoothed: 2 * nobs_i * total_j / nobs**2 is added to
    # each cell, here 0.25 to the successes and 0.75 to the failures of both
    # samples (5 successes and 15 failures in 20 observations).
    counts = [int_type(c) for c in (0, 10, 5, 10)]
    ci = confint_proportions_2indep(
        *counts, compare="odds-ratio", method="logit-smoothed"
    )
    log_or = np.log(0.25 / 10.75 / (5.25 / 5.75))
    se = np.sqrt(1 / 0.25 + 1 / 10.75 + 1 / 5.25 + 1 / 5.75)
    z = stats.norm.isf(0.025)
    assert_allclose(ci, np.exp([log_or - z * se, log_or + z * se]), rtol=1e-12)


@pytest.mark.parametrize("value", [-0.3, -0.1, 0.05, 0.2, 0.4])
@pytest.mark.parametrize(
    "count1, nobs1, count2, nobs2",
    [(7, 34, 1, 34), (15, 40, 12, 60), (3, 20, 9, 25)],
)
def test_score_2indep_diff_constrained_mle(count1, nobs1, count2, nobs2, value):
    # #10269: prop1_null and prop2_null are the MLE under p1 - p2 = value,
    # so they must satisfy the constraint and zero the score of the
    # restricted loglikelihood
    res = score_test_proportions_2indep(
        count1, nobs1, count2, nobs2, value=value, compare="diff"
    )
    p1, p2 = res.prop1_null, res.prop2_null
    assert 0 < p1 < 1
    assert 0 < p2 < 1
    assert_allclose(p1 - p2, value, atol=1e-12)
    score = (
        count1 / p1
        - (nobs1 - count1) / (1 - p1)
        + count2 / p2
        - (nobs2 - count2) / (1 - p2)
    )
    assert_allclose(score, 0, atol=1e-8)


def test_confint_2indep_propcis():
    # unit tests compared to R package PropCis
    # alpha = 0.05
    count1, nobs1 = 7, 34
    count2, nobs2 = 1, 34

    # > library(PropCIs)
    # > diffscoreci(7, 34, 1, 34, 0.95)
    ci = 0.0270416, 0.3452912
    ci1 = confint_proportions_2indep(
        count1, nobs1, count2, nobs2, compare="diff", method="score", correction=True
    )
    assert_allclose(ci1, ci, atol=1e-6)
    # > wald2ci(7, 34, 1, 34, 0.95, adjust="AC")
    ci = 0.01161167, 0.32172166
    ci1 = confint_proportions_2indep(
        count1, nobs1, count2, nobs2, compare="diff", method="agresti-caffo"
    )
    assert_allclose(ci1, ci, atol=6e-7)
    # > wald2ci(7, 34, 1, 34, 0.95, adjust="Wald")
    ci = 0.02916942, 0.32377176
    ci1 = confint_proportions_2indep(
        count1, nobs1, count2, nobs2, compare="diff", method="wald", correction=False
    )
    assert_allclose(ci1, ci, atol=6e-7)

    # > orscoreci(7, 34, 1, 34, 0.95)
    ci = 1.246309, 56.486130
    ci1 = confint_proportions_2indep(
        count1,
        nobs1,
        count2,
        nobs2,
        compare="odds-ratio",
        method="score",
        correction=True,
    )
    assert_allclose(ci1, ci, rtol=5e-4)  # lower agreement (iterative)

    # > riskscoreci(7, 34, 1, 34, 0.95)
    ci = 1.220853, 42.575718
    ci1 = confint_proportions_2indep(
        count1, nobs1, count2, nobs2, compare="ratio", method="score", correction=False
    )
    assert_allclose(ci1, ci, atol=6e-7)


# R 4.6.2, ratesci 1.1.1, bcf is the N / (N - 1) correction:
# > scoreci(x1, n1, x2, n2, contrast = "OR", skew = FALSE, or_bias = FALSE,
# +         bcf = bcf, precis = 12)$estimates[, c("lower", "upper")]
# (PropCIs orscoreci differs from both in the fourth digit, also for tables
# without a zero count.)
_ODDS_RATIO_SCORE_BOUNDARY = [
    # counts, limits with correction, limits without correction
    ((0, 10, 0, 10), (0, np.inf), (0, np.inf)),
    ((10, 10, 10, 10), (0, np.inf), (0, np.inf)),
    ((0, 10, 10, 10), (0, 0.04087757859), (0, 0.036892014678)),
    ((10, 10, 0, 10), (24.4632885432, np.inf), (27.1061368899, np.inf)),
    ((0, 20, 5, 20), (0, 0.657242669544), (0, 0.63897962117)),
    ((5, 20, 0, 20), (1.52150803096, np.inf), (1.56499513735, np.inf)),
    ((3, 10, 10, 10), (0, 0.245448792129), (0, 0.229376252879)),
    ((10, 10, 3, 10), (4.07416957047, np.inf), (4.3596492115, np.inf)),
    ((0, 15, 25, 25), (0, 0.010341714721), (0, 0.009831426784)),
]


@pytest.mark.parametrize("correction", [True, False])
@pytest.mark.parametrize("counts, ci_corr, ci_nocorr", _ODDS_RATIO_SCORE_BOUNDARY)
def test_confint_2indep_odds_ratio_score_boundary(
    counts, ci_corr, ci_nocorr, correction
):
    # A count of 0 or equal to nobs: the estimate is 0, inf or not defined, and
    # the starting values from the "logit" interval raised ZeroDivisionError.
    # The limit is 0 or inf on the side of the estimate.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        low, upp = confint_proportions_2indep(
            *counts, compare="odds-ratio", method="score", correction=correction
        )
    low_r, upp_r = ci_corr if correction else ci_nocorr
    # ratesci solves to about 1e-10
    if low_r == 0:
        assert_equal(low, 0)
    else:
        assert_allclose(low, low_r, rtol=1e-9)
    assert_allclose(upp, upp_r, rtol=1e-9)
    for limit in (low, upp):
        if 0 < limit < np.inf:
            _, pvalue = score_test_proportions_2indep(
                *counts,
                value=limit,
                compare="odds-ratio",
                correction=correction,
                return_results=False,
            )
            assert_allclose(pvalue, 0.05, rtol=1e-8)


# Reference values for the score confint of the odds ratio computed in R 4.4.0
# with ratesci 1.0.0:
#
#   library(ratesci)
#   scoreci(x1, n1, x0, n0, contrast = "OR", distrib = "bin", skew = FALSE,
#           or_bias = FALSE, bcf = correction, level = 1 - alpha,
#           precis = 12)$estimates[1, c("lower", "upper")]
#
# bcf=TRUE is the small sample correction nobs / (nobs - 1), i.e.
# correction=True, bcf=FALSE is correction=False. or_bias=FALSE turns off the
# bias correction of the odds ratio score that ratesci uses by default. Most
# tables have a count that is 0 or equal to nobs, the last two of each block
# have none.
# columns: count1, nobs1, count2, nobs2, alpha, correction, low, upp
_ODDSRATIO_SCORE_RATESCI = [
    (0, 20, 4, 20, 0.05, True, 0, 0.875061421708),
    (15, 15, 10, 20, 0.05, True, 3.33554187852, np.inf),
    (4, 20, 0, 20, 0.05, True, 1.14277692422, np.inf),
    (5, 20, 20, 20, 0.05, True, 0, 0.079528440023),
    (0, 10, 10, 10, 0.05, True, 0, 0.0408775785903),
    (10, 10, 0, 10, 0.05, True, 24.4632885432, np.inf),
    (0, 10, 3, 15, 0.05, True, 0, 1.89375690163),
    (10, 10, 7, 15, 0.05, True, 2.35745217044, np.inf),
    (1, 1, 0, 1, 0.05, True, 0.0677653422248, np.inf),
    (0, 20, 0, 20, 0.05, True, 0, np.inf),
    (20, 20, 20, 20, 0.05, True, 0, np.inf),
    (7, 20, 4, 20, 0.05, True, 0.530636743364, 8.62830387598),
    (3, 10, 12, 15, 0.05, True, 0.0172663011262, 0.662570732844),
    (0, 20, 4, 20, 0.05, False, 0, 0.850953524486),
    (15, 15, 10, 20, 0.05, False, 3.44861312205, np.inf),
    (4, 20, 0, 20, 0.05, False, 1.17515231, np.inf),
    (5, 20, 20, 20, 0.05, False, 0, 0.0771342115465),
    (0, 10, 10, 10, 0.05, False, 0, 0.0368920146778),
    (10, 10, 0, 10, 0.05, False, 27.1061368899, np.inf),
    (0, 10, 3, 15, 0.05, False, 0, 1.80701986353),
    (10, 10, 7, 15, 0.05, False, 2.47640464401, np.inf),
    (1, 1, 0, 1, 0.05, False, 0.271061368899, np.inf),
    (7, 20, 4, 20, 0.05, False, 0.539488905272, 8.49152812205),
    (3, 10, 12, 15, 0.05, False, 0.0178735451575, 0.640230940039),
    (0, 20, 4, 20, 0.5, True, 0, 0.0938305202542),
    (15, 15, 10, 20, 0.5, True, 31.8555695066, np.inf),
    (4, 20, 0, 20, 0.5, True, 10.6575131129, np.inf),
    (5, 20, 20, 20, 0.5, True, 0, 0.00785334834216),
    (0, 10, 10, 10, 0.5, True, 0, 0.000573316202483),
    (10, 10, 0, 10, 0.5, True, 1744.23816341, np.inf),
    (0, 10, 3, 15, 0.5, True, 0, 0.191627780749),
    (10, 10, 7, 15, 0.5, True, 23.8797886395, np.inf),
    (1, 1, 0, 1, 0.5, True, 4.8316846632, np.inf),
    (7, 20, 4, 20, 0.5, True, 1.31131566908, 3.53688630676),
    (3, 10, 12, 15, 0.5, True, 0.056068591821, 0.204731860692),
    (0, 20, 4, 20, 0.5, False, 0, 0.0914636380294),
    (15, 15, 10, 20, 0.5, False, 32.8013264884, np.inf),
    (4, 20, 0, 20, 0.5, False, 10.9333066292, np.inf),
    (5, 20, 20, 20, 0.5, False, 0, 0.00765389107022),
    (0, 10, 10, 10, 0.5, False, 0, 0.000517417872721),
    (10, 10, 0, 10, 0.5, False, 1932.67386528, np.inf),
    (0, 10, 3, 15, 0.5, False, 0, 0.183834077552),
    (10, 10, 7, 15, 0.5, False, 24.8910306368, np.inf),
    (1, 1, 0, 1, 0.5, False, 19.3267386528, np.inf),
    (7, 20, 4, 20, 0.5, False, 1.31945892762, 3.51509760036),
    (3, 10, 12, 15, 0.5, False, 0.0568006708749, 0.202093939794),
]


@pytest.mark.parametrize(
    "count1, nobs1, count2, nobs2, alpha, correction, low, upp",
    _ODDSRATIO_SCORE_RATESCI,
)
def test_confint_2indep_oddsratio_score_ratesci(
    count1, nobs1, count2, nobs2, alpha, correction, low, upp
):
    ci = confint_proportions_2indep(
        count1,
        nobs1,
        count2,
        nobs2,
        compare="odds-ratio",
        method="score",
        alpha=alpha,
        correction=correction,
    )
    # the limits that are 0 or inf are exact
    assert_allclose(ci, (low, upp), rtol=1e-6, atol=0)


@pytest.mark.parametrize("correction", [True, False])
@pytest.mark.parametrize("alpha", [0.05, 0.5, 0.8])
@pytest.mark.parametrize("nobs1, nobs2", [(1, 1), (2, 5), (6, 9)])
def test_confint_2indep_oddsratio_score_all_tables(nobs1, nobs2, alpha, correction):
    # All tables, including the tables with a count equal to nobs or 0. The
    # limits contain the estimate, and the p-value of the score test is alpha
    # at the finite limits.
    for count1 in range(nobs1 + 1):
        for count2 in range(nobs2 + 1):
            low, upp = confint_proportions_2indep(
                count1,
                nobs1,
                count2,
                nobs2,
                compare="odds-ratio",
                method="score",
                alpha=alpha,
                correction=correction,
            )
            low_zero = count1 == 0 or count2 == nobs2
            upp_inf = count1 == nobs1 or count2 == 0
            if not (low_zero and upp_inf):
                # the odds ratio is not defined if both counts are 0 or both
                # are equal to nobs
                den = count2 * (nobs1 - count1)
                oratio = count1 * (nobs2 - count2) / den if den > 0 else np.inf
                assert low <= oratio * (1 + 1e-12)
                assert oratio <= upp * (1 + 1e-12)
            for limit in (low, upp):
                if 0 < limit < np.inf:
                    _, pvalue = score_test_proportions_2indep(
                        count1,
                        nobs1,
                        count2,
                        nobs2,
                        value=limit,
                        compare="odds-ratio",
                        correction=correction,
                        return_results=False,
                    )
                    assert_allclose(pvalue, alpha, rtol=1e-6)
            # the limits are 0 and inf if the p-value does not go to 0
            assert (low == 0) == low_zero
            assert (upp == np.inf) == upp_inf

def test_score_test_2indep():
    # this does not verify the statistic and pvalue yet
    count1, nobs1 = 7, 34
    count2, nobs2 = 1, 34

    for co in ["diff", "ratio", "or"]:
        res = score_test_proportions_2indep(count1, nobs1, count2, nobs2, compare=co)
        assert_allclose(res.prop1_null, res.prop2_null, rtol=1e-10)

        # check that equality case is handled
        val = 0 if co == "diff" else 1.0
        s0, pv0 = score_test_proportions_2indep(
            count1, nobs1, count2, nobs2, compare=co, value=val, return_results=False
        )[:2]
        s1, pv1 = score_test_proportions_2indep(
            count1,
            nobs1,
            count2,
            nobs2,
            compare=co,
            value=val + 1e-10,
            return_results=False,
        )[:2]
        assert_allclose(s0, s1, rtol=1e-8)
        assert_allclose(pv0, pv1, rtol=1e-8)
        s1, pv1 = score_test_proportions_2indep(
            count1,
            nobs1,
            count2,
            nobs2,
            compare=co,
            value=val - 1e-10,
            return_results=False,
        )[:2]
        assert_allclose(s0, s1, rtol=1e-8)
        assert_allclose(pv0, pv1, rtol=1e-8)


def test_score_test_2indep_diff_boundary():
    # The constrained estimate is on the boundary for these tables, one of
    # the proportions is 0 or 1. The argument of arccos in the solution of the
    # cubic equation was 1 + 4.4e-16 and the statistic and p-value were nan.
    # R, gsDesign 4.0.0, adj = 1 is the correction nobs / (nobs - 1):
    # library(gsDesign)
    # testBinomial(x1 = 0, x2 = 84, n1 = 150, n2 = 300, delta0 = -0.2, adj = 0)
    # testBinomial(x1 = 0, x2 = 84, n1 = 150, n2 = 300, delta0 = -0.2, adj = 1)
    # testBinomial(x1 = 100, x2 = 81, n1 = 100, n2 = 100, delta0 = 0.1, adj = 0)
    # testBinomial(x1 = 20, x2 = 10, n1 = 20, n2 = 30, delta0 = 0.5, adj = 0)
    res = score_test_proportions_2indep(0, 150, 84, 300, value=-0.2, correction=False)
    assert_allclose(res.statistic, -3.464101615137759, rtol=1e-12)
    # atol: the constrained estimate of prop1 is 0 up to rounding, -1.1e-16
    assert_allclose([res.prop1_null, res.prop2_null], [0, 0.2], atol=1e-14)
    res = score_test_proportions_2indep(0, 150, 84, 300, value=-0.2)
    assert_allclose(res.statistic, -3.460250472629599, rtol=1e-12)
    res = score_test_proportions_2indep(100, 100, 81, 100, value=0.1, correction=False)
    assert_allclose(res.statistic, 3, rtol=1e-12)
    assert_allclose([res.prop1_null, res.prop2_null], [1, 0.9], rtol=1e-14)
    res = score_test_proportions_2indep(20, 20, 10, 30, value=0.5, correction=False)
    assert_allclose(res.statistic, 1.825741858350555, rtol=1e-12)
    assert_allclose([res.prop1_null, res.prop2_null], [1, 0.5], rtol=1e-14)

    res = smprop.test_proportions_2indep(
        0, 150, 84, 300, value=-0.2, method="score", alternative="smaller"
    )
    assert_allclose(res.statistic, -3.460250472629599, rtol=1e-12)
    assert_allclose(res.pvalue, stats.norm.cdf(-3.460250472629599), rtol=1e-11)

    # no table has a nan statistic
    count1 = np.arange(101)[:, None]
    count2 = np.arange(101)
    for value in [-0.5, -0.2, 0.1, 0.3]:
        res = score_test_proportions_2indep(count1, 100, count2, 100, value=value)
        assert np.isfinite(res.statistic).all()
        assert np.isfinite(res.pvalue).all()


@pytest.mark.parametrize(
    "func, match",
    [
        (score_test_proportions_2indep, "compare must be one of"),
        (smprop.test_proportions_2indep, 'compare "risk-ratio" not recognized'),
        (confint_proportions_2indep, "compare not recognized"),
    ],
)
def test_2indep_invalid_compare(func, match):
    # without a method an unknown compare raised an UnboundLocalError in the
    # score test and a KeyError in the others
    with pytest.raises(ValueError, match=match):
        func(7, 34, 1, 34, compare="risk-ratio")


def test_score_test_2indep_or_alias():
    # "or" is accepted as an alias of "odds-ratio"
    for value in [None, 2.5]:
        res_or = score_test_proportions_2indep(7, 34, 1, 34, value=value, compare="or")
        res = score_test_proportions_2indep(
            7, 34, 1, 34, value=value, compare="odds-ratio"
        )
        assert_allclose(res_or.statistic, res.statistic, rtol=1e-14)
        assert_allclose(res_or.variance, res.variance, rtol=1e-14)


def test_test_2indep():
    # this checks the pvalue of the hypothesis test at value equal to the
    # confidence limit
    alpha = 0.05
    count1, nobs1 = 7, 34
    count2, nobs2 = 1, 34

    methods_both = [
        ("diff", "agresti-caffo"),
        # ('diff', 'newcomb'),  # only confint
        ("diff", "score"),
        ("diff", "wald"),
        ("ratio", "log"),
        ("ratio", "log-adjusted"),
        ("ratio", "score"),
        ("odds-ratio", "logit"),
        ("odds-ratio", "logit-adjusted"),
        ("odds-ratio", "logit-smoothed"),
        ("odds-ratio", "score"),
    ]

    for co, method in methods_both:
        low, upp = confint_proportions_2indep(
            count1,
            nobs1,
            count2,
            nobs2,
            compare=co,
            method=method,
            alpha=alpha,
            correction=False,
        )

        res = smprop.test_proportions_2indep(
            count1,
            nobs1,
            count2,
            nobs2,
            value=low,
            compare=co,
            method=method,
            correction=False,
        )
        assert_allclose(res.pvalue, alpha, atol=1e-10)

        res = smprop.test_proportions_2indep(
            count1,
            nobs1,
            count2,
            nobs2,
            value=upp,
            compare=co,
            method=method,
            correction=False,
        )
        assert_allclose(res.pvalue, alpha, atol=1e-10)

        _, pv = smprop.test_proportions_2indep(
            count1,
            nobs1,
            count2,
            nobs2,
            value=upp,
            compare=co,
            method=method,
            alternative="smaller",
            correction=False,
            return_results=False,
        )
        assert_allclose(pv, alpha / 2, atol=1e-10)

        _, pv = smprop.test_proportions_2indep(
            count1,
            nobs1,
            count2,
            nobs2,
            value=low,
            compare=co,
            method=method,
            alternative="larger",
            correction=False,
            return_results=False,
        )
        assert_allclose(pv, alpha / 2, atol=1e-10)

    # test Miettinen/Nurminen small sample correction
    co, method = "ratio", "score"
    low, upp = confint_proportions_2indep(
        count1,
        nobs1,
        count2,
        nobs2,
        compare=co,
        method=method,
        alpha=alpha,
        correction=True,
    )

    res = smprop.test_proportions_2indep(
        count1,
        nobs1,
        count2,
        nobs2,
        value=low,
        compare=co,
        method=method,
        correction=True,
    )
    assert_allclose(res.pvalue, alpha, atol=1e-10)


def test_test_2indep_odds_ratio_alias():
    # "or" is an alias of "odds-ratio", the default method is the Wald test of
    # the log odds ratio with 0.5 added to the four cells (Gart)
    res = smprop.test_proportions_2indep(7, 34, 1, 34, compare="or")
    assert res.compare == "odds-ratio"
    assert res.method == "logit-adjusted"
    cells = np.array([7.5, 27.5, 1.5, 33.5])
    log_or = np.log(cells[0] * cells[3] / (cells[1] * cells[2]))
    statistic = log_or / np.sqrt((1 / cells).sum())
    assert_allclose(res.statistic, statistic, rtol=1e-13)
    assert_allclose(res.pvalue, 2 * stats.norm.sf(statistic), rtol=1e-12)
    assert_allclose(res.odds_ratio, 7 / 27 / (1 / 33), rtol=1e-13)


def test_test_2indep_newcomb_not_available():
    with pytest.raises(NotImplementedError, match="newcomb not available"):
        smprop.test_proportions_2indep(7, 34, 1, 34, method="newcomb")


@pytest.mark.parametrize("compare", ["diff", "ratio", "odds-ratio"])
def test_test_2indep_invalid_method_raises(compare):
    with pytest.raises(ValueError, match="not recognized"):
        smprop.test_proportions_2indep(7, 34, 1, 34, method="bogus", compare=compare)


def test_test_2indep_invalid_compare_raises():
    with pytest.raises(ValueError, match='compare "bogus" not recognized'):
        smprop.test_proportions_2indep(7, 34, 1, 34, method="wald", compare="bogus")


def test_equivalence_2indep():
    # this checks the pvalue of the equivalence test at value equal to the
    # confidence limit
    alpha = 0.05
    count1, nobs1 = 7, 34
    count2, nobs2 = 1, 34
    count1v, nobs1v = [7, 1], 34
    count2v, nobs2v = [1, 7], 34

    methods_both = [
        ("diff", "agresti-caffo"),
        # ('diff', 'newcomb'),  # only confint
        ("diff", "score"),
        ("diff", "wald"),
        ("ratio", "log"),
        ("ratio", "log-adjusted"),
        ("ratio", "score"),
        ("odds-ratio", "logit"),
        ("odds-ratio", "logit-adjusted"),
        ("odds-ratio", "logit-smoothed"),
        ("odds-ratio", "score"),
    ]

    for co, method in methods_both:
        low, upp = confint_proportions_2indep(
            count1,
            nobs1,
            count2,
            nobs2,
            compare=co,
            method=method,
            alpha=2 * alpha,
            correction=False,
        )

        # Note: test should have only one margin at confint
        res = smprop.tost_proportions_2indep(
            count1,
            nobs1,
            count2,
            nobs2,
            low,
            upp * 1.05,
            compare=co,
            method=method,
            correction=False,
        )
        assert_allclose(res.pvalue, alpha, atol=1e-10)

        res = smprop.tost_proportions_2indep(
            count1,
            nobs1,
            count2,
            nobs2,
            low * 0.95,
            upp,
            compare=co,
            method=method,
            correction=False,
        )
        assert_allclose(res.pvalue, alpha, atol=1e-10)

        # vectorized
        if method == "logit-smoothed":
            # not correctly vectorized
            return
        res = smprop.tost_proportions_2indep(
            count1v,
            nobs1v,
            count2v,
            nobs2v,
            low * 0.95,
            upp,
            compare=co,
            method=method,
            correction=False,
        )
        assert_allclose(res.pvalue[0], alpha, atol=1e-10)


@pytest.mark.parametrize("correction", [True, False])
@pytest.mark.parametrize(
    "counts", [(7, 34, 1, 34), (36, 40, 16, 80), (15, 40, 12, 60), (3, 20, 9, 25)]
)
def test_score_confint_inversion_ratio(counts, correction):
    # Inverting the score test for the risk ratio numerically gives Koopman's
    # interval, which has a closed form. The estimate was computed from a
    # score test at a ratio of 0, which divided 0 by 0 with a RuntimeWarning.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ci = smprop._score_confint_inversion(
            *counts, compare="ratio", correction=correction
        )
    res = smprop._confint_riskratio_koopman(*counts, correction=correction)
    assert_allclose(ci, res.confint, rtol=1e-9)


def test_score_confint_koopman_nam():

    # example Koopman, based on Nam 1995

    x0, n0 = 16, 80
    x1, n1 = 36, 40
    # x = x0 + x1
    # n = n0 + n1
    # p0 = x0 / n0
    # p1 = x1 / n1

    results_nam = Holder()
    results_nam.p0_roots = [0.1278, 0.2939, 0.4876]
    results_nam.conf_int = [2.940, 7.152]

    # Nam does not use the small sample correction. The published values have
    # 4 and 3 decimals.
    res = smprop._confint_riskratio_koopman(x1, n1, x0, n0, alpha=0.05, correction=False)

    assert_allclose(res.p_roots, results_nam.p0_roots, atol=5e-5)
    assert_allclose(res.confint, results_nam.conf_int, atol=5e-4)

    table = [67, 9, 7, 16]  # [67, 7, 9, 16]
    resp = smprop._confint_riskratio_paired_nam(table, alpha=0.05)
    # TODO: currently regression test, need verified results
    ci_old = [0.917832, 1.154177]
    assert_allclose(resp.confint, ci_old, rtol=1e-6)


def test_paired_nam_confint_result_deprecated():
    # The private function returns a named tuple with the same fields and
    # does not warn; only the deprecated public class does.
    table = [67, 9, 7, 16]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = smprop._confint_riskratio_paired_nam(table, alpha=0.05)
    # marginal proportions x1. / n and x.1 / n
    assert_allclose(res.p, (76 / 99, 74 / 99), rtol=1e-13)
    with pytest.warns(FutureWarning, match="PairedNamConfintResult is deprecated"):
        old = smprop.PairedNamConfintResult(*res)
    with pytest.warns(FutureWarning, match=r"removed in statsmodels 0\.18\.0"):
        old_kw = smprop.PairedNamConfintResult(
            confint=res.confint, p=res.p, p_roots=res.p_roots
        )
    for obj in (old, old_kw):
        assert obj._fields == ("confint", "p", "p_roots")
        assert_allclose(obj.confint, res.confint, rtol=1e-13)
        assert_allclose(obj.p, (76 / 99, 74 / 99), rtol=1e-13)
        assert_allclose(obj.p_roots, res.p_roots, rtol=1e-13)


@pytest.mark.parametrize(
    "count1, nobs1, count2, nobs2, ci_expected",
    [
        (7, 10, 10, 10, (0.38986150248208756, 1.0437094711118755)),
        (10, 10, 7, 10, (0.958121036244503, 2.5650134564028813)),
        (0, 10, 10, 10, (0.0, 0.2879339412820121)),
        (15, 20, 20, 20, (0.5284369902899365, 0.9223731531332053)),
        (10, 10, 0, 10, (3.473018830456555, np.inf)),
    ],
)
def test_confint_2indep_ratio_score_count_equal_nobs(
    count1, nobs1, count2, nobs2, ci_expected
):
    # The closed form of Koopman/Nam does not apply if a count is equal to
    # nobs. Expected values are from maximizing the likelihood under the
    # ratio constraint numerically and inverting the score statistic.
    ci = confint_proportions_2indep(
        count1, nobs1, count2, nobs2, compare="ratio", method="score"
    )
    assert all(np.isrealobj(limit) for limit in ci)
    assert_allclose(ci, ci_expected, rtol=1e-6)
    for limit in ci:
        if 0 < limit < np.inf:
            pv = smprop.test_proportions_2indep(
                count1,
                nobs1,
                count2,
                nobs2,
                value=limit,
                compare="ratio",
                method="score",
            ).pvalue
            assert_allclose(pv, 0.05, rtol=1e-6)


# Reference values for the score confint of the risk ratio computed in R 4.6.1
# with ratesci 1.1.1:
#
#   library(ratesci)
#   scoreci(x1, n1, x0, n0, contrast = "RR", distrib = "bin", skew = FALSE,
#           bcf = correction, level = 1 - alpha, precis = 12)$estimates[
#           1, c("lower", "upper")]
#
# bcf=TRUE is the small sample correction nobs / (nobs - 1), i.e.
# correction=True, bcf=FALSE is correction=False. The tables have one or both
# counts equal to nobs, or a count 0, and alpha is up to 0.9. PropCIs 0.3-0
# riskscoreci(x1, n1, x0, n0, 1 - alpha) is the same as bcf=FALSE, but its root
# finding is coarse. It is off in the 4th digit or worse for some tables, e.g.
# for alpha=0.7 and the table (10, 10, 7, 10).
# columns: count1, nobs1, count2, nobs2, alpha, correction, low, upp
_RATIO_SCORE_RATESCI = [
    (7, 10, 10, 10, 0.05, True, 0.389861502482, 1.04370947336),
    (10, 10, 7, 10, 0.05, True, 0.958121034116, 2.56501345639),
    (0, 10, 10, 10, 0.05, True, 0.0, 0.287933941282),
    (10, 10, 0, 10, 0.05, True, 3.47301883043, np.inf),
    (15, 20, 20, 20, 0.05, True, 0.52843699029, 0.922373152234),
    (10, 10, 10, 10, 0.05, True, 0.712066058718, 1.40436408641),
    (3, 3, 20, 20, 0.05, True, 0.42758976888, 1.20080352926),
    (1, 1, 1, 1, 0.05, True, 0.115168661192, 8.68291764252),
    (5, 20, 20, 20, 0.05, True, 0.110725309332, 0.47156300971),
    (0, 10, 3, 10, 0.05, True, 0.0, 1.13539976451),
    (5, 10, 3, 10, 0.05, True, 0.560506248595, 5.37193293573),
    (7, 10, 10, 10, 0.05, False, 0.396778147461, 1.02652399977),
    (10, 10, 7, 10, 0.05, False, 0.974161344727, 2.52030008807),
    (0, 10, 10, 10, 0.05, False, 0.0, 0.277532799863),
    (10, 10, 0, 10, 0.05, False, 3.6031777162, np.inf),
    (15, 20, 20, 20, 0.05, False, 0.531299122381, 0.918063823396),
    (10, 10, 10, 10, 0.05, False, 0.722467200137, 1.38414588201),
    (3, 3, 20, 20, 0.05, False, 0.438502968245, 1.19207294097),
    (1, 1, 1, 1, 0.05, False, 0.206549314377, 4.84145882102),
    (5, 20, 20, 20, 0.05, False, 0.111861701408, 0.468700877619),
    (0, 10, 3, 10, 0.05, False, 0.0, 1.08225979476),
    (5, 10, 3, 10, 0.05, False, 0.575198047523, 5.22444041025),
    (7, 10, 10, 10, 0.5, True, 0.59247080557, 0.789249362042),
    (10, 10, 7, 10, 0.5, True, 1.26702668141, 1.68784687885),
    (0, 10, 10, 10, 0.5, True, 0.0, 0.04569958097),
    (10, 10, 0, 10, 0.5, True, 21.8820387074, np.inf),
    (15, 20, 20, 20, 0.5, True, 0.678671606957, 0.809929298265),
    (10, 10, 10, 10, 0.5, True, 0.95430041903, 1.04788804449),
    (3, 3, 20, 20, 0.5, True, 0.863156505151, 1.02378076776),
    (1, 1, 1, 1, 0.5, True, 0.523595066535, 1.90987284629),
    (5, 20, 20, 20, 0.5, True, 0.190070701735, 0.321328393043),
    (7, 10, 10, 10, 0.5, False, 0.595309250613, 0.78728513716),
    (10, 10, 7, 10, 0.5, False, 1.27018783007, 1.67979919508),
    (0, 10, 10, 10, 0.5, False, 0.0, 0.04351403057),
    (10, 10, 0, 10, 0.5, False, 22.9810933757, np.inf),
    (15, 20, 20, 20, 0.5, False, 0.679623979624, 0.809255564811),
    (10, 10, 10, 10, 0.5, False, 0.95648596943, 1.04549364233),
    (3, 3, 20, 20, 0.5, False, 0.868322780102, 1.02274682104),
    (1, 1, 1, 1, 0.5, False, 0.687315255917, 1.45493642314),
    (5, 20, 20, 20, 0.5, False, 0.190744435189, 0.320376020376),
    (7, 10, 10, 10, 0.7, True, 0.639992792913, 0.753851958299),
    (10, 10, 7, 10, 0.7, True, 1.32652039833, 1.56251759563),
    (0, 10, 10, 10, 0.7, True, 0.0, 0.01538812197),
    (10, 10, 0, 10, 0.7, True, 64.9851879913, np.inf),
    (10, 10, 10, 10, 0.7, True, 0.98461187803, 1.01562861706),
    (1, 1, 1, 1, 0.7, True, 0.771043478412, 1.29694372368),
    (7, 10, 10, 10, 0.7, False, 0.641568549794, 0.752579461301),
    (10, 10, 7, 10, 0.7, False, 1.32876334184, 1.55867989527),
    (0, 10, 10, 10, 0.7, False, 0.0, 0.014629972261),
    (10, 10, 0, 10, 0.7, False, 68.3528294414, np.inf),
    (10, 10, 10, 10, 0.7, False, 0.985370027739, 1.01484718628),
    (1, 1, 1, 1, 0.7, False, 0.870722246868, 1.14847186181),
    (7, 10, 10, 10, 0.9, True, 0.68099754586, 0.718338682753),
    (10, 10, 7, 10, 0.9, True, 1.39210100195, 1.46843407304),
    (0, 10, 10, 10, 0.9, True, 0.0, 0.001659428467),
    (10, 10, 0, 10, 0.9, True, 602.617111895, np.inf),
    (10, 10, 10, 10, 0.9, True, 0.998340571533, 1.00166218677),
    (7, 10, 10, 10, 0.9, False, 0.681486251872, 0.717883112986),
    (10, 10, 7, 10, 0.9, False, 1.39298443146, 1.46738103264),
    (0, 10, 10, 10, 0.9, False, 0.0, 0.001576587855),
    (10, 10, 0, 10, 0.9, False, 634.281187823, np.inf),
    (10, 10, 10, 10, 0.9, False, 0.998423412145, 1.00157907737),
]


@pytest.mark.parametrize(
    "count1, nobs1, count2, nobs2, alpha, correction, low, upp",
    _RATIO_SCORE_RATESCI,
)
def test_confint_2indep_ratio_score_ratesci(
    count1, nobs1, count2, nobs2, alpha, correction, low, upp
):
    # includes alpha >= 0.5 and count1 == nobs1 and count2 == nobs2
    ci = confint_proportions_2indep(
        count1,
        nobs1,
        count2,
        nobs2,
        compare="ratio",
        method="score",
        alpha=alpha,
        correction=correction,
    )
    assert all(np.isrealobj(limit) for limit in ci)
    assert_allclose(ci, (low, upp), rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("correction", [True, False])
@pytest.mark.parametrize(
    "counts, upp_corr, upp_nocorr",
    [
        ((0, 10, 0, 10), np.inf, np.inf),
        ((0, 15, 0, 25), np.inf, np.inf),
        ((0, 20, 5, 20), 0.704847323721, 0.688270027317),
        ((0, 12, 3, 9), 0.871195759814, 0.831993769074),
    ],
)
def test_confint_2indep_ratio_score_count1_zero(
    counts, upp_corr, upp_nocorr, correction
):
    # If count1 is 0, the lower limit is 0. Koopman's closed form gave it only
    # up to rounding (8.9e-16, and -8.9e-16 without the correction for the
    # third table), and nan for both limits with a RuntimeWarning if count2 is
    # 0 too. R 4.6.2, with the correction ratesci 1.1.1
    # > scoreci(x1, n1, x2, n2, contrast = "RR", skew = FALSE, bcf = TRUE,
    # +         rr_tang = FALSE, precis = 12)$estimates[, c("lower", "upper")]
    # and without it PropCIs 0.3.0
    # > riskscoreci(x1, n1, x2, n2, conf.level = 0.95)$conf.int
    # Both give (0, Inf) if both counts are 0.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        low, upp = confint_proportions_2indep(
            *counts, compare="ratio", method="score", correction=correction
        )
    assert_equal(low, 0)
    # ratesci solves to about 1e-10
    assert_allclose(upp, upp_corr if correction else upp_nocorr, rtol=1e-9)


@pytest.mark.parametrize("correction", [True, False])
@pytest.mark.parametrize("alpha", [0.05, 0.5, 0.8])
@pytest.mark.parametrize("nobs1, nobs2", [(1, 1), (2, 5), (6, 9)])
def test_confint_2indep_ratio_score_all_tables(nobs1, nobs2, alpha, correction):
    # All tables, including the tables with a count equal to nobs or 0. The
    # limits are real, contain the estimate, and the p-value of the score test
    # is alpha at the finite limits.
    for count1 in range(nobs1 + 1):
        for count2 in range(nobs2 + 1):
            if count1 == 0 and count2 == 0:
                # the ratio is not defined
                continue
            ci = confint_proportions_2indep(
                count1,
                nobs1,
                count2,
                nobs2,
                compare="ratio",
                method="score",
                alpha=alpha,
                correction=correction,
            )
            low, upp = ci
            assert all(np.isrealobj(limit) for limit in ci)
            ratio = np.inf if count2 == 0 else (count1 / nobs1) / (count2 / nobs2)
            assert low <= ratio * (1 + 1e-12) + 1e-9
            assert ratio <= upp * (1 + 1e-12)
            for limit in ci:
                if 1e-9 < limit < np.inf:
                    _, pvalue = score_test_proportions_2indep(
                        count1,
                        nobs1,
                        count2,
                        nobs2,
                        value=limit,
                        compare="ratio",
                        correction=correction,
                        return_results=False,
                    )
                    assert_allclose(pvalue, alpha, rtol=1e-6)
            # the limits are 0 and inf if the p-value does not go to 0
            assert (low < 1e-9) == (count1 == 0)
            assert (upp == np.inf) == (count2 == 0)


@pytest.mark.parametrize("convert", [list, tuple, np.asarray])
def test_power_2indep_array_like(convert):
    # diff, prop2, nobs1, power and alpha are array_like. Lists and tuples
    # raised a TypeError (prop2 + diff is a list concatenation). Each element
    # agrees with the scalar computation, which test_power_2indep checks
    # against R.
    diff, prop2, nobs1, alpha = [-0.25, -0.15], [0.75, 0.65], [76.7, 83.4], [0.05, 0.1]
    res = power_proportions_2indep(
        convert(diff), convert(prop2), convert(nobs1), ratio=2, alpha=convert(alpha)
    )
    for i in range(2):
        res_i = power_proportions_2indep(
            diff[i], prop2[i], nobs1[i], ratio=2, alpha=alpha[i]
        )
        for name in ["power", "p_pooled", "std_null", "std_alt", "nobs1", "nobs2"]:
            assert_allclose(getattr(res, name)[i], getattr(res_i, name), rtol=1e-13)
    power = [0.9, 0.5]
    n = samplesize_proportions_2indep_onetail(
        convert(diff), convert(prop2), convert(power), ratio=2, alpha=convert(alpha)
    )
    expected = [
        samplesize_proportions_2indep_onetail(
            diff[i], prop2[i], power[i], ratio=2, alpha=alpha[i]
        )
        for i in range(2)
    ]
    assert_allclose(n, expected, rtol=1e-13)
    # an array diff with a scalar prop2
    res = power_proportions_2indep(convert(diff), 0.7, 80, return_results=False)
    expected = [power_proportions_2indep(d, 0.7, 80).power for d in diff]
    assert_allclose(res, expected, rtol=1e-13)
    n = samplesize_proportions_2indep_onetail(convert(diff), 0.7, 0.8)
    expected = [samplesize_proportions_2indep_onetail(d, 0.7, 0.8) for d in diff]
    assert_allclose(n, expected, rtol=1e-13)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.intp, np.float32, np.float64])
def test_power_2indep_nobs1_dtypes(dtype):
    # Integer sample sizes are converted to double. nobs2 = ratio * nobs1
    # overflowed for int8 nobs1.
    nobs1 = np.array([50, 100]).astype(dtype)
    res = power_proportions_2indep(-0.1, 0.3, nobs1, ratio=2)
    assert_allclose(res.nobs1, [50, 100], rtol=1e-15)
    assert_allclose(res.nobs2, [100, 200], rtol=1e-15)
    expected_dtype = np.float32 if dtype == np.float32 else np.float64
    assert res.nobs1.dtype == expected_dtype
    assert res.nobs2.dtype == expected_dtype
    # the square root of float32 nobs1 is single precision
    rtol = 1e-6 if dtype == np.float32 else 1e-13
    for i, n1 in enumerate([50.0, 100.0]):
        expected = power_proportions_2indep(-0.1, 0.3, n1, ratio=2).power
        assert_allclose(res.power[i], expected, rtol=rtol)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_power_2indep_diff_float_dtypes(dtype):
    # float16 values are converted to double; the standard errors and the
    # sample size were computed in half precision
    diff = np.array([-0.15, 0.15], dtype=dtype)
    res = power_proportions_2indep(diff, 0.6, 80)
    n = samplesize_proportions_2indep_onetail(diff, 0.6, 0.8)
    rtol = 1e-6 if dtype == np.float32 else 1e-13
    for i, d in enumerate(diff.astype(np.float64)):
        expected = power_proportions_2indep(d, 0.6, 80)
        for name in ["power", "p_pooled", "std_null", "std_alt"]:
            assert_allclose(getattr(res, name)[i], getattr(expected, name), rtol=rtol)
        expected = samplesize_proportions_2indep_onetail(d, 0.6, 0.8)
        assert_allclose(n[i], expected, rtol=rtol)


def test_power_2indep_results_types():
    # scalars give scalar attributes, pandas input keeps its type and index
    res = power_proportions_2indep(-0.1, 0.3, 50, ratio=2, alpha=0.1)
    for name in ["power", "p_pooled", "nobs1", "nobs2", "alpha"]:
        value = getattr(res, name)
        assert np.ndim(value) == 0, name
        assert not isinstance(value, np.ndarray), name
    assert_allclose([res.nobs1, res.nobs2, res.alpha], [50, 100, 0.1], rtol=1e-15)

    index = ["a", "b"]
    nobs1 = pd.Series([50, 100], index=index)
    alpha = pd.Series([0.05, 0.1], index=index)
    res = power_proportions_2indep(-0.1, 0.3, nobs1, ratio=2, alpha=alpha)
    for name, expected in [("nobs1", [50, 100]), ("nobs2", [100, 200])]:
        value = getattr(res, name)
        assert isinstance(value, pd.Series)
        assert list(value.index) == index
        assert_allclose(value, expected, rtol=1e-15)
    assert isinstance(res.alpha, pd.Series)
    assert list(res.alpha.index) == index

    diff = pd.Series([-0.25, -0.15], index=index)
    res = power_proportions_2indep(diff, 0.7, 80)
    n = samplesize_proportions_2indep_onetail(diff, 0.7, 0.8)
    for value in [res.p_pooled, res.std_null, res.std_alt, n]:
        assert isinstance(value, pd.Series)
        assert list(value.index) == index
    expected = [samplesize_proportions_2indep_onetail(d, 0.7, 0.8) for d in diff]
    assert_allclose(n, expected, rtol=1e-13)


def test_power_2indep():
    # test against R
    pow_ = power_proportions_2indep(-0.25, 0.75, 76.70692)
    assert_allclose(pow_.power, 0.9, atol=1e-8)

    n = samplesize_proportions_2indep_onetail(
        -0.25, 0.75, 0.9, ratio=1, alpha=0.05, value=0, alternative="two-sided"
    )
    assert_allclose(n, 76.70692, atol=1e-5)

    power_proportions_2indep(-0.25, 0.75, 62.33551, alternative="smaller")
    assert_allclose(pow_.power, 0.9, atol=1e-8)

    pow_ = power_proportions_2indep(0.25, 0.5, 62.33551, alternative="smaller")
    assert_array_less(pow_.power, 0.05)

    pow_ = power_proportions_2indep(
        0.25, 0.5, 62.33551, alternative="larger", return_results=False
    )
    assert_allclose(pow_, 0.9, atol=1e-8)

    pow_ = power_proportions_2indep(-0.15, 0.65, 83.4373, return_results=False)
    assert_allclose(pow_, 0.5, atol=1e-8)

    n = samplesize_proportions_2indep_onetail(
        -0.15, 0.65, 0.5, ratio=1, alpha=0.05, value=0, alternative="two-sided"
    )

    assert_allclose(n, 83.4373, atol=0.05)

    # Stata example
    from statsmodels.stats.power import normal_sample_size_one_tail

    res = power_proportions_2indep(-0.014, 0.015, 550, ratio=1.0)
    assert_allclose(res.power, 0.7415600, atol=1e-7)
    n = normal_sample_size_one_tail(
        -0.014, 0.7415600, 0.05 / 2, std_null=res.std_null, std_alternative=res.std_alt
    )
    assert_allclose(n, 550, atol=0.05)
    n2 = samplesize_proportions_2indep_onetail(
        -0.014, 0.015, 0.7415600, ratio=1, alpha=0.05, value=0, alternative="two-sided"
    )
    assert_allclose(n2, n, rtol=1e-13)

    # with nobs ratio != 1
    # note Stata has reversed ratio compared to ours, see #8049
    pwr_st = 0.7995659211532175
    n = 154
    res = power_proportions_2indep(-0.1, 0.2, n, ratio=2.0)
    assert_allclose(res.power, pwr_st, atol=1e-7)

    n2 = samplesize_proportions_2indep_onetail(-0.1, 0.2, pwr_st, ratio=2)
    assert_allclose(n2, n, rtol=1e-4)


@pytest.mark.parametrize("alternative", ["larger", "smaller"])
def test_samplesize_2indep_one_sided(alternative):
    # R: power.prop.test(p1 = 0.5, p2 = 0.75, power = 0.9,
    #                    alternative = "one.sided", tol = 1e-13)$n
    # (the default tol of uniroot gives 62.3355114474162)
    n = samplesize_proportions_2indep_onetail(
        -0.25, 0.75, 0.9, alpha=0.05, alternative=alternative
    )
    assert_allclose(n, 62.3355080370964, rtol=1e-10)
    # the same as the two-sided sample size with twice the level
    n2 = samplesize_proportions_2indep_onetail(-0.25, 0.75, 0.9, alpha=0.1)
    assert_allclose(n, n2, rtol=1e-13)


def test_power_2indep_value():
    # Power and sample size for a null difference that is not zero. The
    # standard deviation under the null uses the constrained estimate of the
    # proportions of the score test, Farrington and Manning (1990).
    # R, gsDesign 4.0.0. ratio is n2 / n1 as in statsmodels, n is the total
    # sample size and sigma0, sigma1 are for the total sample size:
    # library(gsDesign)
    # p1 <- c(0.75, 0.6, 0.35); p2 <- c(0.8, 0.65, 0.2)
    # delta0 <- c(-0.15, -0.2, 0.05); ratio <- c(1, 2, 0.5)
    # n1 <- c(500, 150, 400)
    # r <- nBinomial(p1 = p1, p2 = p2, delta0 = delta0, alpha = 0.025,
    #                sided = 1, ratio = ratio, n = n1 * (1 + ratio),
    #                outtype = 3)
    # r$Power; r$sigma0 / sqrt(1 + ratio); r$sigma1 / sqrt(1 + ratio)
    # nBinomial(p1 = p1, p2 = p2, delta0 = delta0, alpha = 0.025, beta = 0.1,
    #           sided = 1, ratio = ratio, outtype = 2)$n1
    # nBinomial(p1 = p1, p2 = p2, delta0 = delta0, alpha = 0.05, beta = 0.2,
    #           sided = 2, ratio = ratio, outtype = 2)$n1
    prop1 = [0.75, 0.6, 0.35]
    prop2 = [0.8, 0.65, 0.2]
    value = [-0.15, -0.2, 0.05]
    ratio = [1, 2, 0.5]
    nobs1 = [500, 150, 400]
    power = [0.9661573522670871, 0.8691847951841333, 0.7400656693593990]
    std_null = [0.5913428093427546, 0.5966752334616943, 0.7774724793521692]
    std_alt = [0.5894913061275797, 0.5947688626685160, 0.7399324293474373]
    n_one_sided = [366.5211137277911, 165.8409840955515, 611.1177656166516]
    n_two_sided = [273.9485139352298, 123.9558720584076, 460.7723707923981]
    for i in range(3):
        diff = prop1[i] - prop2[i]
        kwds = dict(ratio=ratio[i], value=value[i])
        res = power_proportions_2indep(
            diff, prop2[i], nobs1[i], alpha=0.025, alternative="larger", **kwds
        )
        assert_allclose(res.power, power[i], rtol=1e-12)
        assert_allclose(res.std_null, std_null[i], rtol=1e-12)
        assert_allclose(res.std_alt, std_alt[i], rtol=1e-12)
        # p_pooled is not used for std_null, it stays the pooled proportion
        p_pooled = (prop1[i] + ratio[i] * prop2[i]) / (1 + ratio[i])
        assert_allclose(res.p_pooled, p_pooled, rtol=1e-13)
        # there is no power in the other tail
        res = power_proportions_2indep(
            diff, prop2[i], nobs1[i], alpha=0.025, alternative="smaller", **kwds
        )
        assert res.power < 1e-5
        # two-sided with twice the level, the other tail is negligible
        res = power_proportions_2indep(diff, prop2[i], nobs1[i], alpha=0.05, **kwds)
        assert_allclose(res.power, power[i], rtol=1e-5)

        n = samplesize_proportions_2indep_onetail(
            diff, prop2[i], 0.9, alpha=0.025, alternative="larger", **kwds
        )
        assert_allclose(n, n_one_sided[i], rtol=1e-12)
        n = samplesize_proportions_2indep_onetail(
            diff, prop2[i], 0.8, alpha=0.05, **kwds
        )
        assert_allclose(n, n_two_sided[i], rtol=1e-12)

    # diff, prop2 and nobs1 are array_like, the first elements are case 2
    kwds = dict(ratio=2, alpha=0.025, value=-0.2, alternative="larger")
    args = [-0.05, 0.1], [0.65, 0.5], [150, 300]
    res = power_proportions_2indep(*args, **kwds)
    res1 = power_proportions_2indep(0.1, 0.5, 300, **kwds)
    for name in ["power", "p_pooled", "std_null", "std_alt"]:
        assert_allclose(getattr(res, name)[1], getattr(res1, name), rtol=1e-13)
    assert_allclose(res.power[0], power[1], rtol=1e-12)
    assert_allclose(res.std_null[0], std_null[1], rtol=1e-12)
    n = samplesize_proportions_2indep_onetail(*args[:2], 0.9, **kwds)
    assert_allclose(n[0], n_one_sided[1], rtol=1e-12)
    # pandas input keeps its index
    diff = pd.Series(args[0], index=["a", "b"])
    res2 = power_proportions_2indep(diff, *args[1:], **kwds)
    assert_allclose(res2.power, res.power, rtol=1e-13)
    for name in ["std_null", "std_alt"]:
        std = getattr(res2, name)
        assert isinstance(std, pd.Series)
        assert list(std.index) == ["a", "b"]
        assert_allclose(std, getattr(res, name), rtol=1e-13)


def test_power_2indep_value_smaller():
    # Alternative that the difference is smaller than the null value. This is
    # the alternative "larger" if the two samples are exchanged, which gives
    # the values from R gsDesign, with ratio = n1 / n2:
    # nBinomial(p1 = 0.1, p2 = 0.12, delta0 = -0.05, alpha = 0.025, sided = 1,
    #           ratio = 1 / 2, n = 600 * 3, outtype = 3)
    # nBinomial(p1 = 0.1, p2 = 0.12, delta0 = -0.05, alpha = 0.025, beta = 0.1,
    #           sided = 1, ratio = 1 / 2, outtype = 2)$n2
    kwds = dict(ratio=2, alpha=0.025, value=0.05, alternative="smaller")
    res = power_proportions_2indep(0.02, 0.1, 600, **kwds)
    assert_allclose(res.power, 0.4397562566012055, rtol=1e-12)
    # sigma0 and sigma1 of R are for the total sample size, 3 * nobs1
    assert_allclose(res.std_null, 0.701381856356748 / np.sqrt(3), rtol=1e-12)
    assert_allclose(res.std_alt, 0.6721606950722424 / np.sqrt(3), rtol=1e-12)
    n = samplesize_proportions_2indep_onetail(0.02, 0.1, 0.9, **kwds)
    assert_allclose(n, 1851.891258927903, rtol=1e-12)
    # round trip of power and sample size
    n = samplesize_proportions_2indep_onetail(0.02, 0.1, res.power, **kwds)
    assert_allclose(n, 600, rtol=1e-10)

    # the same with the samples exchanged
    res2 = power_proportions_2indep(
        -0.02, 0.12, 1200, ratio=0.5, alpha=0.025, value=-0.05, alternative="larger"
    )
    assert_allclose(res2.power, res.power, rtol=1e-12)


def test_power_2indep_value_pass():
    # Farrington and Manning score test in the documentation of PASS, chapter
    # "Non-Inferiority Tests for the Difference Between Two Proportions".
    # Example 1 and 4: P2 = 0.6, delta0 = -0.05, alpha = 0.025, N1 = N2,
    # H1: P1 - P2 > delta0, power by the normal approximation. PASS reports
    # the power with 5 decimals, which is the reason for atol=6e-6 in the
    # comparisons with these values.
    kwds = dict(alpha=0.025, value=-0.05, alternative="larger")
    nobs1 = [50, 100, 150, 200]
    res = power_proportions_2indep(0.1, 0.6, nobs1, **kwds)
    assert_allclose(res.power, [0.34823, 0.60443, 0.77857, 0.88318], atol=6e-6)
    res = power_proportions_2indep(0.05, 0.6, nobs1, **kwds)
    assert_allclose(res.power, [0.17692, 0.30896, 0.43247, 0.54261], atol=6e-6)
    # close to the null
    res = power_proportions_2indep(-0.03, 0.6, nobs1, **kwds)
    assert_allclose(res.power, [0.03959, 0.04733, 0.05405, 0.06029], atol=6e-6)

    # Example 4 also has the power by binomial enumeration for P1 = 0.7, the
    # probability of all tables for which the score test rejects. The normal
    # approximation differs by up to 0.0026, which is the reason for
    # atol=0.003 in its comparison.
    for nobs, power_exact in [(100, 0.60298), (200, 0.88573)]:
        count1 = np.arange(nobs + 1)[:, None]
        count2 = np.arange(nobs + 1)
        pvalue = smprop.test_proportions_2indep(
            count1,
            nobs,
            count2,
            nobs,
            value=-0.05,
            method="score",
            alternative="larger",
            correction=False,
        ).pvalue
        prob = stats.binom.pmf(count1, nobs, 0.7) * stats.binom.pmf(count2, nobs, 0.6)
        assert_allclose(prob[pvalue <= 0.025].sum(), power_exact, atol=6e-6)
        res = power_proportions_2indep(0.1, 0.6, nobs, **kwds)
        assert_allclose(res.power, power_exact, atol=0.003)

    # Example 6, Machin et al. (1997, page 106): P2 = 0.5, delta0 = -0.2,
    # delta1 = 0, one-sided alpha = 0.1, power 0.8. The sample size is 55 in
    # each group, PASS reports the power 0.80009 for it.
    kwds = dict(alpha=0.1, value=-0.2, alternative="larger")
    n = samplesize_proportions_2indep_onetail(0, 0.5, 0.8, **kwds)
    assert np.ceil(n) == 55
    res = power_proportions_2indep(0, 0.5, 55, **kwds)
    assert_allclose(res.power, 0.80009, atol=6e-6)


def test_power_2indep_value_limits():
    # the constrained estimate is the pooled proportion at value=0, so that
    # the results are continuous in value
    kwds = dict(ratio=2, alternative="smaller")
    res0 = power_proportions_2indep(-0.1, 0.3, 150, **kwds)
    res = power_proportions_2indep(-0.1, 0.3, 150, value=1e-10, **kwds)
    assert_allclose(res.power, res0.power, rtol=1e-8)
    assert_allclose(res.std_null, res0.std_null, rtol=1e-8)
    n0 = samplesize_proportions_2indep_onetail(-0.1, 0.3, 0.8, **kwds)
    n = samplesize_proportions_2indep_onetail(-0.1, 0.3, 0.8, value=-1e-10, **kwds)
    assert_allclose(n, n0, rtol=1e-8)

    # if the alternative is on the null, then the constrained estimate is the
    # alternative and the power is the size of the test
    res = power_proportions_2indep(-0.1, 0.3, 150, alpha=0.025, value=-0.1, **kwds)
    assert_allclose(res.std_null, res.std_alt, rtol=1e-13)
    assert_allclose(res.power, 0.025, rtol=1e-12)

    # Alternative with a proportion on the boundary, prop1 = 0, for which the
    # constrained estimate is on the boundary, (0, 0.5), see
    # test_score_test_2indep_diff_boundary
    res = power_proportions_2indep(-0.75, 0.75, 20, value=-0.5, alternative="smaller")
    assert_allclose(res.std_null, 0.5, rtol=1e-13)
    assert_allclose(res.std_alt, np.sqrt(0.75 * 0.25), rtol=1e-13)
    power = stats.norm.cdf(
        (stats.norm.ppf(0.05) * res.std_null + 0.25 * np.sqrt(20)) / res.std_alt
    )
    assert_allclose(res.power, power, rtol=1e-13)


@pytest.mark.parametrize("func", ["power", "samplesize"])
@pytest.mark.parametrize("value", [-1, 1, 1.5, np.nan])
def test_power_2indep_value_invalid(func, value):
    # the null difference of two proportions is inside (-1, 1)
    with pytest.raises(ValueError, match="value must be in the range"):
        if func == "power":
            power_proportions_2indep(-0.25, 0.75, 50, value=value)
        else:
            samplesize_proportions_2indep_onetail(-0.25, 0.75, 0.9, value=value)


@pytest.mark.parametrize("count", np.arange(10, 90, 5))
@pytest.mark.parametrize("method", list(probci_methods.keys()) + ["binom_test"])
def test_ci_symmetry(count, method):
    n = 100
    a = proportion_confint(count, n, method=method)
    b = proportion_confint(n - count, n, method=method)
    assert_allclose(np.array(a), 1.0 - np.array(b[::-1]))


@pytest.mark.parametrize("nobs", [47, 50])
@pytest.mark.parametrize("count", np.arange(48))
@pytest.mark.parametrize("array_like", [False, True])
def test_ci_symmetry_binom_test(nobs, count, array_like):
    _count = [count] * 3 if array_like else count
    nobs_m_count = [nobs - count] * 3 if array_like else nobs - count
    a = proportion_confint(_count, nobs, method="binom_test")
    b = proportion_confint(nobs_m_count, nobs, method="binom_test")
    assert_allclose(np.array(a), 1.0 - np.array(b[::-1]))


def test_int_check():
    # integer values are required only if method="binom_test"
    with pytest.raises(ValueError):
        proportion_confint(10.5, 20, method="binom_test")
    with pytest.raises(ValueError):
        proportion_confint(10, 20.5, method="binom_test")
    with pytest.raises(ValueError):
        proportion_confint(np.array([10.3]), 20, method="binom_test")

    a = proportion_confint(21.0, 47, method="binom_test")
    b = proportion_confint(21, 47, method="binom_test")
    c = proportion_confint(21, 47.0, method="binom_test")
    assert_allclose(a, b)
    assert_allclose(a, c)


def test_int_check_names():
    # the message for a non-integral nobs said count
    with pytest.raises(ValueError, match="nobs must have an integral dtype"):
        proportion_confint(10, 20.5, method="binom_test")
    with pytest.raises(ValueError, match="count must have an integral dtype"):
        proportion_confint(10.5, 20, method="binom_test")


@pytest.mark.parametrize("count", np.arange(10, 90, 5))
@pytest.mark.parametrize("method", list(probci_methods.keys()) + ["binom_test"])
def test_ci_symmetry_array(count, method):
    n = 100
    a = proportion_confint([count, count], n, method=method)
    b = proportion_confint([n - count, n - count], n, method=method)
    assert_allclose(np.array(a), 1.0 - np.array(b[::-1]))


@pytest.mark.parametrize(
    "count, nobs, alternative, expected",
    [
        (1, 1, "two-sided", [1.0, 1.0]),
        (0, 1, "two-sided", [0.0, 0.0]),
        (1, 1, "larger", [1.0, 1.0]),
        (0, 1, "larger", [0.0, 1.0]),
        (1, 1, "smaller", [0.0, 1.0]),
        (0, 1, "smaller", [0.0, 0.0]),
    ],
)
def test_proportion_confint_edge(count, nobs, alternative, expected):
    # test against R 4.3.3 / DescTools / BinomCI and binom.test
    ci_low, ci_upp = proportion_confint(count, nobs, alternative=alternative)
    assert_allclose(np.array([ci_low, ci_upp]), np.array(expected))


@pytest.mark.parametrize("count", [100])
@pytest.mark.parametrize("nobs", [200])
@pytest.mark.parametrize(
    "method, alpha, alternative, expected",
    [
        # two-sided
        ("normal", 0.05, "two-sided", [0.4307048, 0.5692952]),
        ("normal", 0.01, "two-sided", [0.4089307, 0.5910693]),
        ("normal", 0.10, "two-sided", [0.4418456, 0.5581544]),
        ("agresti_coull", 0.05, "two-sided", [0.4313609, 0.5686391]),
        ("beta", 0.05, "two-sided", [0.4286584, 0.5713416]),
        ("wilson", 0.05, "two-sided", [0.4313609, 0.5686391]),
        ("jeffreys", 0.05, "two-sided", [0.4311217, 0.5688783]),
        # larger
        ("normal", 0.05, "larger", [0.4418456, 1.0]),
        ("agresti_coull", 0.05, "larger", [0.442235, 1.0]),
        ("beta", 0.05, "larger", [0.439641, 1.0]),
        ("wilson", 0.05, "larger", [0.442235, 1.0]),
        ("jeffreys", 0.05, "larger", [0.4421138, 1.0]),
        # smaller
        ("normal", 0.05, "smaller", [0.0, 0.5581544]),
        ("agresti_coull", 0.05, "smaller", [0.0, 0.557765]),
        ("beta", 0.05, "smaller", [0.0, 0.560359]),
        ("wilson", 0.05, "smaller", [0.0, 0.557765]),
        ("jeffreys", 0.05, "smaller", [0.0, 0.5578862]),
    ],
)
def test_proportion_confint(count, nobs, method, alpha, alternative, expected):
    # test against R 4.3.3 / DescTools / BinomCI and binom.test
    ci_low, ci_upp = proportion_confint(
        count, nobs, alpha=alpha, method=method, alternative=alternative
    )
    assert_allclose(np.array([ci_low, ci_upp]), np.array(expected))


@pytest.mark.parametrize(
    "method", ["normal", "agresti_coull", "beta", "wilson", "jeffreys", "binom_test"]
)
@pytest.mark.parametrize("alternative", ["larger", "smaller"])
@pytest.mark.parametrize("kind", ["list", "ndarray", "Series", "DataFrame"])
def test_proportion_confint_one_sided_shape(method, alternative, kind):
    # The bound that a one-sided interval does not compute was the scalar 0 or
    # 1 for array and pandas input. It has the type and shape of the other
    # bound, which agrees elementwise with the intervals of scalar input.
    count = np.array([[0, 3, 10], [5, 7, 9]])
    nobs = 10
    if kind == "list":
        count = count[0].tolist()
    elif kind == "Series":
        count = pd.Series(count[0], index=["a", "b", "c"])
    elif kind == "DataFrame":
        count = pd.DataFrame(count, index=["a", "b"])
    ci_low, ci_upp = proportion_confint(
        count, nobs, method=method, alternative=alternative
    )
    if alternative == "larger":
        fixed, computed, value, idx = ci_upp, ci_low, 1.0, 0
    else:
        fixed, computed, value, idx = ci_low, ci_upp, 0.0, 1
    assert type(fixed) is type(computed)
    assert type(fixed) is (np.ndarray if kind in ("list", "ndarray") else type(count))
    assert fixed.shape == computed.shape == np.shape(count)
    assert_equal(np.asarray(fixed), np.full(np.shape(count), value))
    if kind in ("Series", "DataFrame"):
        assert fixed.index.equals(count.index)
    expected = [
        proportion_confint(c, nobs, method=method, alternative=alternative)[idx]
        for c in np.ravel(count)
    ]
    assert_allclose(np.ravel(computed), expected, rtol=1e-13)


def test_proportion_confint_invalid_alternative_raises():
    with pytest.raises(ValueError, match="alternative"):
        proportion_confint(50, 100, alternative="not-a-real-alternative")


@pytest.mark.parametrize("count", [100])
@pytest.mark.parametrize("nobs", [200])
@pytest.mark.parametrize(
    "alpha, alternative, expected, rtol",
    [
        # binom.exact with method="two.sided" returns values with a precision of up to 4 decimal places.
        (0.01, "two-sided", [0.4094, 0.5906], 1e-4),
        (0.05, "two-sided", [0.4299, 0.5701], 1e-4),
        (0.10, "two-sided", [0.44, 0.56], 1e-4),
        (0.01, "larger", [0.4159551, 1.0], 1e-7),
        (0.05, "larger", [0.439641, 1.0], 1e-7),
        (0.10, "larger", [0.4523578, 1.0], 1e-7),
        (0.01, "smaller", [0.0, 0.5840449], 1e-7),
        (0.05, "smaller", [0.0, 0.560359], 1e-7),
        (0.10, "smaller", [0.0, 0.5476422], 1e-7),
    ],
)
def test_proportion_confint_binom_test(count, nobs, alpha, alternative, expected, rtol):
    # test against R 4.3.3 / DescTools / exactci
    ci_low, ci_upp = proportion_confint(
        count, nobs, alpha=alpha, method="binom_test", alternative=alternative
    )
    assert_allclose(np.array([ci_low, ci_upp]), np.array(expected), rtol=rtol)


def test_proportion_confint_beta_one_sided_duality():
    count, nobs, alpha, p0 = 6, 10, 0.05, 0.25
    ci_larger = proportion_confint(
        count, nobs, alpha=alpha, method="beta", alternative="larger"
    )
    ci_smaller = proportion_confint(
        count, nobs, alpha=alpha, method="beta", alternative="smaller"
    )

    assert_allclose(
        ci_larger, (stats.beta.ppf(alpha, count, nobs - count + 1), 1.0)
    )
    assert_allclose(
        ci_smaller,
        (0.0, stats.beta.ppf(1 - alpha, count + 1, nobs - count)),
    )
    assert stats.binom.sf(count - 1, nobs, p0) < alpha
    assert not ci_larger[0] <= p0 <= ci_larger[1]
    assert stats.binom.cdf(count, nobs, p0) > alpha
    assert ci_smaller[0] <= p0 <= ci_smaller[1]


@pytest.mark.parametrize(
    "method", ["normal", "agresti_coull", "wilson", "beta", "jeffreys", "binom_test"]
)
def test_proportion_confint_one_sided_all_methods(method):
    count, nobs, alpha = 6, 10, 0.05
    ci_larger = proportion_confint(
        count, nobs, alpha=alpha, method=method, alternative="larger"
    )
    ci_smaller = proportion_confint(
        count, nobs, alpha=alpha, method=method, alternative="smaller"
    )

    assert ci_larger[1] == 1.0
    assert 0.0 < ci_larger[0] < 0.6
    assert ci_smaller[0] == 0.0
    assert 0.6 < ci_smaller[1] < 1.0


@pytest.mark.parametrize(
    "method", ["normal", "agresti_coull", "wilson", "beta", "jeffreys", "binom_test"]
)
def test_proportion_confint_one_sided_vectorized(method):
    counts = np.array([2, 6, 8])
    nobs = np.array([10, 10, 10])

    ci_larger = proportion_confint(
        counts, nobs, method=method, alternative="larger"
    )
    ci_smaller = proportion_confint(
        counts, nobs, method=method, alternative="smaller"
    )

    assert ci_larger[0].shape == ci_larger[1].shape == counts.shape
    assert ci_smaller[0].shape == ci_smaller[1].shape == counts.shape
    assert_allclose(ci_larger[1], np.ones_like(counts, dtype=float))
    assert_allclose(ci_smaller[0], np.zeros_like(counts, dtype=float))


@pytest.mark.parametrize(
    "method", ["normal", "agresti_coull", "wilson", "beta", "jeffreys", "binom_test"]
)
def test_proportion_confint_one_sided_boundaries(method):
    assert_allclose(
        proportion_confint(0, 10, method=method, alternative="larger"),
        (0.0, 1.0),
    )
    assert_allclose(
        proportion_confint(10, 10, method=method, alternative="smaller"),
        (0.0, 1.0),
    )


@pytest.mark.parametrize(
    "count, nobs, alpha",
    [
        (12, 40, 0.33019394),
        (28, 40, 0.33019394),
        (2, 35, 2.73322e-05),
        (1, 17, 0.0008217208),
    ],
)
def test_proportion_confint_binom_test_upper_search(count, nobs, alpha):
    # The two-sided p-value of binomtest is not monotone in the proportion.
    # For these alpha, brentq returns an upper limit where the p-value is
    # still above alpha, and so is the p-value a step further. The search for
    # a conservative limit then stepped backwards, below the estimate, and
    # raised "ValueError: problem with signs". (28 is 40 - 12: the lower count
    # is used for the upper limit and the result is mirrored.)
    # Which side of the root brentq returns depends on the last bits of the
    # p-values, so that the search may not run on every platform. Where it
    # runs (Linux and Windows), the limits agree to 2e-8 with R's exactci,
    # the smallest interval that contains all proportions that the test does
    # not reject, for example for (12, 40) the upper limit 0.3891252560656 of
    # > binom.exact(12, 40, conf.level = 1 - 0.33019394, tsmethod = "minlike",
    # +             control = list(relErr = 1 + 1e-7, tol = 1e-14,
    # +                            pRange = c(1e-10, 1 - 1e-10)))$conf.int
    # Either way, the limits are boundaries of the set of proportions that
    # the test does not reject: it rejects at the limits and does not reject
    # just inside them (the conservative bisection stops within about 4e-9).
    ci = proportion_confint(count, nobs, alpha=alpha, method="binom_test")
    assert ci[0] <= count / nobs <= ci[1]
    for limit, step in ((ci[0], 1e-7), (ci[1], -1e-7)):
        if 0 < limit < 1:
            assert stats.binomtest(count, nobs, p=limit).pvalue <= alpha
            assert stats.binomtest(count, nobs, p=limit + step).pvalue >= alpha


@pytest.mark.parametrize(
    "count, nobs, alpha, expected",
    [
        (0, 20, 0.1, (0.0, 0.1466829959925)),
        (0, 21, 0.1, (0.0, 0.1398019289302)),
        (1, 17, 0.5, (0.0399533131452, 0.1614858219568)),
        (1, 19, 0.5, (0.0358240020575, 0.1452060516057)),
        (2, 22, 0.2, (0.0376305579426, 0.2305000292431)),
        (3, 37, 2.73322e-05, (0.0015408796066, 0.4043817327550)),
        (9, 38, 0.3, (0.1765348408398, 0.3313111894300)),
        # mirrored, count > nobs / 2: the lower limit is 1 - upper of (1, 20)
        (19, 20, 0.1, (0.7772520506401, 0.9947458259305)),
    ],
)
def test_proportion_confint_binom_test_outer_limit(count, nobs, alpha, expected):
    # The two-sided p-value is not monotone in the proportion, the set of
    # proportions that the test does not reject has a gap above count / nobs
    # (below it if count > nobs / 2) for these cases. The limit was the inner
    # edge of the gap. It is the last proportion that is not rejected, which
    # gives the smallest interval that contains all of them, as R's exactci
    # 1.4.5:
    # > binom.exact(1, 19, conf.level = 1 - 0.5, tsmethod = "minlike",
    # +             control = exactci:::binomControl(relErr = 1 + 1e-7,
    # +                 tol = 1e-14, pRange = c(1e-10, 1 - 1e-10)))$conf.int
    # exactci puts the jumps of the p-value where two outcomes are equally
    # likely, scipy where one is 1 + 1e-7 times as likely as the other, so
    # that the limits at a jump differ by up to about 3e-8.
    ci = proportion_confint(count, nobs, alpha=alpha, method="binom_test")
    assert_allclose(ci, expected, rtol=5e-8)
    if count <= nobs / 2:
        limit, inside = ci[1], ci[1] - 1e-9
        outside = np.linspace(ci[1], 1, 402)[1:-1]
    else:
        limit, inside = ci[0], ci[0] + 1e-9
        outside = np.linspace(0, ci[0], 402)[1:-1]
    # The limits are jumps of the p-value. The test rejects at the limit and on
    # a grid of the proportions outside it, and does not reject just inside it.
    assert stats.binomtest(count, nobs, p=limit).pvalue <= alpha
    assert stats.binomtest(count, nobs, p=inside).pvalue > alpha
    pvalues = [stats.binomtest(count, nobs, p=p).pvalue for p in outside]
    assert max(pvalues) <= alpha


def test_binom_test_alternative_deprecated_alias():
    # undocumented short forms still work but warn, and are equivalent to
    # spelling out the documented alternative
    with pytest.warns(FutureWarning, match="is a deprecated alias"):
        pval_alias = smprop.binom_test(5, 10, prop=0.3, alternative="2s")
    pval = smprop.binom_test(5, 10, prop=0.3, alternative="two-sided")
    assert pval_alias == pval

    with pytest.warns(FutureWarning, match="is a deprecated alias"):
        pval_alias = smprop.binom_test(5, 10, prop=0.3, alternative="l")
    pval = smprop.binom_test(5, 10, prop=0.3, alternative="larger")
    assert pval_alias == pval

    with pytest.raises(ValueError, match="alternative must be one of"):
        smprop.binom_test(5, 10, prop=0.3, alternative="bogus")


def test_binom_test_reject_interval_alternative():
    # undocumented "2s" alias still works but warns
    with pytest.warns(FutureWarning, match="is a deprecated alias"):
        alias_interval = smprop.binom_test_reject_interval(0.3, 10, alternative="2s")
    interval = smprop.binom_test_reject_interval(0.3, 10, alternative="two-sided")
    assert alias_interval == interval

    # previously a garbage value silently behaved like an unbounded,
    # always-reject interval instead of raising
    with pytest.raises(ValueError, match="alternative must be one of"):
        smprop.binom_test_reject_interval(0.3, 10, alternative="bogus")


ALTERNATIVES_REJECT_INTERVAL = ["two-sided", "larger", "smaller"]


@pytest.mark.parametrize("alternative", ALTERNATIVES_REJECT_INTERVAL)
def test_binom_test_reject_interval_vectorized(alternative):
    # gh-9238: the ``int()`` cast on the result broke vectorized calls
    # (``int(ndarray)`` raises ``TypeError``).
    value = np.array([0.3, 0.5, 0.8])
    nobs = np.array([10, 20, 35])
    alpha = np.array([0.05, 0.1, 0.01])
    res = smprop.binom_test_reject_interval(
        value, nobs, alpha=alpha, alternative=alternative
    )
    expected = np.array(
        [
            smprop.binom_test_reject_interval(v, n, alpha=a, alternative=alternative)
            for v, n, a in zip(value, nobs, alpha, strict=True)
        ]
    )
    for x, exp in zip(res, expected.T, strict=True):
        # the unused bound of a one-sided test has the shape of the input
        assert isinstance(x, np.ndarray)
        assert x.shape == (3,)
        assert np.issubdtype(x.dtype, np.integer)
        assert_equal(x, exp)

    # list and Series input, and broadcasting with scalars
    res_list = smprop.binom_test_reject_interval(
        list(value), 20, alpha=0.1, alternative=alternative
    )
    res_series = smprop.binom_test_reject_interval(
        pd.Series(value), 20, alpha=0.1, alternative=alternative
    )
    for x_list, x_series in zip(res_list, res_series, strict=True):
        assert x_list.shape == (3,)
        assert np.issubdtype(x_list.dtype, np.integer)
        assert_equal(x_list, x_series)
    res_nobs = smprop.binom_test_reject_interval(
        0.5, nobs, alpha=0.1, alternative=alternative
    )
    for x in res_nobs:
        assert x.shape == (3,)
        assert np.issubdtype(x.dtype, np.integer)
    assert_equal(
        [x[1] for x in res_nobs],
        smprop.binom_test_reject_interval(0.5, 20, 0.1, alternative),
    )


@pytest.mark.parametrize("alternative", ALTERNATIVES_REJECT_INTERVAL)
def test_binom_test_reject_interval_region(alternative):
    # the bounds are Python integers for scalar input, and the rejection
    # region is the set of counts with a tail probability below alpha
    for nobs in [1, 5, 20]:
        for value in [0, 0.2, 0.5, 0.85, 1]:
            for alpha in [0.01, 0.05, 0.2]:
                x_low, x_upp = smprop.binom_test_reject_interval(
                    value, nobs, alpha=alpha, alternative=alternative
                )
                assert type(x_low) is int
                assert type(x_upp) is int

                x = np.arange(nobs + 1)
                alpha_tail = alpha / 2 if alternative == "two-sided" else alpha
                if alternative == "larger":
                    assert x_low == 0
                else:
                    cdf = stats.binom.cdf(x, nobs, value)
                    assert_equal(x <= x_low, cdf < alpha_tail)
                if alternative == "smaller":
                    assert x_upp == nobs
                else:
                    sf = stats.binom.sf(x - 1, nobs, value)
                    assert_equal(x >= x_upp, sf <= alpha_tail)


@pytest.mark.parametrize("alternative", ALTERNATIVES_REJECT_INTERVAL)
@pytest.mark.parametrize(
    "kwds, match",
    [
        (dict(value=1.5), "value must be in the range"),
        (dict(value=-0.1), "value must be in the range"),
        (dict(value=np.nan), "value must be in the range"),
        (dict(value=[0.3, 1.5]), "value must be in the range"),
        (dict(nobs=-5), "nobs must be positive"),
        (dict(nobs=np.nan), "nobs must be positive"),
        (dict(nobs=10.5), "nobs must be an integer"),
        (dict(alpha=0), "alpha must be in the range"),
        (dict(alpha=1), "alpha must be in the range"),
        (dict(alpha=2), "alpha must be in the range"),
        (dict(alpha=-1), "alpha must be in the range"),
        (dict(alpha=np.nan), "alpha must be in the range"),
        (dict(alpha=[0.05, np.nan]), "alpha must be in the range"),
    ],
)
def test_binom_test_reject_interval_invalid(alternative, kwds, match):
    # invalid arguments gave nan or a meaningless region
    args = dict(value=0.3, nobs=10, alpha=0.05)
    args.update(kwds)
    with pytest.raises(ValueError, match=match):
        smprop.binom_test_reject_interval(alternative=alternative, **args)


def test_samplesize_proportions_2indep_onetail_alternative():
    with pytest.warns(FutureWarning, match="is a deprecated alias"):
        nobs_alias = samplesize_proportions_2indep_onetail(
            0.1, 0.3, 0.8, alternative="2s"
        )
    nobs = samplesize_proportions_2indep_onetail(0.1, 0.3, 0.8, alternative="two-sided")
    assert nobs_alias == nobs

    # previously a garbage value was silently treated as one-sided instead
    # of raising
    with pytest.raises(ValueError, match="alternative must be one of"):
        samplesize_proportions_2indep_onetail(0.1, 0.3, 0.8, alternative="bogus")


def test_proportions_chisquare_pairscontrol_alternative():
    count = np.array([20, 18, 15, 12])
    nobs = np.array([50, 50, 50, 50])
    with pytest.warns(FutureWarning, match="is a deprecated alias"):
        smprop.proportions_chisquare_pairscontrol(count, nobs, alternative="2s")

    # "larger"/"smaller" are not implemented for this function and must
    # continue to raise, now via the shared alternative validation
    with pytest.raises(ValueError, match="alternative must be one of"):
        smprop.proportions_chisquare_pairscontrol(count, nobs, alternative="larger")


def test_proportion_confint_invalid_inputs_raises():
    # negative counts and count > nobs previously returned (nan, nan);
    # alpha outside (0, 1) silently produced reversed bounds
    with pytest.raises(ValueError, match="count must be non-negative"):
        smprop.proportion_confint(-1, 10)
    with pytest.raises(ValueError, match="nobs must be positive"):
        smprop.proportion_confint(1, 0)
    with pytest.raises(ValueError, match="count must not exceed nobs"):
        smprop.proportion_confint(11, 10)
    with pytest.raises(ValueError, match="alpha must be in the range"):
        smprop.proportion_confint(3, 10, alpha=1.5)


def test_binom_test_invalid_inputs_raises():
    # negative counts previously returned a nan p-value
    with pytest.raises(ValueError, match="count must be non-negative"):
        smprop.binom_test(-1, 10, 0.5)
    with pytest.raises(ValueError, match="nobs must be positive"):
        smprop.binom_test(1, 0, 0.5)
    with pytest.raises(ValueError, match="count must not exceed nobs"):
        smprop.binom_test(11, 10, 0.5)


def test_proportions_ztest_nonfinite_and_value_domain_raises():
    # NaN/inf inputs used to slip past the sign checks and come back as NaN
    # p-values; an out-of-range null proportion used to produce silently
    # wrong p-values
    with pytest.raises(ValueError, match="count must be finite"):
        smprop.proportions_ztest(np.nan, 10, value=0.5)
    with pytest.raises(ValueError, match="nobs must be finite"):
        smprop.proportions_ztest(1, np.inf, value=0.5)
    with pytest.raises(ValueError, match=r"value must be finite and in \[0\.0, 1\.0\] for a 1-sample"):
        smprop.proportions_ztest(3, 10, value=1.5)
    with pytest.raises(ValueError, match=r"value must be finite and in \[-1\.0, 1\.0\] for a 2-sample"):
        smprop.proportions_ztest([3, 5], [10, 10], value=2.0)


@pytest.mark.parametrize(
    "dtype", [bool, np.int8, np.uint8, np.intp, np.float32, np.float64]
)
def test_proportions_chisquare_dtypes(dtype):
    # The table and the expected counts are double. The 2 x 2 table
    # [[1, 1], [0, 2]] has the expected counts [[0.5, 1.5], [0.5, 1.5]], so
    # the statistic is 2 * 0.5**2 / 0.5 + 2 * 0.5**2 / 1.5.
    count = np.array([1, 0]).astype(dtype)
    nobs = np.array([2, 2]).astype(dtype if dtype is not bool else np.int8)
    chi2stat, pvalue, (table, expected) = smprop.proportions_chisquare(count, nobs)
    assert table.dtype == np.float64
    assert expected.dtype == np.float64
    assert_allclose(table, [[1, 1], [0, 2]], rtol=1e-15)
    assert_allclose(expected, [[0.5, 1.5], [0.5, 1.5]], rtol=1e-15)
    assert_allclose(chi2stat, 4 / 3, rtol=1e-14)
    assert_allclose(pvalue, stats.chi2.sf(4 / 3, 1), rtol=1e-13)


@pytest.mark.parametrize("count, nobs", [(15, 50), ([15], [50]), (15, [50])])
def test_proportions_chisquare_one_sample(count, nobs):
    # Without value a single sample has no null hypothesis. The statistic was
    # 0 and the p-value nan.
    with pytest.raises(ValueError, match="value must be provided"):
        smprop.proportions_chisquare(count, nobs)

    # With value the statistic is the square of the z statistic that uses the
    # variance under the null hypothesis, (15 - 10)**2 / 10 + 5**2 / 40
    chi2stat, pvalue, _ = smprop.proportions_chisquare(count, nobs, value=0.2)
    assert_allclose(chi2stat, 3.125, rtol=1e-13)
    zstat, pvalue_z = smprop.proportions_ztest(15, 50, value=0.2, prop_var=0.2)
    assert_allclose(chi2stat, zstat**2, rtol=1e-13)
    assert_allclose(pvalue, pvalue_z, rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize(
    "func",
    [
        smprop.proportions_chisquare,
        smprop.proportions_chisquare_allpairs,
        smprop.proportions_chisquare_pairscontrol,
    ],
)
def test_proportions_chisquare_complex_count_warns_once(func, dtype):
    # The real part of a complex count is used, with the FutureWarning of the
    # deprecation of complex data. The conversion to double also gave NumPy's
    # ComplexWarning.
    count = np.array([10 + 1j, 20, 35], dtype=dtype)
    nobs = np.array([50.0, 50.0, 70.0])
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        res = func(count, nobs)
    categories = {w.category for w in record}
    assert categories == {FutureWarning}
    assert all(str(w.message).startswith("count is complex") for w in record)
    # the chi-square test of the table of the real counts, or of the pairs of
    # its rows
    table = np.column_stack((count.real, nobs - count.real)).astype(np.float64)
    if func is smprop.proportions_chisquare:
        chi2_ref = stats.chi2_contingency(table, correction=False)
        assert_allclose(res[0], chi2_ref.statistic, rtol=1e-13)
        assert_allclose(res[1], chi2_ref.pvalue, rtol=1e-13)
    else:
        pvals_ref = [
            stats.chi2_contingency(table[list(pair)], correction=False).pvalue
            for pair in res.all_pairs
        ]
        assert_allclose(res.pvals_raw, pvals_ref, rtol=1e-13)


def test_proportions_chisquare_nonfinite_and_value_domain_raises():
    with pytest.raises(ValueError, match="count must be finite"):
        smprop.proportions_chisquare(np.nan, 10, value=0.5)
    with pytest.raises(ValueError, match=r"value must be finite and in \[0, 1\], got 1\.5"):
        smprop.proportions_chisquare(3, 10, value=1.5)


@pytest.mark.parametrize(
    "nobs, match",
    [
        (np.inf, "nobs must be finite"),
        ([10, np.nan], "nobs must be finite"),
        (0, "nobs must be positive"),
        ([10, -1], "nobs must be positive"),
    ],
)
def test_proportions_chisquare_invalid_nobs_raises(nobs, match):
    with pytest.raises(ValueError, match=match):
        smprop.proportions_chisquare([0, 0], nobs)


def test_proportions_ztest_invalid_inputs_raises():
    # impossible counts previously returned (nan, nan) or silently wrong
    # p-values (a negative count in a 2-sample test gave z=-2.98, p=0.0029)
    with pytest.raises(ValueError, match="count must be non-negative"):
        smprop.proportions_ztest(-1, 10, value=0.1)
    with pytest.raises(ValueError, match="count must not exceed nobs"):
        smprop.proportions_ztest(11, 10, value=0.5)
    with pytest.raises(ValueError, match="nobs must be positive"):
        smprop.proportions_ztest(1, 0, value=0.5)
    with pytest.raises(ValueError, match="count must be non-negative"):
        smprop.proportions_ztest([-1, 3], [10, 10])


def test_proportions_chisquare_invalid_inputs_raises():
    # a negative count previously returned a "significant" p-value (0.035)
    with pytest.raises(ValueError, match="count must be non-negative"):
        smprop.proportions_chisquare(-1, 10, value=0.1)
    with pytest.raises(ValueError, match="count must not exceed nobs"):
        smprop.proportions_chisquare(11, 10, value=0.5)


def test_binom_tost_invalid_interval_raises():
    # an inverted equivalence interval previously returned p-values without
    # any error
    with pytest.raises(ValueError, match="equivalence interval must satisfy low < upp"):
        smprop.binom_tost(5, 100, 0.6, 0.3)
    p = smprop.binom_tost(5, 100, 0.1, 0.3)
    assert np.isfinite(p).all()


@pytest.mark.parametrize("prop_var", ["sample", "limits", "null", 0.3])
def test_proportions_ztost_prop_var(prop_var):
    # Closed form of the two one-sided z-tests at the equivalence limits.
    # The variance uses the sample proportion, each limit, the midpoint of the
    # limits, or the given proportion.
    count, nobs, low, upp = 15, 60, 0.15, 0.4
    prop = count / nobs
    var_props = {
        "sample": (prop, prop),
        "limits": (low, upp),
        "null": ((low + upp) / 2,) * 2,
        0.3: (0.3, 0.3),
    }[prop_var]
    z_low = (prop - low) / np.sqrt(var_props[0] * (1 - var_props[0]) / nobs)
    z_upp = (prop - upp) / np.sqrt(var_props[1] * (1 - var_props[1]) / nobs)
    pvalue, res_low, res_upp = smprop.proportions_ztost(
        count, nobs, low, upp, prop_var=prop_var
    )
    assert_allclose(res_low, (z_low, stats.norm.sf(z_low)), rtol=1e-13)
    assert_allclose(res_upp, (z_upp, stats.norm.cdf(z_upp)), rtol=1e-13)
    pvalue_max = max(stats.norm.sf(z_low), stats.norm.cdf(z_upp))
    assert_allclose(pvalue, pvalue_max, rtol=1e-12)


@pytest.mark.parametrize("low, upp", [(-0.1, 0.18), (0.05, 0.3)])
def test_proportions_ztost_two_samples(low, upp):
    pvalue, res_low, res_upp = smprop.proportions_ztost(
        [20, 100], [100, 1000], low, upp
    )
    std = np.sqrt(0.2 * 0.8 / 100 + 0.1 * 0.9 / 1000)
    z_low, z_upp = (0.1 - low) / std, (0.1 - upp) / std
    assert_allclose(res_low, (z_low, stats.norm.sf(z_low)), rtol=1e-10)
    assert_allclose(res_upp, (z_upp, stats.norm.cdf(z_upp)), rtol=1e-10)
    assert_allclose(pvalue, max(res_low[1], res_upp[1]), rtol=1e-12)


@pytest.mark.parametrize("prop_var", ["limits", "null"])
def test_proportions_ztost_two_samples_prop_var(prop_var):
    # the margins are differences with two samples, but were used as
    # proportions
    with pytest.raises(ValueError, match="only available for one sample"):
        smprop.proportions_ztost([20, 100], [100, 1000], 0.05, 0.3, prop_var=prop_var)


def test_proportions_ztost_invalid_interval_raises():
    # an inverted equivalence interval previously returned p-value 1.0
    with pytest.raises(ValueError, match="equivalence interval must satisfy low < upp"):
        smprop.proportions_ztost(5, 100, 0.6, 0.3)


@pytest.mark.parametrize("prop_var", ["limit", "Sample", ""])
def test_proportions_ztost_invalid_prop_var(prop_var):
    # an unknown string raised an UnboundLocalError
    with pytest.raises(ValueError, match="prop_var must be 'sample', 'null'"):
        smprop.proportions_ztost(5, 20, 0.1, 0.4, prop_var=prop_var)


def test_samplesize_proportions_2indep_onetail_invalid_inputs_raises():
    # alpha=2 previously returned a sample size of 0.0, power=2 returned nan
    with pytest.raises(ValueError, match="alpha must be in the range"):
        smprop.samplesize_proportions_2indep_onetail(0.1, 0.5, alpha=2, power=0.8)
    with pytest.raises(ValueError, match="power must be in the range"):
        smprop.samplesize_proportions_2indep_onetail(0.1, 0.5, alpha=0.05, power=2)


def test_proportions_chisquare_allpairs_invalid_inputs_raises():
    # count > nobs previously produced a "significant" corrected p-value
    # instead of an error
    with pytest.raises(ValueError, match="count must not exceed nobs"):
        smprop.proportions_chisquare_allpairs(
            np.array([11, 3, 5]), np.array([10.0, 10.0, 10.0])
        )
    with pytest.raises(ValueError, match="count must be non-negative"):
        smprop.proportions_chisquare_allpairs(
            np.array([-1, 3, 5]), np.array([10.0, 10.0, 10.0])
        )
    with pytest.raises(ValueError, match="count must not exceed nobs"):
        smprop.proportions_chisquare_pairscontrol(
            np.array([11, 3, 5]), np.array([10.0, 10.0, 10.0])
        )


@pytest.mark.parametrize(
    "convert",
    [list, tuple, np.asarray, lambda x: pd.Series(x, index=["a", "b", "c"])],
    ids=["list", "tuple", "ndarray", "series"],
)
@pytest.mark.parametrize("scalar_nobs", [False, True])
def test_proportions_chisquare_pairs_array_like(convert, scalar_nobs):
    # count is array_like and nobs an int or array_like. A list, a tuple, a
    # Series with labels and an int nobs raised an error. The p-values are
    # those of the chi-square test of independence of the 2x2 table of each
    # pair, without continuity correction.
    count = np.array([20, 12, 15])
    nobs = 50 if scalar_nobs else [50, 40, 60]
    table = np.column_stack([count, np.broadcast_to(nobs, 3) - count])
    res = smprop.proportions_chisquare_allpairs(
        convert(count.tolist()), nobs if scalar_nobs else convert(nobs)
    )
    pairs = [(0, 1), (0, 2), (1, 2)]
    pvals = [
        stats.chi2_contingency(table[list(p)], correction=False)[1] for p in pairs
    ]
    assert_equal(res.all_pairs, pairs)
    assert_allclose(res.pvals_raw, pvals, rtol=1e-13)
    res = smprop.proportions_chisquare_pairscontrol(
        convert(count.tolist()), nobs if scalar_nobs else convert(nobs)
    )
    assert_equal(res.all_pairs, pairs[:2])
    assert_allclose(res.pvals_raw, pvals[:2], rtol=1e-13)


def test_proportion_effectsize_invalid_inputs_raises():
    # out-of-range proportions previously returned nan without any error
    with pytest.raises(ValueError, match="prop1 must be in the range"):
        smprop.proportion_effectsize(-0.1, 0.2)
    with pytest.raises(ValueError, match="prop2 must be in the range"):
        smprop.proportion_effectsize(0.2, 1.2)
    assert np.isfinite(smprop.proportion_effectsize(0.5, 0.4))
    with pytest.raises(ValueError, match='only "normal" is implemented'):
        smprop.proportion_effectsize(0.5, 0.4, method="arcsin")


def test_confint_proportions_2indep_invalid_inputs_raises():
    # negative counts and non-positive nobs previously returned (nan, nan)
    # or divided by zero instead of raising
    with pytest.raises(ValueError, match="count1 and count2 must be non-negative"):
        smprop.confint_proportions_2indep(-1, 10, 3, 10)
    with pytest.raises(ValueError, match="nobs1 and nobs2 must be positive"):
        smprop.confint_proportions_2indep(1, 0, 3, 10)


@pytest.mark.parametrize("compare", ["diff", "ratio", "odds-ratio"])
def test_confint_proportions_2indep_invalid_method_raises(compare):
    with pytest.raises(ValueError, match="method not recognized"):
        confint_proportions_2indep(7, 34, 1, 34, method="bogus", compare=compare)


def test_confint_proportions_2indep_invalid_compare_raises():
    with pytest.raises(ValueError, match="compare not recognized"):
        confint_proportions_2indep(7, 34, 1, 34, method="wald", compare="bogus")


@pytest.mark.parametrize("func", ["confint", "test"])
def test_proportions_2indep_logit_smoothed_not_vectorized(func):
    # the smoothing toward independence is only implemented for scalars
    count1, count2 = np.array([7, 6]), np.array([1, 2])
    kwds = {"compare": "odds-ratio", "method": "logit-smoothed"}
    with pytest.raises(ValueError, match="function is not vectorized"):
        if func == "confint":
            confint_proportions_2indep(count1, 34, count2, 34, **kwds)
        else:
            smprop.test_proportions_2indep(count1, 34, count2, 34, **kwds)


@pytest.mark.parametrize(
    "counts, expected",
    [
        ((12, 16, 3, 11), (0.0890486619714, 0.739426279773)),
        ((1, 20, 31, 36), (-0.912967201658, -0.591487082224)),
        ((3, 20, 9, 25), (-0.443226028419, 0.0568197462183)),
        ((3, 14, 11, 14), (-0.798498767391, -0.202009770047)),
    ],
)
def test_confint_2indep_score_diff_bracket(counts, expected):
    # The root finding bracket based on the Wald interval was too narrow (first
    # and third table) or left the parameter space (second table). The last
    # table is symmetric (p1 + p2 = 1), so that q == 0 exactly in the cubic
    # equation of the Miettinen-Nurminen restricted MLE for some values of the
    # difference.
    # expected: independent implementation in R (restricted score equation
    # solved by root finding, N / (N - 1) correction), the limits solve
    # z**2 = qchisq(0.95, 1)
    res = confint_proportions_2indep(*counts, method="score", compare="diff")
    assert_allclose(res, expected, rtol=1e-7)


# R 4.6.2, ratesci 1.1.1, bcf is the N / (N - 1) correction:
# > scoreci(x1, n1, x2, n2, contrast = "RD", skew = FALSE, bcf = bcf,
# +         precis = 12)$estimates[, c("lower", "upper")]
# PropCIs 0.3.0 diffscoreci (with the correction) agrees to 1e-7, for example
# > diffscoreci(0, 10, 0, 10, conf.level = 0.95)$conf.int
# [1] -0.287933945656  0.287933945656
_DIFF_SCORE_BOUNDARY = [
    # counts, limits with correction, limits without correction
    ((0, 10, 0, 10), (-0.287933941293, 0.287933941282),
     (-0.277532799885, 0.277532799863)),
    ((10, 10, 10, 10), (-0.287933941282, 0.287933941293),
     (-0.277532799863, 0.277532799885)),
    ((0, 15, 0, 25), (-0.136142484989, 0.208023577124),
     (-0.133192250982, 0.203883301036)),
    ((0, 10, 10, 10), (-1, -0.663641551895), (-1, -0.677749683894)),
    ((10, 10, 0, 10), (0.663641551895, 1), (0.677749683894, 1)),
    ((0, 15, 25, 25), (-1, -0.791976422876), (-1, -0.796116698964)),
]


@pytest.mark.parametrize("correction", [True, False])
@pytest.mark.parametrize("counts, ci_corr, ci_nocorr", _DIFF_SCORE_BOUNDARY)
def test_confint_2indep_score_diff_boundary(counts, ci_corr, ci_nocorr, correction):
    # Both counts 0, both equal to nobs, or an estimate of -1 or 1: the score
    # statistic is 0 / 0 at the estimate, and the root finding raised "The
    # function value at x=0.0 is NaN; solver cannot continue". If the estimate
    # is -1 or 1, it is also a limit.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        ci = confint_proportions_2indep(
            *counts, method="score", compare="diff", correction=correction
        )
    # ratesci solves to about 1e-10
    assert_allclose(ci, ci_corr if correction else ci_nocorr, rtol=1e-9)


@pytest.mark.parametrize("correction", [True, False])
@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("nobs1, nobs2", [(10, 10), (15, 25), (1, 3)])
def test_confint_2indep_score_diff_all_zero_closed_form(
    nobs1, nobs2, full, correction
):
    # If both counts are 0, the restricted MLE for diff > 0 is p2 = 0 and
    # p1 = diff, and the squared score statistic is
    # nobs1 * diff / ((1 - diff) * c), with c = N / (N - 1) if correction is
    # True, else 1. It is crit**2 at diff = c crit**2 / (nobs1 + c crit**2),
    # and likewise for diff < 0 with nobs2. If both counts are equal to nobs,
    # the roles of the samples are swapped.
    c_z2 = stats.norm.isf(0.025) ** 2
    if correction:
        c_z2 *= (nobs1 + nobs2) / (nobs1 + nobs2 - 1)
    if full:
        counts = (nobs1, nobs1, nobs2, nobs2)
        expected = (-c_z2 / (nobs1 + c_z2), c_z2 / (nobs2 + c_z2))
    else:
        counts = (0, nobs1, 0, nobs2)
        expected = (-c_z2 / (nobs2 + c_z2), c_z2 / (nobs1 + c_z2))
    ci = confint_proportions_2indep(
        *counts, method="score", compare="diff", correction=correction
    )
    assert_allclose(ci, expected, rtol=1e-10)


@pytest.mark.parametrize(
    "count1, nobs1, count0, nobs0, delta, prop0, stat",
    [
        (5, 20, 0, 20, 0.2, 1e-13, 0.551985054145214),
        (0, 20, 5, 20, -0.2, 0.2000000000001, -0.551985054145214),
        (20, 20, 3, 20, -0.5, 0.776720061523383, 9.75357596716112),
        (7, 20, 20, 20, 0.05, 0.637268440065536, -4.62812543241672),
        (0, 15, 0, 25, 0.2, 1e-13, -1.91213231759658),
        (1, 30, 0, 12, -0.05, 0.0734479980138942, 1.02643721090643),
    ],
)
def test_score_2indep_diff_boundary_tables(
    count1, nobs1, count0, nobs0, delta, prop0, stat
):
    # tables with a zero or a full cell
    # expected: independent implementation in R (restricted score equation
    # solved by root finding or bounded optimization, N / (N - 1) correction)
    res = score_test_proportions_2indep(
        count1, nobs1, count0, nobs0, value=delta, compare="diff", correction=True
    )
    assert_allclose(res.prop2_null, prop0, atol=1e-8)
    assert_allclose(res.statistic, stat, rtol=1e-8)


def test_score_2indep_diff_symmetric_table():
    # p1 + p2 = 1: q == 0 exactly in the cubic equation for these values of the
    # difference, np.sign(q) = 0 returned nan
    for value in [-0.86, -0.88, -0.8704853539268427]:
        res = score_test_proportions_2indep(
            3, 14, 11, 14, value=value, compare="diff", correction=True
        )
        assert np.isfinite(res.statistic)
        assert np.isfinite(res.pvalue)


# Reference values for confint_proportions_paired computed in R 4.5.1 with
# ratesci 1.1.0 (Newcombe method 10: MOVER on Wilson limits with the phi
# correction) and PropCIs 0.3.0 (Wald). PropCIs defines the difference as
# p2 - p1, so its limits are negated and swapped below.
#
#   library(ratesci); library(PropCIs)
#   t <- c(n11, n12, n21, n22); n <- sum(t)
#   diffpropci.Wald.mp(t[2], t[3], n, conf.level = level)$conf.int
#   moverpairci(t, level = level, contrast = "RD", type = "wilson",
#               corc = TRUE, cc = FALSE, precis = 12)$estimates[, c("lower", "upper")]
#
# Tables cover a positive and a negative phi, no discordant pairs, no
# concordant pairs, a zero marginal (phi set to 0), a single zero discordant
# cell, phi exactly 0, a large table, and degenerate single-cell tables.
_PAIRED_TABLES = [
    (10, 5, 2, 20),
    (3, 12, 7, 3),
    (10, 0, 0, 20),
    (0, 5, 3, 0),
    (0, 0, 4, 6),
    (5, 3, 0, 2),
    (1, 1, 1, 1),
    (100, 20, 30, 850),
    (2, 0, 0, 0),
    (0, 3, 0, 0),
]

_PAIRED_WALD = {
    0.05: [
        (-0.0566130752, 0.2187752374),
        (-0.1326169178, 0.5326169178),
        (0.0, 0.0),
        (-0.4209478039, 0.9209478039),
        (-0.7036363149, -0.0963636851),
        (0.0159742349, 0.5840257651),
        (-0.6929519122, 0.6929519122),
        (-0.0238451723, 0.0038451723),
        (0.0, 0.0),
        (1.0, 1.0),
    ],
    0.01: [
        (-0.0998797149, 0.2620418770),
        (-0.2371327283, 0.6371327283),
        (0.0, 0.0),
        (-0.6317748836, 1.1317748836),
        (-0.7990457598, -0.0009542402),
        (-0.0732731287, 0.6732731287),
        (-0.9106931839, 0.9106931839),
        (-0.0281956407, 0.0081956407),
        (0.0, 0.0),
        (1.0, 1.0),
    ],
}

_PAIRED_NEWCOMB = {
    0.05: [
        (-0.0643926051, 0.2211160179),
        (-0.1336023844, 0.4874632352),
        (-0.0722182713, 0.0722182713),
        (-0.3885152108, 0.7263114284),
        (-0.6873262303, -0.0383858209),
        (-0.0529530013, 0.5665478379),
        (-0.4949196078, 0.4949196078),
        (-0.0243592378, 0.0041365528),
        (-0.6576197725, 0.6576197725),
        (0.2059232825, 1.0),
    ],
    0.01: [
        (-0.1066889470, 0.2599315957),
        (-0.2266187694, 0.5539649645),
        (-0.0983942957, 0.0983942957),
        (-0.5250595443, 0.7983788652),
        (-0.7518402591, 0.0828109031),
        (-0.1427568201, 0.6162757033),
        (-0.5585157773, 0.5585157773),
        (-0.0291585105, 0.0087824399),
        (-0.7683817083, 0.7683817083),
        (0.0261275085, 1.0),
    ],
}


@pytest.mark.parametrize("alpha", [0.05, 0.01])
@pytest.mark.parametrize("idx", range(len(_PAIRED_TABLES)))
@pytest.mark.parametrize("method", ["wald", "newcomb"])
def test_confint_proportions_paired(method, idx, alpha):
    n11, n12, n21, n22 = _PAIRED_TABLES[idx]
    table = [[n11, n12], [n21, n22]]
    expected = {"wald": _PAIRED_WALD, "newcomb": _PAIRED_NEWCOMB}[method][alpha][idx]
    low, upp = smprop.confint_proportions_paired(table, method=method, alpha=alpha)
    assert_allclose((low, upp), expected, atol=1e-9)
    assert isinstance(low, float)
    assert isinstance(upp, float)


@pytest.mark.parametrize("method", ["newcomb", "newcombe", "Newcombe"])
def test_confint_proportions_paired_default_method(method):
    table = np.array([[10, 5], [2, 20]])
    assert_allclose(
        smprop.confint_proportions_paired(table),
        smprop.confint_proportions_paired(table, method=method),
    )


@pytest.mark.parametrize("convert", [list, np.asarray, pd.DataFrame])
def test_confint_proportions_paired_array_like(convert):
    # the docstring example, verified against R (ratesci::moverpairci)
    table = convert([[10, 5], [2, 20]])
    assert_allclose(
        smprop.confint_proportions_paired(table),
        (-0.0643926050711, 0.2211160178958),
        rtol=1e-11,
    )


@pytest.mark.parametrize(
    "table, match",
    [
        ([1, 2, 3, 4], "table must have"),
        (np.ones((2, 2, 1)), "table must have"),
        (5, "table must have"),
        ([[1, 2, 3], [4, 5, 6], [7, 8, 9]], "required to have shape"),
        ([[1, 2, 3], [4, 5, 6]], "required to have shape"),
    ],
    ids=["1d", "2x2x1", "scalar", "3x3", "2x3"],
)
def test_confint_proportions_paired_rejects_non_2x2(table, match):
    with pytest.raises(ValueError, match=match):
        smprop.confint_proportions_paired(table)


def test_confint_proportions_paired_invalid_inputs_raises():
    with pytest.raises(ValueError, match="non-negative"):
        smprop.confint_proportions_paired([[1, -2], [3, 4]])
    with pytest.raises(ValueError, match="at least one observation"):
        smprop.confint_proportions_paired([[0, 0], [0, 0]])
    with pytest.raises(ValueError, match="method must be one of"):
        smprop.confint_proportions_paired([[1, 2], [3, 4]], method="score")
    with pytest.raises(TypeError, match="method must be a string"):
        smprop.confint_proportions_paired([[1, 2], [3, 4]], method=10)


@pytest.mark.parametrize("method", ["newcomb", "wald"])
@pytest.mark.parametrize("alpha", [0, 1, -0.1, 2, np.nan, np.inf])
def test_confint_proportions_paired_invalid_alpha(method, alpha):
    # these returned nan, inf or an interval of zero width
    with pytest.raises(ValueError, match="alpha must be in the range"):
        smprop.confint_proportions_paired(
            [[10, 5], [2, 20]], method=method, alpha=alpha
        )


@pytest.mark.parametrize("alpha", [[0.05, 0.1], np.array([0.05, 0.1]), None, "a"])
def test_confint_proportions_paired_alpha_type(alpha):
    with pytest.raises(TypeError, match="alpha"):
        smprop.confint_proportions_paired([[10, 5], [2, 20]], alpha=alpha)


def test_confint_proportions_paired_alpha_bool():
    # True is not a level, whether float_like rejects the type or the value
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        with pytest.raises((TypeError, ValueError), match="alpha"):
            smprop.confint_proportions_paired([[10, 5], [2, 20]], alpha=True)


@pytest.mark.parametrize("method", ["newcomb", "wald"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_confint_proportions_paired_nonfinite_table(method, bad):
    with pytest.raises(ValueError, match="must be finite"):
        smprop.confint_proportions_paired([[10, bad], [2, 20]], method=method)


def test_proportions_ztest_invalid_prop_var_raises():
    # a prop_var outside (0, 1) previously returned (nan, nan) silently
    with pytest.raises(ValueError, match="prop_var must be in the range"):
        smprop.proportions_ztest(3, 10, value=0.3, prop_var=-0.5)
    with pytest.raises(ValueError, match="prop_var must be in the range"):
        smprop.proportions_ztest(3, 10, value=0.3, prop_var=1.5)
    stat, pval = smprop.proportions_ztest(3, 10, value=0.3, prop_var=0.5)
    assert np.isfinite([stat, pval]).all()


def test_confint_proportions_2indep_invalid_alpha_raises():
    # alpha outside (0, 1) previously returned (nan, nan) silently
    with pytest.raises(ValueError, match="alpha must be in the range"):
        smprop.confint_proportions_2indep(3, 10, 5, 10, alpha=2)
    with pytest.raises(ValueError, match="alpha must be in the range"):
        smprop.confint_proportions_2indep(3, 10, 5, 10, alpha=0)
    lo, hi = smprop.confint_proportions_2indep(3, 10, 5, 10)
    assert np.isfinite([lo, hi]).all()


def test_power_proportions_2indep_invalid_bounds_raises():
    # out-of-range probabilities used to propagate into negative variances
    # and a silent NaN power
    with pytest.raises(ValueError, match="prop2 must be in the range"):
        power_proportions_2indep(0.1, 1.5, nobs1=100)
    with pytest.raises(ValueError, match="prop2 must be in the range"):
        power_proportions_2indep(0.1, -0.2, nobs1=100)
    with pytest.raises(ValueError, match="diff must keep prop1"):
        power_proportions_2indep(0.7, 0.8, nobs1=100)
    with pytest.raises(ValueError, match="diff must keep prop1"):
        power_proportions_2indep(-2.0, 0.5, nobs1=100)

    # boundary values stay valid
    res = power_proportions_2indep(0.5, 0.5, nobs1=100)
    assert np.isfinite(res.power)


def test_samplesize_proportions_2indep_invalid_bounds_raises():
    # diff pushing prop1 outside [0, 1], or prop2 outside [0, 1], used to
    # propagate into negative variances and a silent NaN sample size
    with pytest.raises(ValueError, match="prop2 must be in the range"):
        samplesize_proportions_2indep_onetail(0.1, 1.5, 0.8)
    with pytest.raises(ValueError, match="prop2 must be in the range"):
        samplesize_proportions_2indep_onetail(0.1, -0.2, 0.8)
    with pytest.raises(ValueError, match="diff must keep prop1"):
        samplesize_proportions_2indep_onetail(0.5, 0.8, 0.8)
    with pytest.raises(ValueError, match="diff must keep prop1"):
        samplesize_proportions_2indep_onetail(-0.5, 0.2, 0.8)

    # boundary values remain valid (prop1 = prop2 + diff exactly at 0 or 1)
    n = samplesize_proportions_2indep_onetail(0.5, 0.5, 0.8)
    assert np.isfinite(n)
    n = samplesize_proportions_2indep_onetail(-0.5, 0.5, 0.8)
    assert np.isfinite(n)


def test_binom_tost_helpers_invalid_inputs_raises():
    # inverted intervals previously returned a reversed rejection region
    # (69, 22) or a negative power (-0.9999) silently
    with pytest.raises(ValueError, match="equivalence interval must satisfy low < upp"):
        smprop.binom_tost_reject_interval(0.6, 0.3, 100)
    with pytest.raises(ValueError, match="alpha must be in the range"):
        smprop.binom_tost_reject_interval(0.1, 0.3, 100, alpha=2)
    with pytest.raises(ValueError, match="equivalence interval must satisfy low < upp"):
        smprop.power_binom_tost(0.6, 0.3, 100, p_alt=0.5)
    with pytest.raises(ValueError, match="alpha must be in the range"):
        smprop.power_binom_tost(0.1, 0.3, 100, p_alt=0.5, alpha=2)
    with pytest.raises(ValueError, match="p_alt must be in the range"):
        smprop.power_binom_tost(0.1, 0.3, 100, p_alt=1.5)
    power = smprop.power_binom_tost(0.1, 0.3, 100, p_alt=0.5)
    assert np.isfinite(power)


@pytest.mark.parametrize(
    "func, args",
    [
        (smprop.binom_tost_reject_interval, (0.4, 0.6)),
        (smprop.power_binom_tost, (0.4, 0.6)),
        (smprop.power_ztost_prop, (0.4, 0.6)),
    ],
    ids=["binom_tost_reject_interval", "power_binom_tost", "power_ztost_prop"],
)
def test_binom_tost_helpers_nobs_raises(func, args):
    # nobs <= 0 gave a "power" of -1 or nan without an error
    is_ztost = func is smprop.power_ztost_prop
    kwds = {"p_alt": 0.5, "continuity": 1} if is_ztost else {}
    bad = [-5, np.nan, [100, -5]]
    if func is not smprop.binom_tost_reject_interval:
        # the power without data used to be -1 or an error
        bad.append(0)
    for nobs in bad:
        with pytest.raises(ValueError, match="nobs must be positive"):
            func(*args, nobs, **kwds)
    # arrays of nobs keep working
    res = func(*args, np.array([100, 200]), **kwds)
    assert np.shape(res[0] if isinstance(res, tuple) else res)[0] == 2


@pytest.mark.parametrize(
    "kwds, match",
    [
        # alpha outside of (0, 1) returned inf or nan
        ({"alpha": 2}, "alpha must be in the range"),
        ({"alpha": 0}, "alpha must be in the range"),
        ({"alpha": 1}, "alpha must be in the range"),
        ({"alpha": -0.1}, "alpha must be in the range"),
        ({"alpha": np.nan}, "alpha must be in the range"),
        ({"alpha": np.array([0.05, 1.5])}, "alpha must be in the range"),
        ({"alpha": np.array([0.05, np.nan])}, "alpha must be in the range"),
        ({"alpha": pd.Series([0.05, 0.0])}, "alpha must be in the range"),
        ({"alpha": [0.05, 2]}, "alpha must be in the range"),
        # a negative half_length returned a positive sample size
        ({"half_length": -0.1}, "half_length must be positive"),
        ({"half_length": 0}, "half_length must be positive"),
        ({"half_length": np.nan}, "half_length must be positive"),
        ({"half_length": np.array([0.1, -0.1])}, "half_length must be positive"),
        ({"half_length": np.array([0.1, np.nan])}, "half_length must be positive"),
        ({"half_length": pd.Series([0.1, 0.0])}, "half_length must be positive"),
        ({"half_length": [0.1, 0]}, "half_length must be positive"),
        # proportions outside of [0, 1] returned a negative sample size
        ({"proportion": 1.5}, "proportion must be in the range"),
        ({"proportion": -0.1}, "proportion must be in the range"),
        ({"proportion": np.nan}, "proportion must be in the range"),
        ({"proportion": np.array([0.5, 1.5])}, "proportion must be in the range"),
        ({"proportion": np.array([-0.1, 0.5])}, "proportion must be in the range"),
        ({"proportion": pd.Series([0.5, 1.2])}, "proportion must be in the range"),
        ({"proportion": [0.5, -0.1]}, "proportion must be in the range"),
    ],
)
def test_samplesize_confint_proportion_invalid_raises(kwds, match):
    args = {"proportion": 0.5, "half_length": 0.1, "alpha": 0.05}
    args.update(kwds)
    with pytest.raises(ValueError, match=match):
        smprop.samplesize_confint_proportion(**args)


@pytest.mark.parametrize("arg", ["proportion", "half_length", "alpha"])
def test_samplesize_confint_proportion_none_raises(arg):
    args = {"proportion": 0.5, "half_length": 0.1, "alpha": 0.05, arg: None}
    with pytest.raises(TypeError, match=f"{arg} must be array_like"):
        smprop.samplesize_confint_proportion(**args)


def test_samplesize_confint_proportion_method_raises():
    with pytest.raises(NotImplementedError, match="only"):
        smprop.samplesize_confint_proportion(0.5, 0.1, method="wilson")


def test_samplesize_confint_proportion_closed_form():
    n = smprop.samplesize_confint_proportion(0.5, 0.1)
    assert isinstance(n, float)
    assert_allclose(n, 96.03647051735317, rtol=1e-13)

    # n = q * (1 - q) / (half_length / z) ** 2 with z the 1 - alpha / 2 quantile
    for q, h, alpha in [(0.5, 0.1, 0.05), (0.2, 0.05, 0.1), (0.9, 0.03, 0.01)]:
        expected = q * (1 - q) / (h / stats.norm.isf(alpha / 2)) ** 2
        n = smprop.samplesize_confint_proportion(q, h, alpha=alpha)
        assert_allclose(n, expected, rtol=1e-13)


def test_samplesize_confint_proportion_r():
    # Reference values from R 4.6.1, qnorm based formula of the normal
    # approximation interval, element wise for the four parameter sets:
    # p <- c(0.5, 0.2, 0.9, 0.35); h <- c(0.1, 0.05, 0.03, 0.02)
    # a <- c(0.05, 0.1, 0.01, 0.2)
    # print(p * (1 - p) / (h / qnorm(1 - a / 2))^2, digits = 17)
    p = [0.5, 0.2, 0.9, 0.35]
    h = [0.1, 0.05, 0.03, 0.02]
    a = [0.05, 0.1, 0.01, 0.2]
    expected = [
        96.036470517353081,
        173.154781062106338,
        663.489660102120979,
        934.100448616458380,
    ]
    res = smprop.samplesize_confint_proportion(np.array(p), np.array(h), np.array(a))
    assert_allclose(res, expected, rtol=1e-13)
    for pi, hi, ai, ei in zip(p, h, a, expected, strict=True):
        res = smprop.samplesize_confint_proportion(pi, hi, alpha=ai)
        assert_allclose(res, ei, rtol=1e-13)


@pytest.mark.parametrize("proportion", [0, 1, 0.0, 1.0])
def test_samplesize_confint_proportion_endpoints(proportion):
    # the end points of the proportion are valid and need no observations
    assert smprop.samplesize_confint_proportion(proportion, 0.1) == 0
    res = smprop.samplesize_confint_proportion(np.array([proportion, 0.5]), 0.1)
    assert_allclose(res, [0, 96.03647051735317], rtol=1e-13)


@pytest.mark.parametrize("arg", ["proportion", "half_length", "alpha"])
@pytest.mark.parametrize("kind", ["ndarray", "list", "tuple", "series"])
def test_samplesize_confint_proportion_vectorized(arg, kind):
    # arrays, lists and Series give the same as the scalar calls
    values = {
        "proportion": [0.2, 0.5, 0.0, 1.0],
        "half_length": [0.05, 0.1, 0.2, 0.3],
        "alpha": [0.01, 0.05, 0.1, 0.5],
    }[arg]
    container = {
        "ndarray": np.array,
        "list": list,
        "tuple": tuple,
        "series": lambda x: pd.Series(x, index=list("abcd")),
    }[kind]
    args = {"proportion": 0.4, "half_length": 0.1, "alpha": 0.05}
    expected = np.array(
        [smprop.samplesize_confint_proportion(**{**args, arg: v}) for v in values]
    )

    res = smprop.samplesize_confint_proportion(**{**args, arg: container(values)})
    assert_allclose(np.asarray(res), expected, rtol=1e-13)
    assert np.shape(res) == (4,)
    # the result type is the same as before the input validation was added
    if kind == "series" and arg != "alpha":
        assert isinstance(res, pd.Series)
        assert list(res.index) == list("abcd")
    else:
        assert isinstance(res, np.ndarray)


def test_samplesize_confint_proportion_broadcast():
    q = np.array([0.2, 0.5])
    h = np.array([0.05, 0.1, 0.2])
    res = smprop.samplesize_confint_proportion(q[:, None], h)
    assert res.shape == (2, 3)
    for i, qi in enumerate(q):
        for j, hj in enumerate(h):
            expected = smprop.samplesize_confint_proportion(qi, hj)
            assert_allclose(res[i, j], expected, rtol=1e-13)


@pytest.mark.parametrize(
    "counts, ratio, odds_ratio",
    [
        ((10, 10, 0, 10), np.inf, np.inf),
        ((10, 10, 7, 10), 10 / 7, np.inf),
        ((0, 10, 0, 10), np.nan, np.nan),
        ((10, 10, 10, 10), 1.0, np.nan),
    ],
)
def test_proportions_2indep_estimates_no_runtime_warning(counts, ratio, odds_ratio):
    # The ratio and odds ratio estimates are inf or nan if a count is 0 or
    # equal to nobs. They are computed for every compare and method, and
    # warned "divide by zero" or "invalid value".
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        res = smprop.test_proportions_2indep(*counts)
    assert_allclose(res.ratio, ratio, rtol=1e-12)
    assert_allclose(res.odds_ratio, odds_ratio, rtol=1e-12)


def test_confint_2indep_ratio_score_count2_zero_no_runtime_warning():
    # If count2 is 0, Koopman's closed form has a root at 0, which gives the
    # upper limit inf and warned "divide by zero"
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        low, upp = smprop.confint_proportions_2indep(
            3, 6, 0, 9, compare="ratio", method="score"
        )
    assert upp == np.inf
    # The value before the change; the p-value of the score test is alpha there
    assert_allclose(low, 1.3390549695047, rtol=1e-10)
    pvalue = smprop.score_test_proportions_2indep(
        3, 6, 0, 9, value=low, compare="ratio", return_results=False
    )[1]
    assert_allclose(pvalue, 0.05, rtol=1e-6)


# Labelled inputs. The functions whose pandas inputs were aligned by pandas,
# partly or with nan, or raised, match them by label whatever the option
# future.match_labels says (fixed sites); the others pair them by position with
# a LabelMatchingWarning where matching by label changes the result, and match
# them by label with the option on (warning sites). The expected values are
# those of the inputs put in order by hand.
OPTION = "future.match_labels"
LAB = ["d", "b", "a", "c"]
OTHER = ["w", "x", "y", "z"]
PERMS = {2: [1, 0], 4: [2, 0, 3, 1]}
COUNT = [3.0, 4.0, 5.0, 6.0]
NOBS = [20.0, 25.0, 30.0, 40.0]
COUNT2 = [7.0, 2.0, 9.0, 4.0]
NOBS2 = [30.0, 15.0, 35.0, 22.0]
PROP1 = [0.3, 0.6, 0.45, 0.2]
PROP2 = [0.5, 0.2, 0.4, 0.35]
ALPHA = [0.05, 0.1, 0.01, 0.2]
LOW = [0.1, 0.15, 0.2, 0.05]
UPP = [0.4, 0.5, 0.45, 0.35]
TWO_SAMPLES = {"count1": COUNT, "nobs1": NOBS, "count2": COUNT2, "nobs2": NOBS2}


def _partial(func, **kwargs):
    def call(**args):
        return func(**args, **kwargs)

    return call


FIXED_SITES = {
    "proportion_effectsize": (
        smprop.proportion_effectsize,
        {"prop1": PROP1, "prop2": PROP2},
    ),
    "std_prop": (smprop.std_prop, {"prop": PROP1, "nobs": NOBS}),
    "samplesize_confint_proportion": (
        smprop.samplesize_confint_proportion,
        {"proportion": PROP1, "half_length": [0.05, 0.1, 0.02, 0.08], "alpha": ALPHA},
    ),
    "binom_test": (
        smprop.binom_test,
        {"count": COUNT, "nobs": NOBS, "prop": PROP2},
    ),
    "binom_test larger": (
        _partial(smprop.binom_test, alternative="larger"),
        {"count": COUNT, "nobs": NOBS, "prop": PROP2},
    ),
    "binom_tost": (
        smprop.binom_tost,
        {"count": COUNT, "nobs": NOBS, "low": LOW, "upp": UPP},
    ),
    "binom_tost_reject_interval": (
        smprop.binom_tost_reject_interval,
        {"low": LOW, "upp": UPP, "nobs": NOBS, "alpha": ALPHA},
    ),
    "power_binom_tost": (
        smprop.power_binom_tost,
        {"low": LOW, "upp": UPP, "nobs": NOBS, "p_alt": [0.25, 0.3, 0.35, 0.2]},
    ),
    "power_ztost_prop": (
        _partial(smprop.power_ztost_prop, continuity=1, nested_limits=False),
        {
            "low": LOW,
            "upp": UPP,
            "nobs": [200.0, 250.0, 300.0, 400.0],
            "p_alt": [0.25, 0.3, 0.35, 0.2],
        },
    ),
    "confint_proportions_2indep": (smprop.confint_proportions_2indep, TWO_SAMPLES),
    "confint_proportions_2indep wald": (
        _partial(smprop.confint_proportions_2indep, method="wald"),
        TWO_SAMPLES,
    ),
    "score_test_proportions_2indep": (
        smprop.score_test_proportions_2indep,
        TWO_SAMPLES,
    ),
    "power_proportions_2indep": (
        smprop.power_proportions_2indep,
        {
            "diff": [0.1, 0.2, 0.05, 0.15],
            "prop2": PROP2,
            "nobs1": NOBS,
            "ratio": [1.0, 2.0, 0.5, 1.5],
            "alpha": ALPHA,
        },
    ),
    "samplesize_proportions_2indep_onetail": (
        smprop.samplesize_proportions_2indep_onetail,
        {
            "diff": [0.1, 0.2, 0.05, 0.15],
            "prop2": PROP2,
            "power": [0.8, 0.9, 0.7, 0.6],
            "ratio": [1.0, 2.0, 0.5, 1.5],
            "alpha": ALPHA,
        },
    ),
}
WARNING_SITES = {
    "proportion_confint": (smprop.proportion_confint, {"count": COUNT, "nobs": NOBS}),
    "binom_test_reject_interval": (
        smprop.binom_test_reject_interval,
        {"value": PROP2, "nobs": NOBS, "alpha": ALPHA},
    ),
    "proportions_ztest": (
        smprop.proportions_ztest,
        {"count": [5.0, 12.0], "nobs": [83.0, 99.0]},
    ),
    "proportions_ztost": (
        _partial(smprop.proportions_ztost, low=-0.1, upp=0.1),
        {"count": [5.0, 12.0], "nobs": [83.0, 99.0]},
    ),
    "proportions_chisquare": (
        smprop.proportions_chisquare,
        {"count": COUNT, "nobs": NOBS, "value": [0.2, 0.25, 0.15, 0.3]},
    ),
    "proportions_chisquare_allpairs": (
        lambda **kw: smprop.proportions_chisquare_allpairs(**kw).pvals_raw,
        {"count": COUNT, "nobs": NOBS},
    ),
    "proportions_chisquare_pairscontrol": (
        lambda **kw: smprop.proportions_chisquare_pairscontrol(**kw).pvals_raw,
        {"count": COUNT, "nobs": NOBS},
    ),
    "test_proportions_2indep": (smprop.test_proportions_2indep, TWO_SAMPLES),
    "tost_proportions_2indep": (
        _partial(smprop.tost_proportions_2indep, low=-0.1, upp=0.1),
        TWO_SAMPLES,
    ),
}


def _series(values, index=None):
    values = np.asarray(values, dtype=float)
    index = LAB[: len(values)] if index is None else index
    return pd.Series(values, index=index)


def _labelled(values, index=None):
    return {name: _series(v, index) for name, v in values.items()}


def _arrays(values):
    return {name: np.asarray(v, dtype=float) for name, v in values.items()}


def _range(values):
    return _labelled(values, pd.RangeIndex(len(next(iter(values.values())))))


def _fields(result):
    return [getattr(result, f.name) for f in dataclasses.fields(result)]


def _assert_same(result, expected):
    # the same types, labels and values
    assert type(result) is type(expected)
    if isinstance(expected, tuple):
        assert len(result) == len(expected)
        for res, exp in zip(result, expected, strict=True):
            _assert_same(res, exp)
    elif dataclasses.is_dataclass(expected):
        for res, exp in zip(_fields(result), _fields(expected), strict=True):
            _assert_same(res, exp)
    elif isinstance(expected, pd.Series):
        pd.testing.assert_series_equal(result, expected, rtol=1e-12)
    elif isinstance(expected, (str, type(None))):
        assert result == expected
    else:
        assert_allclose(result, expected, rtol=1e-12)


def _assert_values(result, expected):
    # the same values, whatever the types and labels
    if isinstance(expected, tuple):
        for res, exp in zip(result, expected, strict=True):
            _assert_values(res, exp)
    elif dataclasses.is_dataclass(expected):
        for res, exp in zip(_fields(result), _fields(expected), strict=True):
            _assert_values(res, exp)
    elif not isinstance(expected, (str, type(None))):
        assert_allclose(np.asarray(result), np.asarray(expected), rtol=1e-12)


def _take(result, order):
    # the elementwise parts of a result in another order
    if isinstance(result, tuple) and hasattr(result, "_fields"):
        return type(result)(*(_take(x, order) for x in result))
    if isinstance(result, tuple):
        return tuple(_take(x, order) for x in result)
    if dataclasses.is_dataclass(result):
        values = {
            f.name: _take(getattr(result, f.name), order)
            for f in dataclasses.fields(result)
        }
        return dataclasses.replace(result, **values)
    if isinstance(result, pd.Series) and len(result) == len(order):
        return result.iloc[order]
    if isinstance(result, np.ndarray) and result.ndim and len(result) == len(order):
        return result[order]
    return result


def _site_name(site):
    return site.split(" ")[0]


FIXED_ARGUMENTS = [(s, k) for s in FIXED_SITES for k in FIXED_SITES[s][1]]


def _binomtest_accepts_arrays():
    try:
        stats.binomtest(np.array([3, 4]), n=10)
    except (TypeError, ValueError):
        return False
    return True


# the two-sided binom_test passes arrays to scipy.stats.binomtest, which
# accepts them only in recent versions of SciPy
BINOMTEST_ACCEPTS_ARRAYS = _binomtest_accepts_arrays()


def _fixed_site(site):
    if site == "binom_test" and not BINOMTEST_ACCEPTS_ARRAYS:
        pytest.skip("scipy.stats.binomtest does not accept arrays")
    return FIXED_SITES[site]


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("site, name", FIXED_ARGUMENTS)
def test_labels_fixed_reordered(site, name, option):
    func, values = _fixed_site(site)
    reordered = _labelled(values)
    reordered[name] = reordered[name].iloc[::-1]
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        expected = func(**_labelled(values))
        result = func(**reordered)
    _assert_values(expected, func(**_arrays(values)))
    # The inputs were aligned by label with nan or with sorted labels, partly
    # by position, or raised. The result has the order of the first input.
    if name == next(iter(values)):
        expected = _take(expected, [3, 2, 1, 0])
    _assert_same(result, expected)


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("site", list(FIXED_SITES))
def test_labels_fixed_different(site, option):
    func, values = _fixed_site(site)
    first, name = list(values)[:2]
    inputs = _labelled(values)
    inputs[name] = _series(values[name], OTHER)
    msg = f"{_site_name(site)}: {name}.index and {first}.index have different"
    with option_context(OPTION, option), pytest.raises(ValueError, match=msg):
        func(**inputs)


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("site", list(FIXED_SITES))
def test_labels_fixed_default_index(site, option):
    # A default index is paired by position and has the labels of the others
    func, values = _fixed_site(site)
    name = list(values)[1]
    inputs = _labelled(values)
    inputs[name] = _series(values[name], pd.RangeIndex(4))
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        expected = func(**_labelled(values))
        result = func(**inputs)
    _assert_same(result, expected)


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("site", list(FIXED_SITES))
def test_labels_fixed_shuffled_default_index(site, option):
    # 0, ..., n - 1 in another order next to a default index are the same
    # labels; the result has the order of the input that is not a default
    # index
    func, values = _fixed_site(site)
    name = list(values)[1]
    inputs = _range(values)
    inputs[name] = inputs[name].iloc[PERMS[4]]
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        expected = func(**_range(values))
        result = func(**inputs)
    _assert_same(result, _take(expected, PERMS[4]))


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("site", list(FIXED_SITES))
def test_labels_fixed_single_value(site, option):
    # A single labelled value broadcasts like a scalar, whatever its label
    func, values = _fixed_site(site)
    name = list(values)[1]
    inputs = _labelled(values)
    scalar = dict(inputs, **{name: values[name][0]})
    inputs[name] = _series(values[name][:1], ["q"])
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        expected = func(**scalar)
        result = func(**inputs)
    _assert_same(result, expected)


@pytest.mark.parametrize("site", list(FIXED_SITES))
def test_labels_fixed_unchanged(site):
    # Arrays and identical labels are paired by position as before, without a
    # warning, and with the option on they have the same values
    func, values = _fixed_site(site)
    with warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        arrays = func(**_arrays(values))
        labelled = func(**_labelled(values))
        with option_context(OPTION, True):
            arrays_on = func(**_arrays(values))
            labelled_on = func(**_labelled(values))
    _assert_same(arrays_on, arrays)
    _assert_values(labelled, arrays)
    _assert_values(labelled_on, arrays)


@pytest.mark.parametrize("option", [False, True])
def test_labels_fixed_output_type(option):
    # The type of the result changes only with the option on
    count = pd.Series([3.0, 8.0], index=["a", "b"])
    nobs = pd.Series([10.0, 20.0], index=["b", "a"])
    with option_context(OPTION, option):
        res = smprop.binom_test(count, nobs, alternative="larger")
    expected = stats.binom.sf([2.0, 7.0], [20.0, 10.0], 0.5)
    if option:
        _assert_same(res, pd.Series(expected, index=["a", "b"]))
    else:
        _assert_same(res, expected)


def test_labels_fixed_values():
    # binom_test raised, confint_proportions_2indep was half aligned
    count = pd.Series([3.0, 8.0], index=["a", "b"])
    nobs = pd.Series([20.0, 10.0], index=["b", "a"])
    if BINOMTEST_ACCEPTS_ARRAYS:
        res = smprop.binom_test(count, nobs)
        expected = [stats.binomtest(3, 10).pvalue, stats.binomtest(8, 20).pvalue]
        assert_allclose(res, expected, rtol=1e-13)

    low, upp = smprop.confint_proportions_2indep(
        pd.Series([10.0, 30.0], index=["a", "b"]),
        pd.Series([50.0, 60.0], index=["a", "b"]),
        pd.Series([15.0, 20.0], index=["b", "a"]),
        pd.Series([55.0, 50.0], index=["a", "b"]),
    )
    expected = smprop.confint_proportions_2indep(
        *(np.array(x) for x in ([10.0, 30.0], [50.0, 60.0], [20.0, 15.0], [55.0, 50.0]))
    )
    pd.testing.assert_series_equal(low, pd.Series(expected[0], index=["a", "b"]))
    pd.testing.assert_series_equal(upp, pd.Series(expected[1], index=["a", "b"]))
    assert_allclose(low, [-0.3222, 0.0157], atol=5e-5)

    # different labels gave nan or a misleading error
    msg = "prop2.index and diff.index have different labels"
    with pytest.raises(ValueError, match=msg):
        smprop.samplesize_proportions_2indep_onetail(
            pd.Series([0.1, 0.2], index=["a", "b"]),
            pd.Series([0.3, 0.4], index=["x", "y"]),
            power=0.8,
        )


def test_labels_fixed_dataframe():
    # The rows and the columns of DataFrames are matched
    index, columns = ["a", "b", "c"], ["u", "v"]
    prop = pd.DataFrame([[0.2, 0.5], [0.3, 0.8], [0.4, 0.6]], index, columns)
    nobs = pd.DataFrame([[50.0, 200.0], [30.0, 80.0], [60.0, 90.0]], index, columns)
    expected = smprop.std_prop(prop, nobs)
    assert_allclose(expected, smprop.std_prop(prop.to_numpy(), nobs.to_numpy()))
    res = smprop.std_prop(prop, nobs.iloc[[2, 0, 1], [1, 0]])
    pd.testing.assert_frame_equal(res, expected, rtol=1e-13)
    with pytest.raises(ValueError, match=r"nobs\.columns and prop\.columns"):
        smprop.std_prop(prop, nobs.set_axis(["u", "w"], axis=1))


def _frame_and_series(values):
    # The first input as a DataFrame with the columns u and v, the second as a
    # Series with the labels of the columns, and the others as scalars
    first, second = list(values)[:2]
    inputs = {name: v[0] for name, v in values.items()}
    frame = np.c_[values[first], values[first][::-1]]
    inputs[first] = pd.DataFrame(frame, index=LAB, columns=["u", "v"])
    inputs[second] = _series(values[second][:2], ["u", "v"])
    return inputs, first, second


def _to_numpy(inputs):
    return {
        name: x.to_numpy() if isinstance(x, (pd.Series, pd.DataFrame)) else x
        for name, x in inputs.items()
    }


def _leaves(result):
    # the parts of a result, without the strings and None
    if isinstance(result, tuple):
        return [leaf for x in result for leaf in _leaves(x)]
    if dataclasses.is_dataclass(result):
        return [leaf for x in _fields(result) for leaf in _leaves(x)]
    if isinstance(result, (str, type(None))):
        return []
    return [result]


def _assert_frames(result):
    # the elementwise results are DataFrames with the labels of the DataFrame
    for leaf in _leaves(result):
        if np.shape(leaf) == (4, 2):
            assert isinstance(leaf, pd.DataFrame)
            assert list(leaf.index) == LAB
            assert list(leaf.columns) == ["u", "v"]


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("site", list(FIXED_SITES))
def test_labels_fixed_series_columns(site, option):
    # A Series next to a DataFrame is paired with the columns, as NumPy pairs
    # a 1-d array with the last axis. pandas used to raise (a ufunc of a
    # DataFrame and a Series) or to align them in some of the computations.
    func, values = _fixed_site(site)
    inputs, first, second = _frame_and_series(values)
    expected = func(**_to_numpy(inputs))
    reordered = dict(inputs, **{second: inputs[second].iloc[::-1]})
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        result = func(**inputs)
        result_reordered = func(**reordered)
    _assert_values(result, expected)
    _assert_values(result_reordered, expected)
    if option:
        _assert_frames(result)
        _assert_frames(result_reordered)
    other = dict(inputs, **{second: inputs[second].set_axis(["u", "w"])})
    msg = f"{_site_name(site)}: {second}.index and {first}.columns have different"
    with option_context(OPTION, option), pytest.raises(ValueError, match=msg):
        func(**other)


def _check_warning(record, site, text):
    assert len(record) == 1
    message = str(record[0].message)
    assert message.startswith(f"{_site_name(site)} pairs labelled inputs by position")
    assert text in message
    # the warning points at the call in this file
    assert record[0].filename == __file__


@pytest.mark.parametrize("site", list(WARNING_SITES))
def test_labels_warn_reordered(site):
    func, values = WARNING_SITES[site]
    name = list(values)[1]
    reordered = _labelled(values)
    reordered[name] = reordered[name].iloc[::-1]
    by_position = _arrays(values)
    by_position[name] = by_position[name][::-1]
    with pytest.warns(LabelMatchingWarning) as record:
        result = func(**reordered)
    _check_warning(record, site, f"{name}.index has the labels of")
    _assert_values(result, func(**by_position))
    with option_context(OPTION, True), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        result = func(**reordered)
        expected = func(**_labelled(values))
    _assert_same(result, expected)
    _assert_values(result, func(**_arrays(values)))


@pytest.mark.parametrize("site", list(WARNING_SITES))
def test_labels_warn_different(site):
    func, values = WARNING_SITES[site]
    name = list(values)[1]
    inputs = _labelled(values)
    inputs[name] = _series(values[name], OTHER[: len(values[name])])
    with pytest.warns(LabelMatchingWarning) as record:
        result = func(**inputs)
    _check_warning(record, site, "which will raise a ValueError")
    _assert_values(result, func(**_arrays(values)))
    with option_context(OPTION, True), pytest.raises(ValueError, match="different"):
        func(**inputs)


@pytest.mark.parametrize("case", ["arrays", "labels", "default index"])
@pytest.mark.parametrize("site", list(WARNING_SITES))
def test_labels_warn_unchanged(site, case):
    # The same result with either rule: no warning
    func, values = WARNING_SITES[site]
    if case == "arrays":
        inputs = _arrays(values)
    else:
        inputs = _labelled(values)
        if case == "default index":
            name = list(values)[1]
            inputs[name] = _series(values[name], pd.RangeIndex(len(values[name])))
    expected = func(**_arrays(values))
    with warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        result = func(**inputs)
        with option_context(OPTION, True):
            result_on = func(**inputs)
    _assert_values(result, expected)
    _assert_values(result_on, expected)
    if case == "arrays":
        _assert_same(result_on, result)


@pytest.mark.parametrize("site", list(WARNING_SITES))
def test_labels_warn_shuffled_default_index(site):
    func, values = WARNING_SITES[site]
    name = list(values)[1]
    perm = PERMS[len(values[name])]
    inputs = _range(values)
    inputs[name] = inputs[name].iloc[perm]
    by_position = _arrays(values)
    by_position[name] = by_position[name][perm]
    with pytest.warns(LabelMatchingWarning, match="labels of"):
        result = func(**inputs)
    _assert_values(result, func(**by_position))
    with option_context(OPTION, True):
        result = func(**inputs)
    # all inputs in the order of the shuffled labels
    in_order = {k: v[perm] for k, v in _arrays(values).items()}
    _assert_values(result, func(**in_order))


@pytest.mark.parametrize(
    "site",
    [
        "binom_test_reject_interval",
        "test_proportions_2indep",
        "tost_proportions_2indep",
    ],
)
def test_labels_warn_series_columns(site):
    # A Series next to a DataFrame is paired with the columns: by position as
    # before, with a warning for labels in another order, and by label with
    # the option on
    func, values = WARNING_SITES[site]
    inputs, first, second = _frame_and_series(values)
    expected = func(**_to_numpy(inputs))
    reordered = dict(inputs, **{second: inputs[second].iloc[::-1]})
    with warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        result = func(**inputs)
        with option_context(OPTION, True):
            result_on = func(**inputs)
            result_reordered_on = func(**reordered)
    _assert_same(result, expected)
    _assert_values(result_on, expected)
    _assert_values(result_reordered_on, expected)
    _assert_frames(result_on)
    _assert_frames(result_reordered_on)
    with pytest.warns(LabelMatchingWarning) as record:
        result = func(**reordered)
    _check_warning(record, site, f"{second}.index has the labels of")
    _assert_same(result, func(**_to_numpy(reordered)))


def test_labels_warn_output_type():
    # With the option on, elementwise results have the labels
    count = pd.Series([3.0, 8.0], index=["a", "b"])
    nobs = pd.Series([10.0, 20.0], index=["b", "a"])
    with pytest.warns(LabelMatchingWarning, match="will be reordered"):
        low, upp = smprop.proportion_confint(count, nobs, method="beta")
    expected = smprop.proportion_confint([3.0, 8.0], [10.0, 20.0], method="beta")
    pd.testing.assert_series_equal(low, pd.Series(expected[0], index=["a", "b"]))
    with option_context(OPTION, True):
        low, upp = smprop.proportion_confint(count.to_numpy(), nobs, method="beta")
    expected = smprop.proportion_confint([3.0, 8.0], [10.0, 20.0], method="beta")
    pd.testing.assert_series_equal(upp, pd.Series(expected[1], index=["b", "a"]))

    with option_context(OPTION, True):
        res = smprop.test_proportions_2indep(
            count, nobs, count.iloc[::-1], nobs, return_results=False
        )
    expected = smprop.test_proportions_2indep(
        [3.0, 8.0], [20.0, 10.0], [3.0, 8.0], [20.0, 10.0], return_results=False
    )
    for res_i, exp_i in zip(res, expected, strict=True):
        pd.testing.assert_series_equal(res_i, pd.Series(exp_i, index=["a", "b"]))


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("index", [["a"], None])
def test_labels_single_value_confint(index, option):
    # A pandas input with a single value next to longer inputs broadcasts like
    # a scalar, whatever its label, also with the option off; it used to raise
    nobs = np.array([10.0, 20.0])
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        res = smprop.proportion_confint(pd.Series([3.0], index=index), nobs)
    _assert_same(res, smprop.proportion_confint(3.0, nobs))


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("index", [["a"], None])
def test_labels_single_value_chisquare(index, option):
    count, nobs = np.array([3.0, 8.0]), np.array([10.0, 20.0])
    value = pd.Series([0.3], index=index)
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        res = smprop.proportions_chisquare(count, nobs, value=value)
    _assert_same(res, smprop.proportions_chisquare(count, nobs, value=0.3))


def _frame(values):
    return pd.DataFrame(np.c_[values, values[::-1]], index=LAB, columns=["u", "v"])


_SERIES_OF_COLUMNS = {
    "columns": ["u", "v"],
    "reordered": ["v", "u"],
    "default": pd.RangeIndex(2),
}


@pytest.mark.parametrize("method", ["normal", "beta", "binom_test"])
@pytest.mark.parametrize("labels", list(_SERIES_OF_COLUMNS))
def test_labels_confint_series_of_columns(labels, method):
    # A Series count of the columns of a DataFrame nobs is paired with the
    # columns by position with the option off, as NumPy pairs a 1-d array with
    # the last axis. The result is labelled by count on the columns and
    # numbered on the rows; it used to raise
    count, nobs = _series(COUNT[:2], _SERIES_OF_COLUMNS[labels]), _frame(NOBS)
    low, upp = smprop.proportion_confint(COUNT[:2], nobs.to_numpy(), method=method)
    expected = (
        pd.DataFrame(low, columns=count.index),
        pd.DataFrame(upp, columns=count.index),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        res_array = smprop.proportion_confint(count, nobs.to_numpy(), method=method)
        if labels != "reordered":
            res = smprop.proportion_confint(count, nobs, method=method)
    if labels == "reordered":
        text = "nobs.columns has the labels of count.index"
        with pytest.warns(LabelMatchingWarning, match=text):
            res = smprop.proportion_confint(count, nobs, method=method)
    _assert_same(res, expected)
    _assert_same(res_array, expected)
    # by label with the option on; a default index is paired by position
    with option_context(OPTION, True):
        res_on = smprop.proportion_confint(count, nobs, method=method)
    by_label = count.loc[["u", "v"]] if labels == "reordered" else count
    expected_on = smprop.proportion_confint(
        by_label.to_numpy(), nobs.to_numpy(), method=method
    )
    for result, values in zip(res_on, expected_on, strict=True):
        frame = pd.DataFrame(values, index=LAB, columns=["u", "v"])
        pd.testing.assert_frame_equal(result.loc[:, ["u", "v"]], frame)


@pytest.mark.parametrize("option", [False, True])
def test_labels_confint_broadcast_count(option):
    # A pandas count broadcast to a larger shape by an array nobs labels the
    # axes it spans; the others are numbered. It used to raise
    nobs = np.array(NOBS)[:, None]
    count = _series(COUNT)
    with option_context(OPTION, option):
        res = smprop.proportion_confint(count, nobs)
        low_frame, _ = smprop.proportion_confint(_frame(COUNT).iloc[:1], nobs)
    expected = smprop.proportion_confint(np.array(COUNT), nobs)
    _assert_same(res, tuple(pd.DataFrame(x, columns=LAB) for x in expected))
    expected = smprop.proportion_confint(np.array([[3.0, 6.0]]), nobs)[0]
    _assert_same(low_frame, pd.DataFrame(expected, columns=["u", "v"]))


@pytest.mark.parametrize(
    "value",
    [
        pd.Series([0.2, 0.3], index=["u", "v"]),
        pd.Series([0.3, 0.2], index=["v", "u"]),
        pd.Series([0.2, 0.3]),
        pd.DataFrame([[0.2, 0.3]], columns=["u", "v"]),
        pd.DataFrame([[0.2], [0.3], [0.1], [0.25]], index=LAB),
    ],
    ids=["columns", "reordered", "default", "row", "column"],
)
def test_labels_chisquare_value_broadcast(value):
    # A pandas value broadcasts against nobs as in NumPy with the option off,
    # such as a Series of the columns of DataFrames count and nobs; it used to
    # raise
    count, nobs = _frame(COUNT), _frame(NOBS)
    expected = smprop.proportions_chisquare(
        count.to_numpy(), nobs.to_numpy(), value=value.to_numpy()
    )
    reordered = list(value.index) == ["v", "u"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        res_array = smprop.proportions_chisquare(
            count.to_numpy(), nobs.to_numpy(), value=value
        )
        if not reordered:
            res = smprop.proportions_chisquare(count, nobs, value=value)
    if reordered:
        with pytest.warns(LabelMatchingWarning, match="value.index has the labels"):
            res = smprop.proportions_chisquare(count, nobs, value=value)
    _assert_same(res, expected)
    _assert_same(res_array, expected)


@pytest.mark.parametrize("kind", [list, tuple])
@pytest.mark.parametrize(
    "count, nobs, value",
    [
        (3.0, 10.0, [0.3]),
        ([3.0], [10.0], [0.3]),
        ([3.0, 8.0], [10.0, 20.0], [0.3, 0.2]),
        ([3.0, 8.0], [10.0, 20.0], [0.3]),
    ],
    ids=["one-scalar", "one", "two", "two-one-value"],
)
def test_chisquare_value_sequence(count, nobs, value, kind):
    # value is array_like: a list or a tuple used to raise a TypeError
    res = smprop.proportions_chisquare(count, nobs, value=kind(value))
    _assert_same(res, smprop.proportions_chisquare(count, nobs, value=np.array(value)))
    if len(value) == 2:
        # observed 3, 7 and 8, 12 against expected 3, 7 and 4, 16: 4 cells less
        # 1, and ddof 1 for the 2 samples, leave 2 degrees of freedom
        assert_allclose(res[:2], [5.0, stats.chi2.sf(5.0, 2)], rtol=1e-12)


_ZTESTS = {
    "proportions_ztest": smprop.proportions_ztest,
    "proportions_ztost": _partial(smprop.proportions_ztost, low=-0.1, upp=0.1),
}


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("labels", ["reordered", "other"])
@pytest.mark.parametrize("kind", ["DataFrame", "Series"])
@pytest.mark.parametrize("site", list(_ZTESTS))
def test_labels_ztest_more_than_two_samples(site, kind, labels, option):
    # More than two samples raise NotImplementedError as before, without a
    # LabelMatchingWarning first, or a ValueError for the labels instead
    if kind == "DataFrame":
        count = pd.DataFrame(
            [[3.0, 4.0], [5.0, 6.0]], index=["a", "b"], columns=["u", "v"]
        )
        nobs = 10 * count.iloc[::-1, ::-1]
        if labels == "other":
            nobs = nobs.set_axis(["c", "d"]).set_axis(["w", "x"], axis=1)
    else:
        count = pd.Series([3.0, 4.0, 5.0], index=["a", "b", "c"])
        nobs = 10 * count.iloc[::-1]
        if labels == "other":
            nobs = nobs.set_axis(["x", "y", "z"])
    with option_context(OPTION, option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        with pytest.raises(NotImplementedError, match="more than two samples"):
            _ZTESTS[site](count=count, nobs=nobs)


# Reference values for the tests of proportions, see
# results/generate_results_proportion_tests.R for the packages
_cur_dir = Path(__file__).resolve().parent
_r_2indep = pd.read_csv(_cur_dir / "results" / "proportion_tests_r_results.csv")
_SAMPLES = ["count1", "nobs1", "count2", "nobs2"]


@pytest.mark.parametrize("alternative", ["two-sided", "larger", "smaller"])
@pytest.mark.parametrize("compare", ["diff", "ratio", "odds-ratio"])
def test_proportions_2indep_r(compare, alternative):
    # R gsDesign testBinomial (score), TOSTER twoprop_test (wald, log), glm
    # (logit) and the estimates and standard errors behind the intervals of
    # contingencytables (adjusted methods), with and without a null of equality
    df = _r_2indep.query("compare == @compare and alternative == @alternative")
    assert len(df) == (45 if compare == "odds-ratio" else 36)
    for row in df.itertuples():
        method, nocorrection, _ = row.method.partition("-nocorrection")
        res = smprop.test_proportions_2indep(
            row.count1, row.nobs1, row.count2, row.nobs2, value=row.low,
            method=method, compare=compare, alternative=alternative,
            correction=not nocorrection,
        )
        assert_allclose(res, (row.statistic, row.pvalue), rtol=1e-10, err_msg=str(row))
        if method == "score":
            res = score_test_proportions_2indep(
                row.count1, row.nobs1, row.count2, row.nobs2, value=row.low,
                compare=compare, alternative=alternative,
                correction=not nocorrection,
            )
            assert_allclose(res, (row.statistic, row.pvalue), rtol=1e-10)


@pytest.mark.parametrize("compare", ["diff", "ratio", "odds-ratio"])
def test_tost_proportions_2indep_r(compare):
    # equivalence test of R TOSTER twoprop_test (wald, log), otherwise the
    # larger p-value of the one-sided tests in test_proportions_2indep_r
    df = _r_2indep.query("compare == @compare and alternative == 'equivalence'")
    assert len(df) == (15 if compare == "odds-ratio" else 12)
    for row in df.itertuples():
        method, nocorrection, _ = row.method.partition("-nocorrection")
        res = smprop.tost_proportions_2indep(
            row.count1, row.nobs1, row.count2, row.nobs2, row.low, row.upp,
            method=method, compare=compare, correction=not nocorrection,
        )
        assert_allclose(res, (row.statistic, row.pvalue), rtol=1e-10, err_msg=str(row))


@pytest.mark.parametrize(
    "alternative, one_sample, two_samples",
    [
        (
            "two-sided",
            (1.290994448735806, 0.1967056024589469),
            (-2.124340018175178, 0.03364172171182351),
        ),
        (
            "larger",
            (1.290994448735806, 0.09835280122947343),
            (-2.124340018175178, 0.9831791391440883),
        ),
        (
            "smaller",
            (1.290994448735806, 0.9016471987705266),
            (-2.124340018175178, 0.01682086085591177),
        ),
    ],
)
def test_proportions_ztest_r(alternative, one_sample, two_samples):
    # R prop.test with correct=FALSE, signed square root of the statistic. It
    # uses the variance under the null, so prop_var=value in one sample.
    res = smprop.proportions_ztest(
        25, 80, value=0.25, alternative=alternative, prop_var=0.25
    )
    assert_allclose(res, one_sample, rtol=1e-10)
    res = smprop.proportions_ztest([15, 30], [50, 60], alternative=alternative)
    assert_allclose(res, two_samples, rtol=1e-10)


def test_proportions_ztest_sample_variance_r():
    # default variance in one sample, R contingencytables Wald_test_1x2
    res = smprop.proportions_ztest(25, 80, value=0.25)
    assert_allclose(res, (1.206045378311055, 0.227799993988229), rtol=1e-10)


def test_proportions_ztost_one_sample_reference():
    # sample variance, SAS PROC FREQ, see test_ztost
    pvalue, low, upp = smprop.proportions_ztost(228, 762, 0.18, 0.38)
    assert_allclose((low[0], upp[0]), (7.1865, -4.8701), atol=5e-5)
    assert pvalue < 0.0001
    # variance at the limits, R prop.test with correct=FALSE for each limit
    pvalue, low, upp = smprop.proportions_ztost(
        228, 762, 0.25, 0.33, prop_var="limits"
    )
    assert_allclose(low, (3.137279025690793, 0.0008526187999131848), rtol=1e-10)
    assert_allclose(upp, (-1.807407794349161, 0.03534935977969992), rtol=1e-10)
    assert_allclose(pvalue, 0.03534935977969992, rtol=1e-10)


@pytest.mark.parametrize(
    "low, upp, nobs, p_alt, variance_prop, power",
    [
        # Example 1, limits 0.5 -/+ 0.1 and 0.5 -/+ 0.05
        (0.4, 0.6, [100, 200, 300], 0.5, None, [0.30226, 0.77632, 0.93604]),
        (0.45, 0.55, [300, 500, 800], 0.5, None, [0.07604, 0.45113, 0.76667]),
        # Examples 2 and 6, limits that are not symmetric in the latter
        (0.45, 0.55, 1077, 0.5, None, 0.90006),
        (0.5, 0.72, 224, 0.6, None, 0.90019),
        # Example 4
        (0.4, 0.6, [80, 120, 160], 0.5, None, [0.14068, 0.43759, 0.64149]),
        # Example 7, variance of the statistics at the sample proportion
        (0.4, 0.8, 52, 0.6, 0.6, 0.80608),
    ],
)
def test_power_ztost_prop_norm_pass(low, upp, nobs, p_alt, variance_prop, power):
    # Examples in PASS chapter 110, Equivalence Tests for One Proportion, with
    # the normal approximation. PASS does not round the critical values to
    # integers, so discrete=False is required.
    res = smprop.power_ztost_prop(
        low, upp, np.asarray(nobs), p_alt, variance_prop=variance_prop,
        discrete=False, nested_limits=False,
    )
    assert_allclose(res[0], power, rtol=0, atol=6e-6)


def _deprecated(func, *args, match="deprecated", **kwargs):
    with pytest.warns(FutureWarning, match=match) as record:
        res = func(*args, **kwargs)
    assert record[0].filename == __file__
    return res


@pytest.mark.parametrize(
    "value, alternative", [(-0.01, "larger"), (1.03, "smaller"), (-0.2, "two-sided")]
)
def test_proportions_ztest_value_just_outside_deprecated(value, alternative):
    res = _deprecated(
        smprop.proportions_ztest,
        30,
        100,
        value,
        alternative=alternative,
        match="A value outside",
    )
    # the variance of the sample proportion does not use value
    zstat = (0.3 - value) / np.sqrt(0.3 * 0.7 / 100)
    pvalue = {
        "larger": stats.norm.sf(zstat),
        "smaller": stats.norm.cdf(zstat),
        "two-sided": 2 * stats.norm.sf(abs(zstat)),
    }[alternative]
    assert_allclose(res, (zstat, pvalue), rtol=1e-13)


@pytest.mark.parametrize("value", [[-0.1, 0.25], [np.nan, 0.25]])
def test_proportions_ztest_value_elements_deprecated(value):
    res = _deprecated(
        smprop.proportions_ztest, 30, 100, np.array(value), match="A value outside"
    )
    expected = smprop.proportions_ztest(30, 100, 0.25)
    assert_allclose([res[0][1], res[1][1]], expected, rtol=1e-13)
    assert_allclose(res[0][0], (0.3 - value[0]) / np.sqrt(0.3 * 0.7 / 100))
    for bad in [1.25, -0.25, np.nan, [np.nan, np.nan], [0.25, np.inf], [0.25, 25]]:
        with pytest.raises(ValueError, match="value must be finite"):
            smprop.proportions_ztest(30, 100, np.array(bad))


def test_proportions_ztest_count_rounding_deprecated():
    count = 1.0000000000000002
    res = _deprecated(
        smprop.proportions_ztest,
        count,
        1.0,
        0.5,
        prop_var=0.5,
        match="by rounding error",
    )
    assert_allclose(res, smprop.proportions_ztest(1.0, 1.0, 0.5, prop_var=0.5))
    # without prop_var the variance used the proportion of the sample, which
    # gave nan
    with pytest.raises(ValueError, match="count must not exceed nobs"):
        smprop.proportions_ztest(count, 1.0, 0.5)
    with pytest.raises(ValueError, match="count must not exceed nobs"):
        smprop.proportions_ztest(1.001, 1.0, 0.5, prop_var=0.5)


@pytest.mark.parametrize(
    "count, nobs, low, upp",
    [(3, 300, -0.01, 0.03), (290, 300, 0.92, 1.02), (30, 100, -0.05, 1.05)],
)
def test_proportions_ztost_limits_outside_deprecated(count, nobs, low, upp):
    res = _deprecated(
        smprop.proportions_ztost, count, nobs, low, upp, match="A value outside"
    )
    prop = count / nobs
    std = np.sqrt(prop * (1 - prop) / nobs)
    expected = max(stats.norm.sf((prop - low) / std), stats.norm.cdf((prop - upp) / std))
    assert_allclose(res[0], expected, rtol=1e-13)


def test_proportions_ztost_equal_limits_deprecated():
    margin = np.array([0.0, 0.05, 0.1])
    res = _deprecated(
        smprop.proportions_ztost,
        30,
        100,
        0.3 - margin,
        0.3 + margin,
        match="low equal to upp",
    )
    expected = smprop.proportions_ztost(30, 100, 0.3 - margin[1:], 0.3 + margin[1:])
    assert_allclose(res[0], [0.5, *expected[0]], rtol=1e-13)
    res = _deprecated(
        smprop.proportions_ztost, 30, 100, 0.25, 0.25, match="low equal to upp"
    )
    zstat = 0.05 / np.sqrt(0.3 * 0.7 / 100)
    assert_allclose(res[0], stats.norm.cdf(zstat), rtol=1e-13)


def test_proportions_ztost_nan_limit_deprecated():
    res = _deprecated(
        smprop.proportions_ztost,
        30,
        100,
        np.array([0.2, np.nan]),
        0.4,
        match="nan element",
    )
    assert_allclose(res[0][0], smprop.proportions_ztost(30, 100, 0.2, 0.4)[0])
    assert np.isnan(res[0][1])


@pytest.mark.parametrize(
    "method", ["normal", "wilson", "beta", "jeffreys", "agresti_coull", "binom_test"]
)
def test_proportion_confint_empty_sample_deprecated(method):
    count, nobs = np.array([3, 0, 5]), np.array([10, 0, 12])
    res = _deprecated(
        proportion_confint, count, nobs, method=method, match="nobs=0"
    )
    expected = proportion_confint(count[[0, 2]], nobs[[0, 2]], method=method)
    assert_allclose(np.asarray(res)[:, [0, 2]], expected, rtol=1e-13)
    empty = np.asarray(res)[:, 1]
    if method in ["normal", "wilson", "beta"]:
        assert np.isnan(empty).all()
    elif method == "jeffreys":
        # the quantiles of the Jeffreys prior
        assert_allclose(empty, stats.beta.ppf([0.025, 0.975], 0.5, 0.5))
    else:
        assert_allclose(empty, [0, 1], atol=1e-12)


@pytest.mark.parametrize("method", ["jeffreys", "agresti_coull", "binom_test"])
def test_proportion_confint_no_data_deprecated(method):
    res = _deprecated(proportion_confint, 0, 0, method=method, match="nobs=0")
    low, upp = res
    assert low < 0.01
    assert upp > 0.99


@pytest.mark.parametrize("method", ["normal", "wilson", "beta"])
def test_proportion_confint_no_data_raises(method):
    for count, nobs in [(0, 0), (np.array([0, 0]), 0)]:
        with pytest.raises(ValueError, match="nobs must be positive"):
            proportion_confint(count, nobs, method=method)
    with pytest.raises(ValueError, match="nobs must be positive"):
        proportion_confint(1, 0, method=method)


@pytest.mark.parametrize(
    "count, nobs, boundary",
    [
        (1.0000000000000002, 1.0, 1.0),
        (-5.551115123125783e-17, 1.0, 0.0),
        (np.array([3.0, 10.000000000000002]), 10, np.array([3.0, 10.0])),
    ],
)
def test_proportion_confint_count_rounding_deprecated(count, nobs, boundary):
    res = _deprecated(
        proportion_confint, count, nobs, method="wilson", match="rounding error"
    )
    assert_allclose(res, proportion_confint(boundary, nobs, method="wilson"))
    with pytest.raises(ValueError, match="count must not exceed nobs"):
        proportion_confint(np.array([1.0000000000000002, 2]), 1.0)


@pytest.mark.parametrize(
    "method", ["normal", "wilson", "beta", "jeffreys", "agresti_coull"]
)
def test_proportion_confint_alpha_one_deprecated(method):
    res = _deprecated(
        proportion_confint, 3, 10, alpha=1, method=method, match="alpha equal to 0"
    )
    # the limit of the interval as the coverage goes to 0
    limit = proportion_confint(3, 10, alpha=1 - 1e-12, method=method)
    assert_allclose(res, limit, rtol=1e-6)


@pytest.mark.parametrize(
    "method, alternative",
    [
        ("normal", "two-sided"),
        ("beta", "two-sided"),
        ("jeffreys", "two-sided"),
        ("binom_test", "larger"),
    ],
)
def test_proportion_confint_alpha_zero_deprecated(method, alternative):
    res = _deprecated(
        proportion_confint,
        3,
        10,
        alpha=0,
        method=method,
        alternative=alternative,
        match="alpha equal to 0",
    )
    assert_equal(res, (0, 1))


@pytest.mark.parametrize(
    "method, count",
    [("wilson", 3), ("agresti_coull", 3), ("binom_test", 3), ("normal", 0)],
)
def test_proportion_confint_alpha_zero_raises(method, count):
    # nan or an error before
    with pytest.raises(ValueError, match="alpha must be in the range"):
        proportion_confint(count, 10, alpha=0, method=method)


def test_proportion_confint_alpha_one_binom_test_raises():
    # 0.15 returned the estimate, but the inverted test tends to [3/11, 4/11]
    with pytest.raises(ValueError, match="alpha must be in the range"):
        proportion_confint(3, 10, alpha=1, method="binom_test")


@pytest.mark.parametrize("container", [np.array, pd.Series])
def test_samplesize_confint_proportion_nan_element_deprecated(container):
    res = _deprecated(
        smprop.samplesize_confint_proportion,
        container([0.3, np.nan, 0.5]),
        0.05,
        match="nan element of proportion",
    )
    expected = smprop.samplesize_confint_proportion(np.array([0.3, 0.5]), 0.05)
    assert_allclose(np.asarray(res)[[0, 2]], expected, rtol=1e-13)
    assert np.isnan(np.asarray(res)[1])
    for bad in [np.nan, container([np.nan, np.nan]), container([np.nan, 30.0])]:
        with pytest.raises(ValueError, match="proportion must be in the range"):
            smprop.samplesize_confint_proportion(bad, 0.05)


def test_samplesize_confint_proportion_rounding_deprecated():
    res = _deprecated(
        smprop.samplesize_confint_proportion,
        1.0000000000000002,
        0.05,
        match="above 1 by rounding",
    )
    assert res == 0
    with pytest.raises(ValueError, match="proportion must be in the range"):
        smprop.samplesize_confint_proportion(1.001, 0.05)


@pytest.mark.parametrize("container", [np.array, pd.Series])
def test_proportion_effectsize_element_outside_deprecated(container):
    res = _deprecated(
        smprop.proportion_effectsize,
        container([0.6, 1.2, -0.1, 0.4]),
        0.5,
        match="outside",
    )
    expected = smprop.proportion_effectsize(np.array([0.6, 0.4]), 0.5)
    assert_allclose(np.asarray(res)[[0, 3]], expected, rtol=1e-13)
    assert np.isnan(np.asarray(res)[[1, 2]]).all()


@pytest.mark.parametrize("swap", [False, True])
def test_proportion_effectsize_rounding_deprecated(swap):
    args = [1.0000000000000002, 0.5]
    expected = smprop.proportion_effectsize(1.0, 0.5)
    if swap:
        args, expected = args[::-1], -expected
    res = _deprecated(smprop.proportion_effectsize, *args, match="outside")
    assert_allclose(res, expected, rtol=1e-13)


@pytest.mark.parametrize(
    "prop1, prop2",
    [
        (60, 50),
        (-1e-17, 0.5),
        (1.001, 0.5),
        (np.array([1.2, -0.1]), 0.5),
        (np.array([1.2, 0.5]), np.array([0.5, 30])),
    ],
)
def test_proportion_effectsize_all_outside_raises(prop1, prop2):
    with pytest.raises(ValueError, match="must be in the range"):
        smprop.proportion_effectsize(prop1, prop2)


def test_binom_tost_equal_limits_deprecated():
    margin = np.array([0.0, 0.1])
    res = _deprecated(
        smprop.binom_tost, 50, 100, 0.5 - margin, 0.5 + margin, match="low equal"
    )
    expected = smprop.binom_tost(50, 100, 0.4, 0.6)
    p_equal = stats.binom.sf(49, 100, 0.5)
    assert_allclose(res[0], [p_equal, expected[0]], rtol=1e-13)


@pytest.mark.parametrize("arg", ["low", "upp", "nobs"])
def test_binom_tost_reject_interval_nan_element_deprecated(arg):
    kwargs = {"low": 0.4, "upp": 0.6, "nobs": 100}
    value = kwargs[arg]
    kwargs[arg] = np.array([value, np.nan])
    res = _deprecated(smprop.binom_tost_reject_interval, match="nan element", **kwargs)
    expected = smprop.binom_tost_reject_interval(0.4, 0.6, 100)
    bounds = np.broadcast_arrays(*res)
    assert_equal([bounds[0][0], bounds[1][0]], expected)
    # the bound that uses the missing value is nan
    assert np.isnan([bounds[0][1], bounds[1][1]]).any()
    for bad in [np.nan, np.array([np.nan, np.nan])]:
        kwargs[arg] = bad
        with pytest.raises(ValueError, match=r"low < upp|nobs must be positive"):
            smprop.binom_tost_reject_interval(**kwargs)


@pytest.mark.parametrize("nobs", [0, np.array([0, 100])])
def test_binom_tost_reject_interval_nobs_zero_deprecated(nobs):
    res = _deprecated(
        smprop.binom_tost_reject_interval, 0.4, 0.6, nobs, match="nobs=0"
    )
    bounds = np.atleast_2d(res) if np.ndim(nobs) == 0 else np.transpose(res)
    assert_equal(bounds[0], [1, -1])
    if np.ndim(nobs):
        assert_equal(bounds[1], smprop.binom_tost_reject_interval(0.4, 0.6, 100))
    for bad in [-5, [100, -5]]:
        with pytest.raises(ValueError, match="nobs must be positive"):
            smprop.binom_tost_reject_interval(0.4, 0.6, bad)


@pytest.mark.parametrize(
    "alternative, expected",
    [("two-sided", (-1, 1)), ("larger", (0, 1)), ("smaller", (-1, 0))],
)
def test_binom_test_reject_interval_nobs_zero_deprecated(alternative, expected):
    res = _deprecated(
        smprop.binom_test_reject_interval,
        0.5,
        0,
        alternative=alternative,
        match="nobs=0",
    )
    assert res == expected
    with pytest.raises(ValueError, match="nobs must be positive"):
        smprop.binom_test_reject_interval(0.5, np.nan)


@pytest.mark.parametrize("alternative", ["two-sided", "larger", "smaller"])
def test_binom_test_nan_prop_element_deprecated(alternative):
    res = _deprecated(
        smprop.binom_test,
        5,
        10,
        prop=np.array([0.5, np.nan]),
        alternative=alternative,
        match="nan elements",
    )
    assert_allclose(res[0], smprop.binom_test(5, 10, alternative=alternative))
    assert np.isnan(res[1])
    for bad in [np.nan, np.array([np.nan, np.nan]), np.array([np.nan, 1.5])]:
        with pytest.raises(ValueError, match="p must be in range"):
            smprop.binom_test(5, 10, prop=bad, alternative=alternative)


@pytest.mark.parametrize(
    "nobs, alternative",
    [
        (0, "two-sided"),
        (np.array([0, 0]), "two-sided"),
        (np.nan, "larger"),
        (-1, "larger"),
    ],
)
def test_binom_test_no_data_raises(nobs, alternative):
    with pytest.raises(ValueError, match="nobs must be positive"):
        smprop.binom_test(0, nobs, alternative=alternative)


def test_power_binom_tost_empty_region_deprecated():
    res = _deprecated(
        smprop.power_binom_tost, 0.4, 0.6, np.array([0, 100]), match="nobs=0"
    )
    assert_allclose(res, [0, smprop.power_binom_tost(0.4, 0.6, 100)], rtol=1e-13)
    # a single empty region or empty sample gave a negative power, equal limits
    # raise as in binom_tost_reject_interval
    with pytest.raises(ValueError, match="low < upp"):
        smprop.power_binom_tost(0.5, 0.5, 100)
    with pytest.raises(ValueError, match="nobs must be positive"):
        smprop.power_binom_tost(0.4, 0.6, 0)


def test_power_binom_tost_nan_p_alt_deprecated():
    res = _deprecated(
        smprop.power_binom_tost,
        0.4,
        0.6,
        100,
        p_alt=np.array([0.5, np.nan]),
        match="nan element of p_alt",
    )
    assert_allclose(res[0], smprop.power_binom_tost(0.4, 0.6, 100))
    assert np.isnan(res[1])
    for bad in [np.nan, np.array([np.nan, np.nan]), np.array([np.nan, 50])]:
        with pytest.raises(ValueError, match="p_alt must be in the range"):
            smprop.power_binom_tost(0.4, 0.6, 100, p_alt=bad)


@pytest.mark.parametrize("dist", ["norm", "binom"])
@pytest.mark.parametrize("alpha", [0, 1])
def test_power_ztost_prop_alpha_limits_deprecated(alpha, dist):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", HypothesisTestWarning)
        res = _deprecated(
            smprop.power_ztost_prop,
            0.4,
            0.6,
            100,
            0.5,
            alpha=alpha,
            dist=dist,
            match="alpha equal to 0 or 1",
        )
    assert res[0] == alpha
    for bad in [-0.1, 5, np.nan]:
        with pytest.raises(ValueError, match="alpha must be in the range"):
            smprop.power_ztost_prop(0.4, 0.6, 100, 0.5, alpha=bad)


@pytest.mark.parametrize("dist", ["norm", "binom"])
@pytest.mark.parametrize("missing", [0, np.nan])
def test_power_ztost_prop_empty_or_nan_nobs_deprecated(missing, dist):
    nobs = np.array([missing, 100, 200])
    res = _deprecated(
        smprop.power_ztost_prop, 0.4, 0.6, nobs, 0.5, dist=dist, match="nobs=0"
    )
    expected = smprop.power_ztost_prop(0.4, 0.6, nobs[1:], 0.5, dist=dist)
    assert np.isnan(res[0][0])
    assert_allclose(res[0][1:], expected[0], rtol=1e-13)
    for bad in [missing, np.array([missing, missing]), -10]:
        with pytest.raises(ValueError, match="nobs must be positive"):
            smprop.power_ztost_prop(0.4, 0.6, bad, 0.5, dist=dist)


def test_power_ztost_prop_nan_limit_deprecated():
    res = _deprecated(
        smprop.power_ztost_prop,
        np.array([0.4, np.nan]),
        0.6,
        100,
        0.5,
        match="nan",
    )
    assert_allclose(res[0][0], smprop.power_ztost_prop(0.4, 0.6, 100, 0.5)[0])
    assert np.isnan(res[0][1])
    with pytest.raises(ValueError, match="low < upp"):
        smprop.power_ztost_prop(np.nan, 0.6, 100, 0.5)


@pytest.mark.parametrize(
    "compare, method",
    [("diff", "wald"), ("diff", "newcomb"), ("ratio", "log")],
)
def test_confint_2indep_empty_sample_deprecated(compare, method):
    count1, nobs1 = np.array([12, 0, 7]), np.array([20, 0, 20])
    kwds = {"compare": compare, "method": method}
    with pytest.warns(FutureWarning, match="nobs1=0 and nobs2=0"):
        res = confint_proportions_2indep(count1, nobs1, 5, 25, **kwds)
    expected = confint_proportions_2indep(count1[[0, 2]], nobs1[[0, 2]], 5, 25, **kwds)
    res = np.asarray(res)
    assert np.isnan(res[:, 1]).all()
    assert_allclose(res[:, [0, 2]], expected, rtol=1e-13)
    with pytest.raises(ValueError, match="must be positive"):
        confint_proportions_2indep(0, 0, 5, 25, **kwds)
    with pytest.raises(ValueError, match="must be positive"):
        confint_proportions_2indep(np.array([1, 12]), nobs1[:2], 5, 25, **kwds)


@pytest.mark.parametrize(
    "compare, method",
    [
        ("diff", "agresti-caffo"),
        ("diff", "score"),
        ("ratio", "log-adjusted"),
        ("odds-ratio", "logit"),
        ("odds-ratio", "logit-adjusted"),
    ],
)
def test_confint_2indep_empty_sample_raises(compare, method):
    # pseudo counts gave an interval without data, "logit" raises as for
    # other zero cells
    with pytest.raises(ValueError, match=r"must be positive|strictly between"):
        confint_proportions_2indep(
            np.array([12, 0]),
            np.array([20, 0]),
            5,
            25,
            compare=compare,
            method=method,
        )


@pytest.mark.parametrize(
    "compare, method",
    [
        ("diff", "wald"),
        ("diff", "agresti-caffo"),
        ("ratio", "log"),
        ("odds-ratio", "logit-adjusted"),
    ],
)
@pytest.mark.parametrize("container", [np.array, pd.Series])
def test_confint_2indep_array_alpha_deprecated(container, compare, method):
    alpha = np.array([0.05, 0.1])
    kwds = {"compare": compare, "method": method}
    with pytest.warns(FutureWarning, match="array alpha"):
        res = confint_proportions_2indep(12, 20, 5, 25, alpha=container(alpha), **kwds)
    expected = [
        confint_proportions_2indep(12, 20, 5, 25, alpha=a, **kwds) for a in alpha
    ]
    assert_allclose(res, np.array(expected).T, rtol=1e-13)
    with pytest.raises(ValueError, match="alpha must be in the range"):
        confint_proportions_2indep(
            12, 20, 5, 25, alpha=container([0.05, 1.0]), **kwds
        )
    for alpha in [0, 1, True]:
        with pytest.raises((TypeError, ValueError), match="alpha"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                confint_proportions_2indep(12, 20, 5, 25, alpha=alpha, **kwds)


@pytest.mark.parametrize("value", [0, 0.05])
@pytest.mark.parametrize("arg", ["diff", "prop2"])
def test_power_proportions_2indep_nan_element_deprecated(arg, value):
    kwds = {"diff": 0.2, "prop2": 0.5}
    expected = power_proportions_2indep(0.2, 0.5, 100, value=value).power
    kwds[arg] = np.array([kwds[arg], np.nan])
    res = _deprecated(
        power_proportions_2indep,
        nobs1=100,
        value=value,
        match="nan element of diff or prop2",
        **kwds,
    )
    assert_allclose(res.power[0], expected, rtol=1e-13)
    assert np.isnan(res.power[1])
    for bad in [np.nan, np.array([np.nan, np.nan]), np.array([np.nan, 0.9])]:
        kwds[arg] = bad
        with pytest.raises(ValueError, match="must"):
            power_proportions_2indep(nobs1=100, value=value, **kwds)


@pytest.mark.parametrize("value", [0, 0.05])
@pytest.mark.parametrize("arg", ["diff", "prop2", "power"])
def test_samplesize_proportions_2indep_nan_element_deprecated(arg, value):
    kwds = {"diff": 0.2, "prop2": 0.5, "power": 0.8}
    expected = samplesize_proportions_2indep_onetail(value=value, **kwds)
    kwds[arg] = np.array([kwds[arg], np.nan])
    res = _deprecated(
        samplesize_proportions_2indep_onetail,
        value=value,
        match="nan element",
        **kwds,
    )
    assert_allclose(res[0], expected, rtol=1e-13)
    assert np.isnan(res[1])
    for bad in [np.nan, np.array([np.nan, np.nan])]:
        kwds[arg] = bad
        with pytest.raises(ValueError, match="must"):
            samplesize_proportions_2indep_onetail(value=value, **kwds)


@pytest.mark.parametrize("alpha", [0, 1])
@pytest.mark.parametrize("low, upp", [(0.0, 0.5), (0.5, 1.0), (0.0, 1.0)])
@pytest.mark.parametrize("dist", ["norm", "binom"])
def test_power_ztost_prop_alpha_limits_no_variance_raises(alpha, low, upp, dist):
    # the power would be nan, no warning may go with it
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        with pytest.raises(ValueError, match="alpha must be in the range"):
            smprop.power_ztost_prop(low, upp, 100, 0.25, alpha=alpha, dist=dist)


def test_proportion_confint_agresti_coull_no_data_alpha_one_raises():
    with pytest.raises(ValueError):
        proportion_confint(0, 0, alpha=1, method="agresti_coull")


@pytest.mark.parametrize(
    "count, low, upp, prop_var",
    [
        (0, -0.1, 0.0, "sample"),
        (0, 0.0, 0.0, "limits"),
        (50, 1.0, 1.1, "sample"),
    ],
)
def test_proportions_ztost_deprecated_limits_nan_raises(count, low, upp, prop_var):
    # the p-value would be nan
    with pytest.raises(ValueError, match="the test is undefined"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            smprop.proportions_ztost(count, 50, low, upp, prop_var=prop_var)


@pytest.mark.parametrize("alpha", [True, False, np.True_])
@pytest.mark.parametrize(
    "func",
    [
        lambda a: proportion_confint(3, 10, alpha=a),
        lambda a: proportion_confint(3, 10, alpha=a, method="beta"),
        lambda a: smprop.power_ztost_prop(0.4, 0.6, 100, 0.5, alpha=a),
    ],
    ids=["normal", "beta", "ztost"],
)
def test_alpha_bool_raises(func, alpha):
    with pytest.raises(ValueError, match="alpha must be in the range"):
        func(alpha)


@pytest.mark.parametrize("container", [np.array, pd.Series])
def test_confint_2indep_empty_sample_keeps_pandas(container):
    # the index comes from the only pandas argument
    nobs1 = pd.Series([0, 10], index=["a", "b"])
    with pytest.warns(FutureWarning, match="nobs1=0 and nobs2=0"):
        low, upp = confint_proportions_2indep(container([0, 5]), nobs1, 3, 10)
    expected = confint_proportions_2indep(5, 10, 3, 10)
    for res, value in zip((low, upp), expected, strict=True):
        assert isinstance(res, pd.Series)
        assert list(res.index) == ["a", "b"]
        assert np.isnan(res["a"])
        assert_allclose(res["b"], value, rtol=1e-13)


def test_proportions_ztost_two_sample_limits():
    # limits of two samples are differences, three margins broadcast with the
    # two samples of count
    margin = np.array([0.1, 0.2, 0.3])
    res = smprop.proportions_ztost([10, 12], [100, 100], -margin, margin)
    expected = [
        smprop.proportions_ztost([10, 12], [100, 100], -m, m)[0] for m in margin
    ]
    assert_allclose(res[0], expected, rtol=1e-13)
    # nan, without an error or a deprecation
    res = smprop.proportions_ztost([0, 0], [10, 10], -0.1, 0.0)
    assert np.isnan(res[0])


@pytest.mark.parametrize(
    "func",
    [
        lambda: smprop.proportion_confint(3, 10, alpha=np.array([0.05, 0.1])),
        lambda: smprop.binom_test(0, 0, alternative="larger"),
        # reaches binom_test with nobs=0, the p-value was 2
        lambda: nonequivalence_poisson_2indep(
            0, 10.0, 0, 12.0, 0.5, 2.0, method="exact-cond"
        ),
        lambda: smprop.binom_test(np.array([3, 0]), np.array([10, 0])),
        lambda: smprop.binom_tost_reject_interval(0.5, 0.5, 100),
        lambda: smprop.power_ztost_prop(0.5, 0.5, 100, 0.5),
        lambda: smprop.proportions_chisquare_allpairs([3, 0, 5], [10, 0, 12]),
        lambda: smprop.proportions_ztost(5, 10, 0.5, 1, prop_var="limits"),
        lambda: smprop.power_proportions_2indep(0.1, 0.4, 50, alpha=1),
        lambda: smprop.confint_proportions_2indep(
            np.array([0, 5]), 10, 3, 10, compare="odds-ratio", method="logit"
        ),
    ],
    ids=[
        "confint-array-alpha",
        "binom_test-no-data",
        "binom_test-some-no-data",
        "rates-no-data",
        "tost-reject-equal-limits",
        "ztost-prop-equal-limits",
        "chisquare-pairs-empty",
        "ztost-upp-one",
        "power-2indep-alpha-one",
        "confint-2indep-logit-zero",
    ],
)
def test_inputs_without_a_right_result_raise(func):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        with pytest.raises((TypeError, ValueError)):
            func()
