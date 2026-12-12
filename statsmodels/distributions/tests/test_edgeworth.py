import warnings

import numpy as np
import numpy.testing as npt
from numpy.testing import assert_allclose, assert_equal
import pytest
from scipy import stats
from scipy.special import factorial, factorial2, gamma

from statsmodels.distributions.edgeworth import (
    ExpandedNormal,
    _faa_di_bruno_partitions,
    cumulant_from_moments,
)


class TestFaaDiBruno:
    def test_neg_arg(self):
        with pytest.raises(ValueError):
            _faa_di_bruno_partitions(-1)
        with pytest.raises(ValueError):
            _faa_di_bruno_partitions(0)

    def test_small_vals(self):
        for n in range(1, 5):
            for ks in _faa_di_bruno_partitions(n):
                lhs = sum(m * k for (m, k) in ks)
                assert_equal(lhs, n)


def _norm_moment(n):
    # moments of N(0, 1)
    return (1 - n % 2) * factorial2(n - 1)


def _norm_cumulant(n):
    # cumulants of N(0, 1)
    try:
        return {1: 0, 2: 1}[n]
    except KeyError:
        return 0


def _chi2_moment(n, df):
    # (raw) moments of \chi^2(df)
    return (2**n) * gamma(n + df / 2.0) / gamma(df / 2.0)


def _chi2_cumulant(n, df):
    assert n > 0
    return 2 ** (n - 1) * factorial(n - 1) * df


class TestCumulants:
    def test_badvalues(self):
        with pytest.raises(ValueError):
            cumulant_from_moments([1, 2, 3], 0)
        with pytest.raises(ValueError):
            cumulant_from_moments([1, 2, 3], 4)

    def test_norm(self):
        N = 4
        momt = [_norm_moment(j + 1) for j in range(N)]
        for n in range(1, N + 1):
            kappa = cumulant_from_moments(momt, n)
            assert_allclose(kappa, _norm_cumulant(n), atol=1e-12)

    def test_chi2(self):
        N = 4
        df = 8
        momt = [_chi2_moment(j + 1, df) for j in range(N)]
        for n in range(1, N + 1):
            kappa = cumulant_from_moments(momt, n)
            assert_allclose(kappa, _chi2_cumulant(n, df))


class TestExpandedNormal:
    def test_too_few_cumulants(self):
        with pytest.raises(ValueError):
            ExpandedNormal([1])

    def test_coefficients(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            # 3rd order in n**(1/2)
            ne3 = ExpandedNormal([0.0, 1.0, 1.0])
            assert_allclose(ne3._coef, [1.0, 0.0, 0.0, 1.0 / 6])

            # 4th order in n**(1/2)
            ne4 = ExpandedNormal([0.0, 1.0, 1.0, 1.0])
            assert_allclose(
                ne4._coef, [1.0, 0.0, 0.0, 1.0 / 6, 1.0 / 24, 0.0, 1.0 / 72]
            )

            # 5th order
            ne5 = ExpandedNormal([0.0, 1.0, 1.0, 1.0, 1.0])
            assert_allclose(
                ne5._coef,
                [
                    1.0,
                    0.0,
                    0.0,
                    1.0 / 6,
                    1.0 / 24,
                    1.0 / 120,
                    1.0 / 72,
                    1.0 / 144,
                    0.0,
                    1.0 / 1296,
                ],
            )

            # adding trailing zeroes increases the order
            ne33 = ExpandedNormal([0.0, 1.0, 1.0, 0.0])
            assert_allclose(ne33._coef, [1.0, 0.0, 0.0, 1.0 / 6, 0.0, 0.0, 1.0 / 72])

    def test_normal(self):
        # with two cumulants, it's just a gaussian
        ne2 = ExpandedNormal([3, 4])
        x = np.linspace(-2.0, 2.0, 100)
        assert_allclose(ne2.pdf(x), stats.norm.pdf(x, loc=3, scale=2))

    @pytest.mark.parametrize(
        "kind", ["tuple", "array", "column", "series", "labelled series"]
    )
    def test_cum_array_like(self, kind):
        # cum is array_like: a Series with labels has no keys 0 and 1
        import pandas as pd

        cum = [1.0, 2.0, 0.3, 0.2]
        converted = {
            "tuple": tuple(cum),
            "array": np.array(cum),
            "column": np.array(cum)[:, None],
            "series": pd.Series(cum),
            "labelled series": pd.Series(cum, index=["mean", "var", "k3", "k4"]),
        }[kind]
        x = np.linspace(-2.0, 4.0, 7)
        expected = ExpandedNormal(cum)
        res = ExpandedNormal(converted)
        assert_allclose(res.pdf(x), expected.pdf(x), rtol=1e-12)
        assert_allclose(res.cdf(x), expected.cdf(x), rtol=1e-12)

    @pytest.mark.parametrize(
        "cum, match",
        [
            (np.ones((2, 3)), "cum is required to have ndim 1"),
            (1.0, "At least two"),
        ],
    )
    def test_cum_bad_shape(self, cum, match):
        with pytest.raises(ValueError, match=match):
            ExpandedNormal(cum)

    def test_chi2_moments(self):
        # construct the expansion for \chi^2
        N, df = 6, 15
        cum = [_chi2_cumulant(n + 1, df) for n in range(N)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ne = ExpandedNormal(cum, name="edgw_chi2")

        # compare the moments
        assert_allclose(
            [_chi2_moment(n, df) for n in range(N)], [ne.moment(n) for n in range(N)]
        )

        # compare the pdf [fragile!]
        # this one is actually not a very good test: there is, strictly
        # speaking, no guarantee that the pdfs match point-by-point
        # m, s = df, np.sqrt(df)
        # x = np.linspace(m - s, m + s, 10)
        # assert_allclose(ne.pdf(x), stats.chi2.pdf(x, df),
        #        atol=1e-4, rtol=1e-5)

        # pdf-cdf roundtrip
        check_pdf(ne, arg=(), msg="")

        # cdf-ppf roundtrip
        check_cdf_ppf(ne, arg=(), msg="")

        # cdf + sf == 1
        check_cdf_sf(ne, arg=(), msg="")

        # generate rvs & run a KS test
        rs = np.random.RandomState(765456)
        rvs = ne.rvs(size=500, random_state=rs)
        check_distribution_rvs(ne, args=(), alpha=0.01, rvs=rvs)

    def test_pdf_no_roots(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            ExpandedNormal([0, 1])
            ExpandedNormal([0, 1, 0.1, 0.1])

    def test_pdf_has_roots(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(RuntimeWarning):
                ExpandedNormal([0, 1, 101])


# stolen verbatim from scipy/stats/tests/test_continuous_extra.py
DECIMAL = 8


def check_pdf(distfn, arg, msg):
    # compares pdf at median with numerical derivative of cdf
    median = distfn.ppf(0.5, *arg)
    eps = 1e-6
    pdfv = distfn.pdf(median, *arg)
    if (pdfv < 1e-4) or (pdfv > 1e4):
        # avoid checking a case where pdf is close to zero
        # or huge (singularity)
        median = median + 0.1
        pdfv = distfn.pdf(median, *arg)
    cdfdiff = (
        (distfn.cdf(median + eps, *arg) - distfn.cdf(median - eps, *arg)) / eps / 2.0
    )
    # replace with better diff and better test (more points),
    # actually, this works pretty well
    npt.assert_almost_equal(
        pdfv, cdfdiff, decimal=DECIMAL, err_msg=msg + " - cdf-pdf relationship"
    )


def check_cdf_ppf(distfn, arg, msg):
    values = [0.001, 0.5, 0.999]
    npt.assert_almost_equal(
        distfn.cdf(distfn.ppf(values, *arg), *arg),
        values,
        decimal=DECIMAL,
        err_msg=msg + " - cdf-ppf roundtrip",
    )


def check_cdf_sf(distfn, arg, msg):
    values = [0.001, 0.5, 0.999]
    npt.assert_almost_equal(
        distfn.cdf(values, *arg),
        1.0 - distfn.sf(values, *arg),
        decimal=DECIMAL,
        err_msg=msg + " - sf+cdf == 1",
    )


def check_distribution_rvs(distfn, args, alpha, rvs):
    # signature changed to avoid calling a distribution by name
    # test from scipy.stats.tests
    # this version reuses existing random variables
    D, pval = stats.kstest(rvs, distfn.cdf, args=args, N=1000)
    if pval < alpha:
        D, pval = stats.kstest(distfn.rvs, distfn.cdf, args=args, N=1000)
        assert pval > alpha, f"D = {D}; pval = {pval}; alpha = {alpha}; args = {args}"


def test_ndarray_cumulants_match_list_and_are_not_mutated():
    # _compute_coefs_pdf used to scale an np.asarray view of the cumulants in
    # place: after the j=1 step the caller's variance had been overwritten with
    # 1.0, so every higher cumulant was scaled by the wrong factor and the
    # resulting pdf/cdf were nonsense (and differed from the list-input path).
    cum = [12.0, 24.0, 96.0, 576.0]  # chi2(12): mean, variance, 3rd/4th cumulants
    from statsmodels.distributions.edgeworth import ExpandedNormal

    x = np.linspace(2.0, 10.0, 5)

    # the Edgeworth pdf of chi2(12) has real zeros within 4 sigma
    with pytest.warns(RuntimeWarning, match="PDF has zeros"):
        en_list = ExpandedNormal(cum)
    cum_arr = np.array(cum, dtype=float)
    with pytest.warns(RuntimeWarning, match="PDF has zeros"):
        en_arr = ExpandedNormal(cum_arr)

    assert_equal(cum_arr, np.array(cum), err_msg="caller's cumulant array was mutated")
    assert en_arr.pdf(x).shape == en_list.pdf(x).shape
    npt.assert_allclose(en_arr.pdf(x), en_list.pdf(x), rtol=1e-10)
    npt.assert_allclose(en_arr.cdf(x), en_list.cdf(x), rtol=1e-10)
