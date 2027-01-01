import itertools
import json
from pathlib import Path
import warnings

import numpy as np
from numpy.polynomial.hermite_e import hermeval
import numpy.testing as npt
from numpy.testing import assert_allclose, assert_equal
import pytest
from scipy import integrate, stats
from scipy.special import factorial, factorial2, gamma

from statsmodels.distributions.edgeworth import (
    ExpandedNormal,
    _faa_di_bruno_partitions,
    cumulant_from_moments,
)
from statsmodels.stats.moment_helpers import mc2cum, mnc2cum

# see results/generate_results_distributions.R
RESULTS_R = json.loads(
    (Path(__file__).parent / "results" / "results_distributions_r.json").read_text()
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


def _edgeworth_pdf_reference(x, cum):
    # Edgeworth expansion of the pdf, written as
    #   exp(sum_j kappa_j / j! (-D)**j) phi
    # with (-D)**n phi = He_n phi, kept through the terms of order
    # n**(-(len(cum) - 2) / 2). Every kappa_j (j >= 3) of the standardized
    # variable is of order n**(-(j - 2) / 2). The sum runs over all counts
    # k_j of the cumulants j = 3, ..., len(cum) with sum((j - 2) * k_j) at most
    # len(cum) - 2: no integer partitions are needed.
    ncum = len(cum)
    mu, sigma = cum[0], np.sqrt(cum[1])
    z = (np.asarray(x, dtype=float) - mu) / sigma
    orders = range(3, ncum + 1)
    max_counts = [(ncum - 2) // (j - 2) for j in orders]
    total = 0.0
    for counts in itertools.product(*[range(m + 1) for m in max_counts]):
        if sum((j - 2) * k for j, k in zip(orders, counts, strict=True)) > ncum - 2:
            continue
        coef = 1.0
        degree = 0
        for j, k in zip(orders, counts, strict=True):
            kappa = cum[j - 1] / sigma**j
            coef *= (kappa / factorial(j)) ** k / factorial(k)
            degree += j * k
        total = total + coef * hermeval(z, [0] * degree + [1])
    return total * stats.norm.pdf(z) / sigma


@pytest.mark.filterwarnings("ignore:cumulant_from_moments is deprecated:FutureWarning")
class TestCumulants:
    def test_badvalues(self):
        with pytest.raises(ValueError):
            cumulant_from_moments([1, 2, 3], 0)
        with pytest.raises(ValueError):
            cumulant_from_moments([1, 2, 3], 4)

    def test_beyond_fourth_not_implemented(self):
        # the cumulants are available up to the 4th, with enough moments
        with pytest.raises(NotImplementedError, match="not yet implemented"):
            cumulant_from_moments([1, 2, 3, 4, 5], 5)

    @pytest.mark.parametrize("convert", [list, tuple, np.asarray])
    def test_gamma_raw_and_central_moments(self, convert):
        # cumulants of gamma(a, scale=s): kappa_n = a * (n - 1)! * s**n
        a, s = 2.5, 1.5
        raw = [stats.gamma.moment(n, a, scale=s) for n in range(1, 5)]
        mean = raw[0]
        central = [stats.gamma.moment(n, a, loc=-mean, scale=s) for n in range(1, 5)]
        assert_allclose(central[0], 0, atol=1e-12)  # mean of a centered variable
        expected = [a * factorial(n - 1) * s**n for n in range(1, 5)]
        for n in range(1, 5):
            assert_allclose(cumulant_from_moments(convert(raw), n), expected[n - 1])
        # central moments (the first one is zero) give the same cumulants but
        # the first: the mean has been subtracted
        for n in range(2, 5):
            assert_allclose(
                cumulant_from_moments(convert(central), n), expected[n - 1]
            )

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

    def test_deprecated(self):
        # the replacements in moment_helpers give the same cumulants, also
        # of the higher orders that cumulant_from_moments does not have
        a, s = 2.5, 1.5
        raw = [stats.gamma.moment(n, a, scale=s) for n in range(1, 6)]
        with pytest.warns(FutureWarning, match="cumulant_from_moments is deprecated"):
            kappa = [cumulant_from_moments(raw, n) for n in range(1, 5)]
        expected = [a * factorial(n - 1) * s**n for n in range(1, 6)]
        assert_allclose(kappa, expected[:4])
        assert_allclose(mnc2cum(raw), expected)
        central = [stats.gamma.moment(n, a, loc=-raw[0], scale=s) for n in range(1, 6)]
        assert_allclose(mc2cum([raw[0], *central[1:]]), expected)


class TestExpandedNormal:
    def test_too_few_cumulants(self):
        with pytest.raises(ValueError):
            ExpandedNormal([1])

    def test_cumulant_limit(self):
        # up to six cumulants (the expansion through order n**(-2)) are
        # implemented, more raise
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ExpandedNormal([0.0, 1.0, 0.1, 0.1, 0.1, 0.1])
            with pytest.raises(NotImplementedError, match="not yet implemented"):
                ExpandedNormal([0.0, 1.0, 0.1, 0.1, 0.1, 0.1, 0.1])

    @pytest.mark.parametrize(
        "cum",
        [
            [0.5, 2.0],
            [0.5, 2.0, 0.3],
            [0.5, 2.0, 0.3, 0.4],
            [-1.0, 0.7, 0.05, 0.03, -0.02],
            [2.0, 1.5, 0.1, 0.1, 0.05, 0.02],
            # Poisson with rate 16 (all cumulants are 16), as an ndarray
            16 * np.ones(4),
        ],
        ids=["2", "3", "4", "5", "6", "poisson"],
    )
    def test_pdf_cdf_against_expansion(self, cum):
        # pdf: the Hermite expansion written out term by term, which does not
        # use integer partitions. cdf, sf: integral of that pdf.
        cum = np.asarray(cum, dtype=float)
        sigma = np.sqrt(cum[1])
        x = cum[0] + sigma * np.linspace(-2.5, 2.5, 5)
        with warnings.catch_warnings():
            # the pdf of some of these has zeros, which is warned about
            warnings.simplefilter("ignore", RuntimeWarning)
            ne = ExpandedNormal(cum)

        pdf_expected = _edgeworth_pdf_reference(x, cum)
        assert_allclose(ne.pdf(x), pdf_expected, rtol=1e-10, atol=1e-14)

        # the lower limit is below the point where the density is 1e-12
        low = cum[0] - 12 * sigma
        cdf_expected = np.array(
            [
                integrate.quad(_edgeworth_pdf_reference, low, xi, args=(cum,))[0]
                for xi in x
            ]
        )
        # quad's own error is about 1e-10 here, cdf values are about 0.01-1
        assert_allclose(ne.cdf(x), cdf_expected, rtol=1e-7, atol=1e-9)
        assert_allclose(ne.sf(x), 1 - cdf_expected, rtol=1e-7, atol=1e-9)

    def test_poisson_ndarray_cumulants(self):
        # The cumulants of the Poisson distribution are all equal to the
        # rate. The pdf of the 4th order expansion is close to the pmf and
        # does not depend on the container of the cumulants (it was far off
        # for an ndarray, the cumulants were modified in place).
        rate = 16
        ne_array = ExpandedNormal(rate * np.ones(4))
        ne_list = ExpandedNormal([rate] * 4)
        x = np.arange(6, 27)
        assert_allclose(ne_array.pdf(x), ne_list.pdf(x), rtol=1e-12)
        # Edgeworth is an approximation of the pmf by a density: tolerance of
        # 3%: the difference is at most 0.2% within one standard deviation of
        # the mean and at most 1.6% out to 2.5 standard deviations (6 to 26)
        assert_allclose(ne_array.pdf(x), stats.poisson.pmf(x, rate), rtol=0.03)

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


@pytest.mark.parametrize("mean, scale", [(0, 1), (10, 1), (-3, 5), (2, 0.1)])
def test_expanded_normal_zeros_warning(mean, scale):
    # The roots were standardized twice, so that the warning and the reported
    # zeros depended on the mean and the variance
    from statsmodels.distributions.edgeworth import ExpandedNormal

    # the third cumulant scales with scale ** 3
    cum = [mean, scale**2, 1.5 * scale**3, 0]
    with pytest.warns(RuntimeWarning, match="PDF has zeros") as record:
        dist = ExpandedNormal(cum)
    message = str(record[0].message)
    zeros = np.fromstring(message[message.index("[") + 1 : -1], sep=" ")
    assert len(zeros) > 0
    # printed with 8 decimals
    npt.assert_allclose(dist.pdf(zeros) * scale, 0, atol=1e-5)
    npt.assert_array_less(np.abs(zeros - mean), 4 * scale)
    # the pdf is negative on one side of a zero
    assert dist.pdf(mean + scale * np.linspace(-4, 4, 1001)).min() < 0


@pytest.mark.parametrize("mean, scale", [(0, 1), (10, 1), (-3, 5)])
def test_expanded_normal_no_zeros_no_warning(mean, scale):
    from statsmodels.distributions.edgeworth import ExpandedNormal

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dist = ExpandedNormal([mean, scale**2, 0.1 * scale**3, 0.1 * scale**4])
    assert dist.pdf(mean + scale * np.linspace(-4, 4, 1001)).min() > 0
@pytest.mark.parametrize("res", RESULTS_R["edgeworth"], ids=lambda r: str(r["cum"]))
# whether the density has zeros is not of interest here
@pytest.mark.filterwarnings("ignore:PDF has zeros:RuntimeWarning")
def test_expanded_normal_r(res):
    # R PDQutils: dapx_edgeworth, papx_edgeworth
    dist = ExpandedNormal(res["cum"])
    x = res["x"]
    assert_allclose(dist.pdf(x), res["pdf"], rtol=1e-11)
    # PDQutils truncates the cdf and sf to [0, 1], the series can be outside of
    # it. atol: tail probabilities are sums of larger terms
    assert_allclose(np.clip(dist.cdf(x), 0, 1), res["cdf"], rtol=1e-11, atol=1e-14)
    assert_allclose(np.clip(dist.sf(x), 0, 1), res["sf"], rtol=1e-11, atol=1e-14)


def test_expanded_normal_eql_r():
    # R EQL: edgeworth, up to four cumulants
    res = RESULTS_R["edgeworth_eql"]
    assert_allclose(ExpandedNormal(res["cum"]).pdf(res["x"]), res["pdf"], rtol=1e-11)
