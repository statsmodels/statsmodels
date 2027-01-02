from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_equal
import pandas as pd
import pytest

import statsmodels.api as sm
from statsmodels.stats import knockoff_regeffects as kr
from statsmodels.stats._knockoff import (
    RegressionFDR,
    _design_knockoff_equi,
    _design_knockoff_sdp,
)

try:
    import cvxopt  # noqa:F401

    has_cvxopt = True
except ImportError:
    has_cvxopt = False

requires_cvxopt = pytest.mark.skipif(not has_cvxopt, reason="requires cvxopt")
design_methods = ["equi", pytest.param("sdp", marks=requires_cvxopt)]


def test_equi():
    # Test the structure of the equivariant knockoff construction.

    rs = np.random.RandomState(2342)
    exog = rs.normal(size=(10, 4))

    exog1, exog2, sl = _design_knockoff_equi(exog, rng=rs)

    exoga = np.concatenate((exog1, exog2), axis=1)

    gmat = np.dot(exoga.T, exoga)

    cm1 = gmat[0:4, 0:4]
    cm2 = gmat[4:, 4:]
    cm3 = gmat[0:4, 4:]

    assert_allclose(cm1, cm2, rtol=1e-4, atol=1e-4)
    assert_allclose(cm1 - cm3, np.diag(sl * np.ones(4)), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("nobs", [9, 10])
def test_equi_needs_twice_as_many_observations_as_variables(nobs):
    # The equi-correlated construction of Barber and Candes needs n >= 2p:
    # the knockoffs are built in the orthogonal complement of the p columns.
    rs = np.random.default_rng(9283)
    exog = rs.normal(size=(nobs, 5))
    endog = rs.normal(size=nobs)
    if nobs < 10:
        with pytest.raises(ValueError, match="n >= 2\\*p"):
            RegressionFDR(endog, exog, kr.CorrelationEffects(), rng=rs)
    else:
        kn = RegressionFDR(endog, exog, kr.CorrelationEffects(), rng=rs)
        # standardized columns and knockoffs with the same Gram matrix
        gram = kn.exog.T @ kn.exog
        assert_allclose(gram[:5, :5], gram[5:, 5:], rtol=1e-8, atol=1e-10)
        assert_allclose(np.diag(gram), np.ones(10), rtol=1e-10)


@pytest.mark.skipif(has_cvxopt, reason="cvxopt is installed")
def test_sdp_without_cvxopt_raises():
    rs = np.random.default_rng(2342)
    exog = rs.normal(size=(20, 4))
    endog = rs.normal(size=20)
    with pytest.raises(ValueError, match="require installation of cvxopt"):
        RegressionFDR(endog, exog, kr.OLSEffects(), design_method="sdp", rng=rs)


def test_dataframe_exog_names():
    # Column names of a DataFrame label the results; the values are those of
    # the same data as an ndarray, which is labeled x0, x1, ...
    rs = np.random.default_rng(3811)
    x = rs.normal(size=(60, 4))
    y = x[:, 0] + rs.normal(size=60)
    names = ["income", "age", "height", "weight"]

    kn_df = RegressionFDR(y, pd.DataFrame(x, columns=names), kr.OLSEffects(), rng=12)
    kn_arr = RegressionFDR(y, x, kr.OLSEffects(), rng=12)

    assert list(kn_df.fdr_df.index) == names
    assert list(kn_arr.fdr_df.index) == ["x0", "x1", "x2", "x3"]
    assert_allclose(kn_df.stats, kn_arr.stats, rtol=1e-12)
    assert_allclose(kn_df.fdr_df.to_numpy(), kn_arr.fdr_df.to_numpy(), rtol=1e-12)
    summ = kn_df.summary().as_text()
    assert "Regression FDR results" in summ
    for name in names:
        assert name in summ


@requires_cvxopt
def test_sdp():
    # Test the structure of the SDP knockoff construction.

    rs = np.random.RandomState(2342)
    exog = rs.normal(size=(10, 4))

    exog1, exog2, sl = _design_knockoff_sdp(exog, rng=rs)

    exoga = np.concatenate((exog1, exog2), axis=1)

    gmat = np.dot(exoga.T, exoga)

    cm1 = gmat[0:4, 0:4]
    cm2 = gmat[4:, 4:]
    cm3 = gmat[0:4, 4:]

    assert_allclose(cm1, cm2, rtol=1e-4, atol=1e-4)
    assert_allclose(cm1 - cm3, np.diag(sl * np.ones(4)), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "corr, seed", [(0.0, 31), (0.0, 60), (0.0, 196), (0.0, 299), (0.6, 70), (0.6, 377)]
)
def test_equi_repeated_eigenvalues(corr, seed):
    # Designs with a repeated eigenvalue of x'x: orthonormal columns
    # (eigenvalue 1) and equicorrelated columns with correlation 0.6
    # (eigenvalue 0.4, p - 1 times). The general eigenvalue solver can return
    # repeated eigenvalues as complex pairs with a tiny imaginary part, which
    # raised RuntimeError. Which seeds do that depends on LAPACK; these cover
    # Windows and Linux builds of NumPy 1.23 to 2.5. The knockoffs are real,
    # s = min(2 * (1 - corr), 1), and [X X_k]'[X X_k] has the blocks Sigma
    # and Sigma - s I.
    p = 6
    sigma = (1 - corr) * np.eye(p) + corr
    rs = np.random.default_rng(seed)
    a = rs.normal(size=(30, p))
    # centered columns, so that centering in RegressionFDR keeps x'x
    q, _ = np.linalg.qr(a - a.mean(0))
    x = q @ np.linalg.cholesky(sigma).T
    y = x[:, 0] + rs.normal(size=30)
    kn = RegressionFDR(y, x, kr.OLSEffects(), rng=rs)
    assert kn.exog.dtype == np.float64
    cross = sigma - min(2 * (1 - corr), 1) * np.eye(p)
    expected = np.block([[sigma, cross], [cross, sigma]])
    # atol: some elements are zero up to rounding
    assert_allclose(kn.exog.T @ kn.exog, expected, rtol=1e-10, atol=1e-10)


def test_threshold():
    # The knockoff threshold of Barber and Candes (2015) is the smallest t
    # among the nonzero |W_j| with #{j: W_j <= -t} / max(1, #{j: W_j >= t})
    # at most the target FDR q.
    #
    # Statistics given in advance: with W = (-0.1, 10, 11, ..., 30) and
    # q = 0.1, t = 0.1 has the estimated FDR 1 / 21, so the threshold is 0.1
    # and the 21 positive statistics are selected. The smallest statistic,
    # -0.1, was returned, which selected all 22 variables. With q = 0.04,
    # 1 / 21 is too large, and the next candidate, 10, has the estimate 0.
    # A zero statistic is not a candidate: t = 0 would have the estimate
    # 2 / 22 <= 0.1 and select the zero as well. With W = (-5, 2, 6, ..., 14),
    # the estimate at t = 2 is 1 / 10, counting W = 2 itself in #{W_j >= t},
    # so the threshold for q = 0.105 is 2. Without counting it, the estimates
    # at t = 2 and t = 5 would be 1 / 9 and the threshold 6.
    class FixedEffects(kr.RegressionEffects):
        def __init__(self, stats):
            self._stats = stats

        def stats(self, parent):
            return self._stats

    cases = [
        (np.r_[-0.1, np.arange(10.0, 31.0)], {0.1: 0.1, 0.04: 10}, 21),
        (np.r_[-0.1, 0.0, np.arange(10.0, 31.0)], {0.1: 0.1, 0.04: 10}, 21),
        (np.r_[-5.0, 2.0, np.arange(6.0, 15.0)], {0.105: 2}, 10),
    ]
    for stats, thresholds, n_selected in cases:
        rs = np.random.default_rng(4588)
        x = rs.normal(size=(50, len(stats)))
        kn = RegressionFDR(rs.normal(size=50), x, FixedEffects(stats), rng=rs)
        for tfdr, expected in thresholds.items():
            assert kn.threshold(tfdr) == expected
        assert np.sum(kn.stats >= kn.threshold(max(thresholds))) == n_selected

    # OLS statistics of 15 signals and 15 noise variables, against the
    # estimated FDR computed from its definition at every candidate t.
    rs = np.random.default_rng(4589)
    n, p, npos, es = 300, 30, 15, 6.0
    x = rs.normal(size=(n, p))
    x /= np.sqrt(np.sum(x * x, 0))
    coeff = es * (-1.0) ** np.arange(npos)
    y = x[:, :npos].dot(coeff) + rs.normal(size=n)

    kn = RegressionFDR(y, x, kr.OLSEffects(), rng=rs)
    w = kn.stats
    candidates = np.unique(np.abs(w[w != 0]))

    def fdr_estimate(t):
        return np.sum(w <= -t) / max(1, np.sum(w >= t))

    # A negative target FDR is never met. Any target is met by the smallest
    # candidate if it is large enough; that was the smallest statistic, a
    # negative one here.
    assert np.min(w) < 0
    assert kn.threshold(-1.0) == np.inf
    assert kn.threshold(1e6) == candidates[0]

    tfdr = 0.1
    tr = kn.threshold(tfdr)
    assert tr in candidates
    assert fdr_estimate(tr) <= tfdr
    assert all(fdr_estimate(t) > tfdr for t in candidates[candidates < tr])


@pytest.mark.parametrize("convert", [list, tuple])
def test_exog_sequences(convert):
    # array_like exog: lists and tuples raised AttributeError (exog.shape)
    rs = np.random.default_rng(1832)
    x = rs.normal(size=(40, 3))
    y = x[:, 0] + rs.normal(size=40)
    kn_arr = RegressionFDR(y, x, kr.OLSEffects(), rng=5)
    kn = RegressionFDR(y, convert(map(convert, x)), kr.OLSEffects(), rng=5)
    assert_allclose(kn.stats, kn_arr.stats, rtol=1e-12)
    assert_allclose(kn.fdr, kn_arr.fdr, rtol=1e-12)
    assert list(kn.fdr_df.index) == ["x0", "x1", "x2"]


def test_exog_one_dimensional():
    # A 1-d exog is a single variable. The equi-correlated knockoff of one
    # standardized column x has s = 1: it is orthogonal to x with unit norm,
    # and the correlation statistic is |x'y| - |x_k'y|.
    rs = np.random.default_rng(1833)
    x = rs.normal(size=30)
    y = 2 * x + rs.normal(size=30)
    kn = RegressionFDR(y, x, kr.CorrelationEffects(), rng=6)
    assert kn.exog.shape == (30, 2)
    xc = x - x.mean()
    assert_allclose(kn.exog[:, 0], xc / np.linalg.norm(xc), rtol=1e-12)
    gram = kn.exog.T @ kn.exog
    # atol: the off-diagonal element is zero up to rounding
    assert_allclose(gram, np.eye(2), rtol=1e-12, atol=1e-12)
    yc = y - y.mean()
    expected = abs(kn.exog[:, 0] @ yc) - abs(kn.exog[:, 1] @ yc)
    assert_allclose(kn.stats, [expected], rtol=1e-12)
    assert list(kn.fdr_df.index) == ["x0"]


@pytest.mark.parametrize("method", design_methods)
def test_columns_with_nonzero_mean(method):
    # endog is centered, and the knockoffs are only exchangeable with the
    # columns if those are centered too. Means of the columns must not matter.
    rng = np.random.default_rng(2817)
    x = rng.standard_normal((60, 5))
    x -= x.mean(0)
    y = x[:, 0] - x[:, 1] + rng.standard_normal(60)
    shift = np.array([5.0, -2.0, 0.5, 10.0, 1.0])
    effects = kr.ForwardEffects(pursuit=False)
    expected = RegressionFDR(y, x, effects, rng=3, design_method=method)
    res = RegressionFDR(y, x + shift, effects, rng=3, design_method=method)
    assert_allclose(res.exog1, expected.exog1, rtol=0, atol=1e-12)
    assert_allclose(res.exog1.mean(0), 0, rtol=0, atol=1e-14)
    assert_array_equal(res.stats, expected.stats)
    assert_allclose(res.fdr, expected.fdr, rtol=1e-12)


@pytest.mark.parametrize("design", ["constant", "dummies"])
def test_design_with_constant_in_span(design):
    # a constant column and a full set of dummies cannot be centered without
    # losing rank
    rng = np.random.default_rng(2818)
    x = rng.standard_normal((60, 2))
    if design == "constant":
        x = np.column_stack([np.ones(60), x - x.mean(0)])
    else:
        dummies = np.eye(3)[np.arange(60) % 3]
        x = np.column_stack([dummies, x])
    y = rng.standard_normal(60)
    res = RegressionFDR(y, x, kr.OLSEffects(), rng=3)
    assert_allclose(res.exog1, x / np.linalg.norm(x, axis=0), rtol=1e-12)
    assert np.all(np.isfinite(res.stats))


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"design_method": "equivariant"}, ValueError, "design_method must be"),
        ({"design_method": "EQUI"}, ValueError, "design_method must be"),
        ({"design_method": 1}, TypeError, "design_method must be a string"),
        ({"method": "fdr"}, ValueError, "method must be 'knockoff'"),
        ({"design_methd": "sdp"}, TypeError, "unexpected keyword arguments"),
    ],
)
def test_invalid_options_raise(kwargs, error, match):
    # an unknown design_method raised UnboundLocalError, method and other
    # keyword arguments were ignored
    rs = np.random.default_rng(1834)
    x = rs.normal(size=(30, 3))
    y = rs.normal(size=30)
    with pytest.raises(error, match=match):
        RegressionFDR(y, x, kr.OLSEffects(), rng=rs, **kwargs)


@pytest.mark.parametrize("method", ["Knockoff", "KNOCKOFF"])
def test_method_other_case_warns(method):
    rng = np.random.default_rng(2)
    x = rng.standard_normal((60, 5))
    y = x[:, 0] * 2 + x[:, 1] + rng.standard_normal(60)
    expected = RegressionFDR(y, x, kr.CorrelationEffects(), rng=3)
    with pytest.warns(FutureWarning, match="will raise a ValueError"):
        res = RegressionFDR(
            y, x, kr.CorrelationEffects(), method=method, rng=3
        )
    assert_allclose(res.stats, expected.stats)
    assert_allclose(res.fdr, expected.fdr)


@pytest.mark.parametrize("p", [49, 50])
@pytest.mark.parametrize(
    "tester",
    [
        kr.CorrelationEffects(),
        kr.ForwardEffects(pursuit=False),
        kr.ForwardEffects(pursuit=True),
        kr.OLSEffects(),
        kr.RegModelEffects(sm.OLS),
        kr.RegModelEffects(sm.OLS, True, fit_kws={"L1_wt": 0, "alpha": 1}),
    ],
)
@pytest.mark.parametrize("method", design_methods)
def test_testers(p, tester, method):

    rs = np.random.RandomState(2432)
    n = 200

    y = rs.normal(size=n)
    x = rs.normal(size=(n, p))

    kn = RegressionFDR(y, x, tester, design_method=method, rng=rs)
    assert_equal(len(kn.stats), p)
    assert_equal(len(kn.fdr), p)
    kn.summary()  # smoke test


def _forward_selection_ranks(endog, exog, pursuit):
    # Forward selection: the next variable has the largest absolute inner
    # product with the residual. With pursuit, the residual is that of the
    # least squares regression on all selected variables, otherwise each
    # selected (unit norm) variable is regressed out of it marginally.
    nvar = exog.shape[1]
    resid = endog.copy()
    remaining = list(range(nvar))
    selected = []
    ranks = np.empty(nvar)
    for i in range(nvar):
        k = remaining[int(np.argmax([abs(resid @ exog[:, j]) for j in remaining]))]
        ranks[k] = nvar - i - 1
        remaining.remove(k)
        selected.append(k)
        if pursuit:
            xs = exog[:, selected]
            resid = endog - xs @ np.linalg.lstsq(xs, endog, rcond=None)[0]
        else:
            resid = resid - (resid @ exog[:, k]) * exog[:, k]
    r1, r2 = ranks[: nvar // 2], ranks[nvar // 2 :]
    return np.maximum(r1, r2) * np.sign(r1 - r2)


@pytest.mark.parametrize("pursuit", [False, True])
def test_forward_effects_selection_order(pursuit):
    # pursuit=True did not normalize the orthogonalized variables, so the
    # residual was not that of the full regression, and it orthogonalized the
    # columns of parent.exog in place.
    rs = np.random.default_rng(2817)
    n, p = 60, 8
    x = rs.normal(size=(n, p))
    y = x[:, :3] @ [1.0, -0.8, 0.6] + rs.normal(size=n)
    kn = RegressionFDR(y, x, kr.CorrelationEffects(), rng=rs)
    exog = kn.exog.copy()

    stats = kr.ForwardEffects(pursuit=pursuit).stats(kn)

    assert_equal(kn.exog, exog)
    expected = _forward_selection_ranks(kn.endog, exog, pursuit)
    assert_equal(stats, expected)


@pytest.mark.slow
@pytest.mark.parametrize("method", design_methods)
@pytest.mark.parametrize(
    "tester,n,p,es",
    [
        (kr.CorrelationEffects(), 300, 100, 6),
        (kr.ForwardEffects(pursuit=False), 300, 100, 3.5),
        (kr.ForwardEffects(pursuit=True), 300, 100, 3.5),
        (kr.OLSEffects(), 3000, 200, 3.5),
    ],
)
def test_sim(method, tester, n, p, es):
    # This function assesses the performance of the knockoff approach
    # relative to its theoretical claims.

    rs = np.random.RandomState(43234)

    # Number of variables with a non-zero coefficient
    npos = 30

    # Aim to control FDR to this level
    target_fdr = 0.2

    # Number of siumulation replications
    nrep = 10

    fdr, power = 0, 0
    for _ in range(nrep):

        # Generate the predictors
        x = rs.normal(size=(n, p))
        x /= np.sqrt(np.sum(x * x, 0))

        # Generate the response variable
        coeff = es * (-1) ** np.arange(npos)
        y = np.dot(x[:, 0:npos], coeff) + rs.normal(size=n)

        kn = RegressionFDR(y, x, tester, design_method=method, rng=rs)

        # Threshold to achieve the target FDR
        tr = kn.threshold(target_fdr)

        # Number of selected coefficients
        cp = np.sum(kn.stats >= tr)

        # Number of false positives
        fp = np.sum(kn.stats[npos:] >= tr)

        # Observed FDR
        fdr += fp / max(cp, 1)

        # Proportion of true positives that are detected
        power += np.mean(kn.stats[0:npos] >= tr)

        # The estimated FDR may never exceed the target FDR
        estimated_fdr = np.sum(kn.stats <= -tr) / (1 + np.sum(kn.stats >= tr))
        assert_equal(estimated_fdr < target_fdr, True)

    power /= nrep
    fdr /= nrep

    # Check for reasonable power
    assert_array_equal(power > 0.6, True)

    # Check that we are close to the target FDR
    assert_array_equal(fdr < target_fdr + 0.1, True)


# The tests below compare with R knockoff 0.3.6, see
# results/generate_results_knockoff.R


def _knockoff_data():
    path = Path(__file__).parent / "results" / "knockoff_data.csv"
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    return data[:, 0], data[:, 1:]


@pytest.mark.parametrize("method", design_methods)
def test_design_r(method):
    # The knockoffs are unique up to a rotation, which leaves the products with
    # exog unchanged: Sigma - diag(s).
    expected = {
        "equi": np.full(6, 0.3694207207248386),
        "sdp": [
            0.9999999676461750,
            0.9999999679239289,
            0.9999999677373931,
            0.5693944861866772,
            0.3345227841053781,
            0.3998857659903869,
        ],
    }[method]
    y, x = _knockoff_data()
    kn = RegressionFDR(y, x, kr.OLSEffects(), design_method=method, rng=1)
    # the two semidefinite programming solvers stop at a gap of about 1e-7
    rtol = 1e-10 if method == "equi" else 1e-6
    s = 1 - np.diag(kn.exog1.T @ kn.exog2)
    assert_allclose(s, expected, rtol=rtol)
    cross = kn.exog1.T @ kn.exog1 - np.diag(expected)
    assert_allclose(kn.exog1.T @ kn.exog2, cross, rtol=0, atol=rtol)


@pytest.mark.parametrize(
    "pursuit, expected",
    [(True, [12, 10, -7, 11, 9, 6]), (False, [12, 10, -7, 11, 9, -3])],
)
def test_forward_effects_r(pursuit, expected):
    y, x = _knockoff_data()
    # any second design will do for the statistics
    exog = np.column_stack((x, np.roll(x, -1, axis=0)[:, ::-1]))
    exog -= exog.mean(0)
    exog /= np.linalg.norm(exog, axis=0)
    parent = SimpleNamespace(exog=exog, endog=y - y.mean())
    stats = kr.ForwardEffects(pursuit=pursuit).stats(parent)
    # the first variable has rank 2p in R, and 2p - 1 in statsmodels
    expected = np.array(expected)
    assert_equal(stats, expected - np.sign(expected))


def test_fdr_threshold_r():
    class FixedEffects(kr.RegressionEffects):
        def stats(self, parent):
            return w

    w = np.array(
        [5.1, 4.2, 3.9, 3.3, 3.3, -3, 2.8, 2.5, -2.5, 2.2]
        + [1.9, -1.7, 1.4, 1.1, -0.9, -0.8, 0.7, 0.4, -0.3, -0.2]
    )
    rs = np.random.default_rng(0)
    exog = rs.normal(size=(50, len(w)))
    kn = RegressionFDR(rs.normal(size=50), exog, FixedEffects(), rng=rs)

    # knockoff.threshold with offset=0
    thresholds = {0: 3.3, 0.1: 3.3, 0.2: 2.8, 0.25: 1.9, 0.3: 1.1, 0.4: 0.4, 0.5: 0.3}
    for tfdr, expected in thresholds.items():
        assert kn.threshold(tfdr) == expected

    # The smallest target FDR at which knockoff.threshold selects a variable, for
    # offset=0 and offset=1 (knockoff+). fdr and fdrp are the estimates at the
    # threshold W_j. The smallest target is their minimum over the thresholds
    # up to W_j. Variables with a negative statistic are never selected.
    keep = w > 0
    fdr = np.repeat(
        [0, 0.1666666666666667, 0.2222222222222222, 0.2727272727272727]
        + [0.3846153846153846],
        [5, 1, 3, 2, 2],
    )
    fdrp = np.repeat(
        [0.2, 0.3333333333333333, 0.3636363636363636, 0.4615384615384616],
        [5, 4, 2, 2],
    )
    for actual, expected in [(kn.fdr, fdr), (kn.fdrp, fdrp)]:
        # w[keep] is in descending order
        smallest = np.minimum.accumulate(actual[keep][::-1])[::-1]
        assert_allclose(smallest, expected, rtol=1e-14)
