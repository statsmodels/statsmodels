"""
Tests of the deprecations in statsmodels.sandbox.distributions
"""

from statsmodels.compat.scipy import SP_LT_116

import importlib
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import stats

from statsmodels.distributions import skewt
from statsmodels.sandbox.distributions import extras, multivariate, mv_normal

MEAN = np.array([0.5, -1.0])
COV = np.array([[2.0, 0.6], [0.6, 1.0]])
CORR = np.array([[1.0, 0.5], [0.5, 1.0]])
LOWER = np.array([-1.0, -1.0])
UPPER = np.array([1.0, 1.0])


def _mvn(seed=0):
    return stats.multivariate_normal(MEAN, COV, seed=np.random.default_rng(seed))


# module, name, call, a string of the message: the replacement, or None for
# the names that are not used, and whether the call needs scipy.stats._mvn,
# which was removed in SciPy 1.16
DEPRECATED_CALLS = [
    (extras, "pdf_moments_st", lambda: extras.pdf_moments_st([0.0, 1.0]), "Expanded"),
    (extras, "pdf_mvsk", lambda: extras.pdf_mvsk([0.0, 1.0, 0.2, 0.1]), "Expanded"),
    (
        extras,
        "pdf_moments",
        lambda: extras.pdf_moments([0.0, 1.0, 0.1, 3.2]),
        "Expanded",
    ),
    (extras, "get_u_argskwargs", lambda: extras.get_u_argskwargs(u_loc=1.0), None),
    (extras, "inverse", lambda: extras.inverse(2.0), None),
    (extras, "inversew", lambda: extras.inversew(0.5), None),
    (extras, "inversew_inv", lambda: extras.inversew_inv(0.1), None),
    (extras, "identit", lambda: extras.identit(2.0), None),
    (extras, "inverseplus", lambda: extras.inverseplus(2.0), None),
    (extras, "inverseminus", lambda: extras.inverseminus(2.0), None),
    (extras, "derivplus", lambda: extras.derivplus(2.0), None),
    (extras, "derivminus", lambda: extras.derivminus(2.0), None),
    (extras, "negsquarefunc", lambda: extras.negsquarefunc(2.0), None),
    (extras, "absfunc", lambda: extras.absfunc(-2.0), None),
    (
        extras,
        "mvstdnormcdf",
        lambda: extras.mvstdnormcdf(LOWER, UPPER, 0.5),
        "multivariate_normal.cdf",
    ),
    (
        extras,
        "mvnormcdf",
        lambda: extras.mvnormcdf(UPPER, MEAN, COV),
        "multivariate_normal.cdf",
    ),
    (extras, "SkewNorm_gen", extras.SkewNorm_gen, "stats.skewnorm"),
    (
        extras,
        "SkewNorm2_gen",
        lambda: extras.SkewNorm2_gen(name="skewnorm2", shapes="alpha"),
        "stats.skewnorm",
    ),
    (
        extras,
        "NormExpan_gen",
        lambda: extras.NormExpan_gen([0.0, 1.0, 0.2, 0.1], mode="mvsk"),
        "Edgeworth",
    ),
    (
        extras,
        "Transf_gen",
        lambda: extras.Transf_gen(stats.norm, np.exp, np.log, a=0),
        "make_distribution",
    ),
    (extras, "ExpTransf_gen", lambda: extras.ExpTransf_gen(stats.norm), "lognorm"),
    (
        extras,
        "LogTransf_gen",
        lambda: extras.LogTransf_gen(stats.expon, a=-np.inf),
        "loggamma",
    ),
    (
        extras,
        "TransfTwo_gen",
        lambda: extras.TransfTwo_gen(
            stats.norm,
            np.abs,
            extras._abs_inverseplus,
            extras._abs_inverseminus,
            extras._abs_derivplus,
            extras._abs_derivminus,
            shape="u",
            a=0.0,
        ),
        "halfnorm",
    ),
    (extras, "SquareFunc", extras.SquareFunc, None),
    (multivariate, "chi2_pdf", lambda: multivariate.chi2_pdf(2.0, 3), "chi2.pdf"),
    (multivariate, "chi_pdf", lambda: multivariate.chi_pdf(1.0, 3), "chi.pdf"),
    (
        multivariate,
        "chi_logpdf",
        lambda: multivariate.chi_logpdf(1.0, 3),
        "chi.logpdf",
    ),
    (
        multivariate,
        "funbgh",
        lambda: multivariate.funbgh(1.0, LOWER, UPPER, 0.5, 4.0),
        None,
    ),
    (
        multivariate,
        "funbgh2",
        lambda: multivariate.funbgh2(1.0, LOWER, UPPER, CORR, 4.0),
        None,
    ),
    (multivariate, "bghfactor", lambda: multivariate.bghfactor(4.0), None),
    (
        multivariate,
        "mvstdtprob",
        lambda: multivariate.mvstdtprob(LOWER, UPPER, CORR, 4.0),
        "multivariate_t.cdf with a positive definite",
    ),
    (
        multivariate,
        "multivariate_t_rvs",
        lambda: multivariate.multivariate_t_rvs(
            MEAN, COV, df=4, n=5, rng=np.random.default_rng(0)
        ),
        "multivariate_t.rvs",
    ),
    (
        mv_normal,
        "expect_mc",
        lambda: mv_normal.expect_mc(_mvn(), lambda x: x, size=10),
        None,
    ),
    (
        mv_normal,
        "expect_mc_bounds",
        lambda: mv_normal.expect_mc_bounds(
            _mvn(), lambda x: np.ones(x.shape[0]), size=100, lower=LOWER, upper=UPPER
        ),
        None,
    ),
    (
        mv_normal,
        "bivariate_normal",
        lambda: mv_normal.bivariate_normal(np.array([[0.0, 0.0]]), MEAN, COV),
        "multivariate_normal.pdf",
    ),
    (
        mv_normal,
        "quad2d",
        lambda: mv_normal.quad2d(lower=(0.0, 0.0), upper=(1.0, 2.0)),
        "dblquad",
    ),
    (
        mv_normal,
        "BivariateNormal",
        lambda: mv_normal.BivariateNormal(MEAN, COV),
        "multivariate_normal",
    ),
    (mv_normal, "MVElliptical", lambda: mv_normal.MVElliptical(MEAN, COV), None),
    (
        mv_normal,
        "MVNormal0",
        lambda: mv_normal.MVNormal0(MEAN, COV),
        "multivariate_normal",
    ),
    (
        mv_normal,
        "MVNormal",
        lambda: mv_normal.MVNormal(MEAN, COV),
        "multivariate_normal",
    ),
    (mv_normal, "MVT", lambda: mv_normal.MVT(MEAN, COV, 4), "multivariate_t"),
]

NEEDS_MVN = {"mvstdnormcdf", "mvnormcdf", "funbgh", "funbgh2", "mvstdtprob"}

# The module-level objects that extras serves with a warning, and a string of
# the replacement in the message (None for the names that are not used)
DEPRECATED_OBJECTS = [
    ("skewnorm", "scipy.stats.skewnorm"),
    ("skewnorm2", "scipy.stats.skewnorm"),
    ("invdnormalg", "scipy.stats.Normal"),
    ("lognormalg", "scipy.stats.lognorm(1)"),
    ("loggammaexpg", "scipy.stats.loggamma"),
    ("squarenormalg", "scipy.stats.chi2(1)"),
    ("squaretg", "scipy.stats.f(1, df)"),
    ("negsquarenormalg", "scipy.stats.chi2(1)"),
    ("absnormalg", "scipy.stats.halfnorm"),
    ("sqfunc", None),
    ("mux", None),
    ("stdx", None),
    ("informcode", None),
]


def _check_message(record, module, name, replacement):
    # exactly one warning, for the name that was used, at the caller
    assert len(record) == 1
    message = str(record[0].message)
    prefix = f"{module.__name__}.{name} is "
    assert message.startswith(prefix)
    assert "after statsmodels 0.18 is released" in message
    if replacement is None:
        assert "is not used by statsmodels and is deprecated" in message
    else:
        assert "is deprecated and will be removed" in message
        assert replacement in message
    assert record[0].filename == __file__


@pytest.mark.parametrize(
    "module, name, call, replacement",
    DEPRECATED_CALLS,
    ids=[item[1] for item in DEPRECATED_CALLS],
)
def test_deprecated_call(module, name, call, replacement):
    if name in NEEDS_MVN and not SP_LT_116:
        # The call fails after the warning
        with (
            pytest.warns(FutureWarning, match=rf"\.{name} is ") as record,
            pytest.raises(ImportError, match="mvndst"),
        ):
            call()
    else:
        with pytest.warns(FutureWarning, match=rf"\.{name} is ") as record:
            call()
    _check_message(record, module, name, replacement)


@pytest.mark.parametrize("name, replacement", DEPRECATED_OBJECTS)
def test_deprecated_object(name, replacement):
    with pytest.warns(FutureWarning, match=rf"\.{name} is ") as record:
        obj = getattr(extras, name)
    _check_message(record, extras, name, replacement)
    assert obj is getattr(extras, f"_{name}")


def test_deprecated_object_import():
    with pytest.warns(FutureWarning, match=r"\.squarenormalg is ") as record:
        from statsmodels.sandbox.distributions.extras import squarenormalg
    _check_message(record, extras, "squarenormalg", "scipy.stats.chi2(1)")
    assert_allclose(squarenormalg.cdf(1.5), stats.chi2.cdf(1.5, 1), rtol=1e-12)


def test_unknown_attribute():
    with pytest.raises(AttributeError, match="has no attribute 'not_a_name'"):
        extras.not_a_name  # noqa: B018


def test_import_does_not_warn():
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        for module in (extras, multivariate, mv_normal):
            importlib.reload(module)
    assert not [w for w in record if issubclass(w.category, FutureWarning)]


@pytest.mark.filterwarnings("error::FutureWarning")
def test_private_instances_do_not_warn():
    # The served instances, frozen or not, do not warn again
    x = np.array([0.5, 1.5])
    assert_allclose(extras._squaretg(10).cdf(x), stats.f.cdf(x, 1, 10), rtol=1e-10)
    assert_allclose(extras._absnormalg.pdf(x), stats.halfnorm.pdf(x), rtol=1e-12)
    assert_allclose(
        extras._skewnorm.pdf(x, 2.0), stats.skewnorm.pdf(x, 2.0), rtol=1e-12
    )
    # 1 / (10 + Z) for Z standard normal, a decreasing transformation
    cdf = extras._invdnormalg.cdf(0.09)
    assert_allclose(cdf, stats.norm.sf(1 / 0.09 - 10), rtol=1e-12)
    assert_allclose(extras._invdnormalg.ppf(0.5), 0.1, rtol=1e-12)


def _check_moved(record):
    assert len(record) == 1
    assert str(record[0].message) == (
        "statsmodels.sandbox.distributions.extras.ACSkewT_gen has been moved "
        "to statsmodels.distributions.skewt. The sandbox location is "
        "deprecated and will be removed after statsmodels 0.18 is released. "
        "Use statsmodels.distributions.skewt.ACSkewT_gen instead."
    )
    assert record[0].filename == __file__


def test_moved():
    with pytest.warns(FutureWarning, match=r"\.ACSkewT_gen has been moved") as rec:
        cls = extras.ACSkewT_gen
    _check_moved(rec)
    assert cls is skewt.ACSkewT_gen
    with pytest.warns(FutureWarning, match=r"\.ACSkewT_gen has been moved") as rec:
        from statsmodels.sandbox.distributions.extras import ACSkewT_gen
    _check_moved(rec)
    assert ACSkewT_gen is skewt.ACSkewT_gen
    # The class itself does not warn: it draws from scipy's skew normal
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        dist = ACSkewT_gen()
        draws = dist.rvs(5.0, 2.0, size=3, random_state=np.random.default_rng(0))
        assert draws.shape == (3,)
        expected = skewt.acskewt.pdf(0.0, 5.0, 2.0)
        assert_allclose(dist(5.0, 2.0).pdf(0.0), expected, rtol=1e-13)


def test_methods_do_not_warn_again():
    with pytest.warns(FutureWarning, match=r"\.MVNormal is "):
        mvn = mv_normal.MVNormal(np.array([-1.0, 0.0, 2.0]), np.eye(3) + 0.5)
    with pytest.warns(FutureWarning, match=r"\.MVT is "):
        mvt = mv_normal.MVT(np.array([-1.0, 0.0, 2.0]), np.eye(3) + 0.5, 5.0)
    with pytest.warns(FutureWarning, match=r"\.BivariateNormal is "):
        bvn = mv_normal.BivariateNormal(MEAN, COV)
    with pytest.warns(FutureWarning, match=r"\.MVNormal0 is "):
        mvn0 = mv_normal.MVNormal0(MEAN, COV)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        for dist in (mvn, mvt):
            assert isinstance(dist.marginal([0, 2]), type(dist))
            assert isinstance(dist.normalized(), type(dist))
            assert isinstance(dist.normalized2(), type(dist))
            assert isinstance(dist.standardized(), type(dist))
        assert isinstance(mvn.conditional([0], [1.0, 1.0]), mv_normal.MVNormal)
        draws = mvt.rvs(size=4, rng=np.random.default_rng(0))
        assert draws.shape == (4, 3)
        # The method does not warn, unlike the function
        assert mvn.expect_mc.__func__ is mv_normal._expect_mc
        assert mvn0.expect_mc.__func__ is mv_normal._expect_mc
        assert_allclose(
            bvn.pdf(np.array([[0.0, 0.0]])),
            stats.multivariate_normal.pdf([0.0, 0.0], MEAN, COV),
            rtol=1e-12,
        )
        if SP_LT_116:
            mvn.cdf(np.zeros(3))
            mvt.cdf(np.zeros(3))
