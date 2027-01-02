"""
Test functions for genmod.families.family
"""
from statsmodels.compat.platform import PLATFORM_32
from statsmodels.compat.scipy import SP_LT_115

import functools
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest
from scipy import integrate, stats

import statsmodels.genmod.families as F
from statsmodels.genmod.families.family import Binomial, Tweedie
import statsmodels.genmod.families.links as L
import statsmodels.genmod.families.varfuncs as V
from statsmodels.tools.sm_exceptions import DomainWarning, ValueWarning

all_links = {
    L.Logit,
    L.Power,
    L.InversePower,
    L.Sqrt,
    L.InverseSquared,
    L.Identity,
    L.Log,
    L.LogC,
    L.CDFLink,
    L.Probit,
    L.Cauchy,
    L.LogLog,
    L.CLogLog,
    L.NegativeBinomial,
}
# Valid links, including the subclasses of a family's links: CDFLink is a
# Logit, the power aliases are Power links.
power_links = {L.Power, L.InversePower, L.Sqrt, L.InverseSquared, L.Identity}
poisson_links = {L.Log, L.Identity, L.Sqrt}
gaussian_links = {L.Log, L.Identity, L.InversePower}
gamma_links = {L.Log, L.Identity, L.InversePower}
binomial_links = {
    L.Logit,
    L.CDFLink,
    L.Probit,
    L.Cauchy,
    L.Log,
    L.LogC,
    L.CLogLog,
    L.LogLog,
    L.Identity,
}
inverse_gaussian_links = {L.InverseSquared, L.InversePower, L.Identity, L.Log}
negative_binomial_links = {
    L.Log,
    L.CLogLog,
    L.NegativeBinomial,
} | power_links
tweedie_links = {L.Log} | power_links

link_cases = [
    (F.Poisson, poisson_links),
    (F.Gaussian, gaussian_links),
    (F.Gamma, gamma_links),
    (F.Binomial, binomial_links),
    (F.InverseGaussian, inverse_gaussian_links),
    (F.NegativeBinomial, negative_binomial_links),
    (F.Tweedie, tweedie_links),
]

# Data for the value checks: counts, positive values, proportions and means
_Y_COUNT = np.array([1.0, 2.0, 3.0, 7.0, 4.0])
_MU_COUNT = np.array([0.4, 1.7, 2.5, 5.0, 3.2])
_Y_POS = np.array([0.3, 1.2, 2.5, 4.0, 0.9])
_MU_POS = np.array([0.5, 1.0, 3.0, 3.5, 1.4])
_Y_BIN = np.array([0.0, 1.0, 1.0, 0.0, 1.0])
_MU_BIN = np.array([0.2, 0.7, 0.45, 0.6, 0.9])
_VAR_WEIGHTS = np.array([1.0, 0.5, 2.0, 3.0, 1.5])
_FREQ_WEIGHTS = np.array([1.0, 2.0, 1.0, 3.0, 1.0])
_SCALE = 1.7
_NB_ALPHA = 0.6


@pytest.mark.parametrize("family, links", link_cases)
def test_invalid_family_link(family, links):
    """Assert that invalid links for a family raise a ValueError."""
    invalid_links = all_links - links
    with warnings.catch_warnings():
        msg = (
            "Negative binomial dispersion parameter alpha not set. "
            "Using default value alpha=1.0."
        )
        warnings.filterwarnings("ignore", message=msg, category=UserWarning)
        warnings.filterwarnings("ignore", category=FutureWarning)
        # every invalid link raises, not only the first one tried
        for link in invalid_links:
            with pytest.raises(ValueError, match="Invalid link for family"):
                family(link())


@pytest.mark.parametrize("family, links", link_cases)
def test_family_link(family, links):
    """Assert that valid links for a family do not raise a ValueError."""
    with warnings.catch_warnings():
        msg = (
            "Negative binomial dispersion parameter alpha not set. "
            "Using default value alpha=1.0."
        )
        warnings.filterwarnings("ignore", message=msg, category=ValueWarning)
        warnings.filterwarnings("ignore", category=FutureWarning)
        for link in links:
            assert family(link())


def test_tweedie_var_power_1_zero_endog_no_warning():
    # The deviance of Tweedie with var_power=1, the default, took log(0) at
    # zero endog and leaked RuntimeWarnings from GLM.fit. The values were
    # correct: the unit deviance is 2 * mu at zero, as for Poisson.
    from statsmodels.genmod.generalized_linear_model import GLM

    endog = np.array([0.0, 2.0, 0.0, 1.0, 5.0])
    mu = np.array([0.4, 1.7, 2.5, 1.2, 3.2])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        resid_dev = Tweedie(var_power=1).resid_dev(endog, mu)
    assert_allclose(resid_dev[[0, 2]] ** 2, 2 * mu[[0, 2]], rtol=1e-12)
    assert_allclose(resid_dev, F.Poisson().resid_dev(endog, mu), rtol=1e-12)

    rng = np.random.default_rng(0)
    x = rng.standard_normal(100)
    exog = np.column_stack([np.ones(100), x])
    endog = rng.poisson(np.exp(0.2 + 0.5 * x)).astype(float)
    assert np.any(endog == 0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = GLM(endog, exog, family=Tweedie()).fit()
        deviance = res.deviance
    res_poisson = GLM(endog, exog, family=F.Poisson()).fit()
    assert_allclose(deviance, res_poisson.deviance, rtol=1e-10)
    assert_allclose(res.params, res_poisson.params, rtol=1e-8)


@pytest.mark.parametrize("family, links", link_cases)
def test_family_link_check(family, links):
    """Check that we can turn off all link checks."""

    class Hugo:
        pass

    with warnings.catch_warnings():
        msg = (
            "Negative binomial dispersion parameter alpha not set. "
            "Using default value alpha=1.0."
        )
        warnings.filterwarnings("ignore", message=msg, category=ValueWarning)
        assert family(Hugo(), check_link=False)


_FAMILY_FACTORIES = [
    F.Poisson,
    F.Gaussian,
    F.Gamma,
    F.Binomial,
    F.InverseGaussian,
    functools.partial(F.NegativeBinomial, alpha=1.0),
    F.Tweedie,
]
_FAMILY_IDS = [
    "Poisson",
    "Gaussian",
    "Gamma",
    "Binomial",
    "InverseGaussian",
    "NegativeBinomial",
    "Tweedie",
]


@pytest.mark.parametrize("family", _FAMILY_FACTORIES, ids=_FAMILY_IDS)
def test_family_link_not_a_link_instance(family):
    # an object that is not a Link raises when the link is checked
    with pytest.raises(TypeError, match="should be a valid Link object"):
        family(link="log")
    # the default link is set, and can be replaced by any valid link
    fam = family()
    fam.link = L.Log()
    assert isinstance(fam.link, L.Log)
    with pytest.raises(TypeError, match="should be a valid Link object"):
        fam.link = np.log


@pytest.mark.parametrize("check_link", [True, False])
@pytest.mark.parametrize("family", _FAMILY_FACTORIES, ids=_FAMILY_IDS)
def test_family_link_class_raises(family, check_link):
    # a link class instead of an instance raises also without the link check
    with pytest.raises(TypeError, match="with a link class is not allowed"):
        family(link=L.Log, check_link=check_link)


@pytest.mark.parametrize("family", _FAMILY_FACTORIES, ids=_FAMILY_IDS)
def test_family_valid_deprecated(family):
    # valid is not used; reading it from the class or an instance warns
    fam = family()
    name = type(fam).__name__
    expected = [0, np.inf] if name == "Poisson" else [-np.inf, np.inf]
    match = rf"{name}\.valid is not used"
    with pytest.warns(FutureWarning, match=match) as record:
        assert_equal(type(fam).valid, expected)
    # the warning points at the code that reads the attribute
    assert record[0].filename == __file__
    with pytest.warns(FutureWarning, match=match):
        assert_equal(fam.valid, expected)
    with pytest.warns(FutureWarning, match=r"Family\.valid is not used"):
        assert_equal(F.Family.valid, [-np.inf, np.inf])


@pytest.mark.parametrize("power", [1.1, 1.5, 1.9])
def test_tweedie_loglike_obs(power):
    """Test that Tweedie loglike is normalized to 1."""
    tweedie = Tweedie(var_power=power, eql=False)
    mu = 2.0
    scale = 2.9

    def pdf(y):
        return np.squeeze(np.exp(tweedie.loglike_obs(endog=y, mu=mu, scale=scale)))

    assert_allclose(pdf(0) + integrate.quad(pdf, 0, 1e2)[0], 1, atol=1e-4)


@pytest.mark.parametrize("var_power", [0.5, 2.5])
def test_tweedie_eql_var_power_outside_1_2_raises(var_power):
    with pytest.raises(ValueError, match="var_power must fall between 1 and 2"):
        Tweedie(var_power=var_power, eql=True)


@pytest.mark.parametrize("var_power", [0.0, 0.5, 2.5, 3.0])
def test_tweedie_loglike_var_power_outside_1_2_is_nan(var_power):
    # the likelihood is not implemented outside [1, 2], as documented
    tweedie = Tweedie(var_power=var_power, eql=False)
    assert np.isnan(tweedie.loglike_obs(_Y_POS, _MU_POS, scale=_SCALE))
    assert np.isnan(tweedie.loglike(_Y_POS, _MU_POS, scale=_SCALE))


# Reference values from R 4.6.2 with the tweedie package 3.2.2:
#   library(tweedie)
#   y <- c(0, 0.3, 1.2, 4.0, 0.05, 7.5)
#   mu <- c(0.5, 1, 0.8, 2.5, 1.5, 3.0)
#   phi <- 1.7
#   w <- c(1, 0.5, 2, 3, 0.25, 1.5)
#   log(dtweedie_series(y, power = p, mu = mu, phi = phi))
#   log(dtweedie_series(y, power = p, mu = mu, phi = phi / w))
# dtweedie_inversion agrees to 5e-10 (relative).
_TWEEDIE_R_LOGPDF = {
    1.2: (
        [-4.223155716900863e-01, -3.013305735326291e00, -1.476602397640239e00,
         -2.248542602540131e00, -7.923837028803240e00, -3.474722797774612e00],
        [-4.223155716900863e-01, -5.670475078389238e00, -1.124963065420912e00,
         -2.024387635802118e00, -1.399083287188786e01, -3.786483547177694e00],
    ),
    1.5: (
        [-8.318903308077030e-01, -1.003486010946559e00, -1.566103387496198e00,
         -2.445025729980291e00, -1.129462875183180e00, -3.447113329835662e00],
        [-8.318903308077030e-01, -1.774500648922717e00, -1.162227771317429e00,
         -2.093861865366872e00, -2.817615394901348e00, -3.565981778363994e00],
    ),
    1.8: (
        [-2.560442833223895e00, -5.835125390778846e-01, -1.562597945166483e00,
         -2.651316379440314e00, 1.815134595124194e-02, -3.560007864522903e00],
        [-2.560442833223895e00, -9.833139842922787e-01, -1.188928961928680e00,
         -2.206552928760789e00, -3.448637084559326e-01, -3.546018617224377e00],
    ),
}


@pytest.mark.parametrize("var_power", [1.2, 1.5, 1.8])
def test_tweedie_loglike_obs_r(var_power):
    # The full likelihood (eql=False), zeros and positive values, with and
    # without var_weights, against the series evaluation of the density.
    # rtol=1e-5: scipy's (log_)wright_bessel is accurate to about 1e-6 for
    # the arguments of y=7.5, p=1.2 (and differs between scipy versions).
    endog = np.array([0, 0.3, 1.2, 4.0, 0.05, 7.5])
    mu = np.array([0.5, 1, 0.8, 2.5, 1.5, 3.0])
    var_weights = np.array([1, 0.5, 2, 3, 0.25, 1.5])
    freq_weights = np.array([1.0, 2.0, 1.0, 1.0, 3.0, 1.0])
    expected, expected_w = _TWEEDIE_R_LOGPDF[var_power]
    tweedie = Tweedie(var_power=var_power)
    ll = tweedie.loglike_obs(endog, mu, scale=_SCALE)
    assert_allclose(ll, expected, rtol=1e-5)
    ll_w = tweedie.loglike_obs(endog, mu, var_weights=var_weights, scale=_SCALE)
    assert_allclose(ll_w, expected_w, rtol=1e-5)
    llf = tweedie.loglike(
        endog, mu, var_weights=var_weights, freq_weights=freq_weights, scale=_SCALE
    )
    assert_allclose(llf, np.sum(freq_weights * np.array(expected_w)), rtol=1e-5)


@pytest.mark.parametrize("mu", [0, 1])
@pytest.mark.parametrize("endog", [0, 1])
def test_binomial_loglike_obs(mu, endog):
    """Test Binomial loglike with extreme values"""
    ll = Binomial().loglike_obs(endog=endog, mu=mu)
    if mu == endog:
        assert_almost_equal(ll, 0)
    else:
        # For our purposes, -40 is "approximately" -inf
        assert ll < -40


def _ig_logpdf(y, mu, var_weights, scale):
    lam = var_weights / scale
    return stats.invgauss.logpdf(y, mu / lam, scale=lam)


# (family factory, endog, mu, var_weights, scale, scipy log density)
_LOGLIKE_SCIPY_CASES = {
    "Poisson": (
        F.Poisson, _Y_COUNT - 1, _MU_COUNT, 1.0, 1.0,
        lambda y, mu, w, s: stats.poisson.logpmf(y, mu),
    ),
    "Gaussian": (
        F.Gaussian, _Y_POS - 1, _MU_POS, _VAR_WEIGHTS, _SCALE,
        lambda y, mu, w, s: stats.norm.logpdf(y, mu, np.sqrt(s / w)),
    ),
    "Gamma": (
        F.Gamma, _Y_POS, _MU_POS, _VAR_WEIGHTS, _SCALE,
        lambda y, mu, w, s: stats.gamma.logpdf(y, w / s, scale=mu * s / w),
    ),
    "InverseGaussian": (
        F.InverseGaussian, _Y_POS, _MU_POS, _VAR_WEIGHTS, _SCALE, _ig_logpdf,
    ),
    "Binomial": (
        F.Binomial, _Y_BIN, _MU_BIN, 1.0, 1.0,
        lambda y, mu, w, s: stats.bernoulli.logpmf(y, mu),
    ),
    "NegativeBinomial": (
        functools.partial(F.NegativeBinomial, alpha=_NB_ALPHA),
        _Y_COUNT - 1, _MU_COUNT, 1.0, 1.0,
        lambda y, mu, w, s: stats.nbinom.logpmf(
            y, 1 / _NB_ALPHA, 1 / (1 + _NB_ALPHA * mu)
        ),
    ),
    "Tweedie-p=1": (
        functools.partial(F.Tweedie, var_power=1.0),
        _Y_COUNT - 1, _MU_COUNT, 1.0, 1.0,
        lambda y, mu, w, s: stats.poisson.logpmf(y, mu),
    ),
    "Tweedie-p=2": (
        functools.partial(F.Tweedie, var_power=2.0),
        _Y_POS, _MU_POS, _VAR_WEIGHTS, _SCALE,
        lambda y, mu, w, s: stats.gamma.logpdf(y, w / s, scale=mu * s / w),
    ),
}


@pytest.mark.parametrize(
    "case", list(_LOGLIKE_SCIPY_CASES.values()), ids=list(_LOGLIKE_SCIPY_CASES)
)
def test_loglike_obs_scipy(case):
    family, endog, mu, var_weights, scale, logpdf = case
    fam = family()
    expected = logpdf(endog, mu, var_weights, scale)
    ll_obs = fam.loglike_obs(endog, mu, var_weights=var_weights, scale=scale)
    assert_allclose(ll_obs, expected, rtol=1e-12)
    llf = fam.loglike(
        endog, mu, var_weights=var_weights, freq_weights=_FREQ_WEIGHTS, scale=scale
    )
    assert_allclose(llf, np.sum(_FREQ_WEIGHTS * expected), rtol=1e-12)


@pytest.mark.parametrize(
    "family, endog, mu",
    [
        (F.Poisson, _Y_COUNT - 1, _MU_COUNT),
        (functools.partial(F.NegativeBinomial, alpha=_NB_ALPHA),
         _Y_COUNT - 1, _MU_COUNT),
        (F.Binomial, _Y_BIN, _MU_BIN),
    ],
    ids=["Poisson", "NegativeBinomial", "Binomial"],
)
def test_loglike_obs_weights_scale_discrete(family, endog, mu):
    # var_weights / scale multiply the log-likelihood of the discrete
    # families. Binomial ignored scale before 0.16.
    fam = family()
    ll1 = fam.loglike_obs(endog, mu)
    ll = fam.loglike_obs(endog, mu, var_weights=_VAR_WEIGHTS, scale=_SCALE)
    assert_allclose(ll, _VAR_WEIGHTS / _SCALE * ll1, rtol=1e-12)


@pytest.mark.parametrize(
    "counts, scale",
    [(False, 2.5), (True, 2.5), (True, "X2"), (True, "dev")],
    ids=["binary-fixed", "counts-fixed", "counts-X2", "counts-dev"],
)
def test_binomial_glm_llf_scale(counts, scale):
    # The log-likelihood of a Binomial GLM with a scale other than 1 is the
    # binomial log-likelihood divided by the scale, as for Poisson, so that
    # the score is its gradient.
    from statsmodels.genmod.generalized_linear_model import GLM
    from statsmodels.tools.numdiff import approx_fprime

    rng = np.random.default_rng(20261211)
    nobs = 60
    exog = np.column_stack([np.ones(nobs), rng.standard_normal(nobs)])
    prob = 1 / (1 + np.exp(-(0.3 + 0.8 * exog[:, 1])))
    if counts:
        # overdispersed (beta-binomial) counts, so the estimated scale is
        # clearly different from 1
        trials = rng.integers(4, 12, size=nobs)
        prob = rng.beta(2 * prob, 2 * (1 - prob))
        successes = rng.binomial(trials, prob).astype(float)
        trials = trials.astype(float)
        endog = np.column_stack([successes, trials - successes])
    else:
        trials = 1.0
        successes = rng.binomial(1, prob).astype(float)
        endog = successes
    model = GLM(endog, exog, family=F.Binomial())
    res = model.fit(scale=scale)
    loglike = stats.binom.logpmf(successes, trials, res.fittedvalues).sum()
    assert abs(res.scale - 1) > 0.05
    assert_allclose(res.llf, loglike / res.scale, rtol=1e-10)
    assert_allclose(res.aic, -2 * loglike / res.scale + 2 * 2, rtol=1e-10)
    assert_allclose(
        model.loglike(res.params, scale=res.scale), loglike / res.scale, rtol=1e-10
    )
    # the score is the gradient of the log-likelihood at a fixed scale
    params = res.params + np.array([0.2, -0.1])
    numeric = approx_fprime(
        params, lambda p: model.loglike(p, scale=res.scale), centered=True
    )
    assert_allclose(model.score(params, scale=res.scale), numeric, rtol=1e-6)


def test_binomial_counts_initialize_loglike():
    successes = np.array([0.0, 2.0, 5.0, 9.0, 4.0])
    trials = np.array([3.0, 4.0, 10.0, 9.0, 8.0])
    endog = np.column_stack([successes, trials - successes])
    mu = np.array([0.1, 0.4, 0.55, 0.8, 0.5])
    fam = F.Binomial()
    prop, n = fam.initialize(endog, np.ones(5))
    assert_allclose(prop, successes / trials, rtol=1e-15)
    assert_allclose(n, trials, rtol=1e-15)
    assert_allclose(fam.n, trials, rtol=1e-15)
    ll = fam.loglike_obs(prop, mu)
    assert_allclose(ll, stats.binom.logpmf(successes, trials, mu), rtol=1e-12)
    # 1-d endog is returned unchanged, with one trial each
    endog1, n1 = F.Binomial().initialize(_Y_BIN, np.ones(5))
    assert_allclose(endog1, _Y_BIN, rtol=1e-15)
    assert_allclose(n1, np.ones(5), rtol=1e-15)
    with pytest.raises(ValueError, match="endog has more than 2 columns"):
        F.Binomial().initialize(np.ones((5, 3)), np.ones(5))


@pytest.mark.parametrize("first", ["two-column", "one-column"])
def test_binomial_instance_shared_by_glms(first):
    # GLM stored the trials of a two-column endog in the Binomial instance,
    # so a later model with the same instance used them: on star98 the
    # one-column model had scale 21722 instead of 14.46. The results of the
    # first model are used after the second model is fit.
    from statsmodels.datasets import star98
    from statsmodels.genmod.generalized_linear_model import GLM

    data = star98.load()
    counts = np.asarray(data.endog, dtype=float)
    exog = np.column_stack(
        [np.ones(counts.shape[0]), np.asarray(data.exog, dtype=float)]
    )
    trials = counts.sum(1)
    models = {
        "two-column": lambda fam: GLM(counts, exog, family=fam),
        "one-column": lambda fam: GLM(
            counts[:, 0] / trials, exog, family=fam, var_weights=trials
        ),
    }
    second = "one-column" if first == "two-column" else "two-column"
    shared = F.Binomial()
    results = {
        first: models[first](shared).fit(scale="dev"),
        second: models[second](shared).fit(scale="dev"),
    }
    for name, res in results.items():
        expected = models[name](F.Binomial()).fit(scale="dev")
        assert_allclose(res.params, expected.params, rtol=1e-10)
        assert_allclose(res.scale, expected.scale, rtol=1e-10)
        assert_allclose(res.llf, expected.llf, rtol=1e-10)
        assert_allclose(res.bse, expected.bse, rtol=1e-10)


def test_binomial_family_of_fitted_glm():
    # The family of a fitted two-column model, res.model.family, has the
    # trials of that model, and a one-column model with it used them: on
    # star98 the scale was 36971 instead of 17.6 and IRLS did not converge.
    from statsmodels.datasets import star98
    from statsmodels.genmod.generalized_linear_model import GLM

    data = star98.load()
    counts = np.asarray(data.endog, dtype=float)
    exog = np.column_stack(
        [np.ones(counts.shape[0]), np.asarray(data.exog, dtype=float)[:, :5]]
    )
    trials = counts.sum(1)
    res_counts = GLM(counts, exog, family=F.Binomial()).fit()
    family = res_counts.model.family

    prop = counts[:, 0] / trials
    res = GLM(prop, exog, family=family, var_weights=trials).fit(scale="dev")
    expected = GLM(prop, exog, family=F.Binomial(), var_weights=trials).fit(
        scale="dev"
    )
    assert_allclose(res.params, expected.params, rtol=1e-10)
    assert_allclose(res.scale, expected.scale, rtol=1e-10)
    assert_allclose(res.bse, expected.bse, rtol=1e-10)

    # Bernoulli data with as many rows
    rng = np.random.default_rng(9813)
    endog = (rng.uniform(size=prop.shape[0]) < prop).astype(float)
    res = GLM(endog, exog, family=family).fit()
    expected = stats.bernoulli.logpmf(endog, res.fittedvalues).sum()
    assert_allclose(res.llf, expected, rtol=1e-10)

    # The null model of a two-column model with an offset is rebuilt from it
    # with the proportions and n_trials, and keeps the trials: llnull equals
    # the llf of the constant-only model. Both are IRLS fits, and the llf is
    # flat at the optimum, so they agree to far more than rtol.
    offset = np.linspace(-0.1, 0.1, counts.shape[0])
    res_offset = GLM(counts, exog, family=F.Binomial(), offset=offset).fit()
    expected = GLM(counts, exog[:, :1], family=F.Binomial(), offset=offset).fit()
    assert_allclose(res_offset.llnull, expected.llf, rtol=1e-9)


def _binomial_counts():
    # Binomial with n trials per observation, set as in GLM
    fam = F.Binomial()
    successes = np.array([0.0, 2.0, 5.0, 9.0, 4.0])
    trials = np.array([3.0, 4.0, 10.0, 9.0, 8.0])
    endog = np.column_stack([successes, trials - successes])
    prop, _ = fam.initialize(endog, np.ones(5))
    return fam, prop, np.array([0.1, 0.4, 0.55, 0.8, 0.5])


# (family factory, endog, mu, scale) with a log-likelihood that is exact in
# mu, so that 2 * (loglike(y, y) - loglike(y, mu)) is the weighted deviance
_DEVIANCE_CASES = {
    "Poisson": (F.Poisson, _Y_COUNT, _MU_COUNT, _SCALE),
    "Gaussian": (F.Gaussian, _Y_POS - 1, _MU_POS, _SCALE),
    "Gamma": (F.Gamma, _Y_POS, _MU_POS, _SCALE),
    "InverseGaussian": (F.InverseGaussian, _Y_POS, _MU_POS, _SCALE),
    # Binomial.loglike_obs ignores scale
    "Binomial": (F.Binomial, _Y_BIN, _MU_BIN, 1.0),
    "Binomial-counts": (None, None, None, 1.0),
    "NegativeBinomial": (
        functools.partial(F.NegativeBinomial, alpha=_NB_ALPHA),
        _Y_COUNT, _MU_COUNT, _SCALE,
    ),
    "Tweedie-p=1": (
        functools.partial(F.Tweedie, var_power=1.0), _Y_COUNT, _MU_COUNT, _SCALE
    ),
    "Tweedie-p=1.5": (
        functools.partial(F.Tweedie, var_power=1.5), _Y_POS, _MU_POS, _SCALE
    ),
    "Tweedie-p=1.5-eql": (
        functools.partial(F.Tweedie, var_power=1.5, eql=True),
        _Y_POS, _MU_POS, _SCALE,
    ),
    "Tweedie-p=2": (
        functools.partial(F.Tweedie, var_power=2.0), _Y_POS, _MU_POS, _SCALE
    ),
}


@pytest.mark.parametrize(
    "case", list(_DEVIANCE_CASES.values()), ids=list(_DEVIANCE_CASES)
)
def test_deviance_resid_dev_loglike(case):
    family, endog, mu, scale = case
    if family is None:
        fam, endog, mu = _binomial_counts()
    else:
        fam = family()
    w, fw = _VAR_WEIGHTS, _FREQ_WEIGHTS
    ll_sat = fam.loglike_obs(endog, endog, var_weights=w, scale=scale)
    ll = fam.loglike_obs(endog, mu, var_weights=w, scale=scale)
    expected = 2 * (ll_sat - ll)
    deviance = fam.deviance(endog, mu, var_weights=w, freq_weights=fw, scale=scale)
    assert_allclose(deviance, np.sum(fw * expected), rtol=1e-10)
    resid = fam.resid_dev(endog, mu, var_weights=w, scale=scale)
    assert_allclose(resid**2, expected, rtol=1e-10)
    assert_equal(np.sign(resid), np.sign(endog - mu))
    # defaults: no weights and scale 1
    expected1 = 2 * (fam.loglike_obs(endog, endog) - fam.loglike_obs(endog, mu))
    assert_allclose(fam.deviance(endog, mu), np.sum(expected1), rtol=1e-10)
    assert_allclose(fam.resid_dev(endog, mu) ** 2, expected1, rtol=1e-10)


@pytest.mark.parametrize(
    "family, mu, unit_deviance",
    [
        (F.Poisson, _MU_COUNT, lambda mu: 2 * mu),
        (
            functools.partial(F.NegativeBinomial, alpha=_NB_ALPHA),
            _MU_COUNT,
            lambda mu: 2 / _NB_ALPHA * np.log(1 + _NB_ALPHA * mu),
        ),
        (F.Binomial, _MU_BIN, lambda mu: -2 * np.log(1 - mu)),
        (
            functools.partial(F.Tweedie, var_power=1.5),
            _MU_POS,
            lambda mu: 2 * mu**0.5 / 0.5,
        ),
    ],
    ids=["Poisson", "NegativeBinomial", "Binomial", "Tweedie-p=1.5"],
)
def test_deviance_zero_endog(family, mu, unit_deviance):
    # unit deviances at y = 0 in closed form
    fam = family()
    endog = np.zeros_like(mu)
    resid = fam.resid_dev(endog, mu, var_weights=_VAR_WEIGHTS, scale=_SCALE)
    assert_allclose(
        resid, -np.sqrt(unit_deviance(mu) * _VAR_WEIGHTS / _SCALE), rtol=1e-12
    )
    deviance = fam.deviance(endog, mu, freq_weights=_FREQ_WEIGHTS)
    assert_allclose(deviance, np.sum(_FREQ_WEIGHTS * unit_deviance(mu)), rtol=1e-12)


@pytest.mark.parametrize(
    "var_power, family",
    [
        (0.0, F.Gaussian),
        (1.0, F.Poisson),
        (2.0, F.Gamma),
        (3.0, F.InverseGaussian),
    ],
    ids=["p=0-Gaussian", "p=1-Poisson", "p=2-Gamma", "p=3-InverseGaussian"],
)
def test_tweedie_deviance_special_cases(var_power, family):
    # the Tweedie unit deviance for p = 0, 1, 2, 3 is the deviance of the
    # Gaussian, Poisson, Gamma and inverse Gaussian families
    tweedie = F.Tweedie(var_power=var_power)
    fam = family()
    kwds = {"var_weights": _VAR_WEIGHTS, "scale": _SCALE}
    assert_allclose(
        tweedie.deviance(_Y_POS, _MU_POS, freq_weights=_FREQ_WEIGHTS, **kwds),
        fam.deviance(_Y_POS, _MU_POS, freq_weights=_FREQ_WEIGHTS, **kwds),
        rtol=1e-12,
    )
    assert_allclose(
        tweedie.resid_dev(_Y_POS, _MU_POS, **kwds),
        fam.resid_dev(_Y_POS, _MU_POS, **kwds),
        rtol=1e-12,
    )


def _anscombe_reference(variance, endog, mu, var_weights, scale):
    # (A(y) - A(mu)) / v(mu)**(1/6) * sqrt(var_weights / scale) with
    # A(x) the integral of v(t)**(-1/3), integrated numerically
    var_weights = np.broadcast_to(var_weights, endog.shape)
    resid = [
        integrate.quad(lambda t: variance(t) ** (-1 / 3), m, y, epsabs=0)[0]
        / variance(m) ** (1 / 6)
        * np.sqrt(w / scale)
        for y, m, w in zip(endog, mu, var_weights, strict=True)
    ]
    return np.array(resid)


_ANSCOMBE_CASES = {
    "Gaussian": (F.Gaussian, lambda t: 1.0, _Y_POS - 1, _MU_POS),
    "Poisson": (F.Poisson, lambda t: t, _Y_COUNT, _MU_COUNT),
    "Gamma": (F.Gamma, lambda t: t**2, _Y_POS, _MU_POS),
    "InverseGaussian": (F.InverseGaussian, lambda t: t**3, _Y_POS, _MU_POS),
    "Binomial": (F.Binomial, lambda t: t * (1 - t), _Y_BIN, _MU_BIN),
    "NegativeBinomial": (
        functools.partial(F.NegativeBinomial, alpha=_NB_ALPHA),
        lambda t: t + _NB_ALPHA * t**2,
        _Y_COUNT,
        _MU_COUNT,
    ),
    "Tweedie-p=1.5": (
        functools.partial(F.Tweedie, var_power=1.5),
        lambda t: t**1.5,
        _Y_POS,
        _MU_POS,
    ),
    "Tweedie-p=3": (
        functools.partial(F.Tweedie, var_power=3.0),
        lambda t: t**3,
        _Y_POS,
        _MU_POS,
    ),
}


@pytest.mark.parametrize(
    "case", list(_ANSCOMBE_CASES.values()), ids=list(_ANSCOMBE_CASES)
)
def test_resid_anscombe_definition(case):
    # rtol=1e-7 covers the error of the numerical integration
    family, variance, endog, mu = case
    fam = family()
    expected = _anscombe_reference(variance, endog, mu, _VAR_WEIGHTS, _SCALE)
    resid = fam.resid_anscombe(endog, mu, var_weights=_VAR_WEIGHTS, scale=_SCALE)
    assert_allclose(resid, expected, rtol=1e-7)
    expected1 = _anscombe_reference(variance, endog, mu, 1.0, 1.0)
    assert_allclose(fam.resid_anscombe(endog, mu), expected1, rtol=1e-7)


def test_resid_anscombe_binomial_counts():
    # in the scale of the counts, v(s) = s * (1 - s / n) for s successes
    fam, prop, mu = _binomial_counts()
    n = fam.n
    expected = [
        integrate.quad(
            lambda t, n_i=n_i: (t * (1 - t / n_i)) ** (-1 / 3),
            m * n_i, y * n_i, epsabs=0,
        )[0]
        / (m * n_i * (1 - m)) ** (1 / 6)
        * np.sqrt(w / _SCALE)
        for y, m, n_i, w in zip(prop, mu, n, _VAR_WEIGHTS, strict=True)
    ]
    resid = fam.resid_anscombe(prop, mu, var_weights=_VAR_WEIGHTS, scale=_SCALE)
    assert_allclose(resid, expected, rtol=1e-7)


@pytest.mark.parametrize(
    "family, expected",
    [
        (F.Poisson, lambda y: (y + y.mean()) / 2),
        (F.Gaussian, lambda y: (y + y.mean()) / 2),
        (F.Gamma, lambda y: (y + y.mean()) / 2),
        (F.InverseGaussian, lambda y: (y + y.mean()) / 2),
        (functools.partial(F.NegativeBinomial, alpha=1.0),
         lambda y: (y + y.mean()) / 2),
        (F.Tweedie, lambda y: (y + y.mean()) / 2),
        (F.Binomial, lambda y: (y + 0.5) / 2),
    ],
    ids=_FAMILY_IDS[:3] + _FAMILY_IDS[4:] + ["Binomial"],
)
def test_starting_mu(family, expected):
    y = np.array([0.0, 1.0, 1.0, 0.0, 1.0, 1.0])
    assert_allclose(family().starting_mu(y), expected(y), rtol=1e-15)


@pytest.mark.parametrize(
    "family, mu, expected",
    [
        (F.Poisson(), _MU_COUNT, lambda mu: mu),
        (F.Poisson(L.Sqrt()), _MU_COUNT, lambda mu: 4 * np.ones_like(mu)),
        (F.Gaussian(), _MU_POS, np.ones_like),
        (F.Gaussian(L.Log()), _MU_POS, lambda mu: mu**2),
        (F.Gamma(), _MU_POS, lambda mu: mu**2),
        (F.Gamma(L.Log()), _MU_POS, np.ones_like),
        (F.InverseGaussian(), _MU_POS, lambda mu: mu**3 / 4),
        (F.Binomial(), _MU_BIN, lambda mu: mu * (1 - mu)),
        (F.NegativeBinomial(alpha=_NB_ALPHA), _MU_COUNT,
         lambda mu: mu / (1 + _NB_ALPHA * mu)),
        (F.Tweedie(var_power=1.5), _MU_POS, lambda mu: mu**0.5),
    ],
    ids=[
        "Poisson-log", "Poisson-sqrt", "Gaussian-identity", "Gaussian-log",
        "Gamma-inverse", "Gamma-log", "InverseGaussian-inverse_squared",
        "Binomial-logit", "NegativeBinomial-log", "Tweedie-log",
    ],
)
def test_irls_weights(family, mu, expected):
    # w = 1 / (g'(mu)**2 * v(mu)) in closed form
    assert_allclose(family.weights(mu), expected(mu), rtol=1e-12)


@pytest.mark.parametrize(
    "family, mu, linear_predictor",
    [
        (F.Poisson(), _MU_COUNT, np.log),
        (F.Gaussian(), _MU_POS, lambda mu: mu),
        (F.Gamma(), _MU_POS, lambda mu: 1 / mu),
        (F.InverseGaussian(), _MU_POS, lambda mu: mu**-2),
        (F.Binomial(), _MU_BIN, lambda mu: np.log(mu / (1 - mu))),
    ],
    ids=["Poisson", "Gaussian", "Gamma", "InverseGaussian", "Binomial"],
)
def test_predict_fitted(family, mu, linear_predictor):
    # predict is the link and fitted its inverse
    lin_pred = family.predict(mu)
    assert_allclose(lin_pred, linear_predictor(mu), rtol=1e-12)
    assert_allclose(family.fitted(lin_pred), mu, rtol=1e-12)


def test_gaussian_weights_none_deprecated():
    # the weights of the identity link do not depend on mu
    family = F.Gaussian()
    with pytest.warns(FutureWarning, match="mu=None to weights is deprecated"):
        weights = family.weights(None)
    assert weights == family.weights(np.array(3.0)) == 1


@pytest.mark.parametrize(
    "family",
    [F.Gaussian(link=L.Log()), F.Poisson(link=L.Identity())],
    ids=["Gaussian-Log", "Poisson-Identity"],
)
def test_weights_none_raises(family):
    # the weights depend on mu
    with pytest.raises(TypeError, match="mu must be array_like"):
        family.weights(None)


@pytest.mark.parametrize(
    "family, endog, variance",
    [
        (F.Gaussian(), _Y_POS - 1, np.ones_like),
        (F.Gamma(), _Y_POS, lambda mu: mu**2),
        (F.InverseGaussian(), _Y_POS, lambda mu: mu**3),
    ],
    ids=["Gaussian", "Gamma", "InverseGaussian"],
)
def test_get_distribution_var_weights(family, endog, variance):
    # mean mu, variance scale * v(mu) / var_weights, and the log density is
    # loglike_obs
    distr = family.get_distribution(_MU_POS, _SCALE, var_weights=_VAR_WEIGHTS)
    mean, var = distr.stats()
    assert_allclose(mean, _MU_POS, rtol=1e-12)
    assert_allclose(var, _SCALE * variance(_MU_POS) / _VAR_WEIGHTS, rtol=1e-12)
    ll_obs = family.loglike_obs(
        endog, _MU_POS, var_weights=_VAR_WEIGHTS, scale=_SCALE
    )
    assert_allclose(distr.logpdf(endog), ll_obs, rtol=1e-12)


@pytest.mark.parametrize(
    "family, endog, mu, variance",
    [
        (F.Poisson(), _Y_COUNT, _MU_COUNT, lambda mu: mu),
        (F.NegativeBinomial(alpha=_NB_ALPHA), _Y_COUNT, _MU_COUNT,
         lambda mu: mu + _NB_ALPHA * mu**2),
        (F.Binomial(), _Y_BIN, _MU_BIN, lambda mu: mu * (1 - mu)),
    ],
    ids=["Poisson", "NegativeBinomial", "Binomial"],
)
def test_get_distribution_discrete(family, endog, mu, variance):
    # scale and var_weights are ignored
    distr = family.get_distribution(mu, scale=_SCALE, var_weights=_VAR_WEIGHTS)
    mean, var = distr.stats()
    assert_allclose(mean, mu, rtol=1e-12)
    assert_allclose(var, variance(mu), rtol=1e-12)
    assert_allclose(distr.logpmf(endog), family.loglike_obs(endog, mu), rtol=1e-12)


def test_get_distribution_binomial_trials():
    n_trials = np.array([3, 4, 10, 9, 8])
    distr = F.Binomial().get_distribution(_MU_BIN, n_trials=n_trials)
    mean, var = distr.stats()
    assert_allclose(mean, n_trials * _MU_BIN, rtol=1e-12)
    assert_allclose(var, n_trials * _MU_BIN * (1 - _MU_BIN), rtol=1e-12)


# (family, endog, mu) for the array_like checks of the family methods; the
# default Gaussian link is the identity, which returns a list unchanged
_ARRAY_LIKE_FAMILIES = {
    "Poisson": (F.Poisson(), _Y_COUNT, _MU_COUNT),
    "Gaussian": (F.Gaussian(), _Y_POS - 1, _MU_POS),
    "Gamma": (F.Gamma(), _Y_POS, _MU_POS),
    "Binomial": (F.Binomial(), _Y_BIN, _MU_BIN),
    "InverseGaussian": (F.InverseGaussian(), _Y_POS, _MU_POS),
    "NegativeBinomial": (F.NegativeBinomial(alpha=_NB_ALPHA), _Y_COUNT, _MU_COUNT),
    "Tweedie": (F.Tweedie(var_power=1.5), _Y_COUNT, _MU_COUNT),
}
_ARRAY_LIKE_METHODS = [
    "starting_mu",
    "weights",
    "deviance",
    "resid_dev",
    "fitted",
    "predict",
    "loglike_obs",
    "loglike",
    "resid_anscombe",
    "get_distribution",
]
_ARRAY_LIKE_CASES = [
    (name, method)
    for name in _ARRAY_LIKE_FAMILIES
    for method in _ARRAY_LIKE_METHODS
    if not (name == "Tweedie" and method == "get_distribution")
]


def _family_method_kwargs(family, method, endog, mu):
    weighted = {"var_weights": _VAR_WEIGHTS, "scale": _SCALE}
    freq = {"freq_weights": _FREQ_WEIGHTS}
    return {
        "starting_mu": {"y": endog},
        "weights": {"mu": mu},
        "deviance": {"endog": endog, "mu": mu, **weighted, **freq},
        "resid_dev": {"endog": endog, "mu": mu, **weighted},
        "fitted": {"lin_pred": family.predict(mu)},
        "predict": {"mu": mu},
        "loglike_obs": {"endog": endog, "mu": mu, **weighted},
        "loglike": {"endog": endog, "mu": mu, **weighted, **freq},
        "resid_anscombe": {"endog": endog, "mu": mu, **weighted},
        "get_distribution": {"mu": mu, **weighted},
    }[method]


@pytest.mark.parametrize("container", ["list", "tuple", "Series"])
@pytest.mark.parametrize(
    "name, method",
    _ARRAY_LIKE_CASES,
    ids=[f"{name}.{method}" for name, method in _ARRAY_LIKE_CASES],
)
def test_family_array_like_input(name, method, container):
    # the arrays of the family methods are array_like; lists and tuples
    # raised a TypeError or were returned unchanged, Series were returned or
    # aligned on their index
    family, endog, mu = _ARRAY_LIKE_FAMILIES[name]
    kwargs = _family_method_kwargs(family, method, endog, mu)
    converted = {}
    for i, (key, value) in enumerate(kwargs.items()):
        if not isinstance(value, np.ndarray):
            converted[key] = value
        elif container == "Series":
            # a different index for each argument
            index = np.arange(value.shape[0]) + 10 * (i + 1)
            converted[key] = pd.Series(value, index=index)
        else:
            converted[key] = {"list": list, "tuple": tuple}[container](
                value.tolist()
            )
    expected = getattr(family, method)(**kwargs)
    result = getattr(family, method)(**converted)
    if method == "get_distribution":
        assert_allclose(result.mean(), expected.mean(), rtol=1e-13)
        assert_allclose(result.var(), expected.var(), rtol=1e-13)
    elif method in ("deviance", "loglike"):
        assert np.ndim(result) == 0
        assert_allclose(result, expected, rtol=1e-13)
    else:
        assert type(result) is np.ndarray
        assert_allclose(result, expected, rtol=1e-13)


@pytest.mark.parametrize(
    "container, container1",
    [(list, list), (tuple, tuple), (pd.DataFrame, pd.Series)],
    ids=["list", "tuple", "pandas"],
)
def test_binomial_initialize_array_like(container, container1):
    # a list of (successes, failures) rows raised an AttributeError
    successes = np.array([0.0, 2.0, 5.0, 9.0, 4.0])
    trials = np.array([3.0, 4.0, 10.0, 9.0, 8.0])
    endog = np.column_stack([successes, trials - successes])
    endog_in = container(endog.tolist())
    prop, n = F.Binomial().initialize(endog_in, np.ones(5))
    assert type(prop) is np.ndarray
    assert_allclose(prop, successes / trials, rtol=1e-15)
    assert_allclose(n, trials, rtol=1e-15)
    prop1, n1 = F.Binomial().initialize(container1(_Y_BIN.tolist()), np.ones(5))
    assert type(prop1) is np.ndarray
    assert_allclose(prop1, _Y_BIN, rtol=1e-15)
    assert_allclose(n1, np.ones(5), rtol=1e-15)


def test_binomial_varfunc_deriv():
    """
    Regression: Binomial.deriv should return 1 - 2*p where p = _clean(mu/n).

    Prior to the fix, deriv returned 1 - 2*mu (correct only for n=1).
    For n > 1 the formula was wrong; this test covers the general case.
    """
    from statsmodels.genmod.families.varfuncs import Binomial as BinomialVar

    # n=10: deriv(mu) = 1 - 2*_clean(mu/10)
    bv = BinomialVar(n=10)
    mu_vals = np.array([1.0, 2.0, 5.0, 8.0])
    expected = 1 - 2 * bv._clean(mu_vals / 10)
    assert_allclose(bv.deriv(mu_vals), expected)

    # n=1 (Bernoulli): old and new formula agree
    bv1 = BinomialVar(n=1)
    mu_01 = np.array([0.1, 0.3, 0.7, 0.9])
    assert_allclose(bv1.deriv(mu_01), 1 - 2 * mu_01, rtol=1e-10)

    # Finite-difference numerical check against V'(mu)
    h = 1e-5
    mu0 = 3.0
    numerical = (bv(mu0 + h) - bv(mu0 - h)) / (2 * h)
    assert_allclose(bv.deriv(mu0), numerical, rtol=1e-4)


_MU_SIGNED = np.array([-2.0, -0.5, 0.5, 2.0, 3.5])


@pytest.mark.parametrize(
    "varfunc, mu, variance, deriv",
    [
        (V.constant, _MU_SIGNED, np.ones_like, np.zeros_like),
        (V.VarianceFunction(), _MU_SIGNED, np.ones_like, np.zeros_like),
        (V.mu, _MU_SIGNED, np.abs, np.sign),
        (V.mu_squared, _MU_SIGNED, lambda m: m**2, lambda m: 2 * m),
        (V.mu_cubed, _MU_SIGNED, lambda m: np.abs(m) ** 3,
         lambda m: 3 * m * np.abs(m)),
        (V.Power(power=1.5), _MU_SIGNED, lambda m: np.abs(m) ** 1.5,
         lambda m: 1.5 * np.sign(m) * np.abs(m) ** 0.5),
        (V.binary, _MU_BIN, lambda m: m * (1 - m), lambda m: 1 - 2 * m),
        (V.Binomial(n=10), np.array([1.0, 4.0, 9.5]),
         lambda m: m * (1 - m / 10), lambda m: 1 - m / 5),
        (V.nbinom, _MU_COUNT, lambda m: m + m**2, lambda m: 1 + 2 * m),
        (V.NegativeBinomial(alpha=0.4), _MU_COUNT, lambda m: m + 0.4 * m**2,
         lambda m: 1 + 0.8 * m),
    ],
    ids=[
        "constant", "VarianceFunction", "mu", "mu_squared", "mu_cubed",
        "Power(1.5)", "binary", "Binomial(10)", "nbinom", "NegativeBinomial(0.4)",
    ],
)
def test_varfuncs_closed_form(varfunc, mu, variance, deriv):
    # the variance functions and their derivatives; the power variance uses
    # |mu|, so its derivative changes sign with mu
    assert_allclose(varfunc(mu), variance(mu), rtol=1e-12)
    assert_allclose(varfunc.deriv(mu), deriv(mu), rtol=1e-12)
    assert_equal(np.shape(varfunc(mu)), mu.shape)


@pytest.mark.parametrize(
    "varfunc, edges, inside",
    [
        (V.Binomial(n=1), [-1.0, 0.0], np.finfo(float).eps),
        (V.Binomial(n=1), [1.0, 2.0], 1 - np.finfo(float).eps),
        (V.Binomial(n=10), [0.0, 10.0], 10 * np.finfo(float).eps),
        (V.NegativeBinomial(alpha=0.4), [-1.0, 0.0], np.finfo(float).eps),
    ],
    ids=["Binomial-lower", "Binomial-upper", "Binomial(10)", "NegativeBinomial"],
)
def test_varfuncs_clip(varfunc, edges, inside):
    # mu / n is clipped to [eps, 1 - eps] (Binomial) and mu to [eps, inf)
    # (NegativeBinomial)
    eps = np.finfo(float).eps
    edges = np.array(edges)
    if isinstance(varfunc, V.Binomial):
        p = np.clip(edges / varfunc.n, eps, 1 - eps)
        assert_allclose(varfunc(edges), varfunc.n * p * (1 - p), rtol=1e-12)
        assert_allclose(varfunc.deriv(edges), 1 - 2 * p, rtol=1e-12)
    else:
        assert_allclose(varfunc(edges), eps + 0.4 * eps**2, rtol=1e-12)
        assert_allclose(varfunc.deriv(edges), 1 + 0.8 * eps, rtol=1e-12)
    assert np.all(varfunc(edges) > 0)
    assert_allclose(varfunc(np.array([inside])), varfunc(edges[:1]), rtol=1e-12)


@pytest.mark.skipif(
    PLATFORM_32 or SP_LT_115,
    reason=(
            "scipy.special.log_wright_bessel does not have sufficient accuracy on "
            "32-bit platforms or in SciPy 1.14, and is used with SciPy 1.15 and later"
    )
)
def test_tweedie_log_wright_bessel():
    """
    Test the scipy log_wright_bessel function.
    Values taken from https://github.com/statsmodels/statsmodels/issues/9234.
    """
    endog = np.array(
        [
            [0, 0, 0, 0],
            [192.85613765, 7.84301478, 182.15075391, 51.85940469],
            [39.49500056, 4.07506614, 2.97574021, 92.37706761],
        ]
    )
    endog = endog.ravel()
    mu = np.array(
        [
            [40.8384544, 40.8384544, 7.26705526, 7.26705526],
            [192.85613765, 7.26705526, 182.15075391, 40.8384544],
            [40.8384544, 8.33852205, 2.97574021, 8.33852205],
        ]
    )
    mu = mu.ravel()
    var_weights = np.array(
        [
            [6.3831906, 0.47627479, 1.1490363, 5.11229578],
            [13.72221246, 79.00111743, 15.33762454, 29.44406732],
            [33.02803322, 12.84154581, 6.17631048, 1.73855041],
        ]
    )
    var_weights = var_weights.ravel()
    scale = np.array([1.0])
    p = 1.5
    tweedie = Tweedie(var_power=p)
    # results of the new loglike_obs function with the scipy log_wright_bessel function

    loglike_results = tweedie.loglike_obs(
        endog, mu, var_weights=var_weights, scale=scale
    )

    # expected results, previously loglike_obs would have had overflow issues with 'inf' values
    expected_results = np.array(
        [
            [-81.58352325, -6.08726542, -6.19502375, -27.56291842],
            [-3.55638127, -0.92296862, -3.45786323, -8.24816698],
            [-2.04396817, -7.41592981, -0.83535226, -58.47804978],
        ]
    )
    expected_results = expected_results.ravel()

    assert_allclose(loglike_results, expected_results)


def _tweedie_data():
    endog = np.array([0, 1.5, 0, 2, 4, 7, 3, 8.0])
    exog = np.column_stack((np.ones(8), np.arange(8.0)))
    groups = np.repeat(np.arange(4), 2)
    return endog, exog, groups


@pytest.mark.parametrize(
    "link, name",
    [(L.Identity(), "Identity"), (L.Power(), "Power"), (L.Power(power=1), "Power")],
)
@pytest.mark.parametrize("var_power", [1.5, 2])
def test_tweedie_identity_link_domain_warning(link, name, var_power):
    # every power link was allowed, so the identity link gave no warning
    from statsmodels.genmod.generalized_estimating_equations import GEE
    from statsmodels.genmod.generalized_linear_model import GLM

    endog, exog, groups = _tweedie_data()
    family = Tweedie(link=link, var_power=var_power)
    match = f"The {name} link function does not respect the domain of the Tweedie"
    with pytest.warns(DomainWarning, match=match) as record:
        GLM(endog, exog, family=family)
    assert record[0].filename == __file__
    with pytest.warns(DomainWarning, match=match):
        GEE(endog, exog, groups, family=family)


@pytest.mark.parametrize(
    "link, var_power",
    [
        (None, 1.5),
        (L.Log(), 1.5),
        (L.Power(power=-0.5), 1.5),
        (L.Power(power=0.5), 1.5),
        # the normal distribution, whose mean can be negative
        (L.Identity(), 0),
    ],
)
def test_tweedie_link_no_domain_warning(link, var_power):
    from statsmodels.genmod.generalized_estimating_equations import GEE
    from statsmodels.genmod.generalized_linear_model import GLM

    endog, exog, groups = _tweedie_data()
    family = Tweedie(link=link, var_power=var_power)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DomainWarning)
        GLM(endog, exog, family=family)
        GEE(endog, exog, groups, family=family)
