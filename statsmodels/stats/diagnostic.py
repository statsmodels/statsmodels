"""
Various Statistical Tests

Author: josef-pktd
License: BSD-3

Notes
-----
In many cases of Lagrange multiplier tests both the LM test and the F test are
returned. Some alternative test statistic results have not been verified.

TODO
* refactor to store intermediate results

missing:

* pvalues for breaks_hansen
* additional options, compare with R, check where ddof is appropriate
* new tests:
  - breaks_ap, more recent breaks tests
  - specification tests against nonparametric alternatives
"""

from __future__ import annotations

from statsmodels.compat.pandas import deprecate_kwarg

from collections.abc import Iterable
from typing import NamedTuple
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import solve_triangular

from statsmodels.regression.linear_model import GLS, OLS, WLS, RegressionResultsWrapper
from statsmodels.stats._adnorm import anderson_statistic, normal_ad
from statsmodels.stats._fast_dist import chi2_sf, f_sf
from statsmodels.stats._lilliefors import (
    kstest_exponential,
    kstest_fit,
    kstest_normal,
    lilliefors,
)
from statsmodels.stats._results_store import ResultsStore
from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    dict_like,
    float_like,
    int_like,
    is_int_like,
    match_by_labels,
    string_like,
)
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels
from statsmodels.tsa.tsatools import lagmat

__all__ = [
    "EscancianoLobatoResult",
    "GoldfeldQuandtResult",
    "LMTestResult",
    "NonNestedTestResult",
    "PesaranTimmermannResult",
    "VuongTestResult",
    "acorr_breusch_godfrey",
    "acorr_escanciano_lobato",
    "acorr_ljungbox",
    "acorr_lm",
    "anderson_statistic",
    "compare_cox",
    "compare_j",
    "compare_vuong",
    "het_arch",
    "het_breuschpagan",
    "het_goldfeldquandt",
    "het_white",
    "kstest_exponential",
    "kstest_fit",
    "kstest_normal",
    "lilliefors",
    "linear_harvey_collier",
    "linear_lm",
    "linear_rainbow",
    "normal_ad",
    "pesaran_timmermann",
    "spec_white",
]


NESTED_ERROR = """\
The exog in results_x and in results_z are nested. {test} requires \
that models are non-nested.
"""


def _check_nested_exog(small, large):
    """
    Check if a larger exog nests a smaller exog

    Parameters
    ----------
    small : ndarray
        exog from smaller model, with no more columns than large
    large : ndarray
        exog from larger model

    Returns
    -------
    bool
        True if small is nested by large
    """

    coef = np.linalg.lstsq(large, small, rcond=None)[0]
    err = small - large @ coef
    return np.linalg.matrix_rank(np.c_[large, err]) == large.shape[1]


def _check_nested_results(results_x, results_z):
    if not isinstance(results_x, RegressionResultsWrapper):
        raise TypeError("results_x must come from a linear regression model")
    if not isinstance(results_z, RegressionResultsWrapper):
        raise TypeError("results_z must come from a linear regression model")
    endog_x = results_x.model.endog
    endog_z = results_z.model.endog
    if endog_x.shape[0] != endog_z.shape[0]:
        # the non-nested tests combine residuals from the two fits element
        # by element; mismatched samples used to leak a bare numpy
        # broadcast error instead of naming the problem
        raise ValueError(
            "the two models must be fit on the same number of observations; got "
            f"{endog_x.shape[0]} and {endog_z.shape[0]}. This happens, for "
            "example, if missing values are dropped from the variables of only "
            "one of the models."
        )
    if not np.allclose(endog_x, endog_z):
        raise ValueError("endogenous variables in models are not the same")

    x = results_x.model.exog
    z = results_z.model.exog

    nested = False
    if x.shape[1] <= z.shape[1]:
        nested = nested or _check_nested_exog(x, z)
    else:
        nested = nested or _check_nested_exog(z, x)
    return nested


class NonNestedTestResult(NamedTuple):
    """
    Result of :func:`compare_cox` and :func:`compare_j`.

    Parameters
    ----------
    statistic : float
        The test statistic, a z statistic for the Cox test and a t statistic
        for the J test.
    pvalue : float
        The two-sided p-value of the statistic.
    res_store : ResultsStore or None
        An instance of a dummy class with intermediate results attached as
        attributes, if ``store`` was True, otherwise None.
    """

    statistic: float
    pvalue: float
    res_store: ResultsStore | None


def _check_same_whitening(results_x, results_z):
    # the non-nested tests combine the whitened data of the two models, which
    # needs both models to whiten the data in the same way
    model_x = results_x.model
    model_z = results_z.model
    data = np.column_stack((model_x.endog, model_x.exog, model_z.exog))
    whitened_x = np.asarray(model_x.whiten(data))
    whitened_z = np.asarray(model_z.whiten(data))
    # the same weights, sigma or rho give the same whitened data up to
    # rounding; atol relative to the largest value, so that elements close to
    # zero do not fail the comparison because of rounding
    if whitened_x.shape != whitened_z.shape or not np.allclose(
        whitened_x, whitened_z, rtol=1e-10, atol=1e-10 * np.abs(whitened_z).max()
    ):
        raise ValueError(
            "the two models must whiten the data in the same way, for "
            "example WLS models with the same weights, GLS models with the "
            "same sigma or GLSAR models with the same rho. GLSAR results of "
            "iterative_fit estimate rho for each model; fit the second model "
            "with the rho of the first, for example "
            "GLSAR(y, exog_z, rho=res_x.model.rho).fit()"
        )


@_returns_python_scalars
def compare_cox(
    results_x, results_z, store=False, *, result_object: bool | None = None
):
    """
    Compute the Cox test for non-nested models

    Parameters
    ----------
    results_x : RegressionResults
        The result instance of first model.
    results_z : RegressionResults
        The result instance of second model.
    store : bool, default False
        If true, then the intermediate results are returned.
    result_object : bool, optional
        Flag indicating whether to return the results as a
        ``NonNestedTestResult`` NamedTuple instead of a plain tuple. When
        ``store=True`` the NamedTuple holds the same three elements as the
        legacy tuple, so it unpacks identically and is always returned, with no warning. When ``store=False`` the legacy two-element tuple
        is returned by default and a ``FutureWarning`` is issued.

        .. deprecated:: 0.15.0

            In release 0.17.0 or after July 2027, whichever is later, the
            default will change to always return a
            ``NonNestedTestResult``. Set ``result_object=True`` to opt in
            now, or ``result_object=False`` to silence the warning and
            keep the current return type.

    Returns
    -------
    NonNestedTestResult
        If ``result_object=True``, a NamedTuple with fields ``statistic``,
        ``pvalue``, and ``res_store`` (``res_store`` is ``None`` when not
        computed). See
        :class:`~statsmodels.stats.diagnostic.NonNestedTestResult`.

    Otherwise (the deprecated default), a plain tuple made up of:

    tstat : float
        t statistic for the test that including the fitted values of the
        first model in the second model has no effect.
    pvalue : float
        two-sided pvalue for the t statistic
    res_store : ResultsStore, optional
        Intermediate results. Returned if store is True.

    Raises
    ------
    TypeError
        If a result does not come from a linear regression model.
    ValueError
        If the models are nested, have different ``endog`` or numbers of
        observations, or whiten the data in different ways.

    Notes
    -----
    Tests of non-nested hypothesis might not provide unambiguous answers.
    The test should be performed in both directions and it is possible
    that both or neither test rejects. See [1]_ for more information.

    Formulas from [1]_, section 8.3.4 translated to code

    Matches results for Example 8.3 in Greene

    The test uses the whitened data of the models, ``wendog`` and ``wexog``.
    For ``OLS`` results these are ``endog`` and ``exog``. For ``WLS``, ``GLS``
    and ``GLSAR`` results it is the Cox test of the transformed models, whose
    sums of squared residuals are the ``ssr`` of the results. Both models must
    whiten the data in the same way, for example ``WLS`` models with the same
    weights, ``GLS`` models with the same ``sigma`` or ``GLSAR`` models with
    the same ``rho``. ``GLSAR`` results of ``iterative_fit`` estimate ``rho``
    for each model, so fit the second model with the ``rho`` of the first, for
    example ``GLSAR(y, exog_z, rho=res_x.model.rho).fit()``.

    .. versionchanged:: 0.16.0

        The auxiliary regressions used the data before whitening, although
        the sums of squared residuals of ``WLS``, ``GLS`` and ``GLSAR``
        results are those of the whitened data. The statistic and the p-value
        change for these results, and models that whiten the data in
        different ways raise a ``ValueError``. ``OLS`` results are unchanged.

    References
    ----------
    .. [1] Greene, W. H. Econometric Analysis. New Jersey. Prentice Hall;
       5th edition. (2002).
    """
    result_object = bool_like(result_object, "result_object", optional=True)
    if _check_nested_results(results_x, results_z):
        raise ValueError(NESTED_ERROR.format(test="Cox comparison"))
    _check_same_whitening(results_x, results_z)
    # the auxiliary regressions use the whitened data, as the sums of squared
    # residuals of the results do; for OLS these are the data of the model
    x = results_x.model.wexog
    z = results_z.model.wexog
    nobs = results_x.model.wendog.shape[0]
    sigma2_x = results_x.ssr / nobs
    sigma2_z = results_z.ssr / nobs
    yhat_x = results_x.model.whiten(results_x.fittedvalues)
    res_dx = OLS(yhat_x, z).fit()
    err_zx = res_dx.resid
    res_xzx = OLS(err_zx, x).fit()
    err_xzx = res_xzx.resid

    sigma2_zx = sigma2_x + np.dot(err_zx.T, err_zx) / nobs
    c01 = nobs / 2.0 * (np.log(sigma2_z) - np.log(sigma2_zx))
    v01 = sigma2_x * np.dot(err_xzx.T, err_xzx) / sigma2_zx**2
    q = c01 / np.sqrt(v01)
    pval = 2 * stats.norm.sf(np.abs(q))

    if store:
        res = ResultsStore()
        res.res_dx = res_dx
        res.res_xzx = res_xzx
        res.c01 = c01
        res.v01 = v01
        res.q = q
        res.pvalue = pval
        res.dist = stats.norm
    else:
        res = None

    if result_object is None and not store:
        warnings.warn(
            "compare_cox currently returns a plain tuple whose length "
            "depends on the store argument. In release 0.17 or after "
            "July 2027, whichever is later, the default behavior will "
            "switch to always returning a NonNestedTestResult NamedTuple. "
            "Set result_object=True to switch now, or "
            "result_object=False to keep the current behavior and "
            "silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    if result_object or store:
        return NonNestedTestResult(q, pval, res)
    return q, pval


@_returns_python_scalars
def compare_j(
    results_x,
    results_z,
    store=False,
    cov_type="nonrobust",
    cov_kwds=None,
    *,
    result_object: bool | None = None,
):
    """
    Compute the J-test for non-nested models

    Parameters
    ----------
    results_x : RegressionResults
        The result instance of first model.
    results_z : RegressionResults
        The result instance of second model.
    store : bool, default False
        If true, then the intermediate results are returned.
    cov_type : str, default "nonrobust"
        Covariance type of the auxiliary regression. The default is
        "nonrobust" which uses the classic OLS covariance estimator. All
        covariance types supported by ``OLS.fit`` are accepted. With a robust
        covariance type the p-value uses the normal distribution instead of
        the t distribution.

        .. versionadded:: 0.16.0
    cov_kwds : dict, default None
        Dictionary of covariance options passed to ``OLS.fit``. See OLS.fit
        for more details.

        .. versionadded:: 0.16.0
    result_object : bool, optional
        Flag indicating whether to return the results as a
        ``NonNestedTestResult`` NamedTuple instead of a plain tuple. When
        ``store=True`` the NamedTuple holds the same three elements as the
        legacy tuple, so it unpacks identically and is always returned, with no warning. When ``store=False`` the legacy two-element tuple
        is returned by default and a ``FutureWarning`` is issued.

        .. deprecated:: 0.15.0

            In release 0.17.0 or after July 2027, whichever is later, the
            default will change to always return a
            ``NonNestedTestResult``. Set ``result_object=True`` to opt in
            now, or ``result_object=False`` to silence the warning and
            keep the current return type.

    Returns
    -------
    NonNestedTestResult
        If ``result_object=True``, a NamedTuple with fields ``statistic``,
        ``pvalue``, and ``res_store`` (``res_store`` is ``None`` when not
        computed). See
        :class:`~statsmodels.stats.diagnostic.NonNestedTestResult`.

    Otherwise (the deprecated default), a plain tuple made up of:

    tstat : float
        t statistic for the test that including the fitted values of the
        first model in the second model has no effect.
    pvalue : float
        two-sided pvalue for the t statistic
    res_store : ResultsStore, optional
        Intermediate results. Returned if store is True.

    Raises
    ------
    TypeError
        If the results do not come from linear regression models.
    ValueError
        If the models are nested, have different dependent variables or
        numbers of observations, or whiten the data in different ways.

    Notes
    -----
    From description in Greene, section 8.3.3. Matches results for Example
    8.3, Greene.

    The auxiliary regression is an ``OLS`` regression of the whitened
    ``endog`` on the whitened fitted values of ``results_x`` and the whitened
    ``exog`` of ``results_z``. For ``OLS`` results these are the data and the
    fitted values themselves. Both models must whiten the data in the same
    way, for example ``WLS`` models with the same weights, ``GLS`` models with
    the same ``sigma`` or ``GLSAR`` models with the same ``rho``. ``GLSAR``
    results of ``iterative_fit`` estimate ``rho`` for each model, so fit the
    second model with the ``rho`` of the first, for example
    ``GLSAR(y, exog_z, rho=res_x.model.rho).fit()``.

    .. versionchanged:: 0.16.0

        The auxiliary regression used the data before whitening, so the
        weights of ``WLS``, ``GLS`` and ``GLSAR`` results entered the test
        only through the fitted values. The statistic and the p-value change
        for these results, and models that whiten the data in different ways
        raise a ``ValueError``. ``OLS`` results are unchanged.

    Tests of non-nested hypothesis might not provide unambiguous answers.
    The test should be performed in both directions and it is possible
    that both or neither test rejects. See Greene for more information.

    References
    ----------
    .. [1] Greene, W. H. Econometric Analysis. New Jersey. Prentice Hall;
       5th edition. (2002).
    """
    result_object = bool_like(result_object, "result_object", optional=True)
    cov_type = string_like(cov_type, "cov_type", lower=False)
    cov_kwds = dict_like(cov_kwds, "cov_kwds", optional=True)
    if _check_nested_results(results_x, results_z):
        raise ValueError(NESTED_ERROR.format(test="J comparison"))
    _check_same_whitening(results_x, results_z)
    y = results_x.model.wendog
    z = results_z.model.wexog
    yhat_x = results_x.model.whiten(results_x.fittedvalues)
    res_zx = OLS(y, np.column_stack((yhat_x, z))).fit(
        cov_type=cov_type, cov_kwds=cov_kwds
    )
    tstat = res_zx.tvalues[0]
    pval = res_zx.pvalues[0]
    if store:
        res = ResultsStore()
        res.res_zx = res_zx
        res.dist = stats.t(res_zx.df_resid) if res_zx.use_t else stats.norm
        res.teststat = tstat
        res.pvalue = pval
    else:
        res = None

    if result_object is None and not store:
        warnings.warn(
            "compare_j currently returns a plain tuple whose length "
            "depends on the store argument. In release 0.17 or after "
            "July 2027, whichever is later, the default behavior will "
            "switch to always returning a NonNestedTestResult NamedTuple. "
            "Set result_object=True to switch now, or "
            "result_object=False to keep the current behavior and "
            "silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    if result_object or store:
        return NonNestedTestResult(tstat, pval, res)
    return tstat, pval


class VuongTestResult(NamedTuple):
    """
    Result of :func:`compare_vuong`.

    .. versionadded:: 0.16.0

    Parameters
    ----------
    statistic : float
        Vuong z-statistic. Positive values favor the first model.
    pvalue : float
        P-value for the chosen alternative.
    """

    statistic: float
    pvalue: float


def _vuong_loglike_obs(results, name):
    """Return the per-observation log-likelihood of a results instance."""
    model = results.model
    if not hasattr(model, "loglikeobs"):
        raise ValueError(
            f"The model of {name} does not provide the log-likelihood of "
            "each observation (loglikeobs), which is needed for the Vuong "
            "test."
        )
    llobs = np.asarray(model.loglikeobs(np.asarray(results.params)), dtype=float)
    if not np.allclose(llobs.sum(), results.llf, rtol=1e-6):
        raise ValueError(
            f"The observation-wise log-likelihood of {name} does not add up "
            "to its log-likelihood value llf."
        )
    return llobs


@_returns_python_scalars
def compare_vuong(results1, results2, correction="none", alternative="two-sided"):
    r"""
    Vuong test for non-nested likelihood models.

    .. versionadded:: 0.16.0

    Parameters
    ----------
    results1 : Results
        Results instance of the first model. The model needs to provide
        the log-likelihood of each observation (``loglikeobs``), for example
        Logit, Probit, Poisson, NegativeBinomial or ZeroInflatedPoisson.
    results2 : Results
        Results instance of the second model, estimated on the same
        observations and with the same dependent variable as the first model.
    correction : {"none", "aic", "bic"}, optional
        Correction for the number of estimated parameters of the two models.
        "aic" is the Akaike and "bic" is the Schwarz type correction of the
        log-likelihood ratio. The default is "none", which applies no
        correction.
    alternative : {"two-sided", "larger", "smaller"}, optional
        Alternative hypothesis. "larger" tests whether the first model is
        closer to the true distribution than the second model, "smaller"
        tests the opposite direction. The default is "two-sided".

    Returns
    -------
    VuongTestResult
        A NamedTuple with fields:

        statistic : float
            Vuong z-statistic. Positive values favor the first model.
        pvalue : float
            P-value for the chosen alternative.

    Notes
    -----
    The null hypothesis is that both models are equally close to the true
    data generating process, measured by the Kullback-Leibler divergence.
    With :math:`m_i = \log f_1(y_i | x_i) - \log f_2(y_i | x_i)` the
    difference of the log-likelihood contributions of observation
    :math:`i`, the statistic is

    .. math::

       V = \frac{\sqrt{n}\,\bar{m}}{\hat{\omega}}, \qquad
       \hat{\omega}^2 = \frac{1}{n - 1}\sum_{i=1}^n (m_i - \bar{m})^2 ,

    which is asymptotically standard normal under the null hypothesis [1]_.
    Vuong's original definition of :math:`\hat{\omega}^2` divides by :math:`n`
    instead of :math:`n - 1`. The difference is asymptotically negligible and
    the version here is the one used by the ``vuong`` function of the R
    package pscl. The ``vuongtest`` function of the R package nonnest2 divides
    by :math:`n`, so that its statistic is larger than the one here by the
    factor :math:`\sqrt{n / (n - 1)}`.

    The corrected versions are the Schwarz and Akaike type corrections of
    Section 6 of [1]_, see also [2]_ for their use in practice. They replace
    the log-likelihood ratio :math:`\sum_i m_i` in the numerator by
    :math:`\sum_i m_i - (k_1 - k_2)` for "aic" and
    :math:`\sum_i m_i - (k_1 - k_2) \log(n) / 2` for "bic", where
    :math:`k_1` and :math:`k_2` are the number of estimated parameters
    ``len(results.params)``. This counts every estimated parameter, including
    the dispersion parameter of a negative binomial model. The ``vuong``
    function of pscl does not count the dispersion parameter of a negative
    binomial model, so that the corrected statistics differ from the pscl
    values if a negative binomial model is involved.

    The uncorrected statistic and the corrected statistics for models with the
    same parameter counts, for example Poisson against zero-inflated Poisson
    or Logit against Probit, agree with the results of ``vuong`` in pscl.
    pscl reports the one-sided p-value in the direction of the preferred
    model.

    The test is only valid for non-nested (or overlapping but not nested)
    models, and it assumes that both models are not equivalent, so that
    :math:`\omega^2 > 0`. Statsmodels does not check whether the models are
    nested. Vuong's preliminary test of the null hypothesis
    :math:`\omega^2 = 0`, which is needed for nested or overlapping models,
    is not performed. Using the test for nested models, for example Poisson
    against negative binomial, or for zero-inflation, should be done with
    care, see [3]_.

    If the log-likelihood contributions of the two models are exactly equal,
    so that the estimated :math:`\hat{\omega}` is exactly zero, the statistic
    is not defined and both the statistic and the p-value of the result are
    NaN. No warning is issued. Models that are only numerically almost
    identical, for example the same model estimated with different
    optimizers, produce a finite statistic that is meaningless.

    References
    ----------
    .. [1] Vuong, Quang H. 1989. "Likelihood Ratio Tests for Model Selection
       and Non-Nested Hypotheses." Econometrica 57 (2): 307-333.
    .. [2] Desmarais, Bruce A., and Jeffrey J. Harden. 2013. "Testing for
       Zero Inflation in Count Models: Bias Correction for the Vuong Test."
       The Stata Journal 13 (4): 810-835.
    .. [3] Wilson, Paul. 2015. "The Misuse of the Vuong Test for Non-Nested
       Models to Test for Zero-Inflation." Economics Letters 127: 51-53.

    Examples
    --------
    Compare a Logit and a Probit model for the same binary outcome.

    >>> import statsmodels.api as sm
    >>> from statsmodels.stats.api import compare_vuong
    >>> data = sm.datasets.spector.load()
    >>> exog = sm.add_constant(data.exog)
    >>> res_logit = sm.Logit(data.endog, exog).fit(disp=False)
    >>> res_probit = sm.Probit(data.endog, exog).fit(disp=False)
    >>> result = compare_vuong(res_logit, res_probit, correction="aic")
    >>> statistic, pvalue = result
    >>> print(f"statistic={statistic:.4f}, pvalue={pvalue:.4f}")
    statistic=-0.4972, pvalue=0.6190

    The statistic is small and the p-value is large, so the test does not
    distinguish between the two models.
    """
    correction = string_like(correction, "correction", options=("none", "aic", "bic"))
    alternative = string_like(
        alternative,
        "alternative",
        options=("two-sided", "larger", "smaller"),
    )
    llobs1 = _vuong_loglike_obs(results1, "results1")
    llobs2 = _vuong_loglike_obs(results2, "results2")
    if llobs1.shape != llobs2.shape:
        raise ValueError(
            "The two models must be estimated with the same number of observations."
        )
    if not np.array_equal(
        np.asarray(results1.model.endog), np.asarray(results2.model.endog)
    ):
        raise ValueError("The two models must have the same dependent variable.")
    nobs = llobs1.shape[0]
    diff = llobs1 - llobs2
    omega = np.std(diff, ddof=1)
    if omega == 0:
        return VuongTestResult(np.nan, np.nan)

    lr = diff.sum()
    k_diff = np.size(results1.params) - np.size(results2.params)
    if correction == "aic":
        lr = lr - k_diff
    elif correction == "bic":
        lr = lr - k_diff * np.log(nobs) / 2
    statistic = lr / (np.sqrt(nobs) * omega)

    if alternative == "two-sided":
        pvalue = 2 * stats.norm.sf(np.abs(statistic))
    elif alternative == "larger":
        pvalue = stats.norm.sf(statistic)
    else:
        pvalue = stats.norm.cdf(statistic)
    return VuongTestResult(statistic, pvalue)


class PesaranTimmermannResult(NamedTuple):
    """
    Result of :func:`pesaran_timmermann`.

    Parameters
    ----------
    statistic : float
        Normal test statistic.
    pvalue : float
        P-value for the chosen alternative.
    res_store : ResultsStore or None
        An instance of a dummy class with intermediate results attached as
        attributes, if ``store`` was True, otherwise None.
    """

    statistic: float
    pvalue: float
    res_store: ResultsStore | None


@_returns_python_scalars
def pesaran_timmermann(actual, predicted, alternative="two-sided"):
    r"""
    Pesaran-Timmermann test of directional predictive accuracy.

    Parameters
    ----------
    actual : array_like
        Realized values. The direction is classified by ``actual > 0``.
    predicted : array_like
        Forecasted or predicted values. The direction is classified by
        ``predicted > 0``.
    alternative : {"two-sided", "larger", "smaller"}, default "two-sided"
        Alternative hypothesis for the directional accuracy statistic.

    Returns
    -------
    PesaranTimmermannResult
        A NamedTuple with fields:

        statistic : float
            Normal test statistic.
        pvalue : float
            P-value for the chosen alternative.
        res_store : ResultsStore or None
            Intermediate results.

    Notes
    -----
    The Pesaran-Timmermann test evaluates whether the realized and predicted
    signs are independent. Let

    .. math::

       \hat{p} = n^{-1}\sum_{t=1}^n 1\{\operatorname{sign}(y_t)
       = \operatorname{sign}(\hat{y}_t)\}

    be the observed success rate, and let

    .. math::

       \hat{p}_* = \hat{p}_y \hat{p}_z + (1 - \hat{p}_y)(1 - \hat{p}_z)

    denote the success rate implied by independence, where
    :math:`\hat{p}_y` and :math:`\hat{p}_z` are the sample proportions of
    positive realizations and positive predictions. The test statistic is

    .. math::

       S_n = \frac{\hat{p} - \hat{p}_*} {\sqrt{\hat{v} - \hat{w}}},

    where

    .. math::

       \hat{v} = \hat{p}_* (1 - \hat{p}_*) / n

    and

    .. math::

       \hat{w} = \left[(2\hat{p}_y - 1)^2 \hat{p}_z (1 - \hat{p}_z)
       + (2\hat{p}_z - 1)^2 \hat{p}_y (1 - \hat{p}_y)\right] / n.

    Under the null of no directional predictive ability, the statistic is
    asymptotically standard normal.

    References
    ----------
    .. [1] Pesaran, M. H., and Timmermann, A. "A Simple Nonparametric Test
       of Predictive Performance." Journal of Business & Economic Statistics
       10, no. 4 (1992): 461-465.
    """
    m = match_by_labels(
        actual, predicted, names=["actual", "predicted"], func="pesaran_timmermann"
    )
    actual, predicted = m.arrays
    actual = array_like(actual, "actual", ndim=1)
    predicted = array_like(predicted, "predicted", ndim=1)
    alternative = string_like(
        alternative,
        "alternative",
        options=("two-sided", "larger", "smaller"),
    )

    if actual.shape[0] != predicted.shape[0]:
        raise ValueError("actual and predicted must have the same length")
    if actual.shape[0] < 2:
        raise ValueError("actual and predicted must contain at least 2 values")
    if not np.all(np.isfinite(actual)) or not np.all(np.isfinite(predicted)):
        raise ValueError("actual and predicted must contain only finite values")

    nobs = actual.shape[0]
    realized_pos = (actual > 0).astype(float)
    predicted_pos = (predicted > 0).astype(float)

    p_y = realized_pos.mean()
    p_z = predicted_pos.mean()
    p_hat = np.mean(realized_pos == predicted_pos)
    p_ind = p_y * p_z + (1 - p_y) * (1 - p_z)

    v_hat = p_ind * (1 - p_ind) / nobs
    w_hat = (
        ((2 * p_y - 1) ** 2) * p_z * (1 - p_z) + ((2 * p_z - 1) ** 2) * p_y * (1 - p_y)
    ) / nobs
    variance = v_hat - w_hat
    # An alternative exact estimator that includes terms of order n^2.
    # Retailed but not what was used in P-T
    # w_hat = (
    #     ((2 * p_y - 1) ** 2) * p_z * (1 - p_z)
    #     + ((2 * p_z - 1) ** 2) * p_y * (1 - p_y)
    # ) / nobs + 4 * p_y * (1 - p_y) * p_z * (1 - p_z) / nobs**2

    if variance <= 0:
        raise ValueError(
            "Pesaran-Timmermann test is undefined when the estimated "
            "variance is non-positive."
        )

    statistic = (p_hat - p_ind) / np.sqrt(variance)
    if alternative == "two-sided":
        pvalue = 2 * stats.norm.sf(np.abs(statistic))
    elif alternative == "larger":
        pvalue = stats.norm.sf(statistic)
    else:
        pvalue = stats.norm.cdf(statistic)

    res_store = ResultsStore()
    res_store.statistic = statistic
    res_store.pvalue = pvalue
    res_store.dist = stats.norm
    res_store.alternative = alternative
    res_store.nobs = nobs
    res_store.p_hat = p_hat
    res_store.p_ind = p_ind
    res_store.p_y = p_y
    res_store.p_z = p_z
    res_store.v_hat = v_hat
    res_store.w_hat = w_hat
    res_store.variance = variance

    return PesaranTimmermannResult(statistic, pvalue, res_store)


@deprecate_kwarg("cov_kwargs", "cov_kwds")
def compare_encompassing(results_x, results_z, cov_type="nonrobust", cov_kwds=None):
    r"""
    Davidson-MacKinnon encompassing test for comparing non-nested models

    Parameters
    ----------
    results_x : RegressionResults
        The result instance of first model.
    results_z : RegressionResults
        The result instance of second model.
    cov_type : str, default "nonrobust"
        Covariance type. The default is "nonrobust" which uses the classic
        OLS covariance estimator. Specify one of "HC0", "HC1", "HC2", "HC3"
        to use White's covariance estimator. All covariance types supported
        by ``OLS.fit`` are accepted.
    cov_kwds : dict, default None
        Dictionary of covariance options passed to ``OLS.fit``. See OLS.fit
        for more details.

    Returns
    -------
    DataFrame
        A DataFrame with two rows and four columns. The row labeled x
        contains results for the null that the model contained in
        results_x is equivalent to the encompassing model. The results in
        the row labeled z correspond to the test that the model contained
        in results_z are equivalent to the encompassing model. The columns
        are the test statistic, its p-value, and the numerator and
        denominator degrees of freedom. The test statistic has an F
        distribution. The numerator degree of freedom is the number of
        variables in the encompassing model that are not in the x or z model.
        The denominator degree of freedom is the number of observations minus
        the number of variables in the nesting model.

    Raises
    ------
    TypeError
        If the results do not come from linear regression models.
    ValueError
        If the models are nested, have different dependent variables or
        numbers of observations, or whiten the data in different ways.

    Notes
    -----
    The null is that the fit produced using x is the same as the fit
    produced using both x and z. When testing whether x is encompassed,
    the model estimated is

    .. math::

        Y = X\beta + Z_1\gamma + \epsilon

    where :math:`Z_1` are the columns of :math:`Z` that are not spanned by
    :math:`X`. The null is :math:`H_0:\gamma=0`. When testing whether z is
    encompassed, the roles of :math:`X` and :math:`Z` are reversed.

    Implementation of Davidson and MacKinnon (1993)'s encompassing test.
    Performs two Wald tests where models x and z are compared to a model
    that nests the two. The Wald tests are performed by using an OLS
    regression.

    The regressions use the whitened data of the models, ``wendog`` and
    ``wexog``. For ``OLS`` results these are ``endog`` and ``exog``. For
    ``WLS``, ``GLS`` and ``GLSAR`` results the nesting model has the same
    weights, ``sigma`` or ``rho`` as the two models, which must whiten the
    data in the same way. ``GLSAR`` results of ``iterative_fit`` estimate
    ``rho`` for each model, so fit the second model with the ``rho`` of the
    first, for example ``GLSAR(y, exog_z, rho=res_x.model.rho).fit()``.

    .. versionchanged:: 0.16.0

        The regressions used the data before whitening, which ignored the
        weights of ``WLS``, ``GLS`` and ``GLSAR`` results. The statistics and
        the p-values change for these results, and models that whiten the data
        in different ways raise a ``ValueError``. ``OLS`` results are
        unchanged.
    """
    if _check_nested_results(results_x, results_z):
        raise ValueError(NESTED_ERROR.format(test="Testing encompassing"))
    _check_same_whitening(results_x, results_z)

    y = results_x.model.wendog
    x = results_x.model.wexog
    z = results_z.model.wexog

    def _test_nested(endog, a, b, cov_est, cov_kwds):
        err = b - a @ np.linalg.lstsq(a, b, rcond=None)[0]
        u, s, v = np.linalg.svd(err)
        eps = np.finfo(np.double).eps
        tol = s.max(axis=-1, keepdims=True) * max(err.shape) * eps
        non_zero = np.abs(s) > tol
        aug = err @ v[:, non_zero]
        aug_reg = np.hstack([a, aug])
        k_a = aug.shape[1]
        k = aug_reg.shape[1]

        res = OLS(endog, aug_reg).fit(cov_type=cov_est, cov_kwds=cov_kwds)
        r_matrix = np.zeros((k_a, k))
        r_matrix[:, -k_a:] = np.eye(k_a)
        test = res.wald_test(r_matrix, use_f=True, scalar=True)
        stat, pvalue = test.statistic, test.pvalue
        df_num, df_denom = int(test.df_num), int(test.df_denom)
        return stat, pvalue, df_num, df_denom

    x_nested = _test_nested(y, x, z, cov_type, cov_kwds)
    z_nested = _test_nested(y, z, x, cov_type, cov_kwds)
    return pd.DataFrame(
        [x_nested, z_nested],
        index=["x", "z"],
        columns=["stat", "pvalue", "df_num", "df_denom"],
    )


def _warn_non_integer(value, name):
    """
    Warn if an array of integers was given with non-integer values

    Parameters
    ----------
    value : array_like
        The values as given, after their conversion to an integer array,
        which truncated any non-integer values, has been checked.
    name : str
        The name of the parameter, used in the warning.
    """
    value = np.asarray(value)
    if value.dtype.kind != "f":
        return
    non_integer = value[value != np.trunc(value)]
    if non_integer.size:
        warnings.warn(
            f"{name} must be integers, but contains {non_integer.tolist()}. "
            "Non-integer values are truncated to integers, and non-integer "
            f"{name} will raise a ValueError in statsmodels 0.18.0. Pass "
            f"integer {name} to silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )


def acorr_ljungbox(
    x,
    lags=None,
    boxpierce=False,
    model_df=0,
    period=None,
    return_df=None,
    auto_lag=False,
):
    """
    Ljung-Box test of autocorrelation in residuals

    Parameters
    ----------
    x : array_like
        The data series. The data is demeaned before the test statistic is
        computed.
    lags : int or array_like of int, optional
        If lags is an integer then this is taken to be the largest lag
        that is included, the test result is reported for all smaller lag
        length. If lags is a list or array, then all lags are included up to
        the largest lag in the list, however only the tests for the lags in
        the list are reported. If lags is None, then the default maxlag is
        min(10, nobs // 5). The default number of lags changes if period
        is set.

        All lags must be integers >= 1 and the largest lag must be smaller
        than nobs, the number of observations. An empty sequence is not
        allowed.

        .. versionchanged:: 0.16.0

            A ``ValueError`` is raised if lags is empty or contains a value
            below 1. Previously lag 0 and negative lags silently reported the
            statistic of another lag or failed with an unrelated error.

        .. deprecated:: 0.16.0

            Non-integer values in a list or array of lags, such as 1.5 in
            ``[1.5, 3]``, are truncated to integers and issue a
            ``FutureWarning``. Non-integer lags will raise a ``ValueError`` in
            statsmodels 0.18.0.
    boxpierce : bool, default False
        If true, then additional to the results of the Ljung-Box test also the
        Box-Pierce test results are returned.
    model_df : int, default 0
        Number of degrees of freedom consumed by the model. In an ARMA model,
        this value is usually p+q where p is the AR order and q is the MA
        order. This value is subtracted from the degrees-of-freedom used in
        the test so that the adjusted dof for the statistics are
        lags - model_df. If lags - model_df <= 0, then NaN is returned.
    period : int, default None
        The period of a Seasonal time series.  Used to compute the max lag
        for seasonal data which uses min(2*period, nobs // 5) if set. If None,
        then the default rule is used to set the number of lags. When set, must
        be >= 2.
    return_df : bool, optional
        Unused. A DataFrame is always returned.

        .. deprecated:: 0.16.0

            ``return_df`` has no effect and will be removed in statsmodels
            0.18.0. Passing any value issues a ``FutureWarning``.
    auto_lag : bool, default False
        Flag indicating whether to choose the largest lag with the data-driven
        rule of [2]_, from all lags below nobs. `lags` and `period` are ignored.
        The p-values are not those of the test in [2]_, see Notes.

    Returns
    -------
    DataFrame
        Frame with columns:

        * lb_stat - The Ljung-Box test statistic.
        * lb_pvalue - The p-value based on chi-square distribution. The
          p-value is computed as chi2.sf(lb_stat, dof) where dof is
          lag - model_df. If lag - model_df <= 0, then NaN is returned for
          the pvalue.
        * bp_stat - The Box-Pierce test statistic.
        * bp_pvalue - The p-value based for Box-Pierce test on chi-square
          distribution. The p-value is computed as chi2.sf(bp_stat, dof)
          where dof is lag - model_df. If lag - model_df <= 0, then NaN is
          returned for the pvalue.

    Raises
    ------
    ValueError
        If lags is empty or contains a value below 1, if the largest lag is
        not smaller than nobs, or if the default number of lags (used when
        lags is None) is below 1 because the series is too short.

    See Also
    --------
    statsmodels.regression.linear_model.OLS.fit
        Regression model fitting.
    statsmodels.regression.linear_model.RegressionResults
        Results from linear regression models.
    statsmodels.stats.diagnostic.acorr_escanciano_lobato
        Test with a data-driven number of lags that is robust to ARCH effects.
    statsmodels.stats.stattools.q_stat
        Ljung-Box test statistic computed from estimated
        autocorrelations.

    Notes
    -----
    Ljung-Box and Box-Pierce statistic differ in their scaling of the
    autocorrelation function. Ljung-Box test has better finite-sample
    properties.

    The p-values assume independent observations under the null hypothesis. If
    the variance changes over time, as with ARCH effects, the tests reject too
    often in samples of any size.

    With `auto_lag`, only the rule for the number of lags is the one of [2]_.
    The p-values are the usual ones for a fixed number of lags and ignore that
    it was chosen with the same data. The test in [2]_ uses autocorrelations
    that are robust to ARCH effects and a chi-square distribution with one
    degree of freedom, see
    :func:`~statsmodels.stats.diagnostic.acorr_escanciano_lobato`.

    References
    ----------
    .. [1] Greene, W. "Econometric Analysis," 5th ed., Pearson, 2003.
    .. [2] Escanciano, J. C. and Lobato, I. N. 2009. "An automatic Portmanteau
          test for serial correlation." Journal of Econometrics, 151(2),
          140-149.

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> data = sm.datasets.sunspots.load_pandas().data
    >>> res = sm.tsa.ARIMA(data["SUNACTIVITY"], order=(1, 0, 1)).fit()
    >>> sm.stats.acorr_ljungbox(res.resid, lags=[10])
          lb_stat  lb_pvalue
    10     214.11   1.83e-40
    """
    # Avoid cyclic import
    from statsmodels.tsa.stattools._stattools import acf

    if return_df is not None:
        warnings.warn(
            "return_df is unused and will be removed in statsmodels 0.18.0. "
            "acorr_ljungbox always returns a DataFrame. Remove the return_df "
            "argument to silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    x = array_like(x, "x")
    period = int_like(period, "period", optional=True)
    model_df = int_like(model_df, "model_df", optional=False, bool_deprecated="numpy")
    if period is not None and period <= 1:
        raise ValueError("period must be >= 2")
    if model_df < 0:
        raise ValueError("model_df must be >= 0")
    nobs = x.shape[0]
    if auto_lag:
        maxlag = nobs - 1

        # Compute sum of squared autocorrelations
        sacf = acf(x, nlags=maxlag, fft=True)

        if not boxpierce:
            q_sacf = (
                nobs
                * (nobs + 2)
                * np.cumsum(
                    sacf[1 : maxlag + 1] ** 2 / (nobs - np.arange(1, maxlag + 1))
                )
            )
        else:
            q_sacf = nobs * np.cumsum(sacf[1 : maxlag + 1] ** 2)

        # obtain thresholds
        q = 2.4
        threshold = np.sqrt(q * np.log(nobs))
        # The threshold maximises over lags 1..maxlag. sacf[0] is the lag-0
        # autocorrelation, which is identically 1, so including it fixed
        # threshold_metric at sqrt(nobs) for every input and made the
        # comparison below equivalent to nobs <= q * log(nobs), which has no
        # solution. The penalty on the first branch was therefore never used.
        threshold_metric = np.abs(sacf[1:]).max() * np.sqrt(nobs)

        # compute penalized sum of squared autocorrelations
        if threshold_metric <= threshold:
            q_sacf = q_sacf - (np.arange(1, nobs) * np.log(nobs))
        else:
            q_sacf = q_sacf - (2 * np.arange(1, nobs))

        # q_sacf is built from sacf[1:] and penalised with np.arange(1, nobs),
        # so q_sacf[j] is the criterion for lag j + 1. Convert the index of the
        # maximum into a lag rather than using it directly.
        # note: np.argmax returns first (i.e., smallest) index of largest value
        lags = np.argmax(q_sacf) + 1
        lags = max(1, lags)  # optimal lag has to be at least 1
        lags = int_like(lags, "lags")
        lags = np.arange(1, lags + 1)
    elif period is not None or lags is None:
        if period is not None:
            default_maxlag = min(nobs // 5, 2 * period)
        else:
            default_maxlag = min(nobs // 5, 10)
        if default_maxlag < 1:
            raise ValueError(
                "lags must be positive integers, but the default number of "
                f"lags is below 1 for nobs={nobs}. Set lags explicitly to a "
                "value smaller than nobs or use a longer series."
            )
        lags = np.arange(1, default_maxlag + 1, dtype=int)
    elif not isinstance(lags, Iterable):
        lags = int_like(lags, "lags", bool_deprecated="numpy")
        if lags < 1:
            # validate before building the range, which would be empty
            raise ValueError(
                f"lags must be positive integers, got {lags} (nobs={nobs})"
            )
        lags = np.arange(1, lags + 1)
    lags_given = lags
    lags = array_like(lags, "lags", dtype="int")
    if lags.size == 0:
        raise ValueError(
            f"lags must be positive integers, got an empty lags (nobs={nobs})"
        )
    if lags.min() < 1:
        # lag 0 used to index the cumulative sum at -1 and silently returned
        # the statistic for the largest lag
        raise ValueError(
            "lags must be positive integers, got a smallest lag of "
            f"{lags.min()} (nobs={nobs})"
        )
    maxlag = lags.max()
    if maxlag >= nobs:
        # an autocorrelation at lag >= nobs is undefined; requesting one
        # used to crash inside acf with a broadcast error
        raise ValueError(
            f"The maximum lag ({maxlag}) must be smaller than the number "
            f"of observations ({nobs})"
        )
    _warn_non_integer(lags_given, "lags")

    # normalize by nobs not (nobs-nlags)
    # SS: unbiased=False is default now
    sacf = acf(x, nlags=maxlag, fft=True)
    sacf2 = sacf[1 : maxlag + 1] ** 2 / (nobs - np.arange(1, maxlag + 1))
    qljungbox = nobs * (nobs + 2) * np.cumsum(sacf2)[lags - 1]
    adj_lags = lags - model_df
    pval = np.full_like(qljungbox, np.nan)
    loc = adj_lags > 0
    pval[loc] = stats.chi2.sf(qljungbox[loc], adj_lags[loc])

    if not boxpierce:
        return pd.DataFrame({"lb_stat": qljungbox, "lb_pvalue": pval}, index=lags)

    qboxpierce = nobs * np.cumsum(sacf[1 : maxlag + 1] ** 2)[lags - 1]
    pvalbp = np.full_like(qljungbox, np.nan)
    pvalbp[loc] = stats.chi2.sf(qboxpierce[loc], adj_lags[loc])
    return pd.DataFrame(
        {
            "lb_stat": qljungbox,
            "lb_pvalue": pval,
            "bp_stat": qboxpierce,
            "bp_pvalue": pvalbp,
        },
        index=lags,
    )


class EscancianoLobatoResult(NamedTuple):
    """
    Result of :func:`acorr_escanciano_lobato`.

    Parameters
    ----------
    statistic : float
        The test statistic.
    pvalue : float
        The p-value from the chi-square distribution with one degree of freedom.
    lags : int
        The number of autocorrelations in the statistic.
    """

    statistic: float
    pvalue: float
    lags: int


@_returns_python_scalars
def acorr_escanciano_lobato(x, maxlag=None):
    """
    Escanciano-Lobato automatic portmanteau test for autocorrelation

    The number of lags is chosen from the data, and the test is robust to
    conditional heteroskedasticity, such as ARCH effects.

    Parameters
    ----------
    x : array_like
        The data series, 1-d. The data is demeaned before the test statistic is
        computed.
    maxlag : int, optional
        The largest number of lags that can be chosen, at least 1 and smaller
        than nobs, the number of observations. Default is min(10, nobs // 5).

    Returns
    -------
    EscancianoLobatoResult
        A result object with fields:

        statistic : float
            The test statistic.
        pvalue : float
            The p-value from the chi-square distribution with one degree of
            freedom.
        lags : int
            The number of autocorrelations in the statistic.

    See Also
    --------
    statsmodels.stats.diagnostic.acorr_ljungbox
        Ljung-Box test for given numbers of lags.

    Notes
    -----
    The null hypothesis is that x is not autocorrelated. The statistic for p
    lags is

    .. math::

        Q_p = n \\sum_{j=1}^p \\tilde\\rho_j^2,
        \\quad \\tilde\\rho_j^2 = \\hat\\gamma_j^2 / \\hat\\tau_j

    where :math:`\\hat\\gamma_j` is the autocovariance at lag j and
    :math:`\\hat\\tau_j` is the mean of the products of the squared deviations
    from the mean that are j observations apart. The number of lags maximizes
    :math:`Q_p` minus a penalty, which is :math:`p \\log n` if all
    :math:`\\sqrt{n} |\\tilde\\rho_j|` are at most :math:`\\sqrt{2.4 \\log n}`, and
    :math:`2 p` otherwise. In large samples one lag is chosen under the null
    hypothesis, so that the distribution has one degree of freedom.

    The distribution is for an observed series. It does not take into account
    that residuals depend on estimated parameters.

    .. versionadded:: 0.16.0

    References
    ----------
    .. [1] Escanciano, J. C. and Lobato, I. N. 2009. "An automatic Portmanteau
          test for serial correlation." Journal of Econometrics, 151(2),
          140-149.

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> data = sm.datasets.macrodata.load_pandas().data
    >>> change = data["infl"].diff().dropna()
    >>> res = sm.stats.acorr_escanciano_lobato(change)
    >>> res.lags
    1
    >>> round(res.pvalue, 5)
    0.00039
    """
    x = array_like(x, "x")
    nobs = x.shape[0]
    maxlag = int_like(maxlag, "maxlag", optional=True)
    if maxlag is None:
        maxlag = min(10, nobs // 5)
    if not 1 <= maxlag < nobs:
        raise ValueError(
            "maxlag must be at least 1 and smaller than the number of "
            f"observations, got maxlag={maxlag} (nobs={nobs})"
        )
    x = x - x.mean()
    x2 = x**2
    lags = np.arange(1, maxlag + 1)
    autocov = np.array([x[j:] @ x[:-j] for j in lags]) / nobs
    tau = np.array([x2[j:] @ x2[:-j] for j in lags]) / (nobs - lags)
    # squared autocorrelations, robust to conditional heteroskedasticity
    rho2 = autocov**2 / tau
    penalty = np.log(nobs) if nobs * rho2.max() <= 2.4 * np.log(nobs) else 2
    statistics = nobs * np.cumsum(rho2)
    selected = np.argmax(statistics - penalty * lags)
    statistic = statistics[selected]
    return EscancianoLobatoResult(
        statistic, stats.chi2.sf(statistic, 1), int(lags[selected])
    )


class LMTestResult(NamedTuple):
    """
    Result of :func:`acorr_lm`, :func:`het_arch`, and  :func:`acorr_breusch_godfrey`.

    Parameters
    ----------
    lm : float
        Lagrange multiplier test statistic.
    lmpval : float
        The p-value of the Lagrange multiplier test.
    fval : float
        The F statistic of the F test, an alternative version of the same test.
    fpval : float
        The p-value of the F test.
    res_store : ResultsStore or None
        An instance of a dummy class with intermediate results attached as
        attributes, if ``store`` was True, otherwise None.
    """

    lm: float
    lmpval: float
    fval: float
    fpval: float
    res_store: ResultsStore | None


@_returns_python_scalars
def acorr_lm(
    resid,
    nlags=None,
    store=False,
    *,
    period=None,
    ddof=0,
    cov_type="nonrobust",
    cov_kwds=None,
    result_object: bool | None = None,
):
    """
    Lagrange Multiplier tests for autocorrelation

    This is a generic Lagrange Multiplier test for autocorrelation. Returns
    Engle's ARCH test if resid is the squared residual array. Breusch-Godfrey
    is a variation on this test with additional exogenous variables.

    Parameters
    ----------
    resid : array_like
        Time series to test.
    nlags : int, default None
        Highest lag to use.
    store : bool, default False
        If true then the intermediate results are also returned.
    period : int, default None
        The period of a Seasonal time series.  Used to compute the max lag
        for seasonal data which uses min(2*period, nobs // 5) if set. If None,
        then the default rule is used to set the number of lags. When set, must
        be >= 2.
    ddof : int, default 0
        The number of degrees of freedom consumed by the model used to
        produce resid. The default value is 0.
    cov_type : str, default "nonrobust"
        Covariance type. The default is "nonrobust" which uses the classic
        OLS covariance estimator. Specify one of "HC0", "HC1", "HC2", "HC3"
        to use White's covariance estimator. All covariance types supported
        by ``OLS.fit`` are accepted.
    cov_kwds : dict, default None
        Dictionary of covariance options passed to ``OLS.fit``. See OLS.fit for
        more details.
    result_object : bool, optional
        Flag indicating whether to return the results as an ``LMTestResult``
        NamedTuple instead of a plain tuple. When ``store=True`` the
        NamedTuple holds the same five elements as the legacy tuple, so it
        unpacks identically and is always returned, with no warning.
        When ``store=False`` the legacy four-element tuple is returned by
        default and a ``FutureWarning`` is issued.

        .. deprecated:: 0.15.0

            In release 0.17.0 or after July 2027, whichever is later, the
            default will change to always return an ``LMTestResult``. Set
            ``result_object=True`` to opt in now, or
            ``result_object=False`` to silence the warning and keep the
            current return type.

    Returns
    -------
    LMTestResult
        If ``result_object=True``, a NamedTuple with fields ``lm``,
        ``lmpval``, ``fval``, ``fpval``, and ``res_store`` (``res_store``
        is ``None`` when not computed). See
        :class:`~statsmodels.stats.diagnostic.LMTestResult`.

    Otherwise (the deprecated default), a plain tuple made up of:

    lm : float
        Lagrange multiplier test statistic.
    lmpval : float
        The p-value for Lagrange multiplier test.
    fval : float
        The f statistic of the F test, alternative version of the same
        test based on F test for the parameter restriction.
    fpval : float
        The pvalue of the F test.
    res_store : ResultsStore, optional
        Intermediate results. Only returned if store=True.

    See Also
    --------
    het_arch
        Conditional heteroskedasticity testing.
    acorr_breusch_godfrey
        Breusch-Godfrey test for serial correlation.
    acorr_ljungbox
        Ljung-Box test for serial correlation.

    Notes
    -----
    The test statistic is computed as (nobs - ddof) * r2 where r2 is the
    R-squared from a regression on the residual on nlags lags of the
    residual.
    """
    resid = array_like(resid, "resid", ndim=1)
    cov_type = string_like(cov_type, "cov_type")
    cov_kwds = {} if cov_kwds is None else cov_kwds
    cov_kwds = dict_like(cov_kwds, "cov_kwds")
    result_object = bool_like(result_object, "result_object", optional=True)
    # A NumPy integer such as int8 keeps its dtype when it is subtracted from
    # the number of observations and overflows there
    if is_int_like(ddof, strict=True):
        ddof = int(ddof)
    nobs = resid.shape[0]
    if period is not None and nlags is None:
        maxlag = min(nobs // 5, 2 * period)
    elif nlags is None:
        maxlag = min(10, nobs // 5)
    else:
        maxlag = nlags

    xdall = lagmat(resid[:, None], maxlag, trim="both")
    nobs = xdall.shape[0]
    xdall = np.c_[np.ones((nobs, 1)), xdall]
    xshort = resid[-nobs:]
    res_store = ResultsStore()
    usedlag = maxlag

    resols = OLS(xshort, xdall[:, : usedlag + 1]).fit(
        cov_type=cov_type, cov_kwds=cov_kwds
    )
    fval = float(resols.fvalue)
    fpval = float(resols.f_pvalue)
    if cov_type == "nonrobust":
        lm = (nobs - ddof) * resols.rsquared
        lmpval = chi2_sf(lm, usedlag)
        # Note: deg of freedom for LM test: nvars - constant = lags used
    else:
        r_matrix = np.hstack((np.zeros((usedlag, 1)), np.eye(usedlag)))
        test_stat = resols.wald_test(r_matrix, use_f=False, scalar=True)
        lm = float(test_stat.statistic)
        lmpval = float(test_stat.pvalue)

    if store:
        res_store.resols = resols
        res_store.usedlag = usedlag
    else:
        res_store = None

    if result_object is None and not store:
        warnings.warn(
            "acorr_lm currently returns a plain tuple whose length "
            "depends on the store argument. In release 0.17 or after "
            "July 2027, whichever is later, the default behavior will "
            "switch to always returning an LMTestResult NamedTuple. Set "
            "result_object=True to switch now, or result_object=False "
            "to keep the current behavior and silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    if result_object or store:
        return LMTestResult(lm, lmpval, fval, fpval, res_store)
    return lm, lmpval, fval, fpval


def het_arch(
    resid, nlags=None, store=False, ddof=0, *, result_object: bool | None = None
):
    """
    Engle's Test for Autoregressive Conditional Heteroscedasticity (ARCH)

    Parameters
    ----------
    resid : array_like
        residuals from an estimation, or time series, 1-d or a column with
        shape (nobs, 1).

        .. versionchanged:: 0.16.0

           A list or a tuple is accepted. It used to raise a TypeError.
    nlags : int, default None
        Highest lag to use.
    store : bool, default False
        If true then the intermediate results are also returned
    ddof : int, default 0
        If the residuals are from a regression, or ARMA estimation, then there
        are recommendations to correct the degrees of freedom by the number
        of parameters that have been estimated, for example ddof=p+q for an
        ARMA(p,q).
    result_object : bool, optional
        Flag indicating whether to return the results as an ``LMTestResult``
        NamedTuple instead of a plain tuple. When ``store=True`` the
        NamedTuple holds the same five elements as the legacy tuple, so it
        unpacks identically and is always returned, with no warning.
        When ``store=False`` the legacy four-element tuple is returned by
        default and a ``FutureWarning`` is issued.

        .. deprecated:: 0.15.0

            In release 0.17.0 or after July 2027, whichever is later, the
            default will change to always return an ``LMTestResult``. Set
            ``result_object=True`` to opt in now, or
            ``result_object=False`` to silence the warning and keep the
            current return type.

    Returns
    -------
    LMTestResult
        If ``result_object=True``, a NamedTuple with fields ``lm``,
        ``lmpval``, ``fval``, ``fpval``, and ``res_store`` (``res_store``
        is ``None`` when not computed). See
        :class:`~statsmodels.stats.diagnostic.LMTestResult`.

    Otherwise (the deprecated default), a plain tuple made up of:

    lm : float
        Lagrange multiplier test statistic
    lmpval : float
        p-value for Lagrange multiplier test
    fval : float
        fstatistic for F test, alternative version of the same test based on
        F test for the parameter restriction
    fpval : float
        pvalue for F test
    res_store : ResultsStore, optional
        Intermediate results. Returned if store is True.
    """
    resid = array_like(resid, "resid", ndim=1)
    return acorr_lm(
        resid**2, nlags=nlags, store=store, ddof=ddof, result_object=result_object
    )


@_returns_python_scalars
def acorr_breusch_godfrey(
    res, nlags=None, store=False, *, result_object: bool | None = None
):
    """
    Breusch-Godfrey Lagrange Multiplier tests for residual autocorrelation

    Parameters
    ----------
    res : Results instance
        Estimation results for which the residuals are tested for serial
        correlation.
    nlags : int, optional
        Number of lags to include in the auxiliary regression. (nlags is
        highest lag).
    store : bool, default False
        If store is true, then an additional class instance that contains
        intermediate results is returned.
    result_object : bool, optional
        Flag indicating whether to return the results as an ``LMTestResult``
        NamedTuple instead of a plain tuple. When ``store=True`` the
        NamedTuple holds the same five elements as the legacy tuple, so it
        unpacks identically and is always returned, with no warning.
        When ``store=False`` the legacy four-element tuple is returned by
        default and a ``FutureWarning`` is issued.

        .. deprecated:: 0.15.0

            In release 0.17.0 or after July 2027, whichever is later, the
            default will change to always return an ``LMTestResult``. Set
            ``result_object=True`` to opt in now, or
            ``result_object=False`` to silence the warning and keep the
            current return type.

    Returns
    -------
    LMTestResult
        If ``result_object=True``, a NamedTuple with fields ``lm``,
        ``lmpval``, ``fval``, ``fpval``, and ``res_store`` (``res_store``
        is ``None`` when not computed). See
        :class:`~statsmodels.stats.diagnostic.LMTestResult`.

    Otherwise (the deprecated default), a plain tuple made up of:

    lm : float
        Lagrange multiplier test statistic.
    lmpval : float
        The p-value for Lagrange multiplier test.
    fval : float
        The value of the f statistic for F test, alternative version of the
        same test based on F test for the parameter restriction.
    fpval : float
        The pvalue for F test.
    res_store : ResultsStore
        A class instance that holds intermediate results. Only returned if
        store=True.

    Notes
    -----
    BG adds lags of residual to exog in the design matrix for the auxiliary
    regression with residuals as endog. See [1]_, section 12.7.1.

    For ``AutoReg`` and ``ARDL`` results, the design matrix used in estimation,
    which includes the lagged endogenous and exogenous variables and the
    deterministic terms, is used as exog in the auxiliary regression.

    References
    ----------
    .. [1] Greene, W. H. Econometric Analysis. New Jersey. Prentice Hall;
      5th edition. (2002).
    """
    result_object = bool_like(result_object, "result_object", optional=True)
    x = np.asarray(res.resid).squeeze()
    if x.ndim != 1:
        raise ValueError(
            "Model resid must be a 1d array. Cannot be used on multivariate models."
        )
    from statsmodels.tsa.ar_model import AutoReg

    if isinstance(res.model, AutoReg):
        # model.exog only holds the user exog, so use the full regressor
        # matrix including lags and deterministic terms
        exog_old = res.model._x
        k_constant = res.model.k_constant
    else:
        exog_old = res.model.exog
        k_constant = res.k_constant
    nobs = x.shape[0]
    if nlags is None:
        nlags = min(10, nobs // 5)
    if nlags < 0:
        raise ValueError(f"nlags must be non-negative, got {nlags}")
    if nlags >= nobs:
        raise ValueError(
            "nlags must be smaller than the number of observations "
            f"({nobs}), got {nlags}"
        )

    x = np.concatenate((np.zeros(nlags), x))

    xdall = lagmat(x[:, None], nlags, trim="both")
    nobs = xdall.shape[0]
    if not bool(k_constant):
        xdall = np.c_[np.ones((nobs, 1)), xdall]
    xshort = x[-nobs:]
    if exog_old is None:
        exog = xdall
    else:
        exog = np.column_stack((exog_old, xdall))
    k_vars = exog.shape[1]

    resols = OLS(xshort, exog).fit()
    ft = resols.f_test(np.eye(nlags, k_vars, k_vars - nlags))
    fval = ft.fvalue
    fpval = ft.pvalue
    fval = float(np.squeeze(fval))
    fpval = float(np.squeeze(fpval))
    lm = nobs * resols.rsquared
    lmpval = chi2_sf(lm, nlags)
    # Note: degrees of freedom for LM test is nvars minus constant = usedlags

    if store:
        res_store = ResultsStore()
        res_store.resols = resols
        res_store.usedlag = nlags
    else:
        res_store = None

    if result_object is None and not store:
        warnings.warn(
            "acorr_breusch_godfrey currently returns a plain tuple whose "
            "length depends on the store argument. In release 0.17 or "
            "after July 2027, whichever is later, the default behavior "
            "will switch to always returning an LMTestResult NamedTuple. "
            "Set result_object=True to switch now, or "
            "result_object=False to keep the current behavior and "
            "silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    if result_object or store:
        return LMTestResult(lm, lmpval, fval, fpval, res_store)
    return lm, lmpval, fval, fpval


def _check_het_test(x: np.ndarray, test_name: str) -> None:
    """
    Check validity of the exogenous regressors in a heteroskedasticity test

    Parameters
    ----------
    x : ndarray
        The exogenous regressor array
    test_name : str
        The test name for the exception
    """
    x_max = x.max(axis=0)
    if not np.any(((x_max - x.min(axis=0)) == 0) & (x_max != 0)) or x.shape[1] < 2:
        raise ValueError(
            f"{test_name} test requires exog to have at least "
            "two columns where one is a constant."
        )


@_returns_python_scalars
def het_breuschpagan(resid, exog_het, robust=True):
    r"""
    Breusch-Pagan Lagrange Multiplier test for heteroscedasticity

    The tests the hypothesis that the residual variance does not depend on
    the variables in x in the form

    .. :math: \sigma_i = \sigma * f(\alpha_0 + \alpha z_i)

    Homoscedasticity implies that :math:`\alpha=0`.

    Parameters
    ----------
    resid : array_like
        For the Breusch-Pagan test, this should be an array of residuals
        from a fitted regression model.
    exog_het : array_like
        This contains variables suspected of being related to
        heteroscedasticity in resid.
    robust : bool, default True
        Flag indicating whether to use the Koenker version of the
        test (default) which assumes independent and identically distributed
        error terms, or the original Breusch-Pagan version which assumes
        residuals are normally distributed.

    Returns
    -------
    lm : float
        lagrange multiplier statistic
    lm_pvalue : float
        p-value of lagrange multiplier test
    fvalue : float
        f-statistic of the hypothesis that the error variance does not depend
        on x
    f_pvalue : float
        p-value for the f-statistic

    Notes
    -----
    Assumes x contains constant (for counting dof and calculation of R^2).
    In the general description of LM test, Greene mentions that this test
    exaggerates the significance of results in small or moderately large
    samples. In this case the F-statistic is preferable.

    **Implementation**

    This is calculated using the generic formula for LM test using $R^2$
    (Greene, section 17.6) and not with the explicit formula
    (Greene, section 11.4.3), unless ``robust`` is set to False.
    The degrees of freedom for the p-value assume x is full rank.

    References
    ----------
    .. [1] Greene, W. H. Econometric Analysis. New Jersey. Prentice Hall;
       5th edition. (2002).
    .. [2]  Breusch, T. S.; Pagan, A. R. (1979). "A Simple Test for
       Heteroskedasticity and Random Coefficient Variation". Econometrica.
       47 (5): 1287-1294.
    .. [3] Koenker, R. (1981). "A note on studentizing a test for
       heteroskedasticity". Journal of Econometrics 17 (1): 107-112.
    """
    m = match_by_labels(
        resid, exog_het, names=["resid", "exog_het"], func="het_breuschpagan"
    )
    resid, exog_het = m.arrays
    x = array_like(exog_het, "exog_het", ndim=2)
    _check_het_test(x, "The Breusch-Pagan")
    y = array_like(resid, "resid", ndim=1) ** 2
    if not robust:
        y = y / np.mean(y)
    nobs, nvars = x.shape
    resols = OLS(y, x).fit()
    fval = resols.fvalue
    fpval = resols.f_pvalue
    lm = nobs * resols.rsquared if robust else resols.ess / 2
    # Note: degrees of freedom for LM test is nvars minus constant
    return lm, chi2_sf(lm, nvars - 1), fval, fpval


@_returns_python_scalars
def het_white(resid, exog, interaction_terms=True):
    """
    White's Lagrange Multiplier Test for Heteroscedasticity

    Parameters
    ----------
    resid : array_like
        The residuals. The squared residuals are used as the endogenous
        variable.
    exog : array_like
        The explanatory variables for the variance. Squares and, by default,
        interaction terms are automatically included in the auxiliary regression.
    interaction_terms : bool, default True
        Flag indicating whether to include interaction terms (x1*x2, x1*x3,...).

    Returns
    -------
    lm : float
        The lagrange multiplier statistic.
    lm_pvalue : float
        The p-value of lagrange multiplier test.
    fvalue : float
        The f-statistic of the hypothesis that the error variance does not
        depend on x. This is an alternative test variant not the original
        LM test.
    f_pvalue : float
        The p-value for the f-statistic.

    Notes
    -----
    Assumes x contains constant (for counting dof).

    References
    ----------
    .. [1] Greene, William H. Econometric analysis. 5th Edition. Pearson Education, 2002.
    .. [2] Damodar N. Gujarati, Basic Econometrics, section 11.5. Pg 387.
    """
    m = match_by_labels(resid, exog, names=["resid", "exog"], func="het_white")
    resid, exog = m.arrays
    x = array_like(exog, "exog", ndim=2)
    y = array_like(resid, "resid", ndim=2, shape=(x.shape[0], 1))
    _check_het_test(x, "White's heteroskedasticity")
    nobs, nvars0 = x.shape
    if not interaction_terms:
        exog = x**2
    else:
        i0, i1 = np.triu_indices(nvars0)
        exog = x[:, i0] * x[:, i1]
        nobs, nvars = exog.shape
    resols = OLS(y**2, exog).fit()
    fval = resols.fvalue
    fpval = resols.f_pvalue
    lm = nobs * resols.rsquared
    lmpval = chi2_sf(lm, resols.df_model)
    return lm, lmpval, fval, fpval


class GoldfeldQuandtResult(NamedTuple):
    """
    Result of :func:`het_goldfeldquandt`.

    Parameters
    ----------
    fval : float
        The F statistic, the ratio of the residual variances of the second and
        the first subsample.
    pval : float
        The p-value of the F statistic for the chosen alternative.
    ordering : str
        The alternative used, "increasing", "decreasing" or "two-sided".
    res_store : ResultsStore or None
        An instance of a dummy class with intermediate results attached as
        attributes, if ``store`` was True, otherwise None.
    """

    fval: float
    pval: float
    ordering: str
    res_store: ResultsStore | None


@_returns_python_scalars
def het_goldfeldquandt(
    y,
    x,
    idx=None,
    split=None,
    drop=None,
    alternative="increasing",
    store=False,
    *,
    result_object: bool | None = None,
):
    """
    Goldfeld-Quandt homoskedasticity test

    This test examines whether the residual variance is the same in 2
    subsamples.

    Parameters
    ----------
    y : array_like
        endogenous variable
    x : array_like
        exogenous variable, regressors, 2-d with shape (nobs, k)
    idx : int, default None
        column index of variable according to which observations are
        sorted for the split
    split : int or float, default None
        If an integer, this is the index at which sample is split.
        If a float in 0<split<1 then split is interpreted as fraction
        of the observations in the first sample. If None, uses nobs//2.

        .. deprecated:: 0.16.0

           A negative integer is counted from the end, with a
           ``FutureWarning``. It will raise a ``ValueError`` in statsmodels
           0.18.
    drop : int or float, default None
        If this is not None, then observations are dropped from the middle
        part of the sorted series. If 0<drop<1 then drop is interpreted
        as fraction of the number of observations to be dropped.
        Note: Currently, observations are dropped between split and
        split+drop, where split and drop are the indices (given by rounding
        if specified as fraction). The first sample is [0:split], the
        second sample is [split+drop:]
    alternative : {"increasing", "decreasing", "two-sided"}, default "increasing"
        This specifies the alternative for the p-value calculation.
    store : bool, default False
        Flag indicating to return the regression results
    result_object : bool, optional
        Flag indicating whether to return the results as a
        ``GoldfeldQuandtResult`` NamedTuple instead of a plain tuple. When
        ``store=True`` the NamedTuple holds the same four elements as the
        legacy tuple, so it unpacks identically and is always returned, with no warning. When ``store=False`` the legacy three-element
        tuple is returned by default and a ``FutureWarning`` is issued.

        .. deprecated:: 0.15.0

            In release 0.17.0 or after July 2027, whichever is later, the
            default will change to always return a
            ``GoldfeldQuandtResult``. Set ``result_object=True`` to opt
            in now, or ``result_object=False`` to silence the warning and
            keep the current return type.

    Returns
    -------
    GoldfeldQuandtResult
        If ``result_object=True``, a NamedTuple with fields ``fval``,
        ``pval``, ``ordering``, and ``res_store`` (``res_store`` is
        ``None`` when not computed). See
        :class:`~statsmodels.stats.diagnostic.GoldfeldQuandtResult`.

    Otherwise (the deprecated default), a plain tuple made up of:

    fval : float
        value of the F-statistic
    pval : float
        p-value of the hypothesis that the variance in one subsample is
        larger than in the other subsample
    ordering : str
        The ordering used in the alternative.
    res_store : ResultsStore, optional
        Storage for the intermediate and final results that are calculated

    Raises
    ------
    ValueError
        If ``x`` is not 2-d, if ``split`` is not between 0 and the number of
        observations, if ``split + drop`` is not smaller than the number of
        observations, or if a subsample does not have more observations than
        the rank of its regressors.

    Notes
    -----
    The Null hypothesis is that the variance in the two sub-samples are the
    same. The alternative hypothesis, can be increasing, i.e., the variance
    in the second sample is larger than in the first, or decreasing or
    two-sided.

    The F statistic is the ratio of the residual variance of the second
    subsample to that of the first. Under the null hypothesis it has an F
    distribution with the residual degrees of freedom of the second and of the
    first subsample as numerator and denominator degrees of freedom, in this
    order.

    .. versionchanged:: 0.16.0

       The p-values for ``alternative="increasing"`` and ``"decreasing"`` use
       the degrees of freedom in this order. Before, the order was reversed,
       and the p-values were wrong if the two subsamples had different
       residual degrees of freedom.

    Results are identical to R, but the drop option is defined differently.

    .. versionchanged:: 0.16.0

       Complex ``y`` or ``x`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """
    result_object = bool_like(result_object, "result_object", optional=True)
    m = match_by_labels(y, x, names=["y", "x"], func="het_goldfeldquandt")
    y, x = m.arrays
    x = array_like(x, "x", dtype=np.floating, mindim=0, allow_complex=False)
    y = array_like(y, "y", dtype=np.floating, allow_complex=False)  # **2
    if x.ndim != 2:
        # a 1-d x failed when its shape was unpacked
        raise ValueError(
            "x must be a 2-d array with one column per regressor, but has "
            f"ndim {x.ndim}. Pass a single regressor as a column with shape "
            "(nobs, 1)."
        )
    nobs, nvars = x.shape
    split_given = split
    from_end = False
    if split is None:
        split = nobs // 2
    elif 0 < split < 1:
        split = int(nobs * split)
    elif (
        is_int_like(split, strict=True)
        and -nobs < split < 0
        and (drop is None or drop >= 0)
    ):
        # as in a slice, a negative split is counted from the end
        split += nobs
        from_end = True
    if not 0 < split < nobs:
        # a negative or oversized split silently produced nan test results
        # from empty subsample regressions
        got = f"{split}"
        if split_given is not None and split_given != split:
            # a fraction that is rounded down to the number of observations
            got = f"{split_given}, which is {split} observations"
        raise ValueError(
            "split must be between 0 and the number of observations "
            f"({nobs}), got {got}"
        )

    if drop is None:
        start2 = split
    elif 0 < drop < 1:
        start2 = split + int(nobs * drop)
    else:
        start2 = split + drop
    if start2 >= nobs:
        raise ValueError(
            "split + drop must be smaller than the number of observations "
            f"({nobs}), got {start2}"
        )

    if idx is not None:
        xsortind = np.argsort(x[:, idx])
        y = y[xsortind]
        x = x[xsortind, :]

    alternative = string_like(
        alternative,
        "alternative",
        options=("increasing", "decreasing", "two-sided"),
        lower=True,
        deprecated={
            "i": "increasing",
            "inc": "increasing",
            "d": "decreasing",
            "dec": "decreasing",
            "2": "two-sided",
            "2-sided": "two-sided",
        },
        removed_after="0.17",
    )
    for name, x_sub in (("first", x[:split]), ("second", x[start2:])):
        # the residual variance of a subsample needs more observations than
        # the rank of its regressors, the test statistic is nan otherwise
        rank = np.linalg.matrix_rank(x_sub)
        if x_sub.shape[0] <= rank:
            raise ValueError(
                f"the {name} subsample has {x_sub.shape[0]} observations, "
                f"which is not more than the rank of its regressors ({rank})"
            )
    if from_end:
        warnings.warn(
            "A negative split is deprecated and will raise a ValueError in "
            f"statsmodels 0.18. It is counted from the end. Pass split={split} "
            "instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    resols1 = OLS(y[:split], x[:split]).fit()
    resols2 = OLS(y[start2:], x[start2:]).fit()
    fval = np.divide(resols2.mse_resid, resols1.mse_resid)
    # if fval>1:
    if alternative == "increasing":
        fpval = f_sf(fval, resols2.df_resid, resols1.df_resid)
        ordering = "increasing"
    elif alternative == "decreasing":
        fpval = stats.f.cdf(fval, resols2.df_resid, resols1.df_resid)
        ordering = "decreasing"
    elif alternative == "two-sided":
        fpval_sm = stats.f.cdf(fval, resols2.df_resid, resols1.df_resid)
        fpval_la = f_sf(fval, resols2.df_resid, resols1.df_resid)
        fpval = 2 * min(fpval_sm, fpval_la)
        ordering = "two-sided"

    if store:
        res = ResultsStore()
        res.__doc__ = "Test Results for Goldfeld-Quandt test of heterogeneity"
        res.fval = fval
        res.fpval = fpval
        res.df_fval = (resols2.df_resid, resols1.df_resid)
        res.resols1 = resols1
        res.resols2 = resols2
        res.ordering = ordering
        res.split = split
        res._str = f"""\
The Goldfeld-Quandt test for null hypothesis that the variance in the second
subsample is {ordering} than in the first subsample:
F-statistic ={fval:8.4f} and p-value ={fpval:8.4f}"""
    else:
        res = None

    if result_object is None and not store:
        warnings.warn(
            "het_goldfeldquandt currently returns a plain tuple whose "
            "length depends on the store argument. In release 0.17 or "
            "after July 2027, whichever is later, the default behavior "
            "will switch to always returning a GoldfeldQuandtResult "
            "NamedTuple. Set result_object=True to switch now, or "
            "result_object=False to keep the current behavior and "
            "silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    if result_object or store:
        return GoldfeldQuandtResult(fval, fpval, ordering, res)
    return fval, fpval, ordering


def linear_reset(
    res, power=3, test_type="fitted", use_f=False, cov_type="nonrobust", cov_kwds=None
):
    r"""
    Ramsey's RESET test for neglected nonlinearity

    Parameters
    ----------
    res : RegressionResults
        A results instance from a linear regression.
    power : int or list of int, default 3
        The maximum power to include in the model, if an integer. Includes
        powers 2, 3, ..., power. If an list of integers, includes all powers
        in the list.

        .. deprecated:: 0.16.0

           Non-integer values in a list of powers, such as 2.5 in
           ``[2.5, 3]``, are truncated to integers and issue a
           ``FutureWarning``. Non-integer powers will raise a ``ValueError``
           in statsmodels 0.18.0.

        .. versionchanged:: 0.16.0

           A float with an integral value, such as 3.0, is the maximum power,
           as an int is.
    test_type : {"fitted", "exog", "princomp"}, default "fitted"
        The type of augmentation to use:

        * "fitted" : (default) Augment regressors with powers of fitted values.
        * "exog" : Augment exog with powers of exog. Excludes binary
          regressors.
        * "princomp": Augment exog with powers of first principal component of
          exog.
    use_f : bool, default False
        Flag indicating whether an F-test should be used (True) or a
        chi-square test (False).
    cov_type : str, default "nonrobust"
        Covariance type. The default is "nonrobust" which uses the classic
        OLS covariance estimator. Specify one of "HC0", "HC1", "HC2", "HC3"
        to use White's covariance estimator. All covariance types supported
        by ``OLS.fit`` are accepted.
    cov_kwds : dict, default None
        Dictionary of covariance options passed to ``OLS.fit``. See OLS.fit
        for more details.

    Returns
    -------
    ContrastResults
        Test results for Ramsey's Reset test. See notes for implementation
        details.

    Notes
    -----
    The RESET test uses an augmented regression of the form

    .. math::

       Y = X\beta + Z\gamma + \epsilon

    where :math:`Z` are a set of regressors that are one of:

    * Powers of :math:`X\hat{\beta}` from the original regression.
    * Powers of :math:`X`, excluding the constant and binary regressors.
    * Powers of the first principal component of :math:`X`. If the
      model includes a constant, this column is dropped before computing
      the principal component. In either case, the principal component
      is extracted from the correlation matrix of remaining columns. All
      columns are used if the constant is implicit, for example if exog has a
      dummy variable for every level of a factor.

    A power that is a linear combination of exog and of the other powers, such
    as the cube of a regressor that takes 3 values, is not tested, and the
    number of restrictions is smaller. A ``ValueError`` is raised if no power
    is left, as for the fitted values of a model with only dummy variables.

    .. versionchanged:: 0.16.0

        The auxiliary regression of a ``WLS`` result now uses the weights of
        the model and that of a ``GLS`` result uses its ``sigma``. It was an
        unweighted regression before, so the statistic and the p-value change
        for results of ``WLS`` and ``GLS`` but not for those of ``OLS``.

    .. versionchanged:: 0.16.0

        The added regressors are scaled before their powers are taken, and
        also centred if the model has a constant and the powers are 2, 3, ...,
        without gaps. Neither changes the test.
        Before, the test could be wrong for data with large values, or with
        a mean that is large relative to its variation, such as years.

    .. versionchanged:: 0.16.0

        Redundant powers are left out. Before, the result could depend on the
        units of a regressor with few distinct values, and was arbitrary if no
        power could be tested. ``test_type="princomp"`` with an implicit
        constant raised a ``TypeError``.

    A ``GLSAR`` result has no ``sigma``, and the AR coefficients of the model
    are not used. Its auxiliary regression is a ``GLSAR`` model of order 1 with
    a zero AR coefficient, which is OLS without the first observation. The
    exog and the fitted values still come from the supplied result.

    The test is a Wald test of the null :math:`H_0:\gamma=0`. If use_f
    is True, then the quadratic-form test statistic is divided by the
    number of restrictions and the F distribution is used to compute
    the critical value.
    """
    if not isinstance(res, RegressionResultsWrapper):
        raise TypeError("result must come from a linear regression model")
    if bool(res.model.k_constant) and res.model.exog.shape[1] == 1:
        raise ValueError(
            "exog contains only a constant column. The RESET "
            "test requires exog to have at least 1 "
            "non-constant column."
        )
    test_type = string_like(
        test_type, "test_type", options=("fitted", "exog", "princomp")
    )
    cov_kwds = dict_like(cov_kwds, "cov_kwds", optional=True)
    use_f = bool_like(use_f, "use_f")
    if is_int_like(power):
        power = int(power)
        if power < 2:
            raise ValueError("power must be >= 2")
        power = np.arange(2, power + 1, dtype=int)
    else:
        power_given = power
        try:
            power = np.array(power, dtype=int)
        except Exception as exc:
            raise ValueError("power must be an integer or list of integers") from exc
        if power.ndim != 1 or len(set(power)) != power.shape[0] or (power < 2).any():
            raise ValueError("power must contains distinct integers all >= 2")
        _warn_non_integer(power_given, "power")
    exog = res.model.exog
    if test_type == "fitted":
        aug = np.asarray(res.fittedvalues)[:, None]
    elif test_type == "exog":
        # Remove constant and binary
        aug = res.model.exog
        binary = (exog == exog.max(axis=0)) | (exog == exog.min(axis=0))
        binary = binary.all(axis=0)
        if binary.all():
            raise ValueError("Model contains only constant or binary data")
        aug = aug[:, ~binary]
    else:
        from statsmodels.multivariate.pca import PCA

        aug = exog
        const_idx = res.model.data.const_idx
        # const_idx is None if the constant is implicit
        if res.k_constant and const_idx is not None:
            retain = np.arange(aug.shape[1]).tolist()
            retain.pop(int(const_idx))
            aug = aug[:, retain]
        pca = PCA(
            aug,
            ncomp=1,
            standardize=bool(res.k_constant),
            demean=bool(res.k_constant),
            method="nipals",
        )
        aug = pca.factors[:, :1]
    # The powers of columns with large values, or with a mean that is large
    # relative to their variation, such as years, are numerically collinear.
    # Scaling does not change the test. Centring does not change it either if
    # the constant and all lower powers are in the augmented design.
    centre = res.model.k_constant and max(power, default=1) == len(power) + 1
    centred = aug - aug.mean(axis=0) if centre else aug
    scale = np.abs(centred).max(axis=0)
    centred = centred / np.where(scale > 0, scale, 1.0)
    aug_exog = np.hstack([exog] + [centred**p for p in power])
    norm = np.linalg.norm(aug_exog, axis=0)
    unit_exog = aug_exog / np.where(norm > 0, norm, 1.0)
    rank_exog = np.linalg.matrix_rank(unit_exog[:, : exog.shape[1]])
    n_added = aug_exog.shape[1] - exog.shape[1]
    if np.linalg.matrix_rank(unit_exog) - rank_exog < n_added:
        # Some powers are redundant, for example the cube of a regressor that
        # takes 3 values. Their coefficients are not identified, and testing
        # them would depend on the units, so they are left out.
        # The columns of the triangular factor have the ranks of those of
        # unit_exog, and are much shorter
        r = np.linalg.qr(unit_exog, mode="r")
        tol = np.linalg.norm(r, 2) * max(unit_exog.shape) * np.finfo(r.dtype).eps
        keep = list(range(exog.shape[1]))
        rank = rank_exog
        for column in range(exog.shape[1], aug_exog.shape[1]):
            new_rank = np.linalg.matrix_rank(r[:, [*keep, column]], tol=tol)
            if new_rank > rank:
                keep.append(column)
                rank = new_rank
        if len(keep) == exog.shape[1]:
            raise ValueError(
                "All powers are linear combinations of the columns of exog, so "
                "there is nothing to test. This happens, for example, if all "
                "regressors are dummy variables."
            )
        aug_exog = aug_exog[:, keep]
    mod_class = res.model.__class__
    mod_kwds = {}
    if isinstance(res.model, WLS) and not isinstance(res.model, OLS):
        mod_kwds["weights"] = res.model.weights
    if isinstance(res.model, GLS):
        mod_kwds["sigma"] = res.model.sigma
    mod = mod_class(res.model.data.endog, aug_exog, **mod_kwds)
    cov_kwds = {} if cov_kwds is None else cov_kwds
    res = mod.fit(cov_type=cov_type, cov_kwds=cov_kwds)
    nrestr = aug_exog.shape[1] - exog.shape[1]
    nparams = aug_exog.shape[1]
    r_mat = np.eye(nrestr, nparams, k=nparams - nrestr)
    return res.wald_test(r_mat, use_f=use_f, scalar=True)


def _check_order_by(order_by, nobs):
    """
    Check that order_by holds each position 0, 1, ..., nobs - 1 once

    Parameters
    ----------
    order_by : array_like
        The positions of the observations in the order to use.
    nobs : int
        The number of observations.

    Returns
    -------
    ndarray
        order_by as an integer array.

    Warns
    -----
    FutureWarning
        If order_by holds each negative position -nobs, ..., -1 once. nobs is
        added to these.
    """
    nobs = int(nobs)
    order_by = array_like(order_by, "order_by", ndim=1, dtype=None)
    # only all negative: centered values of a regressor have both signs
    if order_by.dtype.kind == "i" and np.array_equal(
        np.sort(order_by), np.arange(-nobs, 0)
    ):
        warnings.warn(
            "Negative positions in order_by are deprecated and will raise a "
            "ValueError in statsmodels 0.18. They are counted from the end. "
            "Pass order_by + nobs instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        order_by = order_by.astype(np.intp) + nobs
    if order_by.shape[0] != nobs or not np.array_equal(
        np.sort(order_by), np.arange(nobs)
    ):
        raise ValueError(
            "order_by must contain each position 0, 1, ..., nobs - 1 "
            f"(nobs={nobs}) exactly once, a permutation such as np.argsort(x) "
            "that orders the observations by x."
        )
    return order_by.astype(np.intp)


def linear_harvey_collier(res, order_by=None, skip=None):
    """
    Harvey Collier test for linearity

    The Null hypothesis is that the regression is correctly modeled as linear.

    Parameters
    ----------
    res : RegressionResults
        A results instance from a linear regression.
    order_by : array_like, default None
        Integer array specifying the order of the residuals. If not provided,
        the order of the residuals is not changed. If provided, it holds the
        position of each observation in the order to use, a permutation of
        0, 1, ..., nobs - 1 such as ``np.argsort(x)`` to order by ``x``.

        .. versionchanged:: 0.16.0

           An array that is not such a permutation raises a ValueError.
           Non-integer values used to be truncated and repeated positions
           used to repeat observations.

        .. deprecated:: 0.16.0

           The positions -nobs, ..., -1, counted from the end, give a
           ``FutureWarning`` and will raise a ``ValueError`` in statsmodels
           0.18.
    skip : int, default None
        The number of observations to use for initial OLS, if None then skip is
        set equal to the number of regressors (columns in exog).

    Returns
    -------
    tvalue : float
        The test statistic, based on ttest_1sample.
    pvalue : float
        The pvalue of the test.

    See Also
    --------
    statsmodels.stats.diagnostic.recursive_olsresiduals
        Recursive OLS residual calculation used in the test.

    Notes
    -----
    This test is a t-test that the mean of the recursive ols residuals is zero.
    Calculating the recursive residuals might take some time for large samples.

    The recursive residuals are those of the whitened data of the model,
    ``wendog`` and ``wexog``, which are ``endog`` and ``exog`` for ``OLS``.

    .. versionchanged:: 0.16.0

        The test used the data before whitening, which ignored the weights of
        ``WLS``, the ``sigma`` of ``GLS`` and the autocorrelation of
        ``GLSAR`` results. The statistic and the p-value change for these
        results.

    .. versionchanged:: 0.16.0

        The recursive residuals are accurate for large or nearly collinear
        regressors, see
        :func:`~statsmodels.stats.diagnostic.recursive_olsresiduals`.
    """
    # I think this has different ddof than
    # B.H. Baltagi, Econometrics, 2011, chapter 8
    # but it matches Gretl and R:lmtest, pvalue at decimal=13
    if skip is None:
        skip = res.model.exog.shape[1]
    rr = recursive_olsresiduals(res, skip=skip, alpha=0.95, order_by=order_by)
    # recursive residuals start at index skip, earlier entries are nan or
    # the in-sample residual of the initial OLS fit
    return stats.ttest_1samp(rr[3][skip:], 0)


@deprecate_kwarg("center", None)
@_returns_python_scalars
def linear_rainbow(
    res,
    frac=0.5,
    order_by=None,
    use_distance=False,
    center=None,
    *,
    closest=None,
):
    """
    Rainbow test for linearity

    The null hypothesis is the fit of the model using full sample is the same
    as using a central subset. The alternative is that the fits are different.
    The rainbow test has power against many different forms of nonlinearity.

    Parameters
    ----------
    res : RegressionResults
        A results instance from a linear regression.
    frac : float, default 0.5
        The fraction of the data to include in the center model.
    order_by : ndarray, Series, list of int, str or list of str, optional
        If an ndarray, or a Series or a list of integers with one element per
        observation, it holds the position of each observation in the order
        to use, a permutation of 0, 1, ..., nobs - 1 such as ``np.argsort(x)``
        to order by ``x``. If a string or a list of strings, these are
        interpreted as column name(s) which are then used to
        lexicographically sort the data.

        .. versionchanged:: 0.16.0

           An ndarray that is not such a permutation raises a ValueError.
           Non-integer values used to be truncated and repeated positions
           used to repeat observations.

           A Series or a list of integers with one element per observation
           holds positions, as an ndarray does. It used to be read as column
           names, which raised an error.

        .. deprecated:: 0.16.0

           The positions -nobs, ..., -1, counted from the end, give a
           ``FutureWarning`` and will raise a ``ValueError`` in statsmodels
           0.18.
    use_distance : bool, default False
        Flag indicating whether the data should be ordered by the Mahalanobis
        distance to the exog centroid (the multivariate mean). This makes the
        test invariant to the order of the observations; see the Notes for the
        precise statement.
    center : float, default None
        Deprecated and ignored. The center used to order the observations
        when ``use_distance`` is True is always the exog centroid (the
        multivariate mean). Passing a value emits a ``FutureWarning``.

        .. deprecated:: 0.15.0

            ``center`` has no effect. ``center`` previously was a fraction
            of the sample and so was not well-defined for regression with
            more than 1 regressor.
    closest : bool, optional
        The subset for the center model if ``use_distance`` is True; it cannot
        be set otherwise. If True, the ``frac`` of the observations that are
        closest to the centroid. If False, the middle of the observations
        ordered by distance, which leaves out the closest ones, for example
        the closest quarter for ``frac=0.5``.

        .. versionadded:: 0.16.0

        .. deprecated:: 0.16.0

            If ``closest`` is not set, it is False, and a ``FutureWarning`` is
            given. The default will be True in statsmodels 0.18.0.

    Returns
    -------
    fstat : float
        The test statistic based on the F test.
    pvalue : float
        The pvalue of the test.

    Notes
    -----
    For results without weights or ``sigma`` (``OLS``, ``GLSAR`` and ``GLS``
    with ``sigma=None``), this test assumes residuals are homoskedastic and
    may reject a correct linear specification if the residuals are
    heteroskedastic.

    The subset model of a ``WLS`` result is a ``WLS`` model with the weights
    of the observations in the subset, and that of a ``GLS`` result is a
    ``GLS`` model with the part of ``sigma`` that belongs to these
    observations. The test is then the F test of the model of `res` against
    the same model with a dummy variable for each observation outside of the
    subset. The subset model of other results, including those of ``GLSAR``,
    which have no ``sigma``, is estimated by OLS.

    .. versionchanged:: 0.16.0

        The subset model of a ``WLS`` result, or of a ``GLS`` result with a
        ``sigma``, was estimated by OLS, which ignored the weights or
        ``sigma``, although the sum of squared residuals of the full sample is
        weighted. The statistic and the p-value of these results change in
        general; those of ``OLS``, ``GLSAR`` and ``GLS`` without ``sigma`` do
        not.

    When ``use_distance`` is True the observations are ordered by their
    Mahalanobis distance to the centroid of ``exog``. Using the centroid (the
    multivariate mean) as the center follows Utts (1982) [1]_, and so does the
    subset with ``closest=True``. With ``closest=False``, the current default,
    the subset is the middle band of the distance ranks (the same slicing as
    the ``order_by`` path). Both give a valid test, but the closest
    observations usually have more power. Because the
    centroid is order invariant and exact ties in distance are broken
    deterministically using the exog values, the returned statistic does not
    depend on the order of the rows of the data. The one exception is a pair of
    observations with identical exog rows but different ``endog`` values that
    fall on opposite sides of the subset boundary: resolving such a tie would
    require ordering by the response, which would make the subset depend on
    ``endog``, so these are left in their input order.

    References
    ----------
    .. [1] Utts, J. M. (1982). The rainbow test for lack of fit in
       regression. Communications in Statistics - Theory and Methods,
       11(24), 2801-2815.
    """
    if not isinstance(res, RegressionResultsWrapper):
        raise TypeError("res must be a results instance from a linear model.")
    frac = float_like(frac, "frac")

    use_distance = bool_like(use_distance, "use_distance")
    nobs = res.nobs
    endog = res.model.endog
    exog = res.model.exog
    # rows of the original data in the order used to select the subset
    perm = np.arange(endog.shape[0])
    closest = bool_like(closest, "closest", optional=True, strict=True)
    if order_by is not None and use_distance:
        raise ValueError("order_by and use_distance cannot be simultaneously used.")
    if closest is not None and not use_distance:
        raise ValueError("closest can only be set if use_distance is True.")
    if order_by is not None:
        positions = isinstance(order_by, np.ndarray)
        if isinstance(order_by, (pd.Series, list)):
            # integers, one for each observation, are positions as in an
            # ndarray; other lists hold column names
            values = np.asarray(order_by)
            positions = (
                values.ndim == 1
                and values.shape[0] == nobs
                and values.dtype.kind in "iu"
            )
        if positions:
            order_by = _check_order_by(order_by, nobs)
        else:
            if isinstance(order_by, str):
                order_by = [order_by]
            try:
                cols = res.model.data.orig_exog[order_by].copy()
            except (IndexError, KeyError) as exc:
                raise TypeError(
                    "order_by must contain valid column names "
                    "from the exog data used to construct res,"
                    "and exog must be a pandas DataFrame."
                ) from exc
            name = "__index__"
            while name in cols:
                name += "_"
            cols[name] = np.arange(cols.shape[0])
            cols = cols.sort_values(order_by)
            order_by = np.asarray(cols[name])
        endog = endog[order_by]
        exog = exog[order_by]
        perm = perm[order_by]
    if use_distance:
        if center is not None:
            warnings.warn(
                "The center parameter is deprecated and no longer has any "
                "effect. The Mahalanobis distances used to order the "
                "observations are now measured from the exog centroid (the "
                "multivariate mean) rather than from an individual "
                "observation, so that the rainbow test no longer depends on "
                "the order of the observations (Utts, 1982).",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        if closest is None:
            warnings.warn(
                "The default subset of linear_rainbow with use_distance=True "
                "will change to the observations closest to the centroid in "
                "statsmodels 0.18.0. Set closest=True to use them now, or "
                "closest=False to keep the current subset.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        from scipy.spatial.distance import cdist

        center_obs = exog.mean(0, keepdims=True)
        err = exog - center_obs
        vi = np.linalg.pinv(err.T @ err / nobs)
        dist = cdist(exog, center_obs, metric="mahalanobis", VI=vi)
        # Order by distance, breaking exact ties deterministically using the
        # exog values (never endog, which would make the subset depend on the
        # response) so that the ordering, and hence the statistic, does not
        # depend on the input row order even when distances tie (e.g., discrete
        # or duplicated regressors). lexsort uses the last key as primary.
        idx = np.lexsort((*exog.T[::-1], dist.ravel()))
        endog = endog[idx]
        exog = exog[idx]
        perm = perm[idx]

    lowidx = 0 if closest else np.ceil(0.5 * (1 - frac) * nobs).astype(int)
    uppidx = np.floor(lowidx + frac * nobs).astype(int)
    if uppidx - lowidx < exog.shape[1]:
        raise ValueError(
            "frac is too small to perform test. frac * nobs "
            "must be greater than the number of exogenous "
            "variables in the model."
        )
    mi_sl = slice(lowidx, uppidx)
    # the subset model uses the weights or sigma of the subset, so that its
    # sum of squared residuals is weighted as that of the full sample is
    mod_class = OLS
    mod_kwds = {}
    sel = perm[mi_sl]
    if isinstance(res.model, WLS) and not isinstance(res.model, OLS):
        mod_class = WLS
        mod_kwds["weights"] = res.model.weights[sel]
    elif isinstance(res.model, GLS) and res.model.sigma is not None:
        mod_class = GLS
        sigma = res.model.sigma
        if sigma.ndim == 1:
            mod_kwds["sigma"] = sigma[sel]
        else:
            mod_kwds["sigma"] = sigma[np.ix_(sel, sel)]
    res_mi = mod_class(endog[mi_sl], exog[mi_sl], **mod_kwds).fit()
    nobs_mi = res_mi.model.endog.shape[0]
    ss_mi = res_mi.ssr
    ss = res.ssr
    fstat = np.divide(ss - ss_mi, nobs - nobs_mi) / ss_mi * res_mi.df_resid
    pval = f_sf(fstat, nobs - nobs_mi, res_mi.df_resid)
    return fstat, pval


@_returns_python_scalars
def linear_lm(resid, exog, func=None):
    """
    Lagrange multiplier test for linearity against functional alternative

    Currently it does not check whether the transformed variables contain NaNs,
    for example log of negative number.

    Parameters
    ----------
    resid : array_like
        residuals of a regression
    exog : array_like
        exogenous variables for which linearity is tested. All columns are
        transformed except constant columns, which can be in any position.
    func : callable, default None
        If func is None, then squares are used. func needs to take an array
        of exog and return an array of transformed variables.

    Returns
    -------
    lm : float
       Lagrange multiplier test statistic
    lm_pval : float
       p-value of Lagrange multiplier test
    ftest : ContrastResult instance
       the results from the F test variant of this test

    Notes
    -----
    Written to match Gretl's linearity test. The test runs an auxiliary
    regression of the residuals on the combined original and transformed
    regressors. The Null hypothesis is that the linear specification is
    correct.

    .. versionchanged:: 0.16.0

       Integer and boolean ``exog`` are converted to double before ``func``
       is applied. The squares of small integer data overflowed and gave a
       wrong test.

    .. versionchanged:: 0.16.0

       The constant is found in any column. The first column was taken to be
       the constant, so the result changes if the constant of ``exog`` is in
       another column or if ``exog`` has no constant.
    """
    if func is None:

        def func(x):
            return np.power(x, 2)

    m = match_by_labels(resid, exog, names=["resid", "exog"], func="linear_lm")
    resid, exog = m.arrays
    exog = array_like(exog, "exog", dtype=np.floating)
    non_const = np.ptp(exog, axis=0) != 0
    exog_aux = np.column_stack((exog, func(exog[:, non_const])))

    nobs, k_vars = exog.shape
    k_restr = non_const.sum()
    ls = OLS(resid, exog_aux).fit()
    ftest = ls.f_test(np.eye(k_restr, k_vars + k_restr, k_vars))
    lm = nobs * ls.rsquared
    lm_pval = chi2_sf(lm, k_restr)
    return lm, lm_pval, ftest


@_returns_python_scalars
def spec_white(resid, exog):
    """
    White's Two-Moment Specification Test

    Parameters
    ----------
    resid : array_like
        OLS residuals.
    exog : array_like
        OLS design matrix.

    Returns
    -------
    stat : float
        The test statistic.
    pval : float
        A chi-square p-value for test statistic.
    dof : int
        The degrees of freedom.

    See Also
    --------
    het_white
        White's test for heteroskedasticity.

    Notes
    -----
    Implements the two-moment specification test described by White's
    Theorem 2 (1980, p. 823) which compares the standard OLS covariance
    estimator with White's heteroscedasticity-consistent estimator. The
    test statistic is shown to be chi-square distributed.

    Null hypothesis is homoscedastic and correctly specified.

    Assumes the OLS design matrix contains an intercept term and at least
    one variable. The intercept can be in any column. It is removed to
    calculate the test statistic.

    Interaction terms (squares and crosses of OLS regressors) are added to
    the design matrix to calculate the test statistic.

    Degrees-of-freedom (full rank) = nvar + nvar * (nvar + 1) / 2

    Linearly dependent columns are removed to avoid singular matrix error.

    .. versionchanged:: 0.16.0

       The intercept was assumed to be the first column, and a design with the
       intercept in another column raised a ``LinAlgError``.

    References
    ----------
    .. [1] White, H. (1980). A heteroskedasticity-consistent covariance matrix
       estimator and a direct test for heteroscedasticity. Econometrica, 48:
       817-838.
    """
    m = match_by_labels(resid, exog, names=["resid", "exog"], func="spec_white")
    resid, exog = m.arrays
    x = array_like(exog, "exog", ndim=2)
    e = array_like(resid, "resid", ndim=1)
    if x.shape[1] < 2 or not np.any(np.ptp(x, 0) == 0.0):
        raise ValueError(
            "White's specification test requires at least two "
            "columns where one is a constant."
        )

    # add interaction terms
    i0, i1 = np.triu_indices(x.shape[1])
    exog = x[:, i0] * x[:, i1]
    exog = exog[:, np.ptp(exog, axis=0) != 0]

    # collinearity check - see _fit_collinear
    atol = 1e-14
    rtol = 1e-13
    tol = atol + rtol * exog.var(0)
    r = np.linalg.qr(exog, mode="r")
    mask = np.abs(r.diagonal()) < np.sqrt(tol)
    exog = exog[:, np.where(~mask)[0]]

    # calculate test statistic
    sqe = e * e
    sqmndevs = sqe - np.mean(sqe)
    d = np.dot(exog.T, sqmndevs)
    devx = exog - np.mean(exog, axis=0)
    devx *= sqmndevs[:, None]
    b = devx.T.dot(devx)
    stat = d.dot(np.linalg.solve(b, d))

    # chi-square test
    dof = devx.shape[1]
    pval = stats.chi2.sf(stat, dof)
    return stat, pval, dof


def recursive_olsresiduals(res, skip=None, lamda=0.0, alpha=0.95, order_by=None):
    """
    Calculate recursive ols with residuals and Cusum test statistic

    Parameters
    ----------
    res : RegressionResults
        Results from estimation of a regression model.
    skip : int, default None
        The number of observations to use for initial OLS, if None then skip is
        set equal to the number of regressors (columns in exog).
    lamda : float, default 0.0
        The weight for Ridge correction to initial (X'X)^{-1}.
    alpha : {0.90, 0.95, 0.99}, default 0.95
        Confidence level of test, currently only two values supported,
        used for confidence interval in cusum graph.
    order_by : array_like, default None
        Integer array specifying the order of the residuals. If not provided,
        the order of the residuals is not changed. If provided, it holds the
        position of each observation in the order to use, a permutation of
        0, 1, ..., nobs - 1 such as ``np.argsort(x)`` to order by ``x``.

        .. versionchanged:: 0.16.0

           An array that is not such a permutation raises a ValueError.
           Non-integer values used to be truncated and repeated positions
           used to repeat observations.

        .. deprecated:: 0.16.0

           The positions -nobs, ..., -1, counted from the end, give a
           ``FutureWarning`` and will raise a ``ValueError`` in statsmodels
           0.18.

    Returns
    -------
    rresid : ndarray
        The recursive ols residuals.
    rparams : ndarray
        The recursive ols parameter estimates.
    rypred : ndarray
        The recursive prediction of endogenous variable.
    rresid_standardized : ndarray
        The recursive residuals standardized so that N(0,1) distributed.
    rresid_scaled : ndarray
        The recursive residuals scaled so that N(0,sigma2) distributed,
        where sigma2 is the error variance.
    rcusum : ndarray
        The cumulative residuals for cusum test.
    rcusumci : ndarray
        The confidence interval for cusum test using a size of alpha.

    Notes
    -----
    The recursion uses the whitened data of the model, ``wendog`` and
    ``wexog``, whose errors are uncorrelated and have the same variance if the
    model is correct. For ``OLS`` results these are ``endog`` and ``exog``. For
    ``WLS``, ``GLS`` and ``GLSAR`` results, the residuals and the predictions
    are those of the whitened endogenous variable, and the parameters are the
    recursive estimates of the model. ``GLSAR`` has no whitened data for the
    first observations, one for each autoregressive lag, which are left out.

    .. versionchanged:: 0.16.0

        The recursion used the data before whitening, which ignored the
        weights of ``WLS``, the ``sigma`` of ``GLS`` and the autocorrelation
        of ``GLSAR`` results. The returned arrays change for these results.

    It produces same recursive residuals as other version. This version updates
    the inverse of the X'X matrix and does not require matrix inversion during
    updating. looks efficient but no timing

    The inverse is updated for a triangular transformation of the parameters,
    which makes the regressors orthonormal in the initial window.

    The recursion starts from the inverse of the initial window crossprod
    (plus Ridge weight ``lamda``). If the first ``skip`` rows have a lower
    rank than all of exog, e.g. because of duplicated rows or of a dummy
    variable that is zero at the start, then the estimates are computed from
    the rows until these have the rank of all of exog, and the recursion
    starts there. These estimates are the minimum norm solutions for the
    columns of exog scaled to unit norm. If exog itself does not have full
    column rank, the pseudo-inverse is used.

    .. versionchanged:: 0.16.0

        An initial window that is rank deficient used to raise a ValueError.

    .. versionchanged:: 0.16.0

        The inverse of X'X was updated for the regressors as they are, so that
        the returned values were inaccurate for large or nearly collinear
        regressors, such as a year or a level in dollars next to a constant.

    Confidence interval in Greene and Brown, Durbin and Evans is the same as
    in Ploberger after a little bit of algebra.

    References
    ----------
    jplv to check formulas, follows Harvey
    BigJudge 5.5.2b for formula for inverse(X'X) updating
    Greene section 7.5.2

    Brown, R. L., J. Durbin, and J. M. Evans. “Techniques for Testing the
    Constancy of Regression Relationships over Time.”
    Journal of the Royal Statistical Society. Series B (Methodological) 37,
    no. 2 (1975): 149-192.
    """
    if not isinstance(res, RegressionResultsWrapper):
        raise TypeError("res a regression results instance")
    # the errors of the whitened data have the same variance
    y = res.model.wendog
    x = res.model.wexog
    # intialize with skip observations
    if order_by is not None:
        nobs_orig = res.model.endog.shape[0]
        order_by = _check_order_by(order_by, nobs_orig)
        # GLSAR has no whitened data for the first observations
        order_by = order_by - (nobs_orig - y.shape[0])
        order_by = order_by[order_by >= 0]
        x = x[order_by]
        y = y[order_by]

    nobs, nvars = x.shape
    if skip is None:
        skip = nvars
    rparams = np.nan * np.zeros((nobs, nvars))
    rresid = np.nan * np.zeros(nobs)
    rypred = np.nan * np.zeros(nobs)
    rvarraw = np.nan * np.zeros(nobs)

    # The update of a pseudo-inverse is wrong if the new row is not in the row
    # space of the previous rows. The recursion therefore starts with the first
    # window that has the rank of all of x
    norms = np.linalg.norm(x, axis=0)
    norms = np.where(norms > 0, norms, 1)
    unit_x = x / norms
    start = skip
    if not lamda > 0:
        full_rank = np.linalg.matrix_rank(unit_x)
        while start < nobs and np.linalg.matrix_rank(unit_x[:start]) < full_rank:
            start += 1
    x_data = x

    # add Ridge to start (not in jplv)
    penalty = lamda * np.eye(nvars)
    initial = x[:start]
    if lamda > 0:
        initial = np.vstack([initial, np.sqrt(lamda) * np.eye(nvars)])
    # Run the recursion for the parameters basis @ beta, whose regressors are
    # orthonormal in the initial window (with the Ridge rows). Forming and
    # updating (X'X)^{-1} for large or nearly collinear regressors lost
    # precision. A rank deficient window is left as it is.
    basis = None
    scale = np.linalg.norm(initial, axis=0)
    if np.all(scale > 0) and np.linalg.matrix_rank(initial / scale) == nvars:
        basis = np.linalg.qr(initial, mode="r")
        x = solve_triangular(basis, x.T, trans="T", check_finite=False).T
        inverse = solve_triangular(basis, np.eye(nvars))
        penalty = lamda * inverse.T @ inverse

    x0 = x[:start]
    y0 = y[:start]
    xtx0 = np.dot(x0.T, x0) + penalty
    if np.linalg.matrix_rank(xtx0) < nvars:
        # Rank-deficient initial window, e.g. because with skip = nvars a
        # single duplicated row (discrete or discretized regressors)
        # already loses rank. OLS itself estimates with pinv in this case,
        # and pinv is also the lamda -> 0 limit of the Ridge start that is
        # already allowed, so continue from the pseudo-inverse instead of
        # requiring a larger skip. See #8446.
        xtxi = np.linalg.pinv(xtx0)
    else:
        xtxi = np.linalg.inv(xtx0)
    xty = np.dot(x0.T, y0)  # xi * y   # np.dot(xi, y)
    beta = np.dot(xtxi, xty)
    rparams[start - 1] = beta
    yipred = np.dot(x[start - 1], beta)
    rypred[start - 1] = yipred
    rresid[start - 1] = y[start - 1] - yipred
    rvarraw[start - 1] = 1 + np.dot(x[start - 1], np.dot(xtxi, x[start - 1]))
    for i in range(start, nobs):
        xi = x[i : i + 1, :]
        yi = y[i]

        # get prediction error with previous beta
        yipred = np.dot(xi, beta)
        rypred[i] = np.squeeze(yipred)
        residi = yi - yipred
        rresid[i] = np.squeeze(residi)

        # update beta and inverse(X'X)
        tmp = np.dot(xtxi, xi.T)
        ft = 1 + np.dot(xi, tmp)

        xtxi = xtxi - np.dot(tmp, tmp.T) / ft  # BigJudge equ 5.5.15

        beta = beta + (tmp * residi / ft).ravel()  # BigJudge equ 5.5.14
        rparams[i] = beta
        rvarraw[i] = np.squeeze(ft)

    if basis is not None:
        rparams = solve_triangular(basis, rparams.T, check_finite=False).T
    if start > skip:
        # Estimates of the windows before start, minimum norm solutions for the
        # scaled columns. As in the initial window, the first of these predicts
        # a row that it uses
        for i in range(skip - 1, start):
            nrows = max(i, skip)
            pinv_x = np.linalg.pinv(unit_x[:nrows]) / norms[:, None]
            weights = x_data[i] @ pinv_x
            rypred[i] = weights @ y[:nrows]
            rresid[i] = y[i] - rypred[i]
            rvarraw[i] = 1 + weights @ weights
            pinv_x = np.linalg.pinv(unit_x[: i + 1]) / norms[:, None]
            rparams[i] = pinv_x @ y[: i + 1]
    rresid_scaled = rresid / np.sqrt(rvarraw)  # N(0,sigma2) distributed
    nrr = nobs - skip
    # sigma2 = rresid_scaled[skip-1:].var(ddof=1)  # var or sum of squares ?
    # Greene has var, jplv and Ploberger have sum of squares (Ass.:mean=0)
    # Gretl uses: by reverse engineering matching their numbers
    sigma2 = rresid_scaled[skip:].var(ddof=1)
    rresid_standardized = rresid_scaled / np.sqrt(sigma2)  # N(0,1) distributed
    rcusum = rresid_standardized[skip - 1 :].cumsum()
    # confidence interval points in Greene p136 looks strange. Cleared up
    # this assumes sum of independent standard normal, which does not take into
    # account that we make many tests at the same time
    if alpha == 0.90:
        a = 0.850
    elif alpha == 0.95:
        a = 0.948
    elif alpha == 0.99:
        a = 1.143
    else:
        raise ValueError("alpha can only be 0.9, 0.95 or 0.99")

    # following taken from Ploberger,
    # crit = a * np.sqrt(nrr)
    rcusumci = (
        a * np.sqrt(nrr) + 2 * a * np.arange(0, nobs - skip) / np.sqrt(nrr)
    ) * np.array([[-1.0], [+1.0]])
    return (
        rresid,
        rparams,
        rypred,
        rresid_standardized,
        rresid_scaled,
        rcusum,
        rcusumci,
    )


@_returns_python_scalars
def breaks_hansen(olsresults):
    """
    Test for model stability, breaks in parameters for ols, Hansen 1992

    Parameters
    ----------
    olsresults : RegressionResults
        Results from estimation of a regression model.

    Returns
    -------
    teststat : float
        Hansen's test statistic.
    crit : ndarray
        The critical values at alpha=0.95 for different nvars.

    Notes
    -----
    looks good in example, maybe not very powerful for small changes in
    parameters

    According to Greene, distribution of test statistics depends on nvar but
    not on nobs.

    References
    ----------
    Greene section 7.5.1, notation follows Greene
    """
    x = olsresults.model.exog
    resid = array_like(olsresults.resid, "resid", ndim=1, shape=(x.shape[0],))
    nobs, nvars = x.shape
    resid2 = resid**2
    ft = np.c_[x * resid[:, None], (resid2 - resid2.mean())]
    score = ft.cumsum(0)
    f = nobs * (ft[:, :, None] * ft[:, None, :]).sum(0)
    s = (score[:, :, None] * score[:, None, :]).sum(0)
    h = np.trace(np.dot(np.linalg.inv(f), s))
    crit95 = np.array(
        [(2, 1.01), (6, 1.9), (15, 3.75), (19, 4.52)],
        dtype=[("nobs", int), ("crit", float)],
    )
    # TODO: get critical values from Bruce Hansen's 1992 paper
    return h, crit95


@_returns_python_scalars
def breaks_cusumolsresid(resid, ddof=0):
    """
    Cusum test for parameter stability based on ols residuals

    Parameters
    ----------
    resid : array_like
        An array of residuals from an OLS estimation.
    ddof : int, default 0
        The number of parameters in the OLS estimation, used as degrees
        of freedom correction for error variance.

    Returns
    -------
    sup_b : float
        The test statistic, maximum of absolute value of scaled cumulative OLS
        residuals.
    pval : float
        Probability of observing the data under the null hypothesis of no
        structural change, based on asymptotic distribution which is a Brownian
        Bridge
    crit : list
        The tabulated critical values, for alpha = 1%, 5% and 10%.

    Notes
    -----
    Not clear: Assumption 2 in Ploberger, Kramer assumes that exog x have
    asymptotically zero mean, x.mean(0) = [1, 0, 0, ..., 0]
    Is this really necessary? I do not see how it can affect the test statistic
    under the null. It does make a difference under the alternative.
    Also, the asymptotic distribution of test statistic depends on this.

    From examples it looks like there is little power for standard cusum if
    exog (other than constant) have mean zero.

    .. versionchanged:: 0.16.0

       Integer and boolean ``resid`` are converted to double. The sum of
       squares of small integer data overflowed and gave a wrong statistic.

       Complex ``resid`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    References
    ----------
    Ploberger, Werner, and Walter Kramer. “The Cusum Test with OLS Residuals.”
    Econometrica 60, no. 2 (March 1992): 271-285.
    """
    resid = array_like(resid, "resid", dtype=np.floating, allow_complex=False).ravel()
    nobs = len(resid)
    nobssigma2 = (resid**2).sum()
    if ddof > 0:
        nobssigma2 = nobssigma2 / (nobs - ddof) * nobs
    # b is asymptotically a Brownian Bridge
    b = resid.cumsum() / np.sqrt(nobssigma2)  # use T*sigma directly
    # asymptotically distributed as standard Brownian Bridge
    sup_b = np.abs(b).max()
    crit = [(1, 1.63), (5, 1.36), (10, 1.22)]
    # Note stats.kstwobign.isf(0.1) is distribution of sup.abs of Brownian
    # Bridge
    # >>> stats.kstwobign.isf([0.01,0.05,0.1])
    # array([ 1.62762361,  1.35809864,  1.22384787])
    pval = stats.kstwobign.sf(sup_b)
    return sup_b, pval, crit


# def breaks_cusum(recolsresid):
#    """renormalized cusum test for parameter stability based on recursive
#    residuals
#
#
#    still incorrect: in PK, the normalization for sigma is by T not T-K
#    also the test statistic is asymptotically a Wiener Process, Brownian
#    motion
#    not Brownian Bridge
#    for testing: result reject should be identical as in standard cusum
#    version
#
#    References
#    ----------
#    Ploberger, Werner, and Walter Kramer. “The Cusum Test with OLS Residuals.”
#    Econometrica 60, no. 2 (March 1992): 271-285.
#
#    """
#    resid = recolsresid.ravel()
#    nobssigma2 = (resid**2).sum()
#    # B is asymptotically a Brownian Bridge
#    B = resid.cumsum()/np.sqrt(nobssigma2) # use T*sigma directly
#    nobs = len(resid)
#    denom = 1. + 2. * np.arange(nobs)/(nobs-1.) # not sure about limits
#    sup_b = np.abs(B/denom).max()
#    # asymptotically distributed as standard Brownian Bridge
#    crit = [(1,1.63), (5, 1.36), (10, 1.22)]
#    # Note stats.kstwobign.isf(0.1) is distribution of sup.abs of Brownian
#    Bridge
#    #>>> stats.kstwobign.isf([0.01,0.05,0.1])
#    # array([ 1.62762361,  1.35809864,  1.22384787])
#    pval = stats.kstwobign.sf(sup_b)
#    return sup_b, pval, crit
