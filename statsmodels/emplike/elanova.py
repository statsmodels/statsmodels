"""
This script contains empirical likelihood ANOVA

Currently the script only contains one feature that allows the user to compare
means of multiple groups.

References
----------

Owen, A. B. (2001). Empirical Likelihood. Chapman and Hall.
"""

from typing import NamedTuple
import warnings

import numpy as np
from scipy import optimize
from scipy.stats import chi2

from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import array_like, bool_like, float_like
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    _stacklevel_outside_statsmodels,
)

from .descriptive import _legacy_arg, _legacy_number, _OptFuncts
from .elregress import _param_units


class ANOVAResult(NamedTuple):
    """
    Result of :meth:`ANOVA.compute_ANOVA`.

    Parameters
    ----------
    statistic : float
        -2 times the log-likelihood ratio, the test statistic.
    pvalue : float
        The p-value of the test statistic.
    mu : float
        The common mean, either the value supplied by the caller or the
        maximum empirical likelihood estimate, which is nan if no common mean
        is possible.
    weights : ndarray or None
        The observation weights that maximize the likelihood.
    """

    statistic: float
    pvalue: float
    mu: float
    weights: np.ndarray | None


def _no_common_mean(groups, mu=None):
    """
    Check whether no positive weights give every group the common mean

    Parameters
    ----------
    groups : list of ndarray
        The data of each group.
    mu : float, optional
        The common mean.  If None, any common mean.

    Returns
    -------
    bool
        True if `mu` is not a possible mean of every group or, if `mu` is
        None, if no value is.  The possible means of a group are the values
        strictly between its smallest and its largest observation, or the
        value of its observations if they are all equal.
    """
    lows = np.array([group.min() for group in groups])
    highs = np.array([group.max() for group in groups])
    constant = lows == highs
    if mu is None:
        if not constant.any():
            return bool(lows.max() >= highs.min())
        # a constant group has a single possible mean
        if np.ptp(lows[constant]) > 0:
            return True
        mu = lows[constant][0]
    # comparisons with nan are False, so that nan is not reported
    outside = np.where(
        constant, (mu < lows) | (mu > highs), (mu <= lows) | (mu >= highs)
    )
    return bool(outside.any())


class _ANOVAOpt(_OptFuncts):
    """
    Class containing functions that are optimized over when
    conducting ANOVA
    """

    def _opt_common_mu(self, mu):
        """
        Optimizes the likelihood under the null hypothesis that all groups have
        mean mu

        Parameters
        ----------
        mu : float
            The common mean.

        Returns
        -------
        llr : float
            -2 times the llr ratio, which is the test statistic.
        """
        nobs = self.nobs
        endog = self.endog
        num_groups = self.num_groups
        endog_asarray = np.zeros((nobs, num_groups))
        obs_num = 0
        for arr_num in range(len(endog)):
            new_obs_num = obs_num + len(endog[arr_num])
            endog_asarray[obs_num:new_obs_num, arr_num] = endog[arr_num] - mu
            obs_num = new_obs_num
        est_vect = endog_asarray
        wts = np.ones(est_vect.shape[0]) * (1.0 / (est_vect.shape[0]))
        eta_star, self._converged = self._modif_newton(
            np.zeros(num_groups), est_vect, wts, return_converged=True
        )
        denom = 1.0 + np.dot(eta_star, est_vect.T)
        self.new_weights = 1.0 / nobs * 1.0 / denom
        llr = np.sum(np.log(nobs * self.new_weights))
        return -2 * llr


class ANOVA(_ANOVAOpt):
    """
    A class for ANOVA and comparing means

    Parameters
    ----------
    endog : sequence of array_like
        endog should be a list containing 1 dimensional arrays.  Each array
        is the data collected from a certain group.

        .. versionchanged:: 0.16.0

           Groups given as lists or as single columns are accepted.  Lists
           raised a TypeError when ``mu`` was passed to ``compute_ANOVA``,
           and columns always raised.

    Attributes
    ----------
    endog : list of ndarray
        The data of each group as a 1-d array.
    num_groups : int
        The number of groups.
    nobs : int
        The total number of observations across all groups.
    """

    def __init__(self, endog):
        self.endog = [
            array_like(group, f"endog[{i}]", ndim=1) for i, group in enumerate(endog)
        ]
        self.num_groups = len(self.endog)
        self.nobs = 0
        for i in self.endog:
            self.nobs = self.nobs + len(i)

    @_returns_python_scalars
    def compute_ANOVA(
        self, mu=None, mu_start=None, return_weights=False, *, result_object=None
    ):
        """
        Returns -2 log likelihood, the pvalue and the maximum likelihood
        estimate for a common mean

        Parameters
        ----------
        mu : float, optional
            If a mu is specified, ANOVA is conducted with mu as the
            common mean, and the statistic has a chi-square distribution
            with as many degrees of freedom as there are groups under the
            null hypothesis that every group mean equals mu.  Otherwise, the
            common mean is the maximum empirical likelihood estimate of the
            common mean and the statistic has one degree of freedom less.
            Default is None.

            .. versionchanged:: 0.16.0

               The p-value for a given mu uses as many degrees of freedom as
               there are groups.  It used one less, which made it too small.
        mu_start : float, optional
            Starting value for common mean if specific mu is not specified.
            Default is None, the mean of all observations, or the midpoint
            of the possible common means if it is not one of them.

            .. versionchanged:: 0.16.0

               The default start was 0, from which the search failed for
               data far from 0.  The search now runs in units of the
               standard error of the mean of all observations, so that its
               steps and tolerances do not depend on the units of the data.

            .. deprecated:: 0.16.0

               ``mu`` and ``mu_start`` given as a bool, as an array, list or
               tuple that holds a single number or bool, or as a Series that
               holds a single number issue a ``FutureWarning`` and will raise
               a ``TypeError`` after statsmodels 0.18 is released.  Other
               values that are not real numbers raise a ``TypeError``.
        return_weights : bool, optional
            if True, returns the weights on observations that maximize the
            likelihood.  Default is False.

            .. deprecated:: 0.16.0

               Values other than True, False, 0 and 1 issue a
               ``FutureWarning`` and will raise a ``TypeError`` after
               statsmodels 0.18 is released.
        result_object : bool, optional
            Flag indicating whether to return the results as an
            ``ANOVAResult`` NamedTuple instead of a plain tuple. When
            ``return_weights=True`` the NamedTuple holds the same four
            elements as the legacy tuple, so it unpacks identically and is
            always returned, with no warning. When ``return_weights=False``
            the legacy three-element tuple is returned by default and a
            ``FutureWarning`` is issued.

            .. deprecated:: 0.15.0

                In release 0.17.0 or after July 2027, whichever is later, the
                default will change to always return an ``ANOVAResult``. Set
                ``result_object=True`` to opt in now, or
                ``result_object=False`` to silence the warning and keep the
                current return type.

        Returns
        -------
        ANOVAResult or tuple
            If ``result_object=True`` or ``return_weights=True``, a
            NamedTuple with fields ``statistic``, ``pvalue``, ``mu`` and
            ``weights``. See
            :class:`~statsmodels.emplike.elanova.ANOVAResult`.

            Otherwise (the deprecated default), the plain
            ``(llr, pvalue, mu)`` tuple.

        Warns
        -----
        ConvergenceWarning
            If ``mu`` is None and the Powell optimization over the common
            mean does not converge.  The statistic is then the smallest
            value found, which may be too large, and the p-value may be
            too small.  Also if the Newton iteration for the Lagrange
            multiplier does not converge at the common mean, unless no
            weights meet the hypothesis as described in the notes.

            .. versionchanged:: 0.16.0

               The statistic was returned without a warning.

        Notes
        -----
        Positive weights on the observations of a group give it a mean
        strictly between its smallest and its largest observation, or the
        value of its observations if they are all equal.  The empirical
        likelihood ratio is 0 if `mu` is not such a mean of every group, or,
        if `mu` is None, if no value is.  The test statistic is then
        infinite: ``statistic`` is ``inf``, the p-value is 0, the weights are
        nan and, if `mu` is None, the common mean is nan.

        .. versionchanged:: 0.16.0

           Such groups gave a large finite statistic, which depended on the
           iteration limit of the Newton iteration for the Lagrange
           multiplier, and a common mean found where the optimization over
           it stopped.

        .. versionchanged:: 0.16.0

           The statistic does not depend on the units of the data.  The
           Newton iteration for the Lagrange multiplier had an absolute
           tolerance, so that the statistic was wrong for data with a small
           variance.  If `mu` is None and a group has all observations
           equal, the common mean is their value, which the optimization
           over the common mean found only approximately.
        """
        result_object = bool_like(result_object, "result_object", optional=True)
        mu = _legacy_arg(
            mu,
            "mu",
            lambda val: float_like(val, "mu", optional=True),
            _legacy_number,
            "a float",
        )
        mu_start = _legacy_arg(
            mu_start,
            "mu_start",
            lambda val: float_like(val, "mu_start", optional=True),
            _legacy_number,
            "a float",
        )
        return_weights = bool_like(return_weights, "return_weights")
        if mu is not None:
            llr = self._opt_common_mu(mu)
            mu_common = mu
            # every group mean is restricted
            df = self.num_groups
            warnflag = 0
        else:
            constant = [group[0] for group in self.endog if np.ptp(group) == 0]
            if constant:
                # every weighting of a constant group has its value as the
                # mean, so that the value is the only possible common mean
                mu_common = float(constant[0])
                llr = self._opt_common_mu(mu_common)
                warnflag = 0
            else:
                pooled = np.concatenate(self.endog)
                if mu_start is None:
                    mu_start = pooled.mean()
                    # the possible common means are between the largest of
                    # the smallest observations and the smallest of the
                    # largest
                    low = max(group.min() for group in self.endog)
                    high = min(group.max() for group in self.endog)
                    if low < high and not low < mu_start < high:
                        mu_start = (low + high) / 2
                # The search is over the change from the start in units of
                # the standard error of the mean of all observations, so that
                # its first step and its tolerances do not depend on the
                # units of the data.
                unit = _param_units(pooled, np.ones((self.nobs, 1)))[0]

                def objective(step):
                    return self._opt_common_mu(mu_start + unit * step)

                res = optimize.fmin_powell(objective, 0.0, full_output=1, disp=False)
                # the minimum and the warning flag, the last of the output
                llr, warnflag = res[1], res[-1]
                mu_common = float(mu_start + unit * np.squeeze(res[0]))
                # the weights at the minimum, not at the last point tried
                self._opt_common_mu(mu_common)
            # one restriction is used to estimate the common mean
            df = self.num_groups - 1
        if not self._converged and _no_common_mean(self.endog, mu):
            # the Newton iteration for the Lagrange multiplier fails for every
            # common mean
            llr = np.inf
            self.new_weights = np.full(self.nobs, np.nan)
            if mu is None:
                mu_common = np.nan
        else:
            if warnflag:
                warnings.warn(
                    "The Powell optimization over the common mean did not "
                    "converge, so the statistic may be too large and the "
                    "p-value too small.",
                    ConvergenceWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
            if not self._converged:
                warnings.warn(
                    "The Newton iteration for the Lagrange multiplier did not "
                    "converge at the common mean, so the weights do not meet the "
                    "hypothesis and the statistic may be wrong.",
                    ConvergenceWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
        # 1 - chi2.cdf(llr, df) loses the upper tail to cancellation
        pval = chi2.sf(llr, df)

        if result_object is None and not return_weights:
            warnings.warn(
                "ANOVA.compute_ANOVA currently returns a plain tuple whose "
                "length depends on the return_weights argument. In release "
                "0.17.0 or after July 2027, whichever is later, the default "
                "behavior will switch to always returning an ANOVAResult "
                "NamedTuple. Set result_object=True to switch now, or "
                "result_object=False to keep the current behavior and "
                "silence this warning.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        if result_object or return_weights:
            return ANOVAResult(llr, pval, mu_common, self.new_weights)
        return llr, pval, mu_common
