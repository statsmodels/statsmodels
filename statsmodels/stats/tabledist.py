"""
Created on Sat Oct 01 20:20:16 2011

Author: Josef Perktold
License: BSD-3

TODO:
check orientation, size and alpha should be increasing for interp1d,
but what is alpha? can be either sf or cdf probability
change it to use one consistent notation

check: instead of bound checking I could use the fill-value of the
interpolators
"""
import warnings

import numpy as np
from scipy.interpolate import Rbf, interp1d

from statsmodels.tools._decorators import _returns_python_scalars, cache_readonly
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


class TableDist:
    """
    Distribution, critical values and p-values from tables

    currently only 1 extra parameter, e.g., sample size

    Parameters
    ----------
    alpha : array_like, 1d
        probability in the table, could be either sf (right tail) or cdf (left
        tail)
    size : array_like, 1d
        The sample sizes for the table
    crit_table : array_like, 2d
        array with critical values for sample size in rows and probability in
        columns
    asymptotic : callable, optional
        Callable function with the form fn(nobs) that returns len(alpha)
        critical values where the critical value in position i corresponds to
        alpha[i]
    min_nobs : int, optional
        Minimum number of observations to use the asymptotic distribution. If
        not provided, uses max_nobs, so that the asymptotic distribution is
        used above max_nobs. Must not be larger than max_nobs. A value below
        max(size) requires asymptotic.

        .. deprecated:: 0.16.0

           A value larger than max_nobs gives a ``FutureWarning`` and will
           raise a ``ValueError`` in statsmodels 0.18. The table is used up to
           min_nobs.

        .. versionchanged:: 0.16.0

           The default is max_nobs instead of max(size), which ignored a
           max_nobs given without min_nobs.
    max_nobs : int, optional
        Maximum number of observations to use the tabular distribution. If not
        provided, uses max(size).

        .. deprecated:: 0.16.0

           Without asymptotic and min_nobs, the table is used for a sample
           size between max_nobs and max(size) with a ``FutureWarning``. This
           will raise a ``ValueError`` in statsmodels 0.18.

    Notes
    -----
    size and alpha must be sorted and increasing.

    If min_nobs is smaller than max_nobs, then
    the critical values from the tabular distribution and the asymptotic
    distribution are linearly blended using the formula
    :math:`w cv_a + (1-w) cv_t` where the weight is
    :math:`w = (n - a_{min}) / (a_{max} - a_{min})` for
    :math:`a_{min} < n < a_{max}`, with :math:`a_{min}` = min_nobs and
    :math:`a_{max}` = max_nobs, and :math:`w = 1` from :math:`n = a_{max}` on.
    This ensures the
    transition between the tabular and the asymptotic critical values is
    continuous. If only max_nobs is provided, then the asymptotic critical
    value is used for nobs > max_nobs, and if neither is provided, for
    nobs > max(size).
    """

    def __init__(self, alpha, size, crit_table, asymptotic=None,
                 min_nobs=None, max_nobs=None):
        self.alpha = np.asarray(alpha)
        if self.alpha.ndim != 1:
            raise ValueError("alpha is not 1d")
        if self.alpha.size == 0 or not np.all(np.isfinite(self.alpha)):
            raise ValueError("alpha must be non-empty and finite")
        elif (np.diff(self.alpha) <= 0).any():
            raise ValueError("alpha is not sorted")
        self.size = np.asarray(size)
        if self.size.ndim != 1:
            raise ValueError("size is not 1d")
        if self.size.size == 0 or not np.all(np.isfinite(self.size)):
            raise ValueError("size must be non-empty and finite")
        elif (np.diff(self.size) <= 0).any():
            raise ValueError("size is not sorted")
        self.crit_table = np.asarray(crit_table)
        if self.crit_table.shape != (self.size.shape[0], self.alpha.shape[0]):
            raise ValueError("crit_table must have shape "
                             "(len(size), len(alpha))")

        self.n_alpha = len(alpha)
        if self.n_alpha > 1:
            self.signcrit = np.sign(np.diff(self.crit_table, 1).mean())
        else:
            self.signcrit = 0.0
        self.asymptotic = None
        max_size = self.max_size = max(size)

        if asymptotic is not None:
            try:
                cv = asymptotic(self.max_size + 1)
            except Exception as exc:
                raise type(exc)("Calling asymptotic(max(size) + 1) failed. "
                                "The error message was:"
                                f"\n\n{exc}") from exc
            if len(cv) != len(alpha):
                raise ValueError("asymptotic does not return len(alpha) "
                                 "values")
            self.asymptotic = asymptotic

        self.max_nobs = max_size if max_nobs is None else max_nobs
        self.min_nobs = self.max_nobs if min_nobs is None else min_nobs
        self._min_nobs_given = min_nobs is not None
        if self.max_nobs > max_size:
            raise ValueError("max_nobs > max(size)")
        if self.min_nobs > max_size:
            raise ValueError("min_nobs > max(size)")
        if self.min_nobs > self.max_nobs:
            warnings.warn(
                f"min_nobs ({self.min_nobs}) > max_nobs ({self.max_nobs}) is "
                "deprecated and will raise a ValueError in statsmodels 0.18. "
                "The table is used up to min_nobs, a larger n up to max(size) "
                "raises. Use min_nobs <= max_nobs.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

    @cache_readonly
    def polyn(self):
        polyn = [interp1d(self.size, self.crit_table[:, i])
                 for i in range(self.n_alpha)]
        return polyn

    @cache_readonly
    def polyrbf(self):
        if self.size.size == 1 and self.alpha.size == 1:
            val = float(self.crit_table[0, 0])
            return lambda n, p: np.full(
                np.broadcast_shapes(np.asarray(n).shape, np.asarray(p).shape),
                val,
                dtype=float,
            )
        xs, xa = np.meshgrid(self.size.astype(float), self.alpha)
        polyrbf = Rbf(xs.ravel(), xa.ravel(), self.crit_table.T.ravel(),
                      function="linear")
        return polyrbf

    @property
    def critv_bounds(self):
        """
        Columns 0 and 1 of crit_table, swapped if the critical values decrease

        .. deprecated:: 0.16.0

           critv_bounds is deprecated and will be removed in statsmodels
           0.18.0. It is not used by TableDist or elsewhere in statsmodels.
        """
        warnings.warn(
            "critv_bounds is deprecated and will be removed in statsmodels "
            "0.18.0.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        if self.signcrit > 0:  # increasing
            return self.crit_table[:, [0, 1]]
        return self.crit_table[:, [1, 0]]

    def _critvals(self, n):
        """
        Rows of the table, linearly interpolated for given sample size

        Parameters
        ----------
        n : float
            sample size, second parameter of the table

        Returns
        -------
        critv : ndarray, 1d
            critical values (ppf) corresponding to a row of the table

        Notes
        -----
        This is used in two step interpolation, or if we want to know the
        critical values for all alphas for any sample size that we can obtain
        through interpolation
        """
        if n > self.max_size:
            if self.asymptotic is not None:
                cv = self.asymptotic(n)
            else:
                raise ValueError("n is above max(size) and no asymptotic "
                                 "distribution is provided")
        else:
            cv = ([p(n) for p in self.polyn])
            if n > self.min_nobs:
                if self.asymptotic is None:
                    if self._min_nobs_given:
                        raise ValueError("n is above min_nobs and no "
                                         "asymptotic distribution is provided")
                    # min_nobs is max_nobs, n is in the table above max_nobs
                    warnings.warn(
                        "n above max_nobs without an asymptotic distribution "
                        "is deprecated and will raise a ValueError in "
                        "statsmodels 0.18. The table is used. Omit max_nobs "
                        "to use the table up to max(size).",
                        FutureWarning,
                        stacklevel=_stacklevel_outside_statsmodels(),
                    )
                    return cv
                if self.min_nobs > self.max_nobs:
                    raise ValueError(
                        f"min_nobs ({self.min_nobs}) > max_nobs "
                        f"({self.max_nobs}), there are no critical values for "
                        f"n={n}"
                    )
                # weight of the asymptotic critical values, 1 from max_nobs on
                # (also when max_nobs equals min_nobs)
                if n >= self.max_nobs:
                    w = 1.0
                else:
                    w = (n - self.min_nobs) / (self.max_nobs - self.min_nobs)
                a_cv = np.asarray(self.asymptotic(n))
                cv = w * a_cv + (1 - w) * np.asarray(cv)

        return cv

    @_returns_python_scalars
    def prob(self, x, n):
        """
        Find p-values by interpolation, for either cdf(x) or sf(x)

        Returns the smallest or largest tabulated probability, alpha[0] or
        alpha[-1], for x outside of the tabulated range

        Parameters
        ----------
        x : array_like
            observed value, assumed to follow the distribution in the table
        n : float
            sample size, second parameter of the table

        Returns
        -------
        prob : float or ndarray
            This is the probability for each value of x, the p-value in
            underlying distribution is for a statistical test. A float for a
            scalar x, otherwise an array with the shape of x.

            .. versionchanged:: 0.16.0

               A one-element array x gives an array also for x outside of
               the tabulated range, where it gave a float.
        """
        x = np.asarray(x)
        critv = self._critvals(n)
        alpha = self.alpha

        if self.signcrit < 1:
            # reverse if critv is decreasing
            critv, alpha = critv[::-1], alpha[::-1]

        # now critv is increasing
        if x.ndim == 0:
            if x < critv[0]:
                return alpha[0]
            elif x > critv[-1]:
                return alpha[-1]
            return interp1d(critv, alpha)(x)[()]
        else:
            # vectorized
            cond_low = (x < critv[0])
            cond_high = (x > critv[-1])
            cond_interior = ~np.logical_or(cond_low, cond_high)

            probs = np.nan * np.ones(x.shape)  # mistake if nan left
            probs[cond_low] = alpha[0]
            probs[cond_high] = alpha[-1]
            probs[cond_interior] = interp1d(critv, alpha)(x[cond_interior])

            return probs

    @_returns_python_scalars
    def crit(self, prob, n):
        """
        Returns interpolated quantiles, similar to ppf or isf

        use two sequential 1d interpolation, first by n then by prob

        Parameters
        ----------
        prob : array_like
            probabilities corresponding to the definition of table columns
        n : int or float
            sample size, second parameter of the table

        Returns
        -------
        ppf : ndarray or float
            critical values with same shape as prob, nan for probabilities
            outside of the table, that is outside of alpha[0] to alpha[-1]

            .. versionchanged:: 0.16.0

               Probabilities outside of the table give nan instead of raising
               ValueError.
        """
        prob = np.asarray(prob)
        alpha = self.alpha
        critv = self._critvals(n)

        # vectorized
        cond_interior = (prob >= alpha[0]) & (prob <= alpha[-1])

        # scalar
        if prob.size == 1:
            if cond_interior:
                return interp1d(alpha, critv)(prob)
            else:
                return np.full(prob.shape, np.nan)

        # vectorized
        quantile = np.nan * np.ones(prob.shape)  # nans for outside
        quantile[cond_interior] = interp1d(alpha, critv)(prob[cond_interior])
        return quantile

    @_returns_python_scalars
    def crit3(self, prob, n):
        """
        Returns interpolated quantiles, similar to ppf or isf

        uses Rbf to interpolate critical values as function of `prob` and `n`

        Parameters
        ----------
        prob : array_like
            probabilities corresponding to the definition of table columns
        n : int or float
            sample size, second parameter of the table

        Returns
        -------
        ppf : ndarray or float
            critical values with same shape as prob, returns nan for arguments
            that are outside of the table bounds, that is prob outside of
            alpha[0] to alpha[-1] or n outside of min(size) to max(size). The
            asymptotic distribution is not used.

            .. versionchanged:: 0.16.0

               Arguments outside of the table give nan instead of values
               extrapolated from the table.
        """
        prob = np.asarray(prob)
        alpha = self.alpha

        # vectorized
        cond_interior = (prob >= alpha[0]) & (prob <= alpha[-1])
        cond_interior &= self.size[0] <= n <= self.size[-1]

        # scalar
        if prob.size == 1:
            if cond_interior:
                # Rbf needs arguments with the same shape
                return self.polyrbf(*np.broadcast_arrays(n, prob))
            else:
                return np.full(prob.shape, np.nan)

        # vectorized
        quantile = np.nan * np.ones(prob.shape)  # nans for outside

        prob_interior = prob[cond_interior]
        n_interior = np.full(prob_interior.shape, n, dtype=float)
        quantile[cond_interior] = self.polyrbf(n_interior, prob_interior)
        return quantile
