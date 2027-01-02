"""
Tests and descriptive statistics with weights

Created on 2010-09-18

Author: josef-pktd
License: BSD (3-clause)

Notes
-----
This has potential problems with ddof, I started to follow numpy with ddof=0
by default and users can change it, but this might still mess up the t-tests,
since the estimates for the standard deviation will be based on the ddof that
the user chooses.
- fixed ddof for the meandiff ttest, now matches scipy.stats.ttest_ind

Note: scipy has now a separate, pooled variance option in ttest, but I have not
compared yet.

References
----------
SPSS manual
SAS manual

This follows in large parts the SPSS manual, which is largely the same as
the SAS manual with different, simpler notation.

Freq, Weight in SAS seems redundant since they always show up as product, SPSS
has only weights.
"""

import warnings

import numpy as np
import pandas as pd

from statsmodels.stats._fast_dist import norm_cdf, norm_ppf, norm_sf, t_cdf, t_ppf, t_sf
from statsmodels.tools._decorators import _returns_python_scalars, cache_readonly
from statsmodels.tools._validation import array_like, match_by_labels, string_like
from statsmodels.tools._validation.labels import (
    _PAIRED,
    _inputs_paired,
    _match_elementwise,
)
from statsmodels.tools._validation.validation import _check_complex, _to_float
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

# Undocumented short forms accepted for backwards compatibility by
# _tstat_generic, _tconfint_generic, _zstat_generic, _zstat_generic2,
# _zconfint_generic and DescrStatsW.ttest_mean and ztest_mean. Deprecated in
# favor of the documented spellings.
_ALTERNATIVE_ALIASES = {
    "2-sided": "two-sided",
    "2s": "two-sided",
    "l": "larger",
    "s": "smaller",
}


def _replace_alternative_alias(alternative):
    """
    Replace a deprecated short form of alternative by its documented value

    The short forms warn with the same FutureWarning as in the generic test
    functions. Any other value is returned unchanged for the caller to check.
    """
    if isinstance(alternative, str) and alternative in _ALTERNATIVE_ALIASES:
        alternative = string_like(
            alternative,
            "alternative",
            options=("two-sided", "larger", "smaller"),
            lower=False,
            deprecated=_ALTERNATIVE_ALIASES,
            removed_after="0.17",
        )
    return alternative


def _index(data):
    """The index of a Series or DataFrame, an Index itself, None for other data"""
    if isinstance(data, pd.Index):
        return data
    return data.index if isinstance(data, (pd.Series, pd.DataFrame)) else None


def _match_weights(weights, data, names, func):
    """
    Pair case weights with the rows of data by label or by position

    The reference labels are the index of `data` (or `data` itself if it is
    an Index), so that the data keep their order. `names` are the description
    of the reference labels and the name of `weights`. pandas weights are
    returned as an array, as DescrStatsW converts them, so that DescrStatsW
    does not pair them again.
    """
    if weights is None:
        return None
    m = match_by_labels(
        weights,
        names=[names[1]],
        func=func,
        reference=_index(data),
        reference_name=names[0],
        stacklevel=None,
    )
    (weights,) = m.arrays
    if isinstance(weights, (pd.Series, pd.DataFrame)):
        weights = array_like(weights, "weights")
    return weights


def _match_columns(columns, *values, names):
    """
    Pair hypothesized values with the columns of data by label or by position

    `columns` are the columns of a DataFrame or None. A single value is used
    for all columns, whatever its label. Returns the tuple of `values`.
    """
    if _PAIRED.get():
        # the calling method has paired them
        return values
    matched = match_by_labels(
        *(value if np.size(value) > 1 else None for value in values),
        names=names,
        reference=columns,
        reference_name="the columns of the data",
    ).arrays
    return tuple(
        value if match is None else match
        for value, match in zip(values, matched, strict=True)
    )


def _columns(x1, x2):
    """The columns of the first DataFrame of two samples, or None"""
    return next((x.columns for x in (x1, x2) if isinstance(x, pd.DataFrame)), None)


class DescrStatsW:
    """
    Descriptive statistics and tests with weights for case weights

    Assumes that the data is 1d or 2d with (nobs, nvars) observations in rows,
    variables in columns, and that the same weight applies to each column.

    If degrees of freedom correction is used, then weights should add up to the
    number of observations. ttest also assumes that the sum of weights
    corresponds to the sample size.

    This is essentially the same as replicating each observations by its
    weight, if the weights are integers, often called case or frequency weights.

    Parameters
    ----------
    data : array_like, 1-D or 2-D
        dataset
    weights : array_like, optional
        weights for each observation, with same length as zero axis of data.
        The weights must be finite and non-negative, and at least one weight
        must be positive.
    ddof : int or float, optional
        default ddof=0, degrees of freedom correction used for second moments,
        var, std, cov, corrcoef.
        However, statistical tests are independent of `ddof`, based on the
        standard formulas.

    Raises
    ------
    ValueError
        If any weight is not finite or is negative, or if all weights are zero.

    Notes
    -----
    .. deprecated:: 0.16.0

       Hypothesized values given to the tests as a Series are paired with the
       columns of `data` by position, with a ``LabelMatchingWarning`` where
       matching them by label would change the result. After statsmodels 0.18 is
       released, they are matched by label, as now with the option
       ``future.match_labels`` (see :ref:`labelled_inputs`).

    .. versionchanged:: 0.16.0

       Complex ``data`` or ``weights`` with a nonzero imaginary part is deprecated
       and gives a ``FutureWarning``. It will raise a ``TypeError`` after
       statsmodels 0.18 is released.

    Examples
    --------

    >>> import numpy as np
    >>> from scipy import stats
    >>> from statsmodels.stats.weightstats import DescrStatsW
    >>> rng = np.random.default_rng(12345)
    >>> x1_2d = 1.0 + rng.standard_normal((20, 3))
    >>> w1 = rng.integers(1, 4, 20)
    >>> d1 = DescrStatsW(x1_2d, weights=w1)
    >>> d1.mean
    array([0.9373, 1.5044, 0.9624])
    >>> d1.var
    array([0.7065, 0.6133, 1.1443])
    >>> d1.std_mean
    array([0.1401, 0.1305, 0.1783])

    >>> tstat, pval, df = d1.ttest_mean(0)
    >>> tstat; pval; df
    array([ 6.6904, 11.5261,  5.3981])
    array([8.393e-08, 1.225e-13, 4.431e-06])
    36.0

    >>> tstat, pval, df = d1.ttest_mean([0, 1, 1])
    >>> tstat; pval; df
    array([ 6.6904,  3.8643, -0.2107])
    array([8.393e-08, 4.471e-04, 8.343e-01])
    36.0

    # if weights are integers, then asrepeats can be used

    >>> x1r = d1.asrepeats()
    >>> x1r.shape
    (37, 3)
    >>> res = stats.ttest_1samp(x1r, [0, 1, 1])
    >>> res.statistic
    array([ 6.6904,  3.8643, -0.2107])
    >>> res.pvalue
    array([8.393e-08, 4.471e-04, 8.343e-01])

    """

    # defaults for objects that were not created by __init__, for example
    # unpickled from an earlier version or from a subclass without super()
    _data_name = None
    _data_columns = None

    def __init__(self, data, weights=None, ddof=0):

        self.data = array_like(data, "data", dtype=None, allow_complex=False)
        weights = _match_weights(
            weights, data, ["data.index", "weights"], "DescrStatsW"
        )
        if weights is None:
            self.weights = np.ones(self.data.shape[0])
        else:
            self.weights = array_like(weights, "weights")
            # TODO: why squeeze?
            if len(self.weights.shape) > 1 and len(self.weights) > 1:
                self.weights = self.weights.squeeze()
            # NaN is not negative, so that it has to be checked first
            if not np.isfinite(self.weights).all():
                raise ValueError("weights must be finite")
            if np.any(self.weights < 0):
                raise ValueError("weights must be non-negative")
            # empty data keeps its nan results
            if self.weights.size > 0 and not np.any(self.weights > 0):
                raise ValueError("at least one weight must be positive")
        self.ddof = ddof

        # Remember pandas labels, if any, so methods returning pandas objects
        # can use them instead of generic ones; see gh-771. Store the columns
        # as-is so a MultiIndex and the columns' name are preserved.
        self._data_name = None
        self._data_columns = None
        if isinstance(data, pd.DataFrame):
            self._data_columns = data.columns
        elif isinstance(data, pd.Series):
            self._data_name = data.name

    @cache_readonly
    def sum_weights(self):
        """Sum of weights"""
        return self.weights.sum(0)

    @cache_readonly
    def nobs(self):
        """alias for number of observations/cases, equal to sum of weights"""
        return self.sum_weights

    @cache_readonly
    def sum(self):
        """weighted sum of data"""
        return np.dot(self.data.T, self.weights)

    @cache_readonly
    def mean(self):
        """weighted mean of data"""
        return np.divide(self.sum, self.sum_weights)

    @cache_readonly
    def demeaned(self):
        """data with weighted mean subtracted"""
        return self.data - self.mean

    @cache_readonly
    def sumsquares(self):
        """weighted sum of squares of demeaned data"""
        return np.dot((self.demeaned ** 2).T, self.weights)

    # need memoize instead of cache decorator
    @_returns_python_scalars
    def var_ddof(self, ddof=0):
        """
        variance of data given ddof

        Parameters
        ----------
        ddof : int or float, optional
            degrees of freedom correction, independent of attribute ddof

        Returns
        -------
        var : float or ndarray
            variance with denominator ``sum_weights - ddof``
        """
        # Rescale the deviations before squaring, the sum of squares can
        # overflow although the variance is representable. `initial` keeps an
        # empty sample at the historical 0 / 0 -> nan result.
        demeaned = self.demeaned
        scale = np.max(np.abs(demeaned), axis=0, initial=0.0)
        scale = np.where(scale == 0, 1.0, scale)
        sumsquares = np.dot(((demeaned / scale) ** 2).T, self.weights)
        return sumsquares / (self.sum_weights - ddof) * scale * scale

    @_returns_python_scalars
    def std_ddof(self, ddof=0):
        """
        standard deviation of data with given ddof

        Parameters
        ----------
        ddof : int or float, optional
            degrees of freedom correction, independent of attribute ddof

        Returns
        -------
        std : float or ndarray
            standard deviation with denominator ``sum_weights - ddof``
        """
        return np.sqrt(self.var_ddof(ddof=ddof))

    @cache_readonly
    def var(self):
        """variance with default degrees of freedom correction"""
        return self.var_ddof(self.ddof)

    @cache_readonly
    def _var(self):
        """
        variance without degrees of freedom correction

        used for statistical tests with controlled ddof
        """
        return self.var_ddof(0)

    @cache_readonly
    def std(self):
        """standard deviation with default degrees of freedom correction"""
        return np.sqrt(self.var)

    @cache_readonly
    def cov(self):
        """
        weighted covariance of data if data is 2 dimensional

        assumes variables in columns and observations in rows
        uses default ddof
        """
        cov_ = np.dot(self.weights * self.demeaned.T, self.demeaned)
        cov_ /= self.sum_weights - self.ddof
        return cov_

    @cache_readonly
    def corrcoef(self):
        """
        weighted correlation with default ddof

        assumes variables in columns and observations in rows
        """
        return self.cov / self.std / self.std[:, None]

    @cache_readonly
    def std_mean(self):
        """standard deviation of weighted mean"""
        std = self.std
        if self.ddof != 0:
            # ddof correction,   (need copy of std)
            std = std * np.sqrt(
                np.divide(self.sum_weights - self.ddof, self.sum_weights)
            )

        return std / np.sqrt(self.sum_weights - 1)

    def quantile(self, probs, return_pandas=True):
        """
        Compute quantiles for a weighted sample

        Parameters
        ----------
        probs : array_like
            A vector of probability points at which to calculate the
            quantiles.  Each element of `probs` should fall in [0, 1].

            .. deprecated:: 0.16.0

               A value below 0 by rounding error, not less than -1e-10, gives
               a ``FutureWarning`` and will raise a ``ValueError`` in
               statsmodels 0.18.
        return_pandas : bool, optional
            If True, return value is a Pandas DataFrame or Series.
            Otherwise returns a ndarray.

        Returns
        -------
        quantiles : Series, DataFrame, or ndarray
            If `return_pandas` = True, returns one of the following:
              * data are 1d, `return_pandas` = True: a Series indexed by
                the probability points.
              * data are 2d, `return_pandas` = True: a DataFrame with
                the probability points as row index and the variables
                as column index.

            If `return_pandas` = False, returns an ndarray containing the
            same values as the Series/DataFrame.

            If `data` was given as a pandas object, its labels are kept:
            a named Series yields a Series with the same name, and a
            DataFrame yields a DataFrame with the same column labels.
            Otherwise generic labels are used.

            .. versionchanged:: 0.16.0
               The pandas output keeps the labels of the input: a
               DataFrame's columns (including ``MultiIndex`` columns)
               and a Series's ``name``. Previously it always used
               generic ``col1, col2, ...`` columns and an unnamed
               Series.

        Notes
        -----
        To compute the quantiles, first, the weights are summed over
        exact ties yielding distinct data values y_1 < y_2 < ..., and
        corresponding weights w_1, w_2, ....  Let s_j denote the sum
        of the first j weights, and let W denote the sum of all the
        weights.  For a probability point p, if pW falls strictly
        between s_j and s_{j+1} then the estimated quantile is
        y_{j+1}.  If pW = s_j then the estimated quantile is (y_j +
        y_{j+1})/2.  If pW < s_1 then the estimated quantile is y_1.

        .. versionchanged:: 0.16.0
           Integer data at exact cumulative-weight boundaries return
           floating-point midpoints instead of truncating fractional parts.

           Complex ``probs`` with a nonzero imaginary part is deprecated and gives a
           ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
           released.

        References
        ----------
        SAS documentation for weighted quantiles:

        https://support.sas.com/documentation/cdl/en/procstat/63104/HTML/default/viewer.htm#procstat_univariate_sect028.htm
        """
        probs = array_like(probs, "probs", dtype=np.floating, allow_complex=False)

        import pandas as pd

        # the docstring requires [0, 1]; out-of-range values previously
        # silently extrapolated beyond the data range. A probability below 0
        # by rounding error, such as -2e-16, is deprecated
        if np.any(probs < -1e-10) or np.any(probs > 1):
            raise ValueError("probs must be in the range [0, 1]")
        if np.any(probs < 0):
            warnings.warn(
                "probs below 0 by rounding error is deprecated and will raise "
                "a ValueError in statsmodels 0.18. The quantile of 0 is "
                "returned. Clip probs to [0, 1].",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            probs = np.maximum(probs, 0)

        if self.data.ndim == 1:
            rslt = self._quantile(self.data, probs)
            if return_pandas:
                rslt = pd.Series(rslt, index=probs, name=self._data_name)
        else:
            rslt = []
            for vec in self.data.T:
                rslt.append(self._quantile(vec, probs))
            rslt = np.column_stack(rslt)
            if return_pandas:
                if self._data_columns is not None:
                    columns = self._data_columns
                else:
                    columns = [f"col{j + 1:d}" for j in range(rslt.shape[1])]
                rslt = pd.DataFrame(data=rslt, columns=columns, index=probs)

        if return_pandas:
            rslt.index.name = "p"

        return rslt

    def _quantile(self, vec, probs):
        # Helper function to calculate weighted quantiles for one column.
        # Follows definition from SAS documentation.
        # Returns ndarray

        import pandas as pd

        # Aggregate over ties
        df = pd.DataFrame(index=np.arange(len(self.weights)))
        df["weights"] = self.weights
        df["vec"] = vec
        dfg = df.groupby("vec").agg("sum")
        weights = dfg.values[:, 0]
        values = np.asarray(dfg.index)

        cweights = np.cumsum(weights)
        totwt = cweights[-1]
        targets = probs * totwt
        ii = np.searchsorted(cweights, targets)

        rslt = values[ii]

        # Exact hits
        jj = np.flatnonzero(np.abs(targets - cweights[ii]) < 1e-10)
        jj = jj[ii[jj] < len(cweights) - 1]
        if jj.size and values.dtype.kind in "iu":
            # Sum as Python integers before rounding the midpoint to float.
            dtype = np.result_type(values.dtype, np.float64)
            rslt = rslt.astype(dtype)
            sums = values[ii[jj]].astype(object) + values[ii[jj] + 1].astype(object)
            midpoint = sums / 2
        else:
            midpoint = (values[ii[jj]] + values[ii[jj] + 1]) / 2
        rslt[jj] = midpoint

        return rslt

    @_returns_python_scalars
    def tconfint_mean(self, alpha=0.05, alternative="two-sided"):
        """
        two-sided confidence interval for weighted mean of data

        If the data is 2d, then these are separate confidence intervals
        for each column.

        Parameters
        ----------
        alpha : float, optional
            significance level for the confidence interval, coverage is
            ``1-alpha``
        alternative : {"two-sided", "larger", "smaller"}, optional
            This specifies the alternative hypothesis for the test that
            corresponds to the confidence interval.
            The alternative hypothesis, H1, has to be one of the following

              'two-sided': H1: mean not equal to value (default)
              'larger' :   H1: mean larger than value
              'smaller' :  H1: mean smaller than value

        Returns
        -------
        lower, upper : floats or ndarrays
            lower and upper bound of confidence interval

        Notes
        -----
        In a previous version, statsmodels 0.4, alpha was the confidence
        level, e.g., 0.95

        .. versionchanged:: 0.16.0

           The infinite limit of a one-sided interval has the shape of the other
           limit. It was a scalar.

           Complex ``alpha`` with a nonzero imaginary part is deprecated and gives a
           ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
           released.
        """
        alpha = _check_complex(alpha, "alpha")
        dof = self.sum_weights - 1
        ci = _tconfint_generic(
            self.mean, self.std_mean, dof, alpha, alternative
        )
        return ci

    @_returns_python_scalars
    def zconfint_mean(self, alpha=0.05, alternative="two-sided"):
        """
        two-sided confidence interval for weighted mean of data

        Confidence interval is based on normal distribution.
        If the data is 2d, then these are separate confidence intervals
        for each column.

        Parameters
        ----------
        alpha : float, optional
            significance level for the confidence interval, coverage is
            ``1-alpha``
        alternative : {"two-sided", "larger", "smaller"}, optional
            This specifies the alternative hypothesis for the test that
            corresponds to the confidence interval.
            The alternative hypothesis, H1, has to be one of the following

              'two-sided': H1: mean not equal to value (default)
              'larger' :   H1: mean larger than value
              'smaller' :  H1: mean smaller than value

        Returns
        -------
        lower, upper : floats or ndarrays
            lower and upper bound of confidence interval

        Notes
        -----
        In a previous version, statsmodels 0.4, alpha was the confidence
        level, e.g., 0.95

        .. versionchanged:: 0.16.0

           The infinite limit of a one-sided interval has the shape of the other
           limit. It was a scalar.

           Complex ``alpha`` with a nonzero imaginary part is deprecated and gives a
           ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
           released.
        """
        alpha = _check_complex(alpha, "alpha")

        return _zconfint_generic(self.mean, self.std_mean, alpha, alternative)

    @_returns_python_scalars
    def ttest_mean(self, value=0, alternative="two-sided"):
        """
        ttest of Null hypothesis that mean is equal to value

        The alternative hypothesis H1 is defined by the following

        - 'two-sided': H1: mean not equal to value
        - 'larger' :   H1: mean larger than value
        - 'smaller' :  H1: mean smaller than value

        Parameters
        ----------
        value : float or array_like, optional
            the hypothesized value for the mean
        alternative : {"two-sided", "larger", "smaller"}, optional
            The alternative hypothesis, H1, has to be one of the following:

              - 'two-sided': H1: mean not equal to value (default)
              - 'larger' :   H1: mean larger than value
              - 'smaller' :  H1: mean smaller than value

        Returns
        -------
        tstat : float
            test statistic
        pvalue : float
            pvalue of the t-test
        df : int or float
            degrees of freedom of the t-test

        Notes
        -----
        .. versionchanged:: 0.16.0

           Complex ``value`` with a nonzero imaginary part is deprecated and gives a
           ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
           released.
        """
        value = _check_complex(value, "value")
        (value,) = _match_columns(self._data_columns, value, names=["value"])
        alternative = _replace_alternative_alias(alternative)
        tstat = np.divide(np.subtract(self.mean, value), self.std_mean)
        dof = self.sum_weights - 1
        # TODO: use outsourced
        if alternative == "two-sided":
            pvalue = t_sf(np.abs(tstat), dof) * 2
        elif alternative == "larger":
            pvalue = t_sf(tstat, dof)
        elif alternative == "smaller":
            pvalue = t_cdf(tstat, dof)
        else:
            raise ValueError("alternative not recognized")

        return tstat, pvalue, dof

    @_returns_python_scalars
    def ttost_mean(self, low, upp):
        """
        test of (non-)equivalence of one sample

        TOST: two one-sided t tests

        null hypothesis:  m < low or m > upp
        alternative hypothesis:  low < m < upp

        where m is the expected value of the sample (mean of the population).

        If the pvalue is smaller than a threshold, say 0.05, then we reject the
        hypothesis that the expected value of the sample (mean of the
        population) is outside of the interval given by thresholds low and upp.

        Parameters
        ----------
        low, upp : float
            equivalence interval low < mean < upp

        Returns
        -------
        pvalue : float
            pvalue of the non-equivalence test
        t1, pv1, df1 : tuple
            test statistic, pvalue and degrees of freedom for lower threshold
            test
        t2, pv2, df2 : tuple
            test statistic, pvalue and degrees of freedom for upper threshold
            test

        Notes
        -----
        .. versionchanged:: 0.16.0

           Complex ``low`` and ``upp`` with a nonzero imaginary part are deprecated and
           give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels
           0.18 is released.
        """
        low = _check_complex(low, "low")
        upp = _check_complex(upp, "upp")
        low, upp = _match_columns(self._data_columns, low, upp, names=["low", "upp"])
        if np.any(np.asarray(low) >= np.asarray(upp)):
            # bounds may be vectorized per endpoint, so compare elementwise
            raise ValueError(
                f"the equivalence interval must satisfy low < upp, got low={low}, upp={upp}"
            )
        with _inputs_paired():
            t1, pv1, df1 = self.ttest_mean(low, alternative="larger")
            t2, pv2, df2 = self.ttest_mean(upp, alternative="smaller")
        return np.maximum(pv1, pv2), (t1, pv1, df1), (t2, pv2, df2)

    @_returns_python_scalars
    def ztest_mean(self, value=0, alternative="two-sided"):
        """
        z-test of Null hypothesis that mean is equal to value

        The alternative hypothesis H1 is defined by the following
        'two-sided': H1: mean not equal to value
        'larger' :   H1: mean larger than value
        'smaller' :  H1: mean smaller than value

        Parameters
        ----------
        value : float or array_like, optional
            the hypothesized value for the mean
        alternative : {"two-sided", "larger", "smaller"}, optional
            The alternative hypothesis, H1, has to be one of the following

              'two-sided': H1: mean not equal to value (default)
              'larger' :   H1: mean larger than value
              'smaller' :  H1: mean smaller than value

        Returns
        -------
        tstat : float
            test statistic
        pvalue : float
            pvalue of the z-test

        Notes
        -----
        This uses the same degrees of freedom correction as the t-test in the
        calculation of the standard error of the mean, i.e it uses
        `(sum_weights - 1)` instead of `sum_weights` in the denominator.
        See Examples below for the difference.

        .. versionchanged:: 0.16.0

           Complex ``value`` with a nonzero imaginary part is deprecated and gives a
           ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
           released.

        Examples
        --------

        z-test on a proportion, with 20 observations, 15 of those are our event

        >>> import numpy as np
        >>> import statsmodels.api as sm
        >>> x1 = [0, 1]
        >>> w1 = [5, 15]
        >>> d1 = sm.stats.DescrStatsW(x1, w1)
        >>> d1.ztest_mean(0.5)
        (2.516611, 0.011849)

        This differs from the proportions_ztest because of the degrees of
        freedom correction:
        >>> sm.stats.proportions_ztest(15, 20.0, value=0.5)
        (2.581989, 0.009823)

        We can replicate the results from ``proportions_ztest`` if we increase
        the weights to have artificially one more observation:

        >>> sm.stats.DescrStatsW(x1, np.array(w1)*21./20).ztest_mean(0.5)
        (2.581989, 0.009823)
        """
        value = _check_complex(value, "value")
        (value,) = _match_columns(self._data_columns, value, names=["value"])
        alternative = _replace_alternative_alias(alternative)
        tstat = np.divide(np.subtract(self.mean, value), self.std_mean)
        # TODO: use outsourced
        if alternative == "two-sided":
            pvalue = norm_sf(np.abs(tstat)) * 2
        elif alternative == "larger":
            pvalue = norm_sf(tstat)
        elif alternative == "smaller":
            pvalue = norm_cdf(tstat)
        else:
            raise ValueError("alternative not recognized")

        return tstat, pvalue

    @_returns_python_scalars
    def ztost_mean(self, low, upp):
        """
        test of (non-)equivalence of one sample, based on z-test

        TOST: two one-sided z-tests

        null hypothesis:  m < low or m > upp
        alternative hypothesis:  low < m < upp

        where m is the expected value of the sample (mean of the population).

        If the pvalue is smaller than a threshold, say 0.05, then we reject the
        hypothesis that the expected value of the sample (mean of the
        population) is outside of the interval given by thresholds low and upp.

        Parameters
        ----------
        low, upp : float
            equivalence interval low < mean < upp

        Returns
        -------
        pvalue : float
            pvalue of the non-equivalence test
        t1, pv1 : tuple
            test statistic and p-value for lower threshold test
        t2, pv2 : tuple
            test statistic and p-value for upper threshold test

        Notes
        -----
        .. versionchanged:: 0.16.0

           Complex ``low`` and ``upp`` with a nonzero imaginary part are deprecated and
           give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels
           0.18 is released.
        """
        low = _check_complex(low, "low")
        upp = _check_complex(upp, "upp")
        low, upp = _match_columns(self._data_columns, low, upp, names=["low", "upp"])
        if np.any(np.asarray(low) >= np.asarray(upp)):
            # bounds may be vectorized per endpoint, so compare elementwise
            raise ValueError(
                f"the equivalence interval must satisfy low < upp, got low={low}, upp={upp}"
            )
        with _inputs_paired():
            t1, pv1 = self.ztest_mean(low, alternative="larger")
            t2, pv2 = self.ztest_mean(upp, alternative="smaller")
        return np.maximum(pv1, pv2), (t1, pv1), (t2, pv2)

    def get_compare(self, other, weights=None):
        """
        return an instance of CompareMeans with self and other

        Parameters
        ----------
        other : array_like or instance of DescrStatsW
            If array_like then this creates an instance of DescrStatsW with
            the given weights.
        weights : array_like, optional
            weights are only used if other is not an instance of DescrStatsW

        Returns
        -------
        cm : instance of CompareMeans
            the instance has self attached as d1 and other as d2.

        See Also
        --------
        CompareMeans

        """
        if not isinstance(other, self.__class__):
            weights = _match_weights(
                weights, other, ["other.index", "weights"], "DescrStatsW.get_compare"
            )
            d2 = DescrStatsW(other, weights)
        else:
            d2 = other
        return CompareMeans(self, d2)

    def asrepeats(self):
        """
        get array that has repeats given by floor(weights)

        observations with weight=0 are dropped
        """
        w_int = np.floor(self.weights).astype(int)
        return np.repeat(self.data, w_int, axis=0)


def _tstat_generic(value1, value2, std_diff, dof, alternative, diff=0):
    """
    generic ttest based on summary statistic

    The test statistic is :
        tstat = (value1 - value2 - diff) / std_diff

    and is assumed to be t-distributed with ``dof`` degrees of freedom.

    Parameters
    ----------
    value1 : float or ndarray
        Value, for example mean, of the first sample.
    value2 : float or ndarray
        Value, for example mean, of the second sample.
    std_diff : float or ndarray
        Standard error of the difference value1 - value2
    dof : int or float
        Degrees of freedom
    alternative : {"two-sided", "larger", "smaller"}
        The alternative hypothesis, H1, has to be one of the following

           * 'two-sided' : H1: ``value1 - value2 - diff`` not equal to 0.
           * 'larger' :   H1: ``value1 - value2 - diff > 0``
           * 'smaller' :  H1: ``value1 - value2 - diff < 0``

    diff : float, optional
        value of difference ``value1 - value2`` under the null hypothesis

    Returns
    -------
    tstat : float or ndarray
        Test statistic.
    pvalue : float or ndarray
        P-value of the hypothesis test assuming that the test statistic is
        t-distributed with ``df`` degrees of freedom.
    """

    alternative = string_like(
        alternative,
        "alternative",
        options=("two-sided", "larger", "smaller"),
        lower=False,
        deprecated=_ALTERNATIVE_ALIASES,
        removed_after="0.17",
    )
    m = _match_elementwise(
        value1,
        value2,
        std_diff,
        diff,
        names=["value1", "value2", "std_diff", "diff"],
        func="_tstat_generic",
        always=True,
    )
    value1, value2, std_diff, diff = m.arrays
    tstat = np.divide(np.subtract(value1 - value2, diff), std_diff)
    if alternative == "two-sided":
        pvalue = t_sf(np.abs(tstat), dof) * 2
    elif alternative == "larger":
        pvalue = t_sf(tstat, dof)
    else:  # alternative == "smaller"
        pvalue = t_cdf(tstat, dof)
    return tstat, pvalue


def _tconfint_generic(mean, std_mean, dof, alpha, alternative):
    """
    generic t-confint based on summary statistic

    Parameters
    ----------
    mean : float or ndarray
        Point estimate, for example the mean or the difference of means
        of two samples.
    std_mean : float or ndarray
        Standard error of `mean`.
    dof : int or float
        Degrees of freedom
    alpha : float or array_like
        Significance level for the confidence interval, coverage is
        ``1-alpha``.
    alternative : {"two-sided", "larger", "smaller"}
        The alternative hypothesis, H1, has to be one of the following

           * 'two-sided' : H1: ``mean`` not equal to the null value.
           * 'larger' :   H1: ``mean`` larger than the null value.
           * 'smaller' :  H1: ``mean`` smaller than the null value.

    Returns
    -------
    lower : float or ndarray
        Lower confidence limit. This is -inf for the one-sided alternative
        "smaller".
    upper : float or ndarray
        Upper confidence limit. This is inf for the one-sided alternative
        "larger".
    """

    alternative = string_like(
        alternative,
        "alternative",
        options=("two-sided", "larger", "smaller"),
        lower=False,
        deprecated=_ALTERNATIVE_ALIASES,
        removed_after="0.17",
    )
    if not np.all(np.greater(alpha, 0) & np.less(alpha, 1)):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    m = _match_elementwise(
        mean,
        std_mean,
        names=["mean", "std_mean"],
        func="_tconfint_generic",
        always=True,
    )
    mean, std_mean = m.arrays

    if alternative == "two-sided":
        tcrit = t_ppf(1 - alpha / 2.0, dof)
        lower = mean - tcrit * std_mean
        upper = mean + tcrit * std_mean
    elif alternative == "larger":
        tcrit = t_ppf(alpha, dof)
        lower = mean + tcrit * std_mean
        upper = np.full_like(lower, np.inf)[()]
    else:  # alternative == "smaller"
        tcrit = t_ppf(1 - alpha, dof)
        upper = mean + tcrit * std_mean
        lower = np.full_like(upper, -np.inf)[()]

    return lower, upper


def _zstat_generic(value1, value2, std_diff, alternative, diff=0):
    """
    generic (normal) z-test based on summary statistic

    The test statistic is :
        tstat = (value1 - value2 - diff) / std_diff

    and is assumed to be normally distributed.

    Parameters
    ----------
    value1 : float or ndarray
        Value, for example mean, of the first sample.
    value2 : float or ndarray
        Value, for example mean, of the second sample.
    std_diff : float or ndarray
        Standard error of the difference value1 - value2
    alternative : {"two-sided", "larger", "smaller"}
        The alternative hypothesis, H1, has to be one of the following

           * 'two-sided' : H1: ``value1 - value2 - diff`` not equal to 0.
           * 'larger' :   H1: ``value1 - value2 - diff > 0``
           * 'smaller' :  H1: ``value1 - value2 - diff < 0``

    diff : float, optional
        value of difference ``value1 - value2`` under the null hypothesis

    Returns
    -------
    tstat : float or ndarray
        Test statistic.
    pvalue : float or ndarray
        P-value of the hypothesis test assuming that the test statistic is
        t-distributed with ``df`` degrees of freedom.
    """

    alternative = string_like(
        alternative,
        "alternative",
        options=("two-sided", "larger", "smaller"),
        lower=False,
        deprecated=_ALTERNATIVE_ALIASES,
        removed_after="0.17",
    )
    m = _match_elementwise(
        value1,
        value2,
        std_diff,
        diff,
        names=["value1", "value2", "std_diff", "diff"],
        func="_zstat_generic",
        always=True,
    )
    value1, value2, std_diff, diff = m.arrays
    zstat = np.divide(np.subtract(value1 - value2, diff), std_diff)
    if alternative == "two-sided":
        pvalue = norm_sf(np.abs(zstat)) * 2
    elif alternative == "larger":
        pvalue = norm_sf(zstat)
    else:  # alternative == "smaller"
        pvalue = norm_cdf(zstat)
    return zstat, pvalue


def _zstat_generic2(value, std, alternative):
    """
    generic (normal) z-test based on summary statistic

    The test statistic is :
        zstat = value / std

    and is assumed to be normally distributed with standard deviation ``std``.

    Parameters
    ----------
    value : float or ndarray
        Value of a sample statistic, for example mean.
    std : float or ndarray
        Standard error of the sample statistic value.
    alternative : {"two-sided", "larger", "smaller"}
        The alternative hypothesis, H1, has to be one of the following

           * 'two-sided' : H1: ``value`` not equal to 0.
           * 'larger' :   H1: ``value > 0``
           * 'smaller' :  H1: ``value < 0``

    Returns
    -------
    zstat : float or ndarray
        Test statistic.
    pvalue : float or ndarray
        P-value of the hypothesis test assuming that the test statistic is
        normally distributed.
    """

    alternative = string_like(
        alternative,
        "alternative",
        options=("two-sided", "larger", "smaller"),
        lower=False,
        deprecated=_ALTERNATIVE_ALIASES,
        removed_after="0.17",
    )
    m = _match_elementwise(
        value, std, names=["value", "std"], func="_zstat_generic2", always=True
    )
    value, std = m.arrays
    zstat = value / std
    if alternative == "two-sided":
        pvalue = norm_sf(np.abs(zstat)) * 2
    elif alternative == "larger":
        pvalue = norm_sf(zstat)
    else:  # alternative == "smaller"
        pvalue = norm_cdf(zstat)
    return zstat, pvalue


def _zconfint_generic(mean, std_mean, alpha, alternative):
    """
    generic normal-confint based on summary statistic

    Parameters
    ----------
    mean : float or ndarray
        Point estimate, for example the mean or the difference of means
        of two samples.
    std_mean : float or ndarray
        Standard error of `mean`.
    alpha : float
        Significance level for the confidence interval, coverage is
        ``1-alpha``
    alternative : {"two-sided", "larger", "smaller"}
        The alternative hypothesis, H1, has to be one of the following

           * 'two-sided' : H1: ``mean`` not equal to the null value.
           * 'larger' :   H1: ``mean`` larger than the null value.
           * 'smaller' :  H1: ``mean`` smaller than the null value.

    Returns
    -------
    lower : float or ndarray
        Lower confidence limit. This is -inf for the one-sided alternative
        "smaller".
    upper : float or ndarray
        Upper confidence limit. This is inf for the one-sided alternative
        "larger".
    """

    alternative = string_like(
        alternative,
        "alternative",
        options=("two-sided", "larger", "smaller"),
        lower=False,
        deprecated=_ALTERNATIVE_ALIASES,
        removed_after="0.17",
    )
    if not np.all(np.greater(alpha, 0) & np.less(alpha, 1)):
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    m = _match_elementwise(
        mean,
        std_mean,
        names=["mean", "std_mean"],
        func="_zconfint_generic",
        always=True,
    )
    mean, std_mean = m.arrays

    if alternative == "two-sided":
        zcrit = norm_ppf(1 - alpha / 2.0)
        lower = mean - zcrit * std_mean
        upper = mean + zcrit * std_mean
    elif alternative == "larger":
        zcrit = norm_ppf(alpha)
        lower = mean + zcrit * std_mean
        upper = np.full_like(lower, np.inf)[()]
    else:  # alternative == "smaller"
        zcrit = norm_ppf(1 - alpha)
        upper = mean + zcrit * std_mean
        lower = np.full_like(upper, -np.inf)[()]

    return lower, upper


class CompareMeans:
    """
    class for two sample comparison

    The tests and the confidence interval work for multi-endpoint comparison:
    If d1 and d2 have the same number of rows, then each column of the data
    in d1 is compared with the corresponding column in d2.

    Parameters
    ----------
    d1, d2 : instances of DescrStatsW

    Notes
    -----
    The result for the statistical tests and the confidence interval are
    independent of the user specified ddof.

    .. deprecated:: 0.16.0

       Hypothesized values given to the tests as a Series are paired with the
       columns of `d1` by position, with a ``LabelMatchingWarning`` where
       matching them by label would change the result. After statsmodels 0.18 is
       released, they are matched by label, as now with the option
       ``future.match_labels`` (see :ref:`labelled_inputs`). The columns of `d1`
       and `d2` are compared by position, whatever their labels.

    """

    def __init__(self, d1, d2):
        """assume d1, d2 hold the relevant attributes"""
        self.d1 = d1
        self.d2 = d2
        # assume nobs is available

    @property
    def _columns(self):
        """The labels of the compared columns, those of d1 if it has labels"""
        columns = getattr(self.d1, "_data_columns", None)
        return getattr(self.d2, "_data_columns", None) if columns is None else columns

    #        if not hasattr(self.d1, 'nobs'):
    #            d1.nobs1 = d1.sum_weights.astype(float)  # float just to make sure
    #        self.nobs2 = d2.sum_weights.astype(float)

    @classmethod
    def from_data(
        cls, data1, data2, weights1=None, weights2=None, ddof1=0, ddof2=0
    ):
        """
        construct a CompareMeans object from data

        Parameters
        ----------
        data1, data2 : array_like, 1-D or 2-D
            compared datasets
        weights1, weights2 : array_like, optional
            weights for each observation of data1 and data2 respectively,
            with same length as zero axis of corresponding dataset.
        ddof1, ddof2 : int or float, optional
            default ddof1=0, ddof2=0, degrees of freedom for data1,
            data2 respectively.

        Returns
        -------
        CompareMeans
            A CompareMeans instance.
        """
        func = "CompareMeans.from_data"
        weights1 = _match_weights(weights1, data1, ["data1.index", "weights1"], func)
        weights2 = _match_weights(weights2, data2, ["data2.index", "weights2"], func)
        return cls(
            DescrStatsW(data1, weights=weights1, ddof=ddof1),
            DescrStatsW(data2, weights=weights2, ddof=ddof2),
        )

    def _get_names(self, k):
        """
        Names of the k compared means, from the pandas labels of the data

        The columns are compared by position. If the names of the two samples
        differ, then both are shown. Without names for both samples, the
        comparisons are numbered.
        """
        names = []
        for d in (self.d1, self.d2):
            # do not use the default labels of a DataFrame, 0, 1, ...
            if d._data_columns is not None and not isinstance(
                d._data_columns, pd.RangeIndex
            ):
                names.append([str(name) for name in d._data_columns])
            elif d._data_name is not None:
                names.append([str(d._data_name)])

        if len(names) == 2:
            # one column is compared with each column of the other sample
            k_names = max(len(names[0]), len(names[1]))
            names1, names2 = (nam * k_names if len(nam) == 1 else nam for nam in names)
            if len(names1) == len(names2) == k:
                return [
                    name1 if name1 == name2 else f"{name1} - {name2}"
                    for name1, name2 in zip(names1, names2, strict=True)
                ]
        return [f"subset #{ii + 1:d}" for ii in range(k)]

    def summary(self, use_t=True, alpha=0.05, usevar="pooled", value=0, xname=None):
        """
        summarize the results of the hypothesis test

        Parameters
        ----------
        use_t : bool, optional
            if use_t is True, then t test results are returned
            if use_t is False, then z test results are returned
        alpha : float, optional
            significance level for the confidence interval, coverage is
            ``1-alpha``
        usevar : {"pooled", "unequal"}, optional
            If ``pooled``, then the standard deviation of the samples is
            assumed to be the same. If ``unequal``, then the variance of
            Welch ttest will be used, and the degrees of freedom are those
            of Satterthwaite if ``use_t`` is True.
        value : float or array_like, optional
            difference between the means under the Null hypothesis. A scalar,
            or one value for each column of the data.
        xname : sequence of str, optional
            Names of the compared means, one for each row of the table. The
            default uses the column names of DataFrames and the names of
            Series. If the two samples have different names, then both are
            shown, for example "x1 - x2". If a sample has no names, then the
            rows are numbered, "subset #1", "subset #2", ...

            .. versionadded:: 0.16.0

        Returns
        -------
        smry : SimpleTable
            Summary table of the hypothesis test results.

        Raises
        ------
        TypeError
            If ``xname`` is not a sequence of str.
        ValueError
            If ``xname`` does not have one name for each row, or if ``value``
            has neither one entry nor one entry for each column.

        Notes
        -----
        The reported coefficient and confidence interval use the restriction
        ``mean1 - mean2 - value``, which is zero under the null hypothesis.

        .. versionchanged:: 0.16.0

           The confidence interval is that of ``mean1 - mean2 - value``, as
           the coefficient. It was the interval of ``mean1 - mean2``.

        .. versionchanged:: 0.16.0

           The rows have the names of pandas data. Before, they were always
           numbered.

        .. versionchanged:: 0.16.0

           Complex ``alpha`` and ``value`` with a nonzero imaginary part are deprecated
           and give a ``FutureWarning``. They will raise a ``TypeError`` after
           statsmodels 0.18 is released.
        """
        value = _check_complex(value, "value")
        (value,) = _match_columns(self._columns, value, names=["value"])
        value = array_like(value, "value", dtype=None, maxdim=1)

        d1 = self.d1
        d2 = self.d2
        k_vars = np.size(d1.mean)
        if value.shape[0] not in (1, k_vars):
            raise ValueError(
                "value must be a scalar or have one entry for each of the "
                f"{k_vars} columns of the data, but has {value.shape[0]} entries"
            )

        if use_t:
            tstat, pvalue, _ = self.ttest_ind(usevar=usevar, value=value)
            lower, upper = self.tconfint_diff(alpha=alpha, usevar=usevar)
        else:
            tstat, pvalue = self.ztest_ind(usevar=usevar, value=value)
            lower, upper = self.zconfint_diff(alpha=alpha, usevar=usevar)

        if usevar == "pooled":
            std_err = self.std_meandiff_pooledvar
        else:
            std_err = self.std_meandiff_separatevar

        std_err = np.atleast_1d(std_err)
        tstat = np.atleast_1d(tstat)
        pvalue = np.atleast_1d(pvalue)
        lower = np.atleast_1d(lower)
        upper = np.atleast_1d(upper)
        conf_int = np.column_stack((lower - value, upper - value))
        params = np.atleast_1d(d1.mean - d2.mean - value)

        title = "Test for equality of means"
        k_rows = tstat.shape[0]
        if xname is None:
            xname = self._get_names(k_rows)
        else:
            # a str, dict or set is iterable, but not a sequence of names
            if (
                not np.iterable(xname)
                or not hasattr(xname, "__len__")
                or isinstance(xname, (str, dict, set))
                or not all(isinstance(name, str) for name in xname)
            ):
                raise TypeError("xname must be a sequence of str")
            if len(xname) != k_rows:
                raise ValueError(
                    f"xname must have one name for each row, {k_rows}, but has "
                    f"{len(xname)}"
                )

        from statsmodels.iolib.summary import summary_params

        return summary_params(
            (None, params, std_err, tstat, pvalue, conf_int),
            alpha=alpha,
            use_t=use_t,
            xname=xname,
            title=title,
        )

    @cache_readonly
    def std_meandiff_separatevar(self):
        # this uses ``_var`` to use ddof=0 for formula
        d1 = self.d1
        d2 = self.d2
        sem1 = np.divide(d1._var, d1.nobs - 1)
        sem2 = np.divide(d2._var, d2.nobs - 1)
        # normalize by the larger contribution so their sum cannot overflow
        # although each variance is finite; a non positive or non finite
        # scale falls back to the plain sum
        scale = np.maximum(sem1, sem2)
        scale = np.where((scale > 0) & np.isfinite(scale), scale, 1.0)
        a = sem1 / scale
        b = sem2 / scale
        return np.sqrt(scale) * np.sqrt(a + b)

    @cache_readonly
    def std_meandiff_pooledvar(self):
        """standard deviation of the mean difference assuming pooled variance"""
        # this uses ``_var`` to use ddof=0 for formula

        d1 = self.d1
        d2 = self.d2
        # could make var_pooled into attribute
        # NumPy floats give inf or nan if a divisor below is zero
        nobs1, nobs2 = np.float64(d1.nobs), np.float64(d2.nobs)
        df_pooled = nobs1 + nobs2 - 2
        # weight the variances instead of the sums of squares, the latter
        # could overflow although the pooled variance is representable
        var1 = (nobs1 / df_pooled) * d1._var
        var2 = (nobs2 / df_pooled) * d2._var
        # normalize by the larger contribution so their sum cannot overflow
        # although each term is finite; a non positive or non finite scale
        # falls back to the plain sum
        scale = np.maximum(var1, var2)
        scale = np.where((scale > 0) & np.isfinite(scale), scale, 1.0)
        a = var1 / scale
        b = var2 / scale
        return np.sqrt(scale) * np.sqrt((a + b) * (1.0 / nobs1 + 1.0 / nobs2))

    @_returns_python_scalars
    def dof_satt(self):
        """degrees of freedom of Satterthwaite for unequal variance"""
        d1 = self.d1
        d2 = self.d2
        # this follows blindly the SPSS manual
        # except I use  ``_var`` which has ddof=0
        sem1 = np.divide(d1._var, d1.nobs - 1)
        sem2 = np.divide(d2._var, d2.nobs - 1)
        # normalize by the larger contribution so their sum cannot overflow
        # although each variance is finite; the ratios below are unchanged
        # by the rescaling
        scale = np.maximum(sem1, sem2)
        scale = np.where((scale > 0) & np.isfinite(scale), scale, 1.0)
        sem1 = sem1 / scale
        sem2 = sem2 / scale
        semsum = sem1 + sem2
        z1 = (sem1 / semsum) ** 2 / (d1.nobs - 1)
        z2 = (sem2 / semsum) ** 2 / (d2.nobs - 1)
        dof = 1.0 / (z1 + z2)
        return dof

    @_returns_python_scalars
    def ttest_ind(self, alternative="two-sided", usevar="pooled", value=0):
        """
        ttest for the null hypothesis of identical means

        this should also be the same as onewaygls, except for ddof differences

        Parameters
        ----------
        alternative : {"two-sided", "larger", "smaller"}, optional
            The alternative hypothesis, H1, has to be one of the following
            'two-sided': H1: difference in means not equal to value (default)
            'larger' :   H1: difference in means larger than value
            'smaller' :  H1: difference in means smaller than value

        usevar : {"pooled", "unequal"}, optional
            If ``pooled``, then the standard deviation of the samples is assumed to be
            the same. If ``unequal``, then Welch ttest with Satterthwait degrees
            of freedom is used
        value : float, optional
            difference between the means under the Null hypothesis.


        Returns
        -------
        tstat : float
            test statistic
        pvalue : float
            pvalue of the t-test
        df : int or float
            degrees of freedom used in the t-test

        Notes
        -----
        The result is independent of the user specified ddof.

        .. versionchanged:: 0.16.0

           Complex ``value`` with a nonzero imaginary part is deprecated and gives a
           ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
           released.
        """
        value = _check_complex(value, "value")
        (value,) = _match_columns(self._columns, value, names=["value"])
        d1 = self.d1
        d2 = self.d2

        usevar = string_like(
            usevar, "usevar", options=("pooled", "unequal"), lower=False
        )
        if usevar == "pooled":
            stdm = self.std_meandiff_pooledvar
            dof = d1.nobs - 1 + d2.nobs - 1
        else:  # usevar == "unequal"
            stdm = self.std_meandiff_separatevar
            dof = self.dof_satt()

        tstat, pval = _tstat_generic(
            d1.mean, d2.mean, stdm, dof, alternative, diff=value
        )

        return tstat, pval, dof

    @_returns_python_scalars
    def ztest_ind(self, alternative="two-sided", usevar="pooled", value=0):
        """
        z-test for the null hypothesis of identical means

        Parameters
        ----------
        alternative : {"two-sided", "larger", "smaller"}, optional
            The alternative hypothesis, H1, has to be one of the following
            'two-sided': H1: difference in means not equal to value (default)
            'larger' :   H1: difference in means larger than value
            'smaller' :  H1: difference in means smaller than value

        usevar : {"pooled", "unequal"}, optional
            If ``pooled``, then the standard deviation of the samples is assumed to be
            the same. If ``unequal``, then the standard deviations of the samples may
            be different.
        value : float, optional
            difference between the means under the Null hypothesis.

        Returns
        -------
        tstat : float
            test statistic
        pvalue : float
            pvalue of the z-test

        Notes
        -----
        .. versionchanged:: 0.16.0

           Complex ``value`` with a nonzero imaginary part is deprecated and gives a
           ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
           released.
        """
        value = _check_complex(value, "value")
        (value,) = _match_columns(self._columns, value, names=["value"])
        d1 = self.d1
        d2 = self.d2

        usevar = string_like(
            usevar, "usevar", options=("pooled", "unequal"), lower=False
        )
        if usevar == "pooled":
            stdm = self.std_meandiff_pooledvar
        else:  # usevar == "unequal"
            stdm = self.std_meandiff_separatevar

        tstat, pval = _zstat_generic(
            d1.mean, d2.mean, stdm, alternative, diff=value
        )

        return tstat, pval

    @_returns_python_scalars
    def tconfint_diff(
        self, alpha=0.05, alternative="two-sided", usevar="pooled"
    ):
        """
        confidence interval for the difference in means

        Parameters
        ----------
        alpha : float, optional
            significance level for the confidence interval, coverage is
            ``1-alpha``
        alternative : {"two-sided", "larger", "smaller"}, optional
            This specifies the alternative hypothesis for the test that
            corresponds to the confidence interval.
            The alternative hypothesis, H1, has to be one of the following :

            'two-sided': H1: difference in means not equal to value (default)
            'larger' :   H1: difference in means larger than value
            'smaller' :  H1: difference in means smaller than value

        usevar : {"pooled", "unequal"}, optional
            If ``pooled``, then the standard deviation of the samples is assumed to be
            the same. If ``unequal``, then Welch ttest with Satterthwait degrees
            of freedom is used

        Returns
        -------
        lower, upper : floats
            lower and upper limits of the confidence interval

        Notes
        -----
        The result is independent of the user specified ddof.

        .. versionchanged:: 0.16.0

           The infinite limit of a one-sided interval has the shape of the other
           limit. It was a scalar.

           Complex ``alpha`` with a nonzero imaginary part is deprecated and gives a
           ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
           released.
        """
        alpha = _check_complex(alpha, "alpha")
        d1 = self.d1
        d2 = self.d2
        diff = d1.mean - d2.mean
        usevar = string_like(
            usevar, "usevar", options=("pooled", "unequal"), lower=False
        )
        if usevar == "pooled":
            std_diff = self.std_meandiff_pooledvar
            dof = d1.nobs - 1 + d2.nobs - 1
        else:  # usevar == "unequal"
            std_diff = self.std_meandiff_separatevar
            dof = self.dof_satt()

        res = _tconfint_generic(
            diff, std_diff, dof, alpha=alpha, alternative=alternative
        )
        return res

    @_returns_python_scalars
    def zconfint_diff(
        self, alpha=0.05, alternative="two-sided", usevar="pooled"
    ):
        """
        confidence interval for the difference in means

        Parameters
        ----------
        alpha : float, optional
            significance level for the confidence interval, coverage is
            ``1-alpha``
        alternative : {"two-sided", "larger", "smaller"}, optional
            This specifies the alternative hypothesis for the test that
            corresponds to the confidence interval.
            The alternative hypothesis, H1, has to be one of the following :

            'two-sided': H1: difference in means not equal to value (default)
            'larger' :   H1: difference in means larger than value
            'smaller' :  H1: difference in means smaller than value

        usevar : {"pooled", "unequal"}, optional
            If ``pooled``, then the standard deviation of the samples is assumed to be
            the same. If ``unequal``, then Welch ttest with Satterthwait degrees
            of freedom is used

        Returns
        -------
        lower, upper : floats
            lower and upper limits of the confidence interval

        Notes
        -----
        The result is independent of the user specified ddof.

        .. versionchanged:: 0.16.0

           The infinite limit of a one-sided interval has the shape of the other
           limit. It was a scalar.

           Complex ``alpha`` with a nonzero imaginary part is deprecated and gives a
           ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
           released.
        """
        alpha = _check_complex(alpha, "alpha")
        d1 = self.d1
        d2 = self.d2
        diff = d1.mean - d2.mean
        usevar = string_like(
            usevar, "usevar", options=("pooled", "unequal"), lower=False
        )
        if usevar == "pooled":
            std_diff = self.std_meandiff_pooledvar
        else:  # usevar == "unequal"
            std_diff = self.std_meandiff_separatevar

        res = _zconfint_generic(
            diff, std_diff, alpha=alpha, alternative=alternative
        )
        return res

    @_returns_python_scalars
    def ttost_ind(self, low, upp, usevar="pooled"):
        """
        test of equivalence for two independent samples, base on t-test

        Parameters
        ----------
        low, upp : float
            equivalence interval low < m1 - m2 < upp
        usevar : {"pooled", "unequal"}, optional
            If ``pooled``, then the standard deviation of the samples is assumed to be
            the same. If ``unequal``, then Welch ttest with Satterthwait degrees
            of freedom is used

        Returns
        -------
        pvalue : float
            pvalue of the non-equivalence test
        t1, pv1 : tuple of floats
            test statistic and pvalue for lower threshold test
        t2, pv2 : tuple of floats
            test statistic and pvalue for upper threshold test

        Notes
        -----
        .. versionchanged:: 0.16.0

           Complex ``low`` and ``upp`` with a nonzero imaginary part are deprecated and
           give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels
           0.18 is released.
        """
        low = _check_complex(low, "low")
        upp = _check_complex(upp, "upp")
        low, upp = _match_columns(self._columns, low, upp, names=["low", "upp"])
        if np.any(np.asarray(low) >= np.asarray(upp)):
            # bounds may be vectorized per endpoint, so compare elementwise
            raise ValueError(
                f"the equivalence interval must satisfy low < upp, got low={low}, upp={upp}"
            )
        with _inputs_paired():
            tt1 = self.ttest_ind(alternative="larger", usevar=usevar, value=low)
            tt2 = self.ttest_ind(alternative="smaller", usevar=usevar, value=upp)
        # TODO: remove tuple return, use same as for function tost_ind
        return np.maximum(tt1[1], tt2[1]), (tt1, tt2)

    @_returns_python_scalars
    def ztost_ind(self, low, upp, usevar="pooled"):
        """
        test of equivalence for two independent samples, based on z-test

        Parameters
        ----------
        low, upp : float
            equivalence interval low < m1 - m2 < upp
        usevar : {"pooled", "unequal"}, optional
            If ``pooled``, then the standard deviation of the samples is assumed to be
            the same. If ``unequal``, then Welch ttest with Satterthwait degrees
            of freedom is used

        Returns
        -------
        pvalue : float
            pvalue of the non-equivalence test
        t1, pv1 : tuple of floats
            test statistic and pvalue for lower threshold test
        t2, pv2 : tuple of floats
            test statistic and pvalue for upper threshold test

        Notes
        -----
        .. versionchanged:: 0.16.0

           Complex ``low`` and ``upp`` with a nonzero imaginary part are deprecated and
           give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels
           0.18 is released.
        """
        low = _check_complex(low, "low")
        upp = _check_complex(upp, "upp")
        low, upp = _match_columns(self._columns, low, upp, names=["low", "upp"])
        if np.any(np.asarray(low) >= np.asarray(upp)):
            # bounds may be vectorized per endpoint, so compare elementwise
            raise ValueError(
                f"the equivalence interval must satisfy low < upp, got low={low}, upp={upp}"
            )
        with _inputs_paired():
            tt1 = self.ztest_ind(alternative="larger", usevar=usevar, value=low)
            tt2 = self.ztest_ind(alternative="smaller", usevar=usevar, value=upp)
        return np.maximum(tt1[1], tt2[1]), tt1, tt2

    # tost.__doc__ = tost_ind.__doc__


# does not work for 2d, does not take weights into account
#    def test_equal_var(self):
#        """Levene test for independence
#
#        """
#        d1 = self.d1
#        d2 = self.d2
#        # rewrite this, for now just use scipy.stats
#        return stats.levene(d1.data, d2.data)


@_returns_python_scalars
def ttest_ind(
    x1,
    x2,
    alternative="two-sided",
    usevar="pooled",
    weights=(None, None),
    value=0,
):
    """
    ttest independent sample

    Convenience function that uses the classes and throws away the intermediate
    results,
    compared to scipy stats: drops axis option, adds alternative, usevar, and
    weights option.

    Parameters
    ----------
    x1 : array_like, 1-D or 2-D
        first of the two independent samples, see notes for 2-D case
    x2 : array_like, 1-D or 2-D
        second of the two independent samples, see notes for 2-D case
    alternative : {"two-sided", "larger", "smaller"}, optional
        The alternative hypothesis, H1, has to be one of the following

           * 'two-sided' (default): H1: difference in means not equal to value
           * 'larger' :   H1: difference in means larger than value
           * 'smaller' :  H1: difference in means smaller than value

    usevar : {"pooled", "unequal"}, optional
        If ``pooled``, then the standard deviation of the samples is assumed to be
        the same. If ``unequal``, then Welch ttest with Satterthwait degrees
        of freedom is used
    weights : tuple of array_like, optional
        Case weights for the two samples. For details on weights see
        ``DescrStatsW``. None, the same as the default ``(None, None)``,
        uses unit weights for both samples.

        .. versionchanged:: 0.16.0

           None is accepted.
    value : float, optional
        difference between the means under the Null hypothesis.

    Returns
    -------
    tstat : float
        test statistic
    pvalue : float
        pvalue of the t-test
    df : int or float
        degrees of freedom used in the t-test

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``value`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """
    if weights is None:
        weights = (None, None)
    weights = (
        _match_weights(weights[0], x1, ["x1.index", "weights[0]"], "ttest_ind"),
        _match_weights(weights[1], x2, ["x2.index", "weights[1]"], "ttest_ind"),
    )
    cm = CompareMeans(
        DescrStatsW(x1, weights=weights[0], ddof=0),
        DescrStatsW(x2, weights=weights[1], ddof=0),
    )
    tstat, pval, dof = cm.ttest_ind(
        alternative=alternative, usevar=usevar, value=value
    )

    return tstat, pval, dof


@_returns_python_scalars
def ttost_ind(
    x1, x2, low, upp, usevar="pooled", weights=(None, None), transform=None
):
    """
    test of (non-)equivalence for two independent samples

    TOST: two one-sided t tests

    null hypothesis:  m1 - m2 < low or m1 - m2 > upp
    alternative hypothesis:  low < m1 - m2 < upp

    where m1, m2 are the means, expected values of the two samples.

    If the pvalue is smaller than a threshold, say 0.05, then we reject the
    hypothesis that the difference between the two samples is larger than
    the thresholds given by low and upp.

    .. versionchanged:: 0.16.0

       NumPy integer and boolean data are converted to double. With ``transform=np.log``
       the logarithm of int8 and uint8 data was half precision.

       Complex ``low`` and ``upp`` with a nonzero imaginary part are deprecated and give
       a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    Parameters
    ----------
    x1 : array_like, 1-D or 2-D
        first of the two independent samples, see notes for 2-D case
    x2 : array_like, 1-D or 2-D
        second of the two independent samples, see notes for 2-D case
    low, upp : float
        equivalence interval low < m1 - m2 < upp
    usevar : {"pooled", "unequal"}, optional
        If ``pooled``, then the standard deviation of the samples is assumed to be
        the same. If ``unequal``, then Welch ttest with Satterthwait degrees
        of freedom is used
    weights : tuple of array_like, optional
        Case weights for the two samples. For details on weights see
        ``DescrStatsW``
    transform : None or callable, optional
        If None (default), then the data is not transformed. Given a function,
        sample data and thresholds are transformed. If transform is log, then
        the equivalence interval is in ratio: low < m1 / m2 < upp

    Returns
    -------
    pvalue : float
        pvalue of the non-equivalence test
    t1, pv1 : tuple of floats
        test statistic and pvalue for lower threshold test
    t2, pv2 : tuple of floats
        test statistic and pvalue for upper threshold test

    Notes
    -----
    The test rejects if the 2*alpha confidence interval for the difference
    is contained in the ``(low, upp)`` interval.

    This test works also for multi-endpoint comparisons: If d1 and d2
    have the same number of columns, then each column of the data in d1 is
    compared with the corresponding column in d2. This is the same as
    comparing each of the corresponding columns separately. Currently no
    multi-comparison correction is used. The raw p-values reported here can
    be corrected with the functions in ``multitest``.

    """

    weights = (
        _match_weights(weights[0], x1, ["x1.index", "weights[0]"], "ttost_ind"),
        _match_weights(weights[1], x2, ["x2.index", "weights[1]"], "ttost_ind"),
    )
    # np.log of int8 data is half precision; pandas objects keep their index
    x1, x2 = _to_float(x1), _to_float(x2)
    if transform:
        if transform is np.log:
            # avoid hstack in special case
            x1 = transform(x1)
            x2 = transform(x2)
        else:
            # the columns are lost below
            low, upp = _match_columns(_columns(x1, x2), low, upp, names=["low", "upp"])
            # for transforms like rankdata that will need both datasets
            # concatenate works for stacking 1d and 2d arrays
            xx = transform(np.concatenate((x1, x2), 0))
            x1 = xx[: len(x1)]
            x2 = xx[len(x1) :]
        low = transform(low)
        upp = transform(upp)
    cm = CompareMeans(
        DescrStatsW(x1, weights=weights[0], ddof=0),
        DescrStatsW(x2, weights=weights[1], ddof=0),
    )
    pval, res = cm.ttost_ind(low, upp, usevar=usevar)
    return pval, res[0], res[1]


@_returns_python_scalars
def ttost_paired(x1, x2, low, upp, transform=None, weights=None):
    """
    test of (non-)equivalence for two dependent, paired sample

    TOST: two one-sided t tests

    null hypothesis:  md < low or md > upp
    alternative hypothesis:  low < md < upp

    where md is the mean, expected value of the difference x1 - x2

    If the pvalue is smaller than a threshold, say 0.05, then we reject the
    hypothesis that the difference between the two samples is larger than
    the thresholds given by low and upp.

    .. versionchanged:: 0.16.0

       Series and DataFrames ``x1`` and ``x2`` are matched by their index and
       columns (see :ref:`labelled_inputs`): the same labels in another order
       are reordered to the first labels that are not a default index, other
       labels raise a ``ValueError``, and a default index is paired by
       position. pandas aligned them in ``x1 - x2``, which gave nan for other
       labels or a default index next to labels, and a ``transform`` other
       than ``np.log`` paired them by position.

       NumPy integer and boolean data are converted to double. The differences
       ``x1 - x2`` of unsigned integer data, such as uint8 scores, wrapped around,
       and the logarithm of int8 data was half precision.

       Complex ``low`` and ``upp`` with a nonzero imaginary part are deprecated and give
       a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    Parameters
    ----------
    x1 : array_like
        first of the two independent samples
    x2 : array_like
        second of the two independent samples
    low, upp : float
        equivalence interval low < mean of difference < upp
    transform : None or callable, optional
        If None (default), then the data is not transformed. Given a function
        sample data and thresholds are transformed. If transform is log, then
        the equivalence interval is in ratio: low < x1 / x2 < upp
    weights : array_like, optional
        case weights for the two samples. For details on weights see
        ``DescrStatsW``

    Returns
    -------
    pvalue : float
        pvalue of the non-equivalence test
    t1, pv1, df1 : tuple
        test statistic, pvalue and degrees of freedom for lower threshold test
    t2, pv2, df2 : tuple
        test statistic, pvalue and degrees of freedom for upper threshold test

    """
    low = _check_complex(low, "low")
    upp = _check_complex(upp, "upp")
    low, upp = _match_columns(_columns(x1, x2), low, upp, names=["low", "upp"])
    if np.any(np.asarray(low) >= np.asarray(upp)):
        # bounds may be vectorized per endpoint, so compare elementwise
        raise ValueError(
            f"the equivalence interval must satisfy low < upp, got low={low}, upp={upp}"
        )
    # the pairs (and the columns of DataFrames) are matched by label
    for axis in (1, 0):
        m = match_by_labels(
            x1, x2, names=["x1", "x2"], func="ttost_paired", axis=axis, always=True
        )
        x1, x2 = m.arrays
    weights = _match_weights(
        weights, m.labels, ["the index of x1 and x2", "weights"], "ttost_paired"
    )
    if not (hasattr(x1, "shape") or hasattr(x2, "shape")):
        # lists and tuples cannot be subtracted, one array is enough
        x1 = np.asarray(x1)
    # x1 - x2 of uint8 data wraps around, and np.log of int8 data is half
    # precision. The data are used as arrays, as the pairs are matched: pandas
    # would align a default index with labels in x1 - x2
    x1, x2 = np.asarray(_to_float(x1)), np.asarray(_to_float(x2))
    if transform:
        if transform is np.log:
            # avoid hstack in special case
            x1 = transform(x1)
            x2 = transform(x2)
        else:
            # for transforms like rankdata that will need both datasets
            # concatenate works for stacking 1d and 2d arrays
            xx = transform(np.concatenate((x1, x2), 0))
            x1 = xx[: len(x1)]
            x2 = xx[len(x1) :]
        low = transform(low)
        upp = transform(upp)
    dd = DescrStatsW(x1 - x2, weights=weights, ddof=0)
    t1, pv1, df1 = dd.ttest_mean(low, alternative="larger")
    t2, pv2, df2 = dd.ttest_mean(upp, alternative="smaller")
    return np.maximum(pv1, pv2), (t1, pv1, df1), (t2, pv2, df2)


@_returns_python_scalars
def ztest(
    x1, x2=None, value=0, alternative="two-sided", usevar="pooled", ddof=1.0
):
    """
    test for mean based on normal distribution, one or two samples

    In the case of two samples, the samples are assumed to be independent.

    Parameters
    ----------
    x1 : array_like, 1-D or 2-D
        first of the two independent samples
    x2 : array_like, 1-D or 2-D, optional
        second of the two independent samples. If None, then a one-sample
        test is performed using `x1` only.
    value : float, optional
        In the one sample case, value is the mean of x1 under the Null
        hypothesis.
        In the two sample case, value is the difference between mean of x1 and
        mean of x2 under the Null hypothesis. The test statistic is
        `x1_mean - x2_mean - value`.
    alternative : {"two-sided", "larger", "smaller"}, optional
        The alternative hypothesis, H1, has to be one of the following

           'two-sided': H1: difference in means not equal to value (default)
           'larger' :   H1: difference in means larger than value
           'smaller' :  H1: difference in means smaller than value

    usevar : {"pooled", "unequal"}, optional
        If ``pooled``, then the standard deviation of the samples is assumed to be
        the same. If ``unequal``, then the standard deviation of the sample is
        assumed to be different.
    ddof : float or array_like, optional
        Degrees of freedom use in the calculation of the variance of the mean
        estimate. In the case of comparing means this is one, however it can
        be adjusted for testing other statistics (proportion, correlation)

    Returns
    -------
    tstat : float
        test statistic
    pvalue : float
        pvalue of the z-test

    Notes
    -----
    usevar can be pooled or unequal in two sample case

    .. versionchanged:: 0.16.0

       Complex ``x1`` and ``x2`` with a nonzero imaginary part are deprecated and give a
       ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18 is
       released.

       Complex ``value`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """
    value = _check_complex(value, "value")
    (value,) = _match_columns(_columns(x1, x2), value, names=["value"])
    # TODO: this should delegate to CompareMeans like ttest_ind
    #       However that does not implement ddof

    # usevar can be pooled or unequal

    usevar = string_like(
        usevar, "usevar", options=("pooled", "unequal"), lower=False
    )
    if not np.all(np.greater_equal(ddof, 0)):
        raise ValueError(f"ddof must be non-negative, got {ddof}")
    # a list ddof cannot be subtracted from nobs
    ddof = np.asarray(ddof)

    x1 = array_like(x1, "x1", dtype=np.floating, allow_complex=False)
    nobs1 = x1.shape[0]
    x1_mean = x1.mean(0)
    x1_var = x1.var(0)

    if x2 is not None:
        x2 = array_like(x2, "x2", dtype=np.floating, allow_complex=False)
        nobs2 = x2.shape[0]
        x2_mean = x2.mean(0)
        x2_var = x2.var(0)
        if usevar == "pooled":
            var = nobs1 * x1_var + nobs2 * x2_var
            var /= nobs1 + nobs2 - 2 * ddof
            var *= 1.0 / nobs1 + 1.0 / nobs2
        else:  # usevar == "unequal"
            var = x1_var / (nobs1 - ddof) + x2_var / (nobs2 - ddof)
    else:
        var = x1_var / (nobs1 - ddof)
        x2_mean = 0

    std_diff = np.sqrt(var)
    # stat = x1_mean - x2_mean - value
    return _zstat_generic(x1_mean, x2_mean, std_diff, alternative, diff=value)


@_returns_python_scalars
def zconfint(
    x1,
    x2=None,
    value=0,
    alpha=0.05,
    alternative="two-sided",
    usevar="pooled",
    ddof=1.0,
):
    """
    confidence interval based on normal distribution z-test

    Parameters
    ----------
    x1 : array_like, 1-D or 2-D
        first of the two independent samples, see notes for 2-D case
    x2 : array_like, 1-D or 2-D, optional
        second of the two independent samples, see notes for 2-D case. If
        None, then a one-sample test is performed using `x1` only.
    value : float, optional
        In the one sample case, value is the mean of x1 under the Null
        hypothesis.
        In the two sample case, value is the difference between mean of x1 and
        mean of x2 under the Null hypothesis. The test statistic is
        `x1_mean - x2_mean - value`.
    alpha : float or array_like, optional
        significance level for the confidence interval, coverage is
        ``1-alpha``
    alternative : {"two-sided", "larger", "smaller"}, optional
        This specifies the alternative hypothesis for the test that
        corresponds to the confidence interval.
        The alternative hypothesis, H1, has to be one of the following

           'two-sided': H1: difference in means not equal to value (default)
           'larger' :   H1: difference in means larger than value
           'smaller' :  H1: difference in means smaller than value

    usevar : {"pooled"}, optional
        Currently, only 'pooled' is implemented.
        If ``pooled``, then the standard deviation of the samples is assumed to be
        the same. see CompareMeans.ztest_ind for different options.
    ddof : float or array_like, optional
        Degrees of freedom use in the calculation of the variance of the mean
        estimate. In the case of comparing means this is one, however it can
        be adjusted for testing other statistics (proportion, correlation)

    See Also
    --------
    ztest
    CompareMeans

    Notes
    -----
    checked only for 1 sample case

    usevar not implemented, is always pooled in two sample case

    ``value`` shifts the confidence interval so it is centered at
    `x1_mean - x2_mean - value`

    .. versionchanged:: 0.16.0

       The infinite limit of a one-sided interval has the shape of the other limit. It
       was a scalar.

       Complex ``x1`` and ``x2`` with a nonzero imaginary part are deprecated and give a
       ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18 is
       released.

       Complex ``value`` and ``alpha`` with a nonzero imaginary part are deprecated and
       give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18
       is released.
    """
    value = _check_complex(value, "value")
    alpha = _check_complex(alpha, "alpha")
    (value,) = _match_columns(_columns(x1, x2), value, names=["value"])
    # usevar is not used, always pooled
    # mostly duplicate code from ztest

    _ = string_like(usevar, "usevar", options=("pooled",), lower=False)
    if not np.all(np.greater_equal(ddof, 0)):
        raise ValueError(f"ddof must be non-negative, got {ddof}")
    # a list ddof cannot be subtracted from nobs
    ddof = np.asarray(ddof)

    x1 = array_like(x1, "x1", dtype=np.floating, allow_complex=False)
    nobs1 = x1.shape[0]
    x1_mean = x1.mean(0)
    x1_var = x1.var(0)
    if x2 is not None:
        x2 = array_like(x2, "x2", dtype=np.floating, allow_complex=False)
        nobs2 = x2.shape[0]
        x2_mean = x2.mean(0)
        x2_var = x2.var(0)
        var_pooled = nobs1 * x1_var + nobs2 * x2_var
        var_pooled /= nobs1 + nobs2 - 2 * ddof
        var_pooled *= 1.0 / nobs1 + 1.0 / nobs2
    else:
        var_pooled = x1_var / (nobs1 - ddof)
        x2_mean = 0

    std_diff = np.sqrt(var_pooled)
    ci = _zconfint_generic(
        x1_mean - x2_mean - value, std_diff, alpha, alternative
    )
    return ci


@_returns_python_scalars
def ztost(x1, low, upp, x2=None, usevar="pooled", ddof=1.0):
    """
    Equivalence test based on normal distribution

    Parameters
    ----------
    x1 : array_like
        one sample or first sample for 2 independent samples
    low, upp : float
        equivalence interval low < m1 - m2 < upp
    x2 : array_like or None, optional
        second sample for 2 independent samples test. If None, then a
        one-sample test is performed.
    usevar : {"pooled", "unequal"}, optional
        If ``pooled``, then the standard deviation of the samples is assumed to be
        the same. If ``unequal``, then the standard deviation of the sample is
        assumed to be different.
    ddof : int or float, optional
        Degrees of freedom used in the calculation of the variance of the
        mean estimate. In the case of comparing means this is one, however
        it can be adjusted for testing other statistics (proportion,
        correlation).

    Returns
    -------
    pvalue : float
        pvalue of the non-equivalence test
    t1, pv1 : tuple of floats
        test statistic and pvalue for lower threshold test
    t2, pv2 : tuple of floats
        test statistic and pvalue for upper threshold test

    Notes
    -----
    checked only for 1 sample case

    .. versionchanged:: 0.16.0

       Complex ``x1`` and ``x2`` with a nonzero imaginary part are deprecated and give a
       ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18 is
       released.

       Complex ``low`` and ``upp`` with a nonzero imaginary part are deprecated and give
       a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """
    low = _check_complex(low, "low")
    upp = _check_complex(upp, "upp")
    low, upp = _match_columns(_columns(x1, x2), low, upp, names=["low", "upp"])
    if np.any(np.asarray(low) >= np.asarray(upp)):
        # bounds may be vectorized per endpoint, so compare elementwise
        raise ValueError(
            f"the equivalence interval must satisfy low < upp, got low={low}, upp={upp}"
        )
    with _inputs_paired():
        tt1 = ztest(
            x1, x2, alternative="larger", usevar=usevar, value=low, ddof=ddof
        )
        tt2 = ztest(
            x1, x2, alternative="smaller", usevar=usevar, value=upp, ddof=ddof
        )
    return (
        np.maximum(tt1[1], tt2[1]),
        tt1,
        tt2,
    )
