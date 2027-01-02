"""

Created on Fri Mar 30 18:27:25 2012
Author: Josef Perktold
"""

import numpy as np

from statsmodels.stats._multicomp import (
    MultiComparison,
    TukeyHSDResults,
    _GroupSummaryStats,
    _tukeyhsd_results,
    tukeyhsd,
)
from statsmodels.stats.oneway import _match_groups
from statsmodels.tools._validation import (
    array_like,
    float_like,
    match_by_labels,
    string_like,
)

__all__ = ["MultiComparison", "TukeyHSDResults", "tukeyhsd"]


def pairwise_tukeyhsd(endog, groups, alpha=0.05, use_var="equal"):
    """
    Calculate all pairwise comparisons with TukeyHSD or Games-Howell

    Parameters
    ----------
    endog : array_like, 1d
        response variable
    groups : array_like, 1d
        array with groups, can be string or integers
    alpha : float, optional
        significance level for the test
    use_var : {"unequal", "equal"}, optional
        If ``use_var`` is "equal", then the Tukey-hsd pvalues are returned.
        Tukey-hsd assumes that (within) variances are the same across groups.
        If ``use_var`` is "unequal", then the Games-Howell pvalues are
        returned. This uses Welch's t-test for unequal variances with
        Satterthwaite's corrected degrees of freedom for each pairwise
        comparison.

    Returns
    -------
    results : TukeyHSDResults instance
        A results class containing relevant data and some post-hoc
        calculations, including adjusted p-value.

    See Also
    --------
    MultiComparison
        Class for pairwise comparisons of multiple groups.
    pairwise_tukeyhsd_from_stats
        The same comparisons from the summary statistics of the groups.
    tukeyhsd
        Compute simultaneous Tukey HSD comparisons from summary data.
    TukeyHSDResults
        Results from a Tukey HSD comparison.

    Notes
    -----
    The results include the following attributes and methods:

    * ``reject`` is a boolean array indicating whether each comparison is
      statistically significant.
    * ``pvalues`` contains the adjusted p-values for each comparison.
    * ``summary()`` returns a printable table that includes the reject column.
    * ``summary_frame()`` returns a DataFrame with the comparison results.

    This is just a wrapper around tukeyhsd method of MultiComparison.
    Tukey-hsd is not robust to heteroscedasticity, i.e., variance differ across
    groups, especially if group sizes also vary. In those cases, the actual
    size (rejection rate under the Null hypothesis) might be far from the
    nominal size of the test.
    The Games-Howell method uses pairwise t-tests that are robust to differences
    in variances and approximately maintains size unless samples are very
    small.

    .. versionadded:: 0.15

        The `use_var` keyword and option for Games-Howell test.

    Examples
    --------
    The reject decisions and adjusted p-values can be accessed directly from
    the results instance.

    >>> import numpy as np
    >>> from statsmodels.stats.multicomp import pairwise_tukeyhsd
    >>> endog = np.array([1, 2, 3, 4, 5, 6])
    >>> groups = np.array(["a", "a", "b", "b", "c", "c"])
    >>> res = pairwise_tukeyhsd(endog, groups)
    >>> res.reject
    array([False,  True, False])
    >>> res.pvalues.round(3)
    array([0.129, 0.022, 0.129])

    """

    groups = _match_groups(endog, groups, "pairwise_tukeyhsd")
    return MultiComparison(endog, groups).tukeyhsd(alpha=alpha,
                                                   use_var=use_var)


def pairwise_tukeyhsd_from_stats(
    means, variances, nobs, *, group_names=None, alpha=0.05, use_var="equal"
):
    """
    Pairwise comparisons with TukeyHSD or Games-Howell from summary statistics

    .. versionadded:: 0.16.0

    Parameters
    ----------
    means : array_like
        The sample mean of each group, 1-d.
    variances : array_like
        The sample variance of each group, with ``nobs - 1`` in the
        denominator. This is the square of the sample standard deviation.
    nobs : int or array_like
        The number of observations of each group, at least 2. A single number
        is used for all groups.
    group_names : array_like, optional
        The unique names of the groups. The default is the index of the
        pandas inputs, and ``0, 1, 2, ...`` if there are none.
    alpha : float, optional
        significance level for the test
    use_var : {"equal", "unequal"}, optional
        If ``use_var`` is "equal", then the variances are pooled and the
        Tukey-hsd pvalues are returned. If ``use_var`` is "unequal", then the
        Games-Howell pvalues are returned.

    Returns
    -------
    TukeyHSDResults
        The results of `pairwise_tukeyhsd` for data with these statistics.
        The attributes ``data`` and ``groups`` are None.

    See Also
    --------
    pairwise_tukeyhsd
        The same comparisons from the observations.
    tukeyhsd
        Compute simultaneous Tukey HSD comparisons from summary data.

    Notes
    -----
    The groups keep the order of `means`, while `pairwise_tukeyhsd` sorts
    them. Pandas inputs are matched by label.

    The pooled variance is
    ``sum((nobs - 1) * variances) / sum(nobs - 1)``.

    Examples
    --------
    >>> from statsmodels.stats.multicomp import pairwise_tukeyhsd_from_stats
    >>> means = [10.2, 11.0, 12.1]
    >>> std = [1.1, 0.9, 1.2]
    >>> res = pairwise_tukeyhsd_from_stats(
    ...     means, [s**2 for s in std], [6, 8, 7], group_names=["a", "b", "c"]
    ... )
    >>> res.reject
    array([False,  True, False])
    >>> res.pvalues.round(3)
    array([0.365, 0.013, 0.141])
    """
    alpha = float_like(alpha, "alpha")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    use_var = string_like(use_var, "use_var", options=("unequal", "equal"), lower=False)
    match = match_by_labels(
        means,
        variances,
        nobs,
        names=["means", "variances", "nobs"],
        func="pairwise_tukeyhsd_from_stats",
        always=True,
    )
    means, variances, nobs = match.arrays
    means = array_like(means, "means", ndim=1)
    k_groups = len(means)
    if k_groups < 2:
        raise ValueError("2 or more groups required for multiple comparisons")
    variances = array_like(variances, "variances", ndim=1, shape=(k_groups,))
    if np.ndim(nobs) == 0:
        nobs = np.full(k_groups, float_like(nobs, "nobs"))
    nobs = array_like(nobs, "nobs", ndim=1, shape=(k_groups,))
    if not np.all(np.isfinite(means)):
        raise ValueError("means must be finite")
    if not np.all(np.isfinite(variances) & (variances >= 0)):
        raise ValueError("variances must be non-negative and finite")
    if not np.all(np.isfinite(nobs) & (nobs >= 2)):
        raise ValueError("nobs must be at least 2 and finite")

    if group_names is None:
        group_names = range(k_groups) if match.labels is None else match.labels
    group_names = np.asarray(group_names)
    if group_names.shape != (k_groups,):
        raise ValueError(
            f"group_names must have one name for each of the {k_groups} groups"
        )
    if len(set(group_names.tolist())) < k_groups:
        raise ValueError("group_names must be unique")

    if use_var == "equal":
        variances = np.average(variances, weights=nobs - 1)
    stats = _GroupSummaryStats(means, nobs, group_names)
    return _tukeyhsd_results(stats, means, nobs, variances, alpha)
