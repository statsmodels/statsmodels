"""

from pystatsmodels mailinglist 20100524

Notes:
 - unfinished, unverified, but most parts seem to work in MonteCarlo
 - one example taken from lecture notes looks ok
 - needs cases with non-monotonic inequality for test to see difference between
   one-step, step-up and step-down procedures
 - FDR does not look really better then Bonferoni in the MC examples that I tried
update:
 - getting Hommel was impossible until I found reference for pvalue correction
 - now, since I have p-values correction, some of the original tests (rej/norej)
   implementation is not really needed anymore. I think I keep it for reference.
   Test procedure for Hommel in development session log
 - I have not updated other functions and classes in here.
   - multtest has some good helper function according to docs
 - still need to update references, the real papers
 - fdr with estimated true hypothesis still missing
 - multiple comparison procedures incomplete or missing
 - I will get multiple comparison for now only for independent case, which might
   be conservative in correlated case (?).


some References:

Gibbons, Jean Dickinson and Chakraborti Subhabrata, 2003, Nonparametric Statistical
Inference, Fourth Edition, Marcel Dekker
    p.363: 10.4 THE KRUSKAL-WALLIS ONE-WAY ANOVA TEST AND MULTIPLE COMPARISONS
    p.367: multiple comparison for kruskal formula used in multicomp.kruskal

Sheskin, David J., 2004, Handbook of Parametric and Nonparametric Statistical
Procedures, 3rd ed., Chapman&Hall/CRC
    Test 21: The Single-Factor Between-Subjects Analysis of Variance
    Test 22: The Kruskal-Wallis One-Way Analysis of Variance by Ranks Test

Zwillinger, Daniel and Stephen Kokoska, 2000, CRC standard probability and
statistics tables and formulae, Chapman&Hall/CRC
    14.9 WILCOXON RANKSUM (MANN WHITNEY) TEST


S. Paul Wright, Adjusted P-Values for Simultaneous Inference, Biometrics
    Vol. 48, No. 4 (Dec., 1992), pp. 1005-1013, International Biometric Society
    Stable URL: http://www.jstor.org/stable/2532694
 (p-value correction for Hommel in appendix)

for multicomparison

new book "multiple comparison in R"
Hsu is a good reference but I do not have it.


Author: Josef Pktd and example from H Raja and rewrite from Vincent Davis


TODO
----
* name of function multipletests, rename to something like pvalue_correction?


"""
from statsmodels.compat.python import lrange, lzip

import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import studentized_range

from statsmodels.graphics import utils
from statsmodels.iolib.table import SimpleTable
from statsmodels.stats._dunnett_t3 import _dunnett_t3
from statsmodels.stats.oneway import _match_groups
from statsmodels.tools._decorators import _python_scalar, _returns_python_scalars
from statsmodels.tools._validation import array_like, float_like, string_like
from statsmodels.tools.sm_exceptions import (
    ValueWarning,
    _stacklevel_outside_statsmodels,
)


class _GroupsStats:
    """
    statistics by groups (another version)

    groupstats as a class with lazy evaluation (not yet - decorators are still
    missing)

    written this time as equivalent of scipy.stats.rankdata
    gs = GroupsStats(X, useranks=True)
    assert_almost_equal(gs.groupmeanfilter, stats.rankdata(X[:,0]), 15)

    TODO: incomplete doc strings

    """

    def __init__(self, x, useranks=False, uni=None, intlab=None):
        """descriptive statistics by groups

        Parameters
        ----------
        x : ndarray, 2d
            first column data, second column group labels
        useranks : bool
            if true, then use ranks as data corresponding to the
            scipy.stats.rankdata definition (start at 1, ties get mean)
        uni, intlab : arrays (optional)
            to avoid call to unique, these can be given as inputs


        """
        self.x = np.asarray(x)
        if intlab is None:
            uni, intlab = np.unique(x[:, 1], return_inverse=True)
        elif uni is None:
            uni = np.unique(x[:, 1])

        self.useranks = useranks

        self.uni = uni
        self.intlab = intlab
        self.groupnobs = np.bincount(intlab)

        # temporary until separated and made all lazy
        self.runbasic(useranks=useranks)

    def runbasic(self, useranks=False):
        """runbasic"""
        # check: refactoring screwed up case useranks=True

        # groupxsum = np.bincount(intlab, weights=X[:,0])
        # groupxmean = groupxsum * 1.0 / groupnobs
        x = self.x
        if useranks:
            xuni, xintlab = np.unique(x[:, 0], return_inverse=True)
            ranksraw = x[:, 0].argsort().argsort() + 1  # rankraw
            self.xx = _GroupsStats(
                np.column_stack([ranksraw, xintlab]), useranks=False
            ).groupmeanfilter
        else:
            self.xx = x[:, 0]
        self.groupsum = groupranksum = np.bincount(self.intlab, weights=self.xx)
        # print('groupranksum', groupranksum, groupranksum.shape, self.groupnobs.shape
        # start at 1 for stats.rankdata :
        self.groupmean = grouprankmean = groupranksum * 1.0 / self.groupnobs  # + 1
        self.groupmeanfilter = grouprankmean[self.intlab]
        # return grouprankmean[intlab]

    def groupdemean(self):
        """groupdemean"""
        return self.xx - self.groupmeanfilter

    def groupsswithin(self):
        """groupsswithin"""
        xtmp = self.groupdemean()
        return np.bincount(self.intlab, weights=xtmp**2)

    def groupvarwithin(self):
        """groupvarwithin"""
        return self.groupsswithin() / (self.groupnobs - 1)  # .sum()


        # return grouprankmean[intlab]


class TukeyHSDResults:
    """Results from Tukey HSD test, with additional plot methods

    Can also compute and plot additional post-hoc evaluations using this
    results class.

    Parameters
    ----------
    mc_object : MultiComparison
        The instance that computes the results. Its data and groups are
        attached to the results.
    results_table : SimpleTable
        The summary table.
    q_crit : float or ndarray
        The critical value or values.
    reject, reject2 : ndarray, optional
        The reject decisions.
    meandiffs, std_pairs, confint, pvalues : ndarray, optional
        The results of the pairwise comparisons.
    df_total, variance : float or ndarray, optional
        The degrees of freedom and the variance estimates.
    alpha : float, optional
        The significance level.
    group_t, group_c : ndarray, optional
        The group labels of the pairs.

    Attributes
    ----------
    reject : ndarray
        Boolean array indicating whether the null hypothesis is rejected for
        each group pair.
    meandiffs : ndarray
        Pairwise mean differences.
    confint : ndarray
        Confidence intervals for the pairwise mean differences.
    std_pairs : ndarray
        Standard errors of the pairwise mean differences. For Tukey HSD and
        Games-Howell, these are divided by ``sqrt(2)``, the scale of the
        studentized range.
    q_crit : float or ndarray
        Critical value or values at the specified significance level. This is
        the studentized range statistic for Tukey HSD and Games-Howell, and
        the studentized maximum modulus on the scale of the t statistic for
        Dunnett's T3.
    halfwidths : ndarray
        Half widths of the simultaneous confidence intervals. This attribute
        is available after calling `plot_simultaneous`.
    pvalues : ndarray
        Adjusted p-values from the HSD test.
    reject2 : ndarray
        Alternative boolean rejection decisions based on the confidence
        intervals.
    df_total : float or ndarray
        Total degrees of freedom used for each pairwise comparison.
    df_total_hsd : float
        Total degrees of freedom used for the HSD critical value.
    variance : float or ndarray
        Variance estimate or estimates used in the pairwise comparisons.
    alpha : float
        Significance level used for the test.
    group_t : ndarray
        Treatment group label for each pairwise comparison.
    group_c : ndarray
        Control group label for each pairwise comparison.
    data : ndarray
        Original response data from the `MultiComparison` instance. None if
        the results are from summary statistics.
    groups : ndarray
        Original group labels from the `MultiComparison` instance. None if
        the results are from summary statistics.
    groupsunique : ndarray
        Unique group labels from the `MultiComparison` instance.

    Notes
    -----
    The results are created by `MultiComparison.tukeyhsd`,
    `MultiComparison.dunnett_t3`, `pairwise_tukeyhsd` and
    `pairwise_tukeyhsd_from_stats`.
    """

    def __init__(
        self,
        mc_object,
        results_table,
        q_crit,
        reject=None,
        meandiffs=None,
        std_pairs=None,
        confint=None,
        df_total=None,
        reject2=None,
        variance=None,
        pvalues=None,
        alpha=None,
        group_t=None,
        group_c=None,
    ):
        self._multicomp = mc_object
        self._results_table = results_table
        self.q_crit = q_crit = _python_scalar(q_crit)
        self.reject = reject
        self.meandiffs = meandiffs
        self.std_pairs = std_pairs
        self.confint = confint
        self.df_total = _python_scalar(df_total)
        self.reject2 = reject2
        self.variance = _python_scalar(variance)
        self.pvalues = pvalues
        self.alpha = alpha
        self.group_t = group_t
        self.group_c = group_c
        # Taken out of _multicomp for ease of access for unknowledgeable users
        self.data = self._multicomp.data
        self.groups = self._multicomp.groups
        self.groupsunique = self._multicomp.groupsunique

        if np.size(df_total) > 1:  # or should it be np.isscalar
            # assume we have Games-Howell, unequal var case
            self._qcrit_hsd = None
        else:
            self._qcrit_hsd = q_crit

        nobs_group = self._multicomp.groupstats.groupnobs
        self.df_total_hsd = _python_scalar(np.sum(nobs_group - 1))

    def __str__(self):
        return str(self._results_table)

    def summary(self):
        """
        Summary table that can be printed

        Returns
        -------
        SimpleTable
            The pairs, the mean differences, the adjusted p-values, the
            confidence intervals and the reject decisions, rounded to four
            decimals.
        """
        return self._results_table

    def summary_frame(self):
        """Summary DataFrame

        The group columns are labeled as "group_t" and "group_c" with mean
        difference defined as treatment minus control.
        This should be less confusing than numeric labels group1 and group2.

        Returns
        -------
        pandas.DataFrame

        Notes
        -----
        The number of columns will likely increase in a future version of
        statsmodels. Do not use numeric indices for the DataFrame in order
        to be robust to the addition of columns.
        """
        frame = pd.DataFrame(
            {
                "group_t": self.group_t,
                "group_c": self.group_c,
                "meandiff": self.meandiffs,
                "p-adj": self.pvalues,
                "lower": self.confint[:, 0],
                "upper": self.confint[:, 1],
                "reject": self.reject,
            }
        )
        return frame

    def _get_q_crit(self, hsd=True, alpha=None):
        n_means = len(self.groupsunique)

        if alpha is None:
            alpha = self.alpha
            use_attr = True

        if hsd is True:
            if use_attr and self._qcrit_hsd is not None:
                q_crit = self._qcrit_hsd
            else:  # compute it
                q_crit = studentized_range.ppf(1 - alpha, n_means, self.df_total_hsd)
            if use_attr:
                self._qcrit_hsd = q_crit
        else:
            raise NotImplementedError("not yet")

        return q_crit

    def _simultaneous_ci(self):
        """Compute simultaneous confidence intervals for comparison of means."""

        q_crit_hsd = self._get_q_crit(hsd=True)

        self.halfwidths = _simultaneous_ci(
            q_crit_hsd,
            self.variance,
            self._multicomp.groupstats.groupnobs,
            self._multicomp.pairindices,
        )

    # plot_simultaneous is not available for the results of dunnett_t3
    _dunnett_t3 = False

    def plot_simultaneous(
        self,
        comparison_name=None,
        ax=None,
        figsize=(10, 6),
        xlabel=None,
        ylabel=None,
        vertical=False,
    ):
        """Plot a universal confidence interval of each group mean

        Visualize significant differences in a plot with one confidence
        interval per group instead of all pairwise confidence intervals.

        Parameters
        ----------
        comparison_name : scalar, optional
            A group label, one of `groupsunique`. If provided, plot_intervals
            will color code all groups that are significantly different from
            the comparison_name red, and will color code insignificant groups
            gray. Otherwise, all intervals will just be plotted in black.
        ax : matplotlib.axes.Axes, optional
            An axis handle on which to attach the plot.
        figsize : tuple of float, optional
            The size of the figure in inches, (10, 6) by default. If None,
            the size of the figure is not changed.
        xlabel : str, optional
            Name to be displayed on x axis
        ylabel : str, optional
            Name to be displayed on y axis
        vertical : bool, optional
            If True, the groups are on the x axis and the intervals of the
            group means are vertical. The default, False, puts the groups on
            the y axis with horizontal intervals. `xlabel` and `ylabel` label
            the x and y axes in both cases.

            .. versionadded:: 0.16.0

        Returns
        -------
        matplotlib.figure.Figure
            handle to figure object containing interval plots

        Raises
        ------
        NotImplementedError
            If the results are from `MultiComparison.dunnett_t3`.
        ValueError
            If comparison_name is not a group label.

        Notes
        -----
        Multiple comparison tests are nice, but lack a good way to be
        visualized. If you have, say, 6 groups, showing a graph of the means
        between each group will require 15 confidence intervals.
        Instead, we can visualize inter-group differences with a single
        interval for each group mean. Hochberg et al. [1] first proposed this
        idea and used Tukey's Q critical value to compute the interval widths.
        Unlike plotting the differences in the means and their respective
        confidence intervals, any two pairs can be compared for significance
        by looking for overlap.

        The derivation in Hochberg and Tamhane is under the equal variance
        assumption. We use the same computation in the case of unequal
        variances, however, with replacement of the common pooled variance
        by the unequal estimates of the whithin group variances.
        This provides a plot that looks more informative and plausible in the
        case where there are large differences in variances. In the equal
        sample size and equal variance case, the confidence intervals computed
        by the two methods, equal and unequal variance, are very close to
        each other in larger samples.

        References
        ----------
        .. [1] Hochberg, Y., and A. C. Tamhane. Multiple Comparison Procedures.
               Hoboken, NJ: John Wiley & Sons, 1987.

        Examples
        --------
        >>> import numpy as np
        >>> from statsmodels.stats.multicomp import MultiComparison
        >>> rng = np.random.default_rng(0)
        >>> groups = np.repeat(["Germany", "Japan", "USA"], 20)
        >>> mpg = rng.normal(np.repeat([27.0, 28.0, 20.0], 20), 4.0)
        >>> results = MultiComparison(mpg, groups).tukeyhsd()
        >>> fig = results.plot_simultaneous()

        This example shows an example plot comparing significant differences
        in group means. Significant differences at the alpha=0.05 level can be
        identified by intervals that do not overlap (i.e., USA vs Japan,
        USA vs Germany).

        >>> fig = results.plot_simultaneous(comparison_name="USA")

        Optionally provide one of the group names to color code the plot to
        highlight group means different from comparison_name.

        >>> fig = results.plot_simultaneous(comparison_name="USA", vertical=True)

        With ``vertical=True`` the groups are on the x axis.
        """
        if self._dunnett_t3:
            raise NotImplementedError(
                "plot_simultaneous is not available for Dunnett's T3 results. "
                "The intervals of the plot are based on the studentized range "
                "and do not match the T3 test. Use confint for the "
                "simultaneous confidence intervals of the pairwise differences."
            )
        fig, ax1 = utils.create_mpl_ax(ax)
        if figsize is not None:
            fig.set_size_inches(figsize)
        if getattr(self, "halfwidths", None) is None:
            self._simultaneous_ci()
        means = self._multicomp.groupstats.groupmean

        sigidx = []
        nsigidx = []
        minrange = [means[i] - self.halfwidths[i] for i in range(len(means))]
        maxrange = [means[i] + self.halfwidths[i] for i in range(len(means))]
        group_lim = [-1, self._multicomp.ngroups]

        def errorbar(pos, values, halfwidths, color):
            # intervals of the group means at the group positions pos
            if vertical:
                xy, err = (pos, values), {"yerr": halfwidths}
            else:
                xy, err = (values, pos), {"xerr": halfwidths}
            ax1.errorbar(
                *xy, **err, marker="o", linestyle="None", color=color, ecolor=color
            )

        def bound(value):
            # dashed line across all groups at an end of the comparison interval
            xy = (group_lim, [value] * 2) if vertical else ([value] * 2, group_lim)
            ax1.plot(*xy, linestyle="--", color="0.7")

        if comparison_name is None:
            errorbar(lrange(len(means)), means, self.halfwidths, "k")
        else:
            if comparison_name not in self.groupsunique:
                raise ValueError("comparison_name not found in group names.")
            midx = np.where(self.groupsunique == comparison_name)[0][0]
            for i in range(len(means)):
                if self.groupsunique[i] == comparison_name:
                    continue
                if (
                    min(maxrange[i], maxrange[midx]) - max(minrange[i], minrange[midx])
                    < 0
                ):
                    sigidx.append(i)
                else:
                    nsigidx.append(i)
            # Plot the main comparison
            errorbar(midx, means[midx], self.halfwidths[midx], "b")
            bound(minrange[midx])
            bound(maxrange[midx])
            # Plot those that are significantly different
            if len(sigidx) > 0:
                errorbar(sigidx, means[sigidx], self.halfwidths[sigidx], "r")
            # Plot those that are not significantly different
            if len(nsigidx) > 0:
                errorbar(nsigidx, means[nsigidx], self.halfwidths[nsigidx], "0.5")

        ax1.set_title("Multiple Comparisons Between All Pairs (Tukey)")
        r = np.max(maxrange) - np.min(minrange)
        value_lim = [np.min(minrange) - r / 10.0, np.max(maxrange) + r / 10.0]
        lbls = [""] + self.groupsunique.astype(str).tolist() + [""]
        ticks = np.arange(-1, len(means) + 1)
        if vertical:
            ax1.set_xlim(group_lim)
            ax1.set_ylim(value_lim)
            ax1.set_xticks(ticks)
            ax1.set_xticklabels(lbls)
        else:
            ax1.set_ylim(group_lim)
            ax1.set_xlim(value_lim)
            ax1.set_yticks(ticks)
            ax1.set_yticklabels(lbls)
        ax1.set_xlabel(xlabel if xlabel is not None else "")
        ax1.set_ylabel(ylabel if ylabel is not None else "")
        return fig


class MultiComparison:
    """Tests for multiple comparisons

    Parameters
    ----------
    data : array_like
        independent data samples, 1-d
    groups : array_like
        group labels corresponding to each data point, 1-d with the same
        length as data. The labels can be strings, bytes or numbers.
    group_order : array_like, optional
        the desired order for the group mean results to be reported in. If
        not specified, results are reported in increasing order of the group
        labels.
        If group_order does not contain all labels that are in groups, then
        only those observations are kept that have a label in group_order.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``data`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    .. deprecated:: 0.16.0

       `allpairtest` with a testfunc that needs integer data gives a
       ``FutureWarning``. In statsmodels 0.18 testfunc receives integer and
       boolean ``data`` as float64 only.

    """

    def __init__(self, data, groups, group_order=None):
        groups = _match_groups(data, groups, "MultiComparison")
        self.data = array_like(data, "data", dtype=np.floating, allow_complex=False)
        # for a testfunc of allpairtest that needs integers
        raw = np.asarray(data)
        self._int_data = None
        if raw.dtype.kind in "biu":
            self._int_data = raw.reshape(self.data.shape)
        self.groups = groups = np.asarray(groups)

        # Allow for user-provided sorting of groups
        if group_order is None:
            self.groupsunique, self.groupintlab = np.unique(groups, return_inverse=True)
        else:
            # check if group_order has any names not in groups
            for grp in group_order:
                if grp not in groups:
                    raise ValueError(f"group_order value '{grp}' not found in groups")
            self.groupsunique = np.array(group_order)
            self.groupintlab = np.empty(len(data), int)
            self.groupintlab.fill(-999)  # instead of a nan
            count = 0
            for name in self.groupsunique:
                idx = np.where(self.groups == name)[0]
                count += len(idx)
                self.groupintlab[idx] = np.where(self.groupsunique == name)[0]
            if count != self.data.shape[0]:
                # raise ValueError('group_order does not contain all groups')
                # warn and keep only observations with label in group_order
                import warnings

                warnings.warn(
                    "group_order does not contain all groups: dropping observations",
                    ValueWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )

                mask_keep = self.groupintlab != -999
                self.groupintlab = self.groupintlab[mask_keep]
                self.data = self.data[mask_keep]
                if self._int_data is not None:
                    self._int_data = self._int_data[mask_keep]
                self.groups = self.groups[mask_keep]

        if len(self.groupsunique) < 2:
            raise ValueError("2 or more groups required for multiple comparisons")

        self.datali = [self.data[self.groups == k] for k in self.groupsunique]
        self.pairindices = np.triu_indices(len(self.groupsunique), 1)  # tuple
        self.nobs = self.data.shape[0]
        self.ngroups = len(self.groupsunique)

    def getranks(self):
        """convert data to rankdata and attach

        .. deprecated:: 0.16.0

           statsmodels.stats.multicomp.MultiComparison.getranks is deprecated
           and will be removed in statsmodels 0.18.0. Use
           scipy.stats.rankdata instead. It is known to attach the mean rank
           of the group of each observation as rankdata, not its rank.

        This creates rankdata as it is used for non-parametric tests, where
        in the case of ties the average rank is assigned.


        """
        warnings.warn(
            "statsmodels.stats.multicomp.MultiComparison.getranks is deprecated "
            "and will be removed in statsmodels 0.18.0. Use scipy.stats.rankdata "
            "instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        self._getranks()

    def _getranks(self):
        # bug: the next should use self.groupintlab instead of self.groups
        # update: looks fixed
        # self.ranks = GroupsStats(np.column_stack([self.data, self.groups]),
        self.ranks = _GroupsStats(
            np.column_stack([self.data, self.groupintlab]), useranks=True
        )
        self.rankdata = self.ranks.groupmeanfilter

    @_returns_python_scalars
    def kruskal(self, pairs=None, multimethod="T"):
        """
        pairwise comparison for kruskal-wallis test

        .. deprecated:: 0.16.0

           statsmodels.stats.multicomp.MultiComparison.kruskal is deprecated
           and will be removed in statsmodels 0.18.0. Use
           MultiComparison.allpairtest with scipy.stats.mannwhitneyu instead.
           It is known to give wrong results: it returns the p-value of the
           first pair only and its tie correction uses the group mean ranks.

        This is just a reimplementation of scipy.stats.kruskal and does
        not yet use a multiple comparison correction.

        """
        warnings.warn(
            "statsmodels.stats.multicomp.MultiComparison.kruskal is deprecated "
            "and will be removed in statsmodels 0.18.0. Use "
            "MultiComparison.allpairtest with scipy.stats.mannwhitneyu instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        self._getranks()
        tot = self.nobs
        meanranks = self.ranks.groupmean
        groupnobs = self.ranks.groupnobs

        # simultaneous/separate treatment of multiple tests
        # tie correction as in scipy.stats.tiecorrect, deprecated in SciPy 2.0
        nties = np.unique(self.rankdata, return_counts=True)[1].astype(float)
        ntot = float(len(self.rankdata))
        tiecorrection = 1.0 - (nties**3 - nties).sum() / (ntot**3 - ntot)
        f = (tot * (tot + 1.0) / 12.0) / tiecorrection
        print("MultiComparison.kruskal")
        for i, j in zip(*self.pairindices, strict=True):
            # pdiff = np.abs(mrs[i] - mrs[j])
            pdiff = np.abs(meanranks[i] - meanranks[j])
            se = np.sqrt(
                f * np.sum(1.0 / groupnobs[[i, j]])
            )
            Q = pdiff / se

            # TODO : print(statments, fix
            print(i, j, pdiff, se, pdiff / se, pdiff / se > 2.6310)
            print(stats.norm.sf(Q) * 2)
            return stats.norm.sf(Q) * 2

    @_returns_python_scalars
    def allpairtest(self, testfunc, alpha=0.05, method="bonf", pvalidx=1):
        """run a pairwise test on all pairs with multiple test correction

        The statistical test given in testfunc is calculated for all pairs
        and the p-values are adjusted by methods in multipletests. The p-value
        correction is generic and based only on the p-values, and does not
        take any special structure of the hypotheses into account.

        Parameters
        ----------
        testfunc : callable
            A test function for two (independent) samples, called as
            ``testfunc(x1, x2)``. It is assumed that the return value on
            position pvalidx is the p-value. Its name, ``testfunc.__name__``,
            is used in the title of the summary table.
        alpha : float, optional
            familywise error rate. Default is 0.05.
        method : str, optional
            This specifies the method for the p-value correction. Any method
            of multipletests is possible. Default is "bonf", Bonferroni.
        pvalidx : int, optional
            position of the p-value in the return of testfunc. Default is 1.

        Returns
        -------
        results_table : SimpleTable
            summary table for printing, with the statistic, the p-value and
            the corrected p-value of each pair, rounded to four decimals, and
            the reject decision.
        results : tuple
            ``(res, reject, pvals_corrected, alphacSidak, alphacBonf)``.
            ``res`` is an ndarray with the return values of testfunc, one row
            per pair, the others are the returns of
            `statsmodels.stats.multitest.multipletests`.
        resarr : ndarray
            Structured array with the fields "group1", "group2", "stat",
            "pval", "pval_corr" and "reject", the rows of the summary table.

        Notes
        -----
        The pairs are in the order of ``numpy.triu_indices(ngroups, 1)``,
        group1 before group2 in the order of `groupsunique`.

        The "stat" and "pval" columns of the table are the first two return
        values of testfunc, also if pvalidx is not 1.
        """

        from statsmodels.stats.multitest import multipletests

        pairs = list(zip(*self.pairindices, strict=True))
        try:
            res = [testfunc(self.datali[i], self.datali[j]) for i, j in pairs]
        except (TypeError, IndexError):
            if self._int_data is None:
                raise
            datali = [self._int_data[self.groups == k] for k in self.groupsunique]
            res = [testfunc(datali[i], datali[j]) for i, j in pairs]
            warnings.warn(
                "A testfunc that needs integer data is deprecated and will "
                "raise a TypeError or IndexError in statsmodels 0.18, where "
                "testfunc receives float64 data. The integer data are passed "
                "here. Convert them in testfunc, for example with "
                "x.astype(int).",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        res = np.array(res)
        reject, pvals_corrected, alphacSidak, alphacBonf = multipletests(
            res[:, pvalidx], alpha=alpha, method=method
        )
        # print(np.column_stack([res[:,0],res[:,1], reject, pvals_corrected])

        i1, i2 = self.pairindices
        if pvals_corrected is None:
            resarr = np.array(
                lzip(
                    self.groupsunique[i1],
                    self.groupsunique[i2],
                    np.round(res[:, 0], 4),
                    np.round(res[:, 1], 4),
                    reject,
                ),
                dtype=[
                    ("group1", object),
                    ("group2", object),
                    ("stat", float),
                    ("pval", float),
                    ("reject", np.bool_),
                ],
            )
        else:
            resarr = np.array(
                lzip(
                    self.groupsunique[i1],
                    self.groupsunique[i2],
                    np.round(res[:, 0], 4),
                    np.round(res[:, 1], 4),
                    np.round(pvals_corrected, 4),
                    reject,
                ),
                dtype=[
                    ("group1", object),
                    ("group2", object),
                    ("stat", float),
                    ("pval", float),
                    ("pval_corr", float),
                    ("reject", np.bool_),
                ],
            )
        results_table = SimpleTable(resarr, headers=resarr.dtype.names)
        results_table.title = "Test Multiple Comparison {} \n{}{:4.2f} method={}".format(
            testfunc.__name__,
            "FWER=",
            alpha,
            method,
        ) + f"\nalphacSidak={alphacSidak:4.2f}, alphacBonf={alphacBonf:5.3f}"

        return (
            results_table,
            (res, reject, pvals_corrected, alphacSidak, alphacBonf),
            resarr,
        )

    def tukeyhsd(self, alpha=0.05, use_var="equal"):
        """
        Tukey's range test to compare means of all pairs of groups

        Parameters
        ----------
        alpha : float, optional
            Value of FWER at which to calculate HSD.

            .. deprecated:: 0.16.0

               0 and 1 give a ``FutureWarning`` and will raise a
               ``ValueError`` in statsmodels 0.18.
        use_var : {"unequal", "equal"}, optional
            If ``use_var`` is "equal", then the Tukey-hsd pvalues are returned.
            Tukey-hsd assumes that (within) variances are the same across groups.
            If ``use_var`` is "unequal", then the Games-Howell pvalues are
            returned. This uses Welch's t-test for unequal variances with
            Satterthwait's corrected degrees of freedom for each pairwise
            comparison.

        Returns
        -------
        results : TukeyHSDResults
            A results class containing relevant data and some post-hoc
            calculations

        Notes
        -----
        The ``use_var`` keyword and option for Games-Howell test.

        .. versionadded:: 0.15.0
        """
        alpha = float_like(alpha, "alpha", optional=False)
        alpha_error = f"alpha must be in the range (0, 1), got {alpha}"
        if not 0 <= alpha <= 1:
            raise ValueError(alpha_error)
        self.groupstats = _GroupsStats(
            np.column_stack([self.data, self.groupintlab]), useranks=False
        )

        use_var = string_like(
            use_var, "use_var", options=("unequal", "equal"), lower=False
        )
        gmeans = self.groupstats.groupmean
        gnobs = self.groupstats.groupnobs
        if use_var == "unequal":
            var_ = self.groupstats.groupvarwithin()
        else:  # use_var == "equal"
            var_ = np.var(self.groupstats.groupdemean(), ddof=len(gmeans))

        if alpha in (0, 1):
            # without a positive variance the limits are nan
            if not np.all(var_ > 0):
                raise ValueError(alpha_error)
            warnings.warn(
                f"alpha={alpha} is deprecated and will raise a ValueError in "
                "statsmodels 0.18. The limiting results are returned, the "
                "intervals are infinite for 0 and have zero width for 1. Pass "
                "alpha in (0, 1).",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        return _tukeyhsd_results(self, gmeans, gnobs, var_, alpha)

    def dunnett_t3(self, alpha=0.05):
        """
        Dunnett's T3 test to compare means of all pairs of groups

        Pairwise comparisons that do not assume equal variances across
        groups. Each pair is compared with Welch's t statistic using
        Satterthwaite's degrees of freedom for that pair. The p-values and
        the simultaneous confidence intervals are based on the studentized
        maximum modulus distribution for the number of pairwise
        comparisons.

        Parameters
        ----------
        alpha : float, optional
            Value of the family-wise error rate. Default is 0.05.

        Returns
        -------
        results : TukeyHSDResults
            A results class containing the mean differences, adjusted
            p-values, simultaneous confidence intervals and reject
            decisions. ``q_crit`` contains the critical value of the
            studentized maximum modulus distribution for each pair, on
            the scale of the t statistic. ``plot_simultaneous`` is not
            available for these results.

        Raises
        ------
        TypeError
            If alpha is not a float.
        ValueError
            If alpha is not in the interval (0, 1).

        See Also
        --------
        tukeyhsd
            Tukey HSD and Games-Howell pairwise comparisons.

        Notes
        -----
        Dunnett's T3 [1]_ is recommended for small samples with unequal
        variances, where Games-Howell can be liberal.

        The Welch t statistics of the pairs are correlated. Dunnett's T3
        approximates their joint distribution with the studentized maximum
        modulus distribution, which has independent components, so the test
        is conservative.

        The critical values are computed using the degrees of freedom of
        each pair without rounding. ``dunnettT3Test`` in the R package
        PMCMRplus rounds the degrees of freedom to integers, so its p-values
        differ, especially if the degrees of freedom are small.

        Pairs with undefined statistics, for example the pairs of a group
        with a single observation or of two groups with zero variance, have
        nan p-values and confidence intervals. They are kept in the number
        of comparisons of the studentized maximum modulus distribution,
        which is conservative.

        .. versionadded:: 0.16.0

        References
        ----------
        .. [1] Dunnett, C. W. (1980). Pairwise Multiple Comparisons in the
           Unequal Variance Case. Journal of the American Statistical
           Association, 75(372), 796-800.
        """
        alpha = float_like(alpha, "alpha", optional=False)
        if not 0 < alpha < 1:
            raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
        self.groupstats = _GroupsStats(
            np.column_stack([self.data, self.groupintlab]), useranks=False
        )
        gmeans = self.groupstats.groupmean
        gnobs = self.groupstats.groupnobs
        # the variance of a group with one observation is undefined, nan
        with np.errstate(invalid="ignore", divide="ignore"):
            var_ = self.groupstats.groupvarwithin()

        res = _dunnett_t3(gmeans, gnobs, var_, alpha=alpha)
        idx1, idx2 = res["pair_indices"]
        resarr = np.array(
            lzip(
                self.groupsunique[idx1],
                self.groupsunique[idx2],
                np.round(res["meandiffs"], 4),
                np.round(res["pvalues"], 4),
                np.round(res["confint"][:, 0], 4),
                np.round(res["confint"][:, 1], 4),
                res["reject"],
            ),
            dtype=[
                ("group1", object),
                ("group2", object),
                ("meandiff", float),
                ("p-adj", float),
                ("lower", float),
                ("upper", float),
                ("reject", np.bool_),
            ],
        )
        results_table = SimpleTable(resarr, headers=resarr.dtype.names)
        results_table.title = (
            "Multiple Comparison of Means - Dunnett T3, " + f"FWER={alpha:4.2f}"
        )

        results = TukeyHSDResults(
            self,
            results_table,
            res["q_crit"],
            reject=res["reject"],
            meandiffs=res["meandiffs"],
            std_pairs=res["std_pairs"],
            confint=res["confint"],
            df_total=res["df_pairs"],
            reject2=res["reject"],
            variance=var_,
            pvalues=res["pvalues"],
            alpha=alpha,
            group_t=self.groupsunique[idx2],
            group_c=self.groupsunique[idx1],
        )
        results._dunnett_t3 = True
        return results


class _GroupSummaryStats:
    """
    Summary statistics of groups in place of a `MultiComparison` instance

    This has the attributes that `TukeyHSDResults` uses, without the data.

    Parameters
    ----------
    means, nobs : ndarray
        The sample mean and the number of observations of each group.
    group_names : ndarray
        The group labels.
    """

    data = None
    groups = None

    def __init__(self, means, nobs, group_names):
        self.groupstats = self
        self.groupmean = means
        self.groupnobs = nobs
        self.groupsunique = group_names
        self.ngroups = len(group_names)
        self.pairindices = np.triu_indices(self.ngroups, 1)


def _tukeyhsd_results(mc_object, means, nobs, var_, alpha):
    """Tukey HSD or Games-Howell results from summary statistics of the groups"""
    # res contains: 0:(idx1, idx2), 1:reject, 2:meandiffs, 3: std_pairs,
    # 4:confint, 5:q_crit, 6:df_total, 7:reject2, 8: pvals
    res = tukeyhsd(means, nobs, var_, df=None, alpha=alpha, q_crit=None)

    resarr = np.array(
        lzip(
            mc_object.groupsunique[res[0][0]],
            mc_object.groupsunique[res[0][1]],
            np.round(res[2], 4),
            np.round(res[8], 4),
            np.round(res[4][:, 0], 4),
            np.round(res[4][:, 1], 4),
            res[1],
        ),
        dtype=[
            ("group1", object),
            ("group2", object),
            ("meandiff", float),
            ("p-adj", float),
            ("lower", float),
            ("upper", float),
            ("reject", np.bool_),
        ],
    )
    results_table = SimpleTable(resarr, headers=resarr.dtype.names)
    results_table.title = (
        "Multiple Comparison of Means - Tukey HSD, " + f"FWER={alpha:4.2f}"
    )

    return TukeyHSDResults(
        mc_object,  # attached as _multicomp
        results_table,
        res[5],  # q_crit, positional
        reject=res[1],
        meandiffs=res[2],
        std_pairs=res[3],
        confint=res[4],
        df_total=res[6],
        reject2=res[7],
        variance=var_,
        pvalues=res[8],
        alpha=alpha,
        group_t=mc_object.groupsunique[res[0][1]],
        group_c=mc_object.groupsunique[res[0][0]],
    )


def _varcorrection_pairs_unbalanced(nobs_all, srange=False):
    """correction factor for variance with unequal sample sizes for all pairs

    this is just a harmonic mean

    Parameters
    ----------
    nobs_all : array_like
        The number of observations for each sample
    srange : bool
        if true, then the correction is divided by 2 for the variance of
        the studentized range statistic

    Returns
    -------
    correction : ndarray
        Correction factor for variance, square with one row and column for
        each sample.


    Notes
    -----

    variance correction factor of the pair (i, j) is

    1/n_i + 1/n_j

    This needs to be multiplied by the joint variance estimate, mean square
    error, MSE, to obtain the variance of the difference of the two means.
    To obtain the correction factor for the standard deviation, square root
    needs to be taken.

    For the studentized range statistic, the resulting factor has to be
    divided by 2.

    """
    # TODO: test and replace with broadcasting
    n1, n2 = np.meshgrid(nobs_all, nobs_all)
    if not srange:
        return 1.0 / n1 + 1.0 / n2
    else:
        return (1.0 / n1 + 1.0 / n2) / 2.0


def _varcorrection_pairs_unequal(var_all, nobs_all, df_all):
    """return joint variance from samples with unequal variances and unequal
    sample sizes for all pairs

    Parameters
    ----------
    var_all : array_like
        The variance for each sample
    nobs_all : array_like
        The number of observations for each sample
    df_all : array_like
        degrees of freedom for each sample

    Returns
    -------
    varjoint : ndarray
        joint variance, square with one row and column for each sample.
    dfjoint : ndarray
        joint Satterthwait's degrees of freedom, square with one row and
        column for each sample.


    Notes
    -----

    The joint variance of the pair (i, j) is the variance of the difference
    of the two means

    v_i / n_i + v_j / n_j

    and the degrees of freedom are the Welch-Satterthwaite degrees of freedom

    (v_i / n_i + v_j / n_j)**2 / ((v_i / n_i)**2 / df_i + (v_j / n_j)**2 / df_j)

    """
    # TODO: test and replace with broadcasting
    v1, v2 = np.meshgrid(var_all, var_all)
    n1, n2 = np.meshgrid(nobs_all, nobs_all)
    df1, df2 = np.meshgrid(df_all, df_all)

    varjoint = v1 / n1 + v2 / n2
    dfjoint = varjoint**2 / ((v1 / n1) ** 2 / df1 + (v2 / n2) ** 2 / df2)

    return varjoint, dfjoint


@_returns_python_scalars
def tukeyhsd(mean_all, nobs_all, var_all, df=None, alpha=0.05, q_crit=None):
    """
    Simultaneous Tukey HSD or Games-Howell comparisons from summary statistics

    Parameters
    ----------
    mean_all : array_like
        The sample mean of each group, 1-d.
    nobs_all : int or ndarray
        The number of observations of each group, or a single number if all
        groups have the same number of observations.
    var_all : float or array_like
        If a single number, the pooled within-group variance, for example the
        mean squared error of a one-way ANOVA. The comparisons are then Tukey's
        HSD, Tukey-Kramer for unequal group sizes. If 1-d with the variance of
        each group, the comparisons are the Games-Howell comparisons for
        unequal variances.
    df : int or array_like, optional
        The degrees of freedom of the variance of each group, ``nobs_all - 1``
        by default. With a single variance, the degrees of freedom of the
        studentized range are the sum over the groups, ``len(mean_all) * df``
        if df is a single number. With group variances, they are the
        Welch-Satterthwaite degrees of freedom of each pair.
    alpha : float, optional
        The family-wise error rate of the reject decisions and of the
        simultaneous confidence intervals. Default is 0.05.

        .. versionchanged:: 0.16.0

           A value outside of [0, 1] raises a ValueError. The critical value
           was nan and no pair was rejected.
    q_crit : float, optional
        Critical value of the studentized range that is used instead of its
        ``1 - alpha`` quantile.

    Returns
    -------
    pair_indices : tuple of ndarray
        The indices ``(i, j)`` of the groups of each pair, from
        ``numpy.triu_indices(len(mean_all), 1)``.
    reject : ndarray
        Boolean array, True if the difference of the pair is significant.
    meandiffs : ndarray
        The differences of the means, ``mean_all[j] - mean_all[i]``.
    std_pairs : ndarray
        The standard errors of the mean differences divided by ``sqrt(2)``,
        the scale of the studentized range.
    confint : ndarray
        The simultaneous confidence intervals of the mean differences, with
        the lower bounds in the first and the upper bounds in the second
        column.
    q_crit : float or ndarray
        The critical value of the studentized range, one for each pair with
        group variances.
    df_total : float or ndarray
        The degrees of freedom of the studentized range, one for each pair
        with group variances.
    reject2 : ndarray
        Boolean array, True if the confidence interval does not contain zero.
        This is the same as reject up to rounding.
    pvalues : ndarray
        The p-values, adjusted for the comparison of all pairs.

    See Also
    --------
    MultiComparison.tukeyhsd
        Tukey HSD and Games-Howell comparisons of the groups of a sample.
    pairwise_tukeyhsd
        Tukey HSD and Games-Howell comparisons of the groups of a sample.
    pairwise_tukeyhsd_from_stats
        The same comparisons from summary statistics, with a results class.

    Notes
    -----
    The studentized range of a pair is the absolute mean difference divided
    by `std_pairs`. With a single variance ``s2``, ``std_pairs`` is
    ``sqrt(s2 / 2 * (1 / n_i + 1 / n_j))``. With group variances, it is
    ``sqrt((s2_i / n_i + s2_j / n_j) / 2)``.

    Examples
    --------
    Four groups of six observations each, with a mean squared error of 1.3.

    >>> from statsmodels.stats.multicomp import tukeyhsd
    >>> res = tukeyhsd([10.2, 11.0, 12.1, 10.5], 6, 1.3)
    >>> res[1]
    array([False,  True, False, False, False, False])
    >>> res[8].round(4)
    array([0.6247, 0.0418, 0.9677, 0.3642, 0.8715, 0.1033])
    """
    if q_crit is None and not 0 <= alpha <= 1:
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    # differences of small integer means wrap around
    mean_all = array_like(mean_all, "mean_all", dtype=np.floating)
    # check if or when other ones need to be arrays

    n_means = len(mean_all)

    if df is None:
        df = nobs_all - 1
    # n_means * df of a small integer df wraps around
    df = array_like(df, "df", dtype=np.floating, mindim=0)

    if np.size(df) == 1:  # assumes balanced samples with df = n - 1, n_i = n
        df_total = n_means * df
        df = np.ones(n_means) * df
    else:
        df_total = np.sum(df)

    df_pairs_ = None
    if (np.size(nobs_all) == 1) and (np.size(var_all) == 1):
        # balanced sample sizes and homogenous variance
        var_pairs = 1.0 * var_all / nobs_all * np.ones((n_means, n_means))

    elif np.size(var_all) == 1:
        # unequal sample sizes and homogenous variance
        var_pairs = var_all * _varcorrection_pairs_unbalanced(nobs_all, srange=True)
    elif np.size(var_all) > 1:
        var_pairs, df_pairs_ = _varcorrection_pairs_unequal(var_all, nobs_all, df)
        var_pairs /= 2.0
        # check division by two for studentized range

    else:
        raise ValueError("not supposed to be here")

    # meandiffs_ = mean_all[:,None] - mean_all
    meandiffs_ = mean_all - mean_all[:, None]  # reverse sign, check with R example
    std_pairs_ = np.sqrt(var_pairs)

    # select all pairs from upper triangle of matrix
    idx1, idx2 = np.triu_indices(n_means, 1)
    meandiffs = meandiffs_[idx1, idx2]
    std_pairs = std_pairs_[idx1, idx2]
    if df_pairs_ is not None:
        df_total = df_pairs_[idx1, idx2]

    st_range = np.abs(meandiffs) / std_pairs  # studentized range statistic

    if q_crit is None:
        q_crit = studentized_range.ppf(1 - alpha, n_means, df_total)

    pvalues = studentized_range.sf(st_range, n_means, df_total)
    # we need pvalues to be atleast_1d for iteration. see #6132
    pvalues = np.atleast_1d(pvalues)

    reject = st_range > q_crit
    crit_int = std_pairs * q_crit
    reject2 = np.abs(meandiffs) > crit_int

    confint = np.column_stack((meandiffs - crit_int, meandiffs + crit_int))

    return (
        (idx1, idx2),
        reject,
        meandiffs,
        std_pairs,
        confint,
        q_crit,
        df_total,
        reject2,
        pvalues,
    )


def _simultaneous_ci(q_crit, var, groupnobs, pairindices=None):
    """Compute simultaneous confidence intervals for comparison of means.

    q_crit value is generated from tukey hsd test. Variance is considered
    across all groups. Returned halfwidths can be thought of as uncertainty
    intervals around each group mean. They allow for simultaneous
    comparison of pairwise significance among any pairs (by checking for
    overlap)

    Parameters
    ----------
    q_crit : float
        The Q critical value studentized range statistic from Tukey's HSD
    var : float or ndarray
        The pooled variance, or the variance of each group.
    groupnobs : ndarray
        Number of observations contained in each group.
    pairindices : tuple of lists, optional
        Indices corresponding to the upper triangle of matrix. Computed
        here if not supplied

    Returns
    -------
    halfwidths : ndarray
        Half the width of each confidence interval for each group given in
        groupnobs

    See Also
    --------
    MultiComparison : statistics class providing significance tests
    tukeyhsd : among other things, computes q_crit value

    References
    ----------
    .. [1] Hochberg, Y., and A. C. Tamhane. Multiple Comparison Procedures.
           Hoboken, NJ: John Wiley & Sons, 1987.)
    """
    # Set initial variables
    ng = len(groupnobs)
    if pairindices is None:
        pairindices = np.triu_indices(ng, 1)

    # Compute dij for all pairwise comparisons ala hochberg p. 95
    gvar = var / groupnobs

    d12 = np.sqrt(gvar[pairindices[0]] + gvar[pairindices[1]])

    # Create the full d matrix given all known dij vals
    d = np.zeros((ng, ng))
    d[pairindices] = d12
    d = d + d.conj().T

    # Compute the two global sums from hochberg eq 3.32
    sum1 = np.sum(d12)
    sum2 = np.sum(d, axis=0)

    if ng > 2:
        w = ((ng - 1.0) * sum2 - sum1) / ((ng - 1.0) * (ng - 2.0))
    else:
        w = sum1 * np.ones(2) / 2.0

    return (q_crit / np.sqrt(2)) * w
