"""
Created on Thu Apr  2 14:34:25 2020

Author: Josef Perktold
License: BSD-3

"""

from dataclasses import dataclass
from typing import ClassVar
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from statsmodels.stats.base import LimitedIterationMixin
from statsmodels.tools._decorators import _python_scalar, _returns_python_scalars
from statsmodels.tools._validation import float_like, is_float_like, string_like
from statsmodels.tools._validation.labels import _match_elementwise
from statsmodels.tools._validation.validation import _check_complex, _to_float
from statsmodels.tools.sm_exceptions import (
    InvalidTestWarning,
    _stacklevel_outside_statsmodels,
)


@dataclass(frozen=True, slots=True)
class HomogeneityTestResult(LimitedIterationMixin[float]):
    """
    Result of :meth:`CombineResults.test_homogeneity`.

    Parameters
    ----------
    statistic : float
        Test statistic, ``q`` in meta-analysis, this is the pearson_chi2
        statistic for the fixed effects model.
    pvalue : float
        p-value based on the chisquare distribution.
    df : float
        Degrees of freedom, equal to the number of studies or samples
        minus 1.
    distribution : str
        Name of the reference distribution used for `pvalue`, ``"chi2"``.

    Notes
    -----
    Unpacks as ``statistic, pvalue = result``. Other values are only
    accessible using attributes.
    """

    _iter_fields: ClassVar[tuple[str, ...]] = ("statistic", "pvalue")

    statistic: float
    pvalue: float
    df: float
    distribution: str


class CombineResults:
    """
    Results from combined estimate of means or effect sizes

    This currently includes intermediate results that might be removed.
    """

    def __init__(self, **kwds):
        self.__dict__.update(kwds)
        self._ini_keys = list(kwds.keys())

        self.df_resid = self.k - 1

        # TODO: move to property ?
        self.sd_eff_w_fe_hksj = np.sqrt(self.var_hksj_fe)
        self.sd_eff_w_re_hksj = np.sqrt(self.var_hksj_re)

        # explained variance measures, h2 is at least 1 and i2 at least 0
        # (GH#10520), in line with tau2 being truncated at zero
        self.h2 = np.maximum(1, self.q / (self.k - 1))
        self.i2 = np.maximum(0, 1 - 1 / self.h2)
        for name, value in vars(self).items():
            setattr(self, name, _python_scalar(value))

        # memoize ci_samples
        self.cache_ci = {}
        # Populated by `conf_int_samples`; declared here so it exists (as
        # None) even before that method has been called.
        self.ci_sample_distr = None

    def conf_int_samples(self, alpha=0.05, use_t=None, nobs=None, ci_func=None):
        """
        Confidence intervals for the effect size estimate of samples

        Additional information needs to be provided for confidence intervals
        that are not based on normal distribution using available variance.
        This is likely to change in future.

        Parameters
        ----------
        alpha : float in (0, 1), optional
            Significance level for confidence interval. Nominal coverage is
            ``1 - alpha``.
        use_t : None or bool, optional
            If use_t is None, then the attribute `use_t` determines whether
            normal or t-distribution is used for confidence intervals.
            Specifying use_t overrides the attribute.
            If use_t is false, then confidence intervals are based on the
            normal distribution. If it is true, then the t-distribution is
            used.
        nobs : None or float, optional
            Number of observations used for degrees of freedom computation.
            Only used if use_t is true.
        ci_func : None or callable, optional
            User-provided function to compute confidence intervals. It receives
            ``alpha`` and, when available, ``use_t`` as keyword arguments.

        Returns
        -------
        ci_eff : tuple of ndarrays
            Tuple (ci_low, ci_upp) with confidence interval computed for each
            sample.

        Notes
        -----
        CombineResults currently only has information from the combine_effects
        function, which does not provide details about individual samples.

        The intervals are cached for each ``alpha`` and ``use_t``. A call that
        supplies ``nobs`` or ``ci_func`` replaces the cached intervals, so that
        later calls without them, and ``summary_array``, ``summary_frame`` and
        ``plot_forest``, return the intervals of the most recent call.

        .. versionchanged:: 0.16.0

           Calls that supply ``nobs`` or ``ci_func`` recompute the intervals
           even if intervals for the same ``alpha`` and ``use_t`` are cached.
           With ``use_t=None``, the cache uses the result's ``use_t`` setting.
        """
        # this is a bit messy, we don't have enough information about
        # computing conf_int already in results for other than normal
        # TODO: maybe there is a better
        if use_t is None:
            use_t = self.use_t

        if nobs is None and ci_func is None and (alpha, use_t) in self.cache_ci:
            return self.cache_ci[(alpha, use_t)]

        if ci_func is not None:
            kwds = {"use_t": use_t} if use_t is not None else {}
            ci_eff = ci_func(alpha=alpha, **kwds)
            self.ci_sample_distr = "ci_func"
        else:
            if use_t is not None and not use_t:
                crit = stats.norm.isf(alpha / 2)
                self.ci_sample_distr = "normal"
            elif nobs is not None:
                df_resid = nobs - 1
                crit = stats.t.isf(alpha / 2, df_resid)
                self.ci_sample_distr = "t"
            else:
                msg = (
                    "`use_t=True` requires `nobs` for each sample "
                    "or `ci_func`. Using normal distribution for "
                    "confidence interval of individual samples."
                )
                import warnings

                warnings.warn(
                    msg,
                    InvalidTestWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                crit = stats.norm.isf(alpha / 2)
                self.ci_sample_distr = "normal"

            # sgn = np.asarray([-1, 1])
            # ci_eff = self.eff + sgn * crit * self.sd_eff
            ci_low = self.eff - crit * self.sd_eff
            ci_upp = self.eff + crit * self.sd_eff
            ci_eff = (ci_low, ci_upp)

        # if (alpha, use_t) not in self.cache_ci:  # not needed
        self.cache_ci[(alpha, use_t)] = ci_eff
        return ci_eff

    def conf_int(self, alpha=0.05, use_t=None):
        """
        Confidence interval for the overall mean estimate

        Parameters
        ----------
        alpha : float in (0, 1), optional
            Significance level for confidence interval. Nominal coverage is
            ``1 - alpha``.
        use_t : None or bool, optional
            If use_t is None, then the attribute `use_t` determines whether
            normal or t-distribution is used for confidence intervals.
            Specifying use_t overrides the attribute.
            If use_t is false, then confidence intervals are based on the
            normal distribution. If it is true, then the t-distribution is
            used.

        Returns
        -------
        ci_eff_fe : ndarray
            Confidence interval (lower, upper) for mean effects size based on
            fixed effects model with scale=1.
        ci_eff_re : ndarray
            Confidence interval (lower, upper) for mean effects size based on
            random effects model with scale=1
        ci_eff_fe_wls : ndarray
            Confidence interval (lower, upper) for mean effects size based on
            fixed effects model with estimated scale corresponding to WLS,
            ie. HKSJ.
        ci_eff_re_wls : ndarray
            Confidence interval (lower, upper) for mean effects size based on
            random effects model with estimated scale corresponding to WLS,
            ie. HKSJ. If random effects method is fully iterated, i.e.,
            Paule-Mandel, then the estimated scale is 1.
        """
        if use_t is None:
            use_t = self.use_t

        if use_t is not None and not use_t:
            crit = stats.norm.isf(alpha / 2)
        else:
            crit = stats.t.isf(alpha / 2, self.df_resid)

        sgn = np.asarray([-1, 1])
        m_fe = self.mean_effect_fe
        m_re = self.mean_effect_re
        ci_eff_fe = m_fe + sgn * crit * self.sd_eff_w_fe
        ci_eff_re = m_re + sgn * crit * self.sd_eff_w_re

        ci_eff_fe_wls = m_fe + sgn * crit * np.sqrt(self.var_hksj_fe)
        ci_eff_re_wls = m_re + sgn * crit * np.sqrt(self.var_hksj_re)

        return ci_eff_fe, ci_eff_re, ci_eff_fe_wls, ci_eff_re_wls

    def test_homogeneity(self):
        """
        Test whether the means of all samples are the same

        Currently no options, test uses chisquare distribution.
        Default might change depending on `use_t`.

        Returns
        -------
        HomogeneityTestResult
            See :class:`HomogeneityTestResult` for a description of the
            attributes.
        """
        pvalue = stats.chi2.sf(self.q, self.k - 1)
        res = HomogeneityTestResult(
            statistic=self.q, pvalue=pvalue, df=self.k - 1, distribution="chi2"
        )
        return res

    def summary_array(self, alpha=0.05, use_t=None):
        """
        Create array with sample statistics and mean estimates

        Parameters
        ----------
        alpha : float in (0, 1), optional
            Significance level for confidence interval. Nominal coverage is
            ``1 - alpha``.
        use_t : None or bool, optional
            If use_t is None, then the attribute `use_t` determines whether
            normal or t-distribution is used for confidence intervals.
            Specifying use_t overrides the attribute.
            If use_t is false, then confidence intervals are based on the
            normal distribution. If it is true, then the t-distribution is
            used.

        Returns
        -------
        res : ndarray
            Array with columns
            ['eff', "sd_eff", "ci_low", "ci_upp", "w_fe","w_re"].
            Rows include statistics for samples and estimates of overall mean.
        column_names : list of str
            The names for the columns, used when creating summary DataFrame.
        """

        ci_low, ci_upp = self.conf_int_samples(alpha=alpha, use_t=use_t)
        res = np.column_stack(
            [
                self.eff,
                self.sd_eff,
                ci_low,
                ci_upp,
                self.weights_rel_fe,
                self.weights_rel_re,
            ]
        )

        ci = self.conf_int(alpha=alpha, use_t=use_t)
        res_fe = [
            [self.mean_effect_fe, self.sd_eff_w_fe, ci[0][0], ci[0][1], 1, np.nan]
        ]
        res_re = [
            [self.mean_effect_re, self.sd_eff_w_re, ci[1][0], ci[1][1], np.nan, 1]
        ]
        res_fe_wls = [
            [self.mean_effect_fe, self.sd_eff_w_fe_hksj, ci[2][0], ci[2][1], 1, np.nan]
        ]
        res_re_wls = [
            [self.mean_effect_re, self.sd_eff_w_re_hksj, ci[3][0], ci[3][1], np.nan, 1]
        ]

        res = np.concatenate([res, res_fe, res_re, res_fe_wls, res_re_wls], axis=0)
        column_names = ["eff", "sd_eff", "ci_low", "ci_upp", "w_fe", "w_re"]
        return res, column_names

    def summary_frame(self, alpha=0.05, use_t=None):
        """
        Create DataFrame with sample statistics and mean estimates

        Parameters
        ----------
        alpha : float in (0, 1), optional
            Significance level for confidence interval. Nominal coverage is
            ``1 - alpha``.
        use_t : None or bool, optional
            If use_t is None, then the attribute `use_t` determines whether
            normal or t-distribution is used for confidence intervals.
            Specifying use_t overrides the attribute.
            If use_t is false, then confidence intervals are based on the
            normal distribution. If it is true, then the t-distribution is
            used.

        Returns
        -------
        res : DataFrame
            pandas DataFrame instance with columns
            ['eff', "sd_eff", "ci_low", "ci_upp", "w_fe","w_re"].
            Rows include statistics for samples and estimates of overall mean.
        """
        if use_t is None:
            use_t = self.use_t
        labels = [
            *list(self.row_names),
            "fixed effect",
            "random effect",
            "fixed effect wls",
            "random effect wls",
        ]
        res, col_names = self.summary_array(alpha=alpha, use_t=use_t)
        results = pd.DataFrame(res, index=labels, columns=col_names)
        return results

    def plot_forest(self, alpha=0.05, use_t=None, use_exp=False, ax=None, **kwds):
        """
        Forest plot with means and confidence intervals

        Parameters
        ----------
        alpha : float in (0, 1), optional
            Significance level for confidence interval. Nominal coverage is
            ``1 - alpha``.
        use_t : None or bool, optional
            If use_t is None, then the attribute `use_t` determines whether
            normal or t-distribution is used for confidence intervals.
            Specifying use_t overrides the attribute.
            If use_t is false, then confidence intervals are based on the
            normal distribution. If it is true, then the t-distribution is
            used.
        use_exp : bool, optional
            If `use_exp` is True, then the effect size and confidence limits
            will be exponentiated. This transform log-odds-ration into
            odds-ratio, and similarly for risk-ratio.
        ax : AxesSubplot, optional
            If given, this axes is used to plot in instead of a new figure
            being created.
        **kwds : optional keyword arguments
            Keywords are forwarded to the dot_plot function that creates the
            plot.

        Returns
        -------
        fig : Figure
            The forest plot.

        See Also
        --------
        dot_plot
        """
        from statsmodels.graphics.dotplots import dot_plot

        res_df = self.summary_frame(alpha=alpha, use_t=use_t)
        if use_exp:
            res_df = np.exp(res_df[["eff", "ci_low", "ci_upp"]])
        hw = np.abs(res_df[["ci_low", "ci_upp"]] - res_df[["eff"]].values)
        fig = dot_plot(
            points=res_df["eff"],
            intervals=hw,
            lines=res_df.index,
            line_order=res_df.index,
            ax=ax,
            **kwds,
        )
        return fig


@_returns_python_scalars
def effectsize_smd(mean1, sd1, nobs1, mean2, sd2, nobs2):
    """
    Effect sizes for mean difference for use in meta-analysis

    mean1, sd1, nobs1 are for treatment
    mean2, sd2, nobs2 are for control

    Effect sizes are computed for the mean difference ``mean1 - mean2``
    standardized by an estimate of the within variance.

    This does not have options yet.
    It uses standardized mean difference with bias correction as effect size.

    Lists and tuples are converted to arrays, arrays and pandas objects are used
    as they are and the results have the same type. Series and DataFrames are
    matched by label (see :ref:`labelled_inputs`).

    .. versionchanged:: 0.16.0

       Series and DataFrames are matched by their index: the same labels in
       another order are reordered to the first labels that are not a default
       index, other labels raise a ``ValueError``, and a default index is paired
       by position. pandas aligned them, so that the results were in sorted
       label order for labels in another order and nan for other labels or a
       default index next to labels.

       NumPy integer and boolean sample sizes are converted to double. The bias
       correction of int8 and uint8 sample sizes overflowed, which gave wrong effect
       sizes or nan.

       Complex ``mean1``, ``sd1``, ``nobs1``, ``mean2``, ``sd2`` and ``nobs2`` with a
       nonzero imaginary part are deprecated and give a ``FutureWarning``. They will
       raise a ``TypeError`` after statsmodels 0.18 is released.

    Parameters
    ----------
    mean1 : array_like
        Mean of first sample, treatment groups.
    sd1 : array_like
        Standard deviation of residuals in treatment groups, within.
    nobs1 : array_like
        Number of observations in treatment groups.
    mean2, sd2, nobs2 : array_like
        Mean, standard deviation and number of observations of control
        groups.

    Returns
    -------
    smd_bc : array
        Bias corrected estimate of standardized mean difference.
    var_smdbc : array
        Estimate of variance of smd_bc.

    Notes
    -----
    Status: API will still change. This is currently intended for support of
    meta-analysis.

    References
    ----------
    Borenstein, Michael. 2009. Introduction to Meta-Analysis.
        Chichester: Wiley.

    Chen, Ding-Geng, and Karl E. Peace. 2013. Applied Meta-Analysis with R.
        Chapman & Hall/CRC Biostatistics Series.
        Boca Raton: CRC Press/Taylor & Francis Group.
    """
    m = _match_elementwise(
        mean1,
        sd1,
        nobs1,
        mean2,
        sd2,
        nobs2,
        names=["mean1", "sd1", "nobs1", "mean2", "sd2", "nobs2"],
        func="effectsize_smd",
        always=True,
    )
    mean1, sd1, nobs1, mean2, sd2, nobs2 = m.arrays
    mean1 = _check_complex(mean1, "mean1")
    sd1 = _check_complex(sd1, "sd1")
    nobs1 = _check_complex(nobs1, "nobs1")
    mean2 = _check_complex(mean2, "mean2")
    sd2 = _check_complex(sd2, "sd2")
    nobs2 = _check_complex(nobs2, "nobs2")
    # TODO: not used yet, design and options ?
    # k = len(mean1)
    # if row_names is None:
    #    row_names = list(range(k))
    # crit = stats.norm.isf(alpha / 2)
    # var_diff_uneq = sd1**2 / nobs1 + sd2**2 / nobs2
    # NumPy integer sample sizes overflow in nobs1 + nobs2 and 4 * nobs - 9
    mean1, sd1, nobs1, mean2, sd2, nobs2 = (
        _to_float(np.asarray(v) if isinstance(v, (list, tuple)) else v)
        for v in (mean1, sd1, nobs1, mean2, sd2, nobs2)
    )
    var_diff = (sd1**2 * (nobs1 - 1) + sd2**2 * (nobs2 - 1)) / (nobs1 + nobs2 - 2)
    sd_diff = np.sqrt(var_diff)
    nobs = nobs1 + nobs2
    bias_correction = 1 - 3 / (4 * nobs - 9)
    smd = (mean1 - mean2) / sd_diff
    smd_bc = bias_correction * smd
    var_smdbc = nobs / nobs1 / nobs2 + smd_bc**2 / 2 / (nobs - 3.94)
    return smd_bc, var_smdbc


@_returns_python_scalars
def effectsize_2proportions(
    count1, nobs1, count2, nobs2, statistic="diff", zero_correction=None, zero_kwds=None
):
    """
    Effect sizes for two sample binomial proportions

    Parameters
    ----------
    count1, nobs1, count2, nobs2 : array_like
        Data for two samples. Series and DataFrames are matched by label (see
        :ref:`labelled_inputs`).

        .. versionchanged:: 0.16.0

           Series and DataFrames are matched by their index: the same labels
           in another order are reordered to the first labels that are not a
           default index, other labels raise a ``ValueError``, and a default
           index is paired by position. Labels in another order, other labels
           and a default index next to labels raised a pandas ``ValueError``.
    statistic : {"diff", "odds-ratio", "risk-ratio", "arcsin"}, optional
        Statistic for the comparison of two proportions.
        Effect sizes for "odds-ratio" and "risk-ratio" are in logarithm.
    zero_correction : {None, float, "tac", "clip"}, optional
        Some statistics are not finite when zero counts are in the data.
        The options to remove zeros are:

        * float : if zero_correction is a single float, then it will be added
          to all count (cells) if the sample has any zeros.
        * "tac" : treatment arm continuity correction, see Sweeting et al 2004
          and Ruecker et al 2009, section 3.2. The constants that are added to
          the cells of each sample are proportional to the sample size and add
          up to one, so that a study without events in both samples has no
          effect.
        * "clip" : clip proportions without adding a value to all cells
          The clip bounds can be set with zero_kwds["clip_bounds"]

    zero_kwds : dict, optional
        Additional options to handle zero counts.
        "clip_bounds" tuple, default (1e-6, 1 - 1e-6) if zero_correction="clip"
        other options not yet implemented.

    Returns
    -------
    eff : array
        Effect size for each sample.
    var_eff : array
        Estimate of variance of the effect size.

    Notes
    -----
    Status: API is experimental, Options for zero handling is incomplete.

    The statistics are defined as:

     - risk difference = p1 - p2
     - log risk ratio = log(p1 / p2)
     - log odds_ratio = log(p1 / (1 - p1) * (1 - p2) / p2)
     - arcsine-sqrt = arcsin(sqrt(p1)) - arcsin(sqrt(p2))

    where p1 and p2 are the estimated proportions in sample 1 (treatment) and
    sample 2 (control).

    log-odds-ratio and log-risk-ratio can be transformed back to ``odds-ratio`` and
    ``risk-ratio`` using ``exp`` function.

    Lists and tuples are converted to arrays, arrays and pandas objects keep
    their type and the results have the same type. Integer and nullable data are
    converted to double.

    .. versionchanged:: 0.16.0

       Pandas nullable data, such as ``Int64``, give ``float64`` results instead
       of ``Float64`` results. With ``statistic="arcsin"``, the variance of a
       study with a missing count is finite, as it is for a nan in float data,
       instead of missing.

       Complex ``count1``, ``nobs1``, ``count2`` and ``nobs2`` with a nonzero imaginary
       part are deprecated and give a ``FutureWarning``. They will raise a ``TypeError``
       after statsmodels 0.18 is released.

    See Also
    --------
    statsmodels.stats.contingency_tables

    References
    ----------
    Sweeting, Michael J., Alexander J. Sutton, and Paul C. Lambert. 2004. What
        to Add to Nothing? Use and Avoidance of Continuity Corrections in
        Meta-Analysis of Sparse Data. Statistics in Medicine 23 (9): 1351-75.

    Ruecker, Gerta, Guido Schwarzer, James Carpenter, and Ingram Olkin. 2009.
        Why Add Anything to Nothing? The Arcsine Difference as a Measure of
        Treatment Effect in Meta-Analysis with Zero Cells. Statistics in
        Medicine 28 (5): 721-38.
    """
    m = _match_elementwise(
        count1,
        nobs1,
        count2,
        nobs2,
        names=["count1", "nobs1", "count2", "nobs2"],
        func="effectsize_2proportions",
        always=True,
    )
    count1, nobs1, count2, nobs2 = m.arrays
    count1 = _check_complex(count1, "count1")
    nobs1 = _check_complex(nobs1, "nobs1")
    count2 = _check_complex(count2, "count2")
    nobs2 = _check_complex(nobs2, "nobs2")

    statistic = string_like(
        statistic,
        "statistic",
        options=("diff", "risk-ratio", "odds-ratio", "arcsin"),
        deprecated={
            "rd": "diff",
            "rr": "risk-ratio",
            "or": "odds-ratio",
            "arcsine": "arcsin",
            "as": "arcsin",
        },
        removed_after="0.17",
    )
    # lists and tuples are converted so that the zero cell masks below work
    # elementwise, arrays and pandas objects keep their type, with integer and
    # nullable data converted to double
    count1, nobs1, count2, nobs2 = (
        _to_float(np.asarray(v) if isinstance(v, (list, tuple)) else v)
        for v in (count1, nobs1, count2, nobs2)
    )
    if (np.any(np.asarray(count1) < 0)
            or np.any(np.asarray(count1) > np.asarray(nobs1))
            or np.any(np.asarray(count2) < 0)
            or np.any(np.asarray(count2) > np.asarray(nobs2))):
        raise ValueError(
            "counts must be between 0 and the number of observations "
            "(0 <= count <= nobs)"
        )
    if zero_correction is None:
        cc1 = cc2 = 0
    elif zero_correction == "tac":
        # treatment arm continuity correction, Sweeting et al 2004 and
        # Ruecker et al 2009, section 3.2: the constants added to the cells of
        # each arm are proportional to the size of that arm and add up to one
        nobs_t = nobs1 + nobs2
        cc1 = nobs1 / nobs_t
        cc2 = nobs2 / nobs_t
    elif zero_correction == "clip":
        zero_kwds = {} if zero_kwds is None else zero_kwds
        clip_bounds = zero_kwds.get("clip_bounds", (1e-6, 1 - 1e-6))
        cc1 = cc2 = 0
    else:
        cc1 = cc2 = float_like(zero_correction, "zero_correction", optional=False)
    zero_mask1 = (count1 == 0) | (count1 == nobs1)
    zero_mask2 = (count2 == 0) | (count2 == nobs2)
    zmask = np.logical_or(zero_mask1, zero_mask2)
    n1 = nobs1 + 2 * cc1 * zmask
    n2 = nobs2 + 2 * cc2 * zmask
    # GH#10290: apply the continuity correction per study (only where a cell is
    # zero), gating the numerator with zmask to match the denominator above and
    # the documented behavior. Without this, studies with no zero cell are
    # spuriously altered and depend on whether other studies have zero cells.
    p1 = (count1 + cc1 * zmask) / (n1)
    p2 = (count2 + cc2 * zmask) / (n2)

    if zero_correction == "clip":
        p1 = np.clip(p1, *clip_bounds)
        p2 = np.clip(p2, *clip_bounds)
    if statistic == "diff":
        rd = p1 - p2
        rd_var = p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2
        eff = rd
        var_eff = rd_var
    elif statistic == "risk-ratio":
        # rr = p1 / p2

        log_rr = np.log(p1) - np.log(p2)
        log_rr_var = (1 - p1) / p1 / n1 + (1 - p2) / p2 / n2
        eff = log_rr
        var_eff = log_rr_var
    elif statistic == "odds-ratio":
        # or_ = p1 / (1 - p1) * (1 - p2) / p2

        log_or = np.log(p1) - np.log(1 - p1) - np.log(p2) + np.log(1 - p2)
        log_or_var = 1 / (p1 * (1 - p1) * n1) + 1 / (p2 * (1 - p2) * n2)
        eff = log_or
        var_eff = log_or_var
    else:  # statistic == "arcsin"
        as_ = np.arcsin(np.sqrt(p1)) - np.arcsin(np.sqrt(p2))
        as_var = (1 / n1 + 1 / n2) / 4
        eff = as_
        var_eff = as_var
    return eff, var_eff


def _is_deprecated_alpha(alpha):
    """
    Check for a deprecated value of the unused `alpha` of combine_effects

    True for the bools, arrays and numbers outside (0, 1) that were accepted
    before. None, strings, lists and tuples raised and still raise.
    """
    if isinstance(alpha, (list, tuple)):
        return False
    values = np.asarray(alpha)
    return values.dtype.kind in "biuf" and (
        values.size != 1 or values.dtype.kind == "b" or not 0 < values.item() < 1
    )


def combine_effects(
    effect,
    variance,
    method_re="iterated",
    row_names=None,
    use_t=False,
    alpha=0.05,
    **kwds,
):
    """
    Combining effect sizes for effect sizes using meta-analysis

    Lists and tuples are converted to arrays, arrays and pandas objects are
    used as they are. A single column, an (n, 1) array or a one-column
    DataFrame, is used as a 1-d array or a Series.

    Parameters
    ----------
    effect : array_like
        Mean of effect size measure for all samples, at least two.

        .. versionchanged:: 0.16.0

            A single sample raises ValueError, and a single column is
            used as 1-d. A single sample gave nan with warnings for some
            results, a column gave results that were arrays or wrong.

        .. deprecated:: 0.16.0

            A single sample with a finite effect and a positive variance,
            `method_re` "iterated" or "pm" and ``use_t=False`` is still
            used, with a ``FutureWarning``. It will raise a ``ValueError``
            in statsmodels 0.18.
    variance : array_like
        Variance of mean or effect size measure for all samples.

        .. versionchanged:: 0.16.0

            Series and DataFrames `effect` and `variance` are matched by their
            index: the same labels in another order are reordered to the
            labels of `effect`, other labels raise a ``ValueError``, and a
            default index is paired by position (see :ref:`labelled_inputs`).
            pandas aligned them, so that other labels or a default index next
            to labels gave a mean effect of 0 with ``method_re="dl"`` or
            ``"chi2"`` and raised a ``ValueError`` otherwise, and the rows of
            ``summary_frame`` mixed the two orders for labels in another
            order.
    method_re : {"iterated", "pm", "chi2", "dl"}, optional
        Method that is used to compute the between random effects variance.
        "iterated" or "pm" uses Paule and Mandel method to iteratively
        estimate the random effects variance. Options for the iteration can
        be provided in the ``kwds``.
        "chi2" or "dl" uses DerSimonian and Laird one-step estimator.
    row_names : list of str, optional
        Names for samples or studies, will be included in results summary and
        table.
    use_t : bool, optional
        If use_t is False, then confidence intervals and hypothesis tests are
        based on the normal distribution. If use_t is True, then the results
        instance stores this choice as its `use_t` attribute and it is used
        when computing confidence intervals with the t-distribution.

        .. versionchanged:: 0.16.0

            Other false values than False, such as 0 or ``numpy.False_``, here
            and in the methods of the results give normal confidence
            intervals. They gave t intervals.
    alpha : float in (0, 1), optional
        Significance level, default is 0.05, for the confidence intervals.
        It is not used by any result, pass `alpha` to the methods of the
        results.

        .. deprecated:: 0.16.0

            A bool, an array or a number outside (0, 1) is ignored with a
            ``FutureWarning``. It will raise a ``TypeError`` or a
            ``ValueError`` in statsmodels 0.18.
    **kwds
        Additional keyword arguments passed to the function that estimates
        the random effects variance if ``method_re`` is "iterated" or "pm".

        .. versionchanged:: 0.16.0

            The iteration no longer returns 0 when it starts above the
            solution of the estimating equation, a negative ``tau2_start``
            raises ``ValueError``, and a ``tau2_start`` that is not a real
            number raises ``TypeError``.

        .. deprecated:: 0.16.0

            A negative ``tau2_start`` that is smaller in absolute value than
            every variance starts at 0 with a ``FutureWarning``. It will raise
            a ``ValueError`` in statsmodels 0.18.

    Returns
    -------
    results : CombineResults
        Contains estimation results and intermediate statistics, and includes
        a method to return a summary table.
        Statistics from intermediate calculations might be removed at a later
        time.

    Notes
    -----
    Status: Basic functionality is verified. However, API might still change.

    This computes both fixed effects and random effects estimates. The
    random effects results depend on the method to estimate the RE variance.

    Scale estimate
    In fixed effects models and in random effects models without fully
    iterated random effects variance, the model will in general not account
    for all residual variance. Traditional meta-analysis uses a fixed
    scale equal to 1, that might not produce test statistics and
    confidence intervals with the correct size. Estimating the scale to account
    for residual variance often improves the small sample properties of
    inference and confidence intervals.
    This adjustment to the standard errors is often referred to as the HKSJ
    method, attributed to Hartung and Knapp and Sidik and Jonkman.
    However, this is equivalent to estimating the scale in WLS.
    The results instance includes both, fixed scale and estimated scale
    versions of standard errors and confidence intervals.

    The DerSimonian and Laird one-step estimate of the random effects variance
    ``tau2`` ("chi2" or "dl") is truncated at zero, as is the Paule and Mandel
    estimate ("iterated" or "pm"). If the estimate is truncated, then the
    random effects results are equal to the fixed effects results.

    .. versionchanged:: 0.16.0

        The DerSimonian and Laird estimate of ``tau2`` is truncated at zero.
        Previously a negative ``tau2`` was used, which could produce a random
        effects mean outside the range of the effects.

        Complex ``effect`` and ``variance`` with a nonzero imaginary part are deprecated
        and give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels
        0.18 is released.

    The attributes ``h2`` and ``i2`` of the results are ``q / (k - 1)`` and
    ``1 - 1 / h2``, where ``q`` is the test statistic of the homogeneity test
    and ``k`` is the number of studies. They are floored at their lower bounds,
    ``h2`` at 1 and ``i2`` at 0, which are the values when ``tau2`` is zero.
    ``i2`` is a fraction and not a percent.

    .. versionchanged:: 0.16.0

        ``h2`` is at least 1 and ``i2`` is at least 0. Previously ``h2`` was
        below 1 and ``i2`` was negative (or ``-inf`` if ``q`` is zero) if ``q``
        is smaller than ``k - 1``.

    .. versionchanged:: 0.16.0

        Cochran's Q and the DerSimonian and Laird estimate of ``tau2`` are
        computed more accurately when effect estimates share a large common
        offset.

    .. versionchanged:: 0.16.0

       Integer and boolean `effect` and `variance` are converted to double. The standard
       errors of int8 and uint8 variances were computed in half precision.

    References
    ----------
    Borenstein, Michael. 2009. Introduction to Meta-Analysis.
        Chichester: Wiley.

    Chen, Ding-Geng, and Karl E. Peace. 2013. Applied Meta-Analysis with R.
        Chapman & Hall/CRC Biostatistics Series.
        Boca Raton: CRC Press/Taylor & Francis Group.
    """

    # no new local variable, since the results hold all local variables. A
    # one-column DataFrame is a 1-d sample, also for the matching
    effect, variance = _match_elementwise(
        *(
            v.iloc[:, 0] if isinstance(v, pd.DataFrame) and v.shape[1] == 1 else v
            for v in (effect, variance)
        ),
        names=["effect", "variance"],
        func="combine_effects",
        reference=(
            effect.index if isinstance(effect, (pd.Series, pd.DataFrame)) else None
        ),
        reference_name="effect.index",
        always=True,
    ).arrays
    # lists and tuples are converted so that the computations below work, arrays
    # and pandas objects are used as they are
    effect = _check_complex(effect, "effect")
    variance = _check_complex(variance, "variance")
    effect, variance = (
        _to_float(np.asarray(v) if isinstance(v, (list, tuple)) else v)
        for v in (effect, variance)
    )
    # a single column is a 1-d sample, a Series for a one-column DataFrame
    effect, variance = (
        (v.iloc[:, 0] if isinstance(v, pd.DataFrame) else v[:, 0])
        if np.ndim(v) == 2 and v.shape[1] == 1
        else v
        for v in (effect, variance)
    )
    method = string_like(
        method_re, "method_re", options=("iterated", "pm", "chi2", "dl"), lower=True
    )
    k = len(effect)
    # one study has the right fixed and random effect and normal intervals if
    # tau2 is iterated from 0, the other estimates of tau2 and t give nan
    if (
        k == 1
        and method in ("iterated", "pm")
        and not use_t
        and not kwds.get("tau2_start")
        and np.all(np.isfinite(effect) & np.isfinite(variance))
        and np.all(np.asarray(variance) > 0)
    ):
        warnings.warn(
            "combine_effects with a single study is deprecated and will raise a "
            "ValueError in statsmodels 0.18. tau2 is set to 0, and h2, i2 and the "
            "results with estimated scale are nan. Pass at least two studies.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    elif k < 2:
        raise ValueError(f"combine_effects needs at least two samples, got {k}")
    if row_names is None:
        row_names = list(range(k))
    if _is_deprecated_alpha(alpha):
        error = "ValueError" if is_float_like(alpha) else "TypeError"
        warnings.warn(
            "An alpha that is not a float in (0, 1) is deprecated and will raise a "
            f"{error} in statsmodels 0.18. It is ignored, combine_effects does not "
            "use alpha. Pass alpha to the methods of the results, such as conf_int.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        alpha = 0.05
    alpha = float_like(alpha, "alpha")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
    if np.any(np.asarray(variance) < 0):
        raise ValueError(
            "variance estimates must be non-negative, got negative values"
        )
    crit = stats.norm.isf(alpha / 2)

    # alias for initial version
    eff = effect
    var_eff = variance
    sd_eff = np.sqrt(var_eff)

    # fixed effects computation

    weights_fe = 1 / var_eff  # no bias correction ?
    w_total_fe = weights_fe.sum(axis=0)
    weights_rel_fe = weights_fe / w_total_fe

    eff_w_fe = weights_rel_fe * eff
    mean_effect_fe = eff_w_fe.sum()
    var_eff_w_fe = 1 / w_total_fe
    sd_eff_w_fe = np.sqrt(var_eff_w_fe)

    # random effects computation

    # Recenter the residuals to correct rounding of the weighted mean at a
    # large common offset without changing the reported mean.
    residual = eff - mean_effect_fe
    residual = residual - (weights_rel_fe * residual).sum()
    q = (weights_fe * residual**2).sum(axis=0)
    df = k - 1
    if method in ("iterated", "pm"):
        tau2, _ = _fit_tau_iterative(eff, var_eff, **kwds)
    else:  # method in ["chi2", "dl"]
        c = w_total_fe - (weights_fe**2).sum() / w_total_fe
        # DerSimonian-Laird estimate is truncated at zero
        tau2 = np.maximum(0, (q - df) / c)

    weights_re = 1 / (var_eff + tau2)  # no  bias_correction ?
    w_total_re = weights_re.sum(axis=0)
    weights_rel_re = weights_re / weights_re.sum(axis=0)

    eff_w_re = weights_rel_re * eff
    mean_effect_re = eff_w_re.sum()
    var_eff_w_re = 1 / w_total_re
    sd_eff_w_re = np.sqrt(var_eff_w_re)
    # ci_low_eff_re = mean_effect_re - crit * sd_eff_w_re
    # ci_upp_eff_re = mean_effect_re + crit * sd_eff_w_re

    scale_hksj_re = (weights_re * (eff - mean_effect_re) ** 2).sum() / df
    scale_hksj_fe = (weights_fe * (eff - mean_effect_fe) ** 2).sum() / df
    var_hksj_re = (weights_rel_re * (eff - mean_effect_re) ** 2).sum() / df
    var_hksj_fe = (weights_rel_fe * (eff - mean_effect_fe) ** 2).sum() / df

    res = CombineResults(**locals())
    return res


def _fit_tau_iterative(eff, var_eff, tau2_start=0, atol=1e-5, maxiter=50):
    """
    Paule-Mandel iterative estimate of between random effect variance

    implementation follows DerSimonian and Kacker 2007 Appendix 8
    see also Kacker 2004

    Parameters
    ----------
    eff : ndarray
        Effect sizes.
    var_eff : ndarray
        Variance of effect sizes.
    tau2_start : float, optional
        Starting value for iteration.
    atol : float, optional
        Convergence tolerance for absolute value of estimating equation.
        Default is 1e-5.
    maxiter : int, optional
        Maximum number of iterations.

    Returns
    -------
    tau2 : float
        Estimate of random effects variance tau squared.
    converged : bool
        True if iteration has converged.
    """
    tau2_start = float_like(tau2_start, "tau2_start")
    if tau2_start < 0:
        # a start that keeps all weights positive found the solution before,
        # a start further below could return 0 instead of the solution
        if not -tau2_start < np.min(np.asarray(var_eff)):
            raise ValueError(f"tau2_start must be non-negative, got {tau2_start}")
        warnings.warn(
            "A negative tau2_start is deprecated and will raise a ValueError in "
            "statsmodels 0.18. The iteration starts at 0. Pass a non-negative "
            "tau2_start.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        tau2_start = 0.0
    tau2 = tau2_start
    k = eff.shape[0]
    converged = False
    for _ in range(maxiter):
        w = 1 / (var_eff + tau2)
        m = w.dot(eff) / w.sum(axis=0)
        resid_sq = (eff - m) ** 2
        q_w = w.dot(resid_sq)
        # estimating equation
        ee = q_w - (k - 1)
        if np.allclose(ee, 0, atol=atol):
            if tau2 > 0 and ee < 0:
                w0 = 1 / var_eff
                m0 = w0.dot(eff) / w0.sum(axis=0)
                if w0.dot((eff - m0) ** 2) <= k - 1:
                    tau2 = 0.0
            converged = True
            break
        if ee < 0 and tau2 == 0:
            converged = True
            break
        # update tau2
        denom = (w**2).dot(resid_sq)
        if denom == 0:
            tau2 = 0.0
            continue
        delta = ee / denom
        tau2 = max(0.0, tau2 + delta)

    return tau2, converged


def _fit_tau_mm(eff, var_eff, weights):
    """
    One-step method of moment estimate of between random effect variance

    implementation follows Kacker 2004 and DerSimonian and Kacker 2007 eq. 6

    Parameters
    ----------
    eff : ndarray
        Effect sizes.
    var_eff : ndarray
        Variance of effect sizes.
    weights : ndarray
        Weights for estimating overall weighted mean.

    Returns
    -------
    tau2 : float
        Estimate of random effects variance tau squared.
    """
    w = weights

    m = w.dot(eff) / w.sum(axis=0)
    resid_sq = (eff - m) ** 2
    q_w = w.dot(resid_sq)
    w_t = w.sum()
    expect = w.dot(var_eff) - (w**2).dot(var_eff) / w_t
    denom = w_t - (w**2).sum() / w_t
    # moment estimate from estimating equation, truncated at zero
    tau2 = np.maximum(0, (q_w - expect) / denom)

    return tau2


def _fit_tau_iter_mm(eff, var_eff, tau2_start=0, atol=1e-5, maxiter=50):
    """
    Iterated method of moment estimate of between random effect variance

    This repeatedly estimates tau, updating weights in each iteration
    see two-step estimators in DerSimonian and Kacker 2007

    Parameters
    ----------
    eff : ndarray
        Effect sizes.
    var_eff : ndarray
        Variance of effect sizes.
    tau2_start : float, optional
        Starting value for iteration.
    atol : float, optional
        Convergence tolerance for change in tau2 estimate between iterations.
        Default is 1e-5.
    maxiter : int, optional
        Maximum number of iterations.

    Returns
    -------
    tau2 : float
        Estimate of random effects variance tau squared.
    converged : bool
        True if iteration has converged.
    """
    tau2 = tau2_start
    converged = False
    for _ in range(maxiter):
        w = 1 / (var_eff + tau2)

        tau2_new = _fit_tau_mm(eff, var_eff, w)
        tau2_new = max(0, tau2_new)

        delta = tau2_new - tau2
        if np.allclose(delta, 0, atol=atol):
            converged = True
            break

        tau2 = tau2_new

    return tau2, converged
