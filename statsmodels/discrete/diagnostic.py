"""
Created on Wed Nov 18 15:17:58 2020

Author: Josef Perktold
License: BSD-3

"""

import warnings

import numpy as np

from statsmodels.discrete._diagnostics_count import (
    plot_probs,
    test_chisquare_prob,
    test_poisson_dispersion,
    test_poisson_zeroinflation_broek,
    test_poisson_zeroinflation_jh,
    test_poisson_zeros,
)
from statsmodels.stats.diagnostic_gen import test_chisquare_binning
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools.sm_exceptions import ModelWarning


class CountDiagnostic:
    """
    Diagnostic and specification tests and plots for count models

    Status: experimental.

    Parameters
    ----------
    results : Results instance
        Results instance of a fitted count model.
    y_max : int, optional
        Largest count to include when computing predicted probabilities for
        counts. Default is the largest observed count.

    """

    def __init__(self, results, y_max=None):
        self.results = results
        self.y_max = y_max

    @cache_readonly
    def probs_predicted(self):
        """
        Predicted probabilities of the counts for each observation

        Returns
        -------
        ndarray
            Array with observations in rows and the counts 0, ..., `y_max`
            in columns. The counts go up to the largest observed count if
            `y_max` is None.
        """
        if self.y_max is not None:
            kwds = {"y_values": np.arange(self.y_max + 1)}
        else:
            kwds = {}
        return self.results.predict(which="prob", **kwds)

    def test_chisquare_prob(self, bin_edges=None, method=None):
        """
        Moment test for binned probabilities using OPG

        Parameters
        ----------
        bin_edges : array_like, optional
            This defines which counts are included in the test on frequencies
            and how counts are combined in bins.
            The default if bin_edges is None will change in future.
            See Notes and Example sections below.
        method : str, optional
            Currently only `method = "opg"` is available.
            If method is None, the OPG will be used, but the default might
            change in future versions.
            See Notes section below.

        Returns
        -------
        ChisquareProbResult
            See :class:`~statsmodels.discrete._diagnostics_count.ChisquareProbResult`
            for a description of the attributes.

        Notes
        -----
        Warning: The current default can have many empty or nearly empty bins.
        The default number of bins is given by max(endog).
        Currently it is recommended to limit the number of bins explicitly,
        see Examples below.
        Binning will change in future and automatic binning will be added.

        Currently only the outer product of gradient, OPG, method is
        implemented. In many case, the OPG version of a specification test
        overrejects in small samples.
        Specialized tests that use observed or expected information matrix
        often have better small sample properties.
        The default method will change if better methods are added.

        Examples
        --------
        The following call is a test for the probability of zeros
        `test_chisquare_prob(bin_edges=np.arange(3))`

        `test_chisquare_prob(bin_edges=np.arange(10))` tests the hypothesis
        that the frequencies for counts up to 7 correspond to the estimated
        Poisson distributions.
        In this case, edges are 0, ..., 9 which defines 9 bins for
        counts 0 to 8. The last bin is dropped, so the joint test hypothesis is
        that the observed aggregated frequencies for counts 0 to 7 correspond
        to the model prediction for those frequencies. Predicted probabilities
        Prob(y_i = k | x) are aggregated over observations ``i``.

        """
        kwds = {}
        if bin_edges is not None:
            # TODO: verify upper bound, we drop last bin (may be open, inf)
            kwds["y_values"] = np.arange(bin_edges[-2] + 1)
        probs = self.results.predict(which="prob", **kwds)
        res = test_chisquare_prob(
            self.results, probs, bin_edges=bin_edges
        )
        return res

    def plot_probs(self, label="predicted", upp_xlim=None, fig=None):
        """
        Plot observed versus predicted frequencies for entire sample

        Parameters
        ----------
        label : str, optional
            Label used for the predicted frequencies in the plot legend.
        upp_xlim : int, optional
            If provided, the xlim of the first two subplots is set to
            (0, upp_xlim), otherwise the matplotlib default is used.
        fig : matplotlib.figure.Figure, optional
            If provided, then the axes will be added to it in a (3, 1)
            subplot grid, otherwise a matplotlib figure instance is created.

        Returns
        -------
        Figure
            The figure contains 3 subplots with probabilities, cumulative
            probabilities and a PP-plot.
        """
        probs_predicted = self.probs_predicted.sum(0)
        k_probs = len(probs_predicted)
        freq = np.bincount(self.results.model.endog.astype(int), minlength=k_probs)[
            :k_probs
        ]
        fig = plot_probs(freq, probs_predicted, label=label, upp_xlim=upp_xlim, fig=fig)
        return fig


class PoissonDiagnostic(CountDiagnostic):
    """
    Diagnostic and specification tests and plots for Poisson models

    Status: experimental.

    Parameters
    ----------
    results : PoissonResults instance
        Results instance of a fitted Poisson model.
    y_max : int, optional
        Largest count to include when computing predicted probabilities for
        counts. Default is the largest observed count.
    """

    def __init__(self, results, y_max=None):
        super().__init__(results, y_max=y_max)

    def test_dispersion(self):
        """
        Test for excess (over or under) dispersion in Poisson

        Returns
        -------
        DispersionResults
            See :class:`~statsmodels.discrete._diagnostics_count.DispersionResults`
            for a description of the attributes.

        Notes
        -----
        .. versionchanged:: 0.16.0

           The "CT nb1" test regresses on a constant. Before, it was the same
           as the "CT nb2" test.
        """
        res = test_poisson_dispersion(self.results)
        return res

    def test_poisson_zeroinflation(self, method="prob", exog_infl=None):
        """
        Test for excess zeros, zero inflation or deflation

        Parameters
        ----------
        method : str, optional
            Three methods are available for the test:

             - "prob" : moment test for the probability of zeros
             - "broek" : score test against zero inflation with or without
                explanatory variables for inflation

        exog_infl : array_like, optional
            Optional explanatory variables under the alternative of zero
            inflation, or deflation. Only used if method is "broek".

        Returns
        -------
        ZeroModificationTestResult or ZeroinflationJHResult
            The test result. A
            :class:`~statsmodels.discrete._diagnostics_count.ZeroModificationTestResult`
            is returned if `method` is "prob", or if `method` is "broek" and
            `exog_infl` is not provided. Otherwise, a
            :class:`~statsmodels.discrete._diagnostics_count.ZeroinflationJHResult`
            is returned.

        Notes
        -----
        If method = "prob", then the moment test of He et al [1]_ is used based
        on the explicit formula in Tang and Tang [2]_.

        If method = "broek" and exog_infl is None, then the test by Van den
        Broek [3]_ is used. This is a score test against an alternative of
        constant zero inflation or deflation.

        If method = "broek" and exog_infl is provided, then the extension of
        the broek test to varying zero inflation or deflation by Jansakul and
        Hinde [4]_ is used.

        Warning: The Broek and the Jansakul and Hinde tests are not numerically
        stable when the probability of zeros in Poisson is small, i.e., if the
        conditional means of the estimated Poisson distribution are large.
        In these cases, p-values will not be accurate.

        References
        ----------
        .. [1] He, Hua, Hui Zhang, Peng Ye, and Wan Tang. 2019. “A Test of
               Inflated Zeros for Poisson Regression Models.” Statistical
               Methods in Medical Research 28 (4): 1157-69.
               https://doi.org/10.1177/0962280217749991.

        .. [2] Tang, Yi, and Wan Tang. 2018. “Testing Modified Zeros for
               Poisson Regression Models.” Statistical Methods in Medical
               Research, September. https://doi.org/10.1177/0962280218796253.

        .. [3] Broek, Jan van den. 1995. “A Score Test for Zero Inflation in a
               Poisson Distribution.” Biometrics 51 (2): 738-43.
               https://doi.org/10.2307/2532959.

        .. [4] Jansakul, N., and J. P. Hinde. 2002. “Score Tests for
               Zero-Inflated Poisson Models.” Computational Statistics & Data
               Analysis 40 (1): 75-96.
               https://doi.org/10.1016/S0167-9473(01)00104-9.
        """
        if method == "prob":
            if exog_infl is not None:
                warnings.warn(
                    'exog_infl is only used if method = "broek"',
                    ModelWarning,
                    stacklevel=2,
                )
            res = test_poisson_zeros(self.results)
        elif method == "broek":
            if exog_infl is None:
                res = test_poisson_zeroinflation_broek(self.results)
            else:
                exog_infl = np.asarray(exog_infl)
                if exog_infl.ndim == 1:
                    exog_infl = exog_infl[:, None]
                res = test_poisson_zeroinflation_jh(self.results, exog_infl=exog_infl)

        return res

    def _chisquare_binned(
        self,
        sort_var=None,
        bins=10,
        k_max=None,
        df=None,
        sort_method="quicksort",
        frac_upp=0.1,
        alpha_nc=0.05,
    ):
        """
        Hosmer-Lemeshow style test for count data

        Note, this does not take into account that parameters are estimated.
        The distribution of the test statistic is only an approximation.

        This corresponds to the Hosmer-Lemeshow type test for an ordinal
        response variable. The outcome space y = k is partitioned into bins
        and treated as ordinal variable.
        The observations are split into approximately equal sized groups
        of observations sorted according to ``sort_var``.

        Parameters
        ----------
        sort_var : array_like, optional
            1-dimensional array used for sorting observations into bins.
            If None, the linear predictor, ``results.predict(which="lin")``,
            is used.
        bins : int, optional
            Number of bins used for the Hosmer-Lemeshow type grouping.
        k_max : int, optional
            Largest count included before the upper tail is truncated into
            a single bin. If None, it is chosen so that approximately
            `frac_upp` of the observations fall in the truncated upper bin.
        df : int, optional
            Degrees of freedom of the chi-square distribution used for the
            test. If None, it is computed from the number of bins and
            counts.
        sort_method : str, optional
            Sorting method used by :func:`numpy.argsort` when binning by
            `sort_var`.
        frac_upp : float, optional
            Fraction of observations used to determine the truncation point
            of the upper tail when `k_max` is None.
        alpha_nc : float, optional
            Significance level used in the computation of the noncentrality
            parameter confidence interval.

        Returns
        -------
        ChisquareBinningResult
            See
            :class:`~statsmodels.stats.diagnostic_gen.ChisquareBinningResult`
            for a description of the attributes.
        """

        if sort_var is None:
            sort_var = self.results.predict(which="lin")

        endog = self.results.model.endog
        # not sure yet how this is supposed to work
        # max_count = endog.max * 2
        # no option for max count in predict
        # counts = (endog == np.arange(max_count)).astype(int)
        expected = self.results.predict(which="prob")
        counts = (endog[:, None] == np.arange(expected.shape[1])).astype(int)

        # truncate upper tail
        if k_max is None:
            nobs = len(endog)
            icumcounts_sum = nobs - counts.sum(0).cumsum(0)
            k_max = np.argmax(icumcounts_sum < nobs * frac_upp) - 1
        expected = expected[:, :k_max]
        counts = counts[:, :k_max]
        # we should correct for or include truncated upper bin
        # inplace modification, we cannot reuse expected and counts anymore
        expected[:, -1] += 1 - expected.sum(1)
        counts[:, -1] += 1 - counts.sum(1)

        # TODO: what's the correct df, same as for multinomial/ordered ?
        res = test_chisquare_binning(
            counts,
            expected,
            sort_var=sort_var,
            bins=bins,
            df=df,
            ordered=True,
            sort_method=sort_method,
            alpha_nc=alpha_nc,
        )
        return res
