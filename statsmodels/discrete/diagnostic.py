"""
Created on Wed Nov 18 15:17:58 2020

Author: Josef Perktold
License: BSD-3

"""

import warnings

import numpy as np
import pandas as pd

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.discrete._diagnostics_count import (
    plot_probs,
    test_chisquare_prob,
    test_poisson_dispersion,
    test_poisson_zeroinflation_broek,
    test_poisson_zeroinflation_jh,
    test_poisson_zeros,
)
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._validation import array_like, match_by_labels
from statsmodels.tools.sm_exceptions import (
    ModelWarning,
    _stacklevel_outside_statsmodels,
)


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

        An ndarray with the observations in rows and the counts 0, ...,
        `y_max` in columns. The counts go up to the largest observed count
        if `y_max` is None.
        """
        if self.y_max is not None:
            kwds = {"y_values": np.arange(self.y_max + 1)}
        else:
            kwds = {}
        # the results without the wrapper predict arrays
        results = getattr(self.results, "_results", self.results)
        return np.asarray(results.predict(which="prob", **kwds))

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
        method : {"opg"}, optional
            Currently only `method = "opg"` is available.
            If method is None, the OPG will be used, but the default might
            change in future versions.
            See Notes section below.

            .. versionchanged:: 0.16.0

               Any other value is ignored and warns with a ``FutureWarning``.
               It will raise a ``ValueError`` after statsmodels 0.18 is
               released.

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
        Fit a Poisson model to simulated data:

        >>> import numpy as np
        >>> import statsmodels.api as sm
        >>> rng = np.random.default_rng(12345)
        >>> exog = sm.add_constant(rng.uniform(size=500))
        >>> endog = rng.poisson(np.exp(exog @ [0.5, 1.0]))
        >>> res = sm.Poisson(endog, exog).fit(disp=False)
        >>> dia = res.get_diagnostic()

        The following call is a test for the probability of zeros:

        >>> zeros = dia.test_chisquare_prob(bin_edges=np.arange(3))
        >>> round(zeros.statistic, 3), round(zeros.pvalue, 3), zeros.df
        (0.672, 0.412, 1)

        `test_chisquare_prob(bin_edges=np.arange(10))` tests the hypothesis
        that the frequencies for counts up to 7 correspond to the estimated
        Poisson distributions.
        In this case, edges are 0, ..., 9 which defines 9 bins for
        counts 0 to 8. The last bin is dropped, so the joint test hypothesis is
        that the observed aggregated frequencies for counts 0 to 7 correspond
        to the model prediction for those frequencies. Predicted probabilities
        Prob(y_i = k | x) are aggregated over observations ``i``.

        >>> counts = dia.test_chisquare_prob(bin_edges=np.arange(10))
        >>> round(counts.statistic, 3), round(counts.pvalue, 3), counts.df
        (7.968, 0.437, 8)

        """
        from statsmodels.tools._validation import string_like

        if method is not None:
            try:
                string_like(method, "method", options=("opg",))
            except (TypeError, ValueError):
                warnings.warn(
                    'method is ignored, only method="opg" is available. '
                    "Any other value will raise a ValueError after "
                    "statsmodels 0.18 is released.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
        kwds = {}
        if bin_edges is not None:
            # the last bin, which may be open (inf), is dropped in the test
            kwds["y_values"] = np.arange(bin_edges[-2] + 1)
        results = getattr(self.results, "_results", self.results)
        probs = np.asarray(results.predict(which="prob", **kwds))
        res = test_chisquare_prob(
            self.results, probs, bin_edges=bin_edges
        )
        return res

    def plot_probs(self, label="predicted", upp_xlim=None, fig=None):
        """
        Plot observed versus predicted frequencies for entire sample

        Parameters
        ----------
        label : str, tuple of str or list of str, optional
            Label used for the predicted frequencies in the plot legend. If it
            is a tuple or a list of two strings, then they are the labels of
            the observed and the predicted frequencies, in this order.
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

        Notes
        -----
        The plots show the observed relative frequencies of the counts and
        the predicted probabilities averaged over the observations.

        .. versionchanged:: 0.16.0

           Before, the observed numbers of counts and the predicted
           probabilities summed over the observations were plotted. The
           titles of the plots say probabilities, and the PP-plot compared
           them to a reference line on the scale of probabilities.
        """
        probs_predicted = self.probs_predicted.mean(0)
        k_probs = len(probs_predicted)
        endog = self.results.model.endog
        counts = np.bincount(endog.astype(int), minlength=k_probs)[:k_probs]
        freq = counts / len(endog)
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
        method : {"prob", "broek"}, optional
            Two methods are available for the test:

             - "prob" : moment test for the probability of zeros
             - "broek" : score test against zero inflation with or without
                explanatory variables for inflation

            .. versionchanged:: 0.16.0

               Any other value raises a ``ValueError``. Before, it raised an
               ``UnboundLocalError``.

        exog_infl : array_like, optional
            Optional explanatory variables under the alternative of zero
            inflation, or deflation. Only used if method is "broek". The index
            of a pandas object is matched to the row labels of the model, see
            :ref:`labelled_inputs`.

            .. versionchanged:: 0.16.0

               A pandas object was paired with the rows by position.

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

        .. versionchanged:: 0.16.0

           Complex ``exog_infl`` with a nonzero imaginary part is deprecated and gives a
           ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
           released.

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
        from statsmodels.tools._validation import string_like

        method = string_like(method, "method", options=("prob", "broek"))
        if method == "prob":
            if exog_infl is not None:
                warnings.warn(
                    'exog_infl is only used if method = "broek"',
                    ModelWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
            res = test_poisson_zeros(self.results)
        elif method == "broek":
            if exog_infl is None:
                res = test_poisson_zeroinflation_broek(self.results)
            else:
                if isinstance(exog_infl, (pd.Series, pd.DataFrame)):
                    exog_infl = match_by_labels(
                        exog_infl,
                        names=["exog_infl"],
                        func=f"{type(self).__name__}.test_poisson_zeroinflation",
                        reference=self.results.model.data.row_labels,
                        reference_name="the rows of the model",
                        stacklevel=None,
                    ).arrays[0]
                exog_infl = array_like(
                    exog_infl,
                    "exog_infl",
                    dtype=np.floating,
                    mindim=2,
                    allow_complex=False,
                )
                res = test_poisson_zeroinflation_jh(self.results, exog_infl=exog_infl)

        return res


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "test_chisquare_binning": (
            "statsmodels.stats.diagnostic_gen:test_chisquare_binning"
        ),
    },
)
