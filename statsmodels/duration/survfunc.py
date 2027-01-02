import numpy as np
import pandas as pd
from scipy.stats.distributions import chi2, norm

from statsmodels.graphics import utils
from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import array_like, string_like
from statsmodels.tools._validation.labels import _match_to_first


def _calc_survfunc_right(time, status, weights=None, entry=None, compress=True,
                         retall=True):
    """
    Calculate the survival function and its standard error for a
    single group

    Parameters
    ----------
    time : array_like
        An array of times (censoring times or event times)
    status : array_like
        Status at the event time, status==1 is the 'event'
        (e.g., death, failure), meaning that the event occurs at the
        given value in `time`; status==0 indicates that censoring
        has occurred, meaning that the event occurs after the given
        value in `time`.
    weights : array_like, optional
        Optional frequency weights
    entry : array_like, optional
        An array of entry times for handling left truncation (the
        subject is not in the risk set on or before the entry time)
    compress : bool, optional
        If True, only times at which an event occurred are retained
        in the returned arrays.
    retall : bool, optional
        If True, all computed results (including the standard
        error) are returned.  If False, only `sp`, `utime`, `rtime`,
        `n`, and `d` are returned.

    Returns
    -------
    sp : ndarray
        The estimated survival probabilities
    se : ndarray
        The standard errors for the values in `sp`.  Only returned
        if `retall` is True.
    utime : ndarray
        The unique times at which the survival function is estimated
    rtime : ndarray
        The rank (0, 1, 2, ...) of each observed time among the
        unique times
    n : ndarray
        The size of the risk set just prior to each time in `utime`
    d : ndarray
        The number of events at each time in `utime`
    """

    # Convert the unique times to ranks (0, 1, 2, ...)
    if entry is None:
        utime, rtime = np.unique(time, return_inverse=True)
    else:
        tx = np.concatenate((time, entry))
        utime, rtime = np.unique(tx, return_inverse=True)
        rtime = rtime[0:len(time)]

    # Number of deaths at each unique time.
    ml = len(utime)
    if weights is None:
        d = np.bincount(rtime, weights=status, minlength=ml)
    else:
        d = np.bincount(rtime, weights=status*weights, minlength=ml)

    # Size of risk set just prior to each event time.
    if weights is None:
        n = np.bincount(rtime, minlength=ml)
    else:
        n = np.bincount(rtime, weights=weights, minlength=ml)
    if entry is not None:
        n = np.cumsum(n) - n
        rentry = np.searchsorted(utime, entry, side="left")
        if weights is None:
            n0 = np.bincount(rentry, minlength=ml)
        else:
            n0 = np.bincount(rentry, weights=weights, minlength=ml)
        n0 = np.cumsum(n0) - n0
        n = n0 - n
    else:
        n = np.cumsum(n[::-1])[::-1]

    # Only retain times where an event occurred.
    if compress:
        ii = np.flatnonzero(d > 0)
        d = d[ii]
        n = n[ii]
        utime = utime[ii]

    # The survival function probabilities.  Everyone at risk fails when n
    # equals d. With fractional weights and entry times n is a difference of
    # cumulative sums and equals d only up to rounding.
    sp = 1 - d / n.astype(np.float64)
    ii = (sp < 1e-16) | np.isclose(n, d, rtol=1e-12, atol=0)
    sp[ii] = 1e-16
    sp = np.log(sp)
    sp = np.cumsum(sp)
    sp = np.exp(sp)
    sp[ii] = 0

    if not retall:
        return sp, utime, rtime, n, d

    # Standard errors, Greenwood's formula.  With frequency weights n and d
    # are weighted counts, so integer weights give the standard errors of
    # the data with each row repeated by its weight.
    denom = n * (n - d)
    denom = np.clip(denom, 1e-12, np.inf)
    se = d / denom.astype(np.float64)
    se[ii | (n == 0)] = np.nan
    se = np.cumsum(se)
    se = np.sqrt(se)
    locs = np.isfinite(se) | (sp != 0)
    se[locs] *= sp[locs]
    se[~locs] = np.nan

    return sp, se, utime, rtime, n, d


def _calc_incidence_right(time, status, weights=None):
    """
    Calculate the cumulative incidence function and its standard error

    Parameters
    ----------
    time : array_like
        An array of times (censoring times or event times)
    status : array_like
        If status >= 1 indicates which event occurred at time t.  If
        status = 0, the subject was censored at time t.
    weights : array_like, optional
        Optional frequency weights

    Returns
    -------
    ip : list of ndarray
        ip[k-1] contains the estimated cumulative incidence rates
        for outcome k=1, 2, ...
    se : list of ndarray or None
        The standard errors for the values in `ip`.  None if
        `weights` is provided.
    utime : ndarray
        The unique times at which the incidence rates are estimated
    """

    # Calculate the all-cause survival function.
    status0 = (status >= 1).astype(np.float64)
    sp, utime, rtime, n, d = _calc_survfunc_right(time, status0, weights,
                                                  compress=False, retall=False)

    ngrp = int(status.max())

    # Number of cause-specific deaths at each unique time.
    d = []
    for k in range(ngrp):
        status0 = (status == k + 1).astype(np.float64)
        if weights is None:
            d0 = np.bincount(rtime, weights=status0, minlength=len(utime))
        else:
            d0 = np.bincount(rtime, weights=status0*weights,
                             minlength=len(utime))
        d.append(d0)

    # The cumulative incidence function probabilities.
    ip = []
    sp0 = np.r_[1, sp[:-1]] / n
    for k in range(ngrp):
        ip0 = np.cumsum(sp0 * d[k])
        ip.append(ip0)

    # The standard error of the cumulative incidence function.
    if weights is not None:
        return ip, None, utime
    se = []
    da = sum(d)
    # The Greenwood terms of the all-cause survival function.  If everyone at
    # risk fails, which can only happen at the last time, the term is
    # infinite, but it is multiplied by the square of the change of the
    # incidence after that time, which is zero.
    rg = np.divide(da, n * (n - da), out=np.zeros(len(n)), where=n > da)
    for k in range(ngrp):

        v = ip[k]**2 * np.cumsum(rg)
        v -= 2 * ip[k] * np.cumsum(ip[k] * rg)
        v += np.cumsum(ip[k]**2 * rg)

        ra = (n - d[k]) * d[k] / n
        v += np.cumsum(sp0**2 * ra)

        ra = sp0 * d[k] / n
        v -= 2 * ip[k] * np.cumsum(ra)
        v += 2 * np.cumsum(ip[k] * ra)

        se.append(np.sqrt(v))

    return ip, se, utime


def _checkargs(time, status, entry, freq_weights, exog):

    if len(time) != len(status):
        raise ValueError("time and status must have the same length")

    if entry is not None and (len(entry) != len(time)):
        msg = "entry times and event times must have the same length"
        raise ValueError(msg)

    if entry is not None and np.any(entry >= time):
        msg = "Entry times must not occur on or after event times"
        raise ValueError(msg)

    if freq_weights is not None and (len(freq_weights) != len(time)):
        raise ValueError("weights, time and status must have the same length")

    if exog is not None and (exog.shape[0] != len(time)):
        raise ValueError("the rows of exog should align with time")


def _check_exog_finite(exog):
    # The proportional hazards regressions drop the rows with NaN, but the
    # kernel weights need every row, so missing values are not supported
    if not np.isfinite(exog).all():
        raise ValueError(
            "exog contains NaN or infinite values. Missing values are not "
            "supported; remove the observations with missing values first."
        )


class CumIncidenceRight:
    """
    Estimation and inference for a cumulative incidence function

    If J = 1, 2, ... indicates the event type, the cumulative
    incidence function for cause j is:

    I(t, j) = P(T <= t and J=j)

    Only right censoring is supported.  If frequency weights are provided,
    the point estimate is returned without a standard error.

    Parameters
    ----------
    time : array_like
        An array of times (censoring times or event times)
    status : array_like
        If status >= 1 indicates which event occurred at time t.  If
        status = 0, the subject was censored at time t.
    title : str, optional
        Optional title used for plots and summary output.
    freq_weights : array_like, optional
        Optional frequency weights.  With `exog`, they are only used to
        average the local estimates, see Notes.

        .. versionchanged:: 0.16.0

           With `exog`, each weight is used for its own observation. Before,
           the weights were used in the order of the observations sorted by
           time, which changed the estimate unless `time` was sorted.

       Complex ``time`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    exog : array_like, optional
        Optional, if present used to account for violation of
        independent censoring.  Missing values are not supported: exog
        must not contain NaN or infinite values.

        .. versionchanged:: 0.16.0

           With tied times, the local estimates use the weighted numbers at
           risk and of failures at each time. Before, the number at risk at
           a tied time only included the last of the tied observations, so
           that the estimates were too large and could exceed 1.

        .. versionchanged:: 0.16.0

           NaN or infinite values (including ``pd.NA``) in exog raise a
           ``ValueError``. Before, ``dimred=True`` raised an unclear
           ``ValueError`` for NaN and a ``MissingDataError`` for infinite
           values, and ``dimred=False`` returned cumulative incidences that
           were NaN, or 0 with ``kernel="product"``.
    bw_factor : float, optional
        Band-width multiplier for kernel-based estimation.  Only
        used if exog is provided.  See Notes for the bandwidth of each
        kernel.
    dimred : bool, optional
        If True, proportional hazards regression models are used to
        reduce exog to two columns by predicting overall events and
        censoring in two separate models.  The kernel weights of every
        cause use these two columns.  If False, exog is used
        directly for calculating kernel weights without dimension
        reduction.

        .. versionchanged:: 0.16.0

           The two models are fit to the events of any cause and to the
           censoring. Before, they were fit to the events of the first cause
           and to the censoring or the events of any other cause, so that
           with two or more causes the estimates change. With one cause, the
           estimates are unchanged.
    kernel : {"sum", "product"}, optional
        The kernel for kernel-based estimation, the sum (the default) or
        the product of a Gaussian kernel in each predictor.  Only used if
        exog is provided.  See Notes.

        .. versionadded:: 0.16.0

    Attributes
    ----------
    times : ndarray
        The distinct times at which the incidence rates are estimated
    cinc : list of ndarray
        cinc[k-1] contains the estimated cumulative incidence rates
        for outcome k=1,2,...
    cinc_se : list of ndarray, ndarray or None
        The standard errors for the values in `cinc`.  Not available with
        frequency weights, when it is None, or with exog, when it is an
        array of NaN with a row for each cause.

        .. versionchanged:: 0.16.0

           If everyone at risk fails at the last time, the standard errors
           at that time are finite. Before, they were NaN.

    Notes
    -----
    When exog is provided, a local estimate of the cumulative incidence
    rate around each point is provided, and these are averaged to
    produce an estimate of the marginal cumulative incidence
    functions.  The procedure is analogous to that described in Zeng
    (2004) for estimation of the marginal survival function.  The
    approach removes bias resulting from dependent censoring when the
    censoring becomes independent conditioned on the columns of exog.

    The local estimates weight each observation by a kernel of the
    differences ``d1, ..., dp`` between its predictors and the predictors
    of the point.  The predictors are two standardized risk scores if
    dimred is True, and the p columns of exog otherwise.
    ``kernel="sum"`` uses ``exp(-d1**2 / h**2) + ... + exp(-dp**2 / h**2)``,
    the sum of a Gaussian kernel in each predictor, with bandwidth
    ``h = bw_factor * n**(-1/3)``, where n is the number of observations.
    ``kernel="product"`` divides the columns of exog by their standard
    deviations if dimred is False, and uses
    ``exp(-(d1**2 + ... + dp**2) / h**2)``, the product of the Gaussian
    kernels, with bandwidth ``h = bw_factor * n**(-1/(4 + p))``.
    See `SurvfuncRight` for the connection to Zeng (2004) and the
    trade-off between the two kernels.  The smaller bandwidths of Zeng
    (2004), multiples of ``n**(-1/3)``, are the undersmoothing needed for
    root-n inference on the averaged estimate, and with exog these
    estimates report no standard errors (`cinc_se` is NaN).

    With exog, the frequency weights are only used to average the local
    estimates.  They do not change the kernel weights, the bandwidth or the
    proportional hazards regressions, so integer weights do not give the
    same estimate as repeating each row.

    .. deprecated:: 0.16.0

       Series or DataFrames `status`, `freq_weights` and `exog` are paired
       with `time` by position, with a ``LabelMatchingWarning`` where
       matching them by label would change the result. After statsmodels
       0.18 is released, their index is matched to the index of `time`, as
       it is now with the option ``future.match_labels`` (see
       :ref:`labelled_inputs`).

    References
    ----------
    The Stata stcompet procedure:
        http://www.stata-journal.com/sjpdf.html?articlenum=st0059

    Dinse, G. E. and M. G. Larson. 1986. A note on semi-Markov models
    for partially censored data. Biometrika 73: 379-386.

    Marubini, E. and M. G. Valsecchi. 1995. Analysing Survival Data
    from Clinical Trials and Observational Studies. Chichester, UK:
    John Wiley & Sons.

    D. Zeng (2004).  Estimating marginal survival function by
    adjusting for dependent censoring using many covariates.  Annals
    of Statistics 32:4.
    https://arxiv.org/pdf/math/0409180.pdf
    """

    def __init__(
            self,
            time,
            status,
            title=None,
            freq_weights=None,
            exog=None,
            bw_factor=1.,
            dimred=True,
            *,
            kernel="sum",
    ):

        kernel = string_like(kernel, "kernel", options=("sum", "product"))
        # The rows of the other inputs are the observations of time
        status, freq_weights, exog = _match_to_first(
            time,
            status,
            freq_weights,
            exog,
            names=["time", "status", "freq_weights", "exog"],
            func="CumIncidenceRight",
        ).arrays
        time = self.time = array_like(time, "time", dtype=None, allow_complex=False)
        _checkargs(time, status, None, freq_weights, None)
        status = self.status = np.asarray(status)
        if freq_weights is not None:
            freq_weights = self.freq_weights = np.asarray(freq_weights)
        self.title = "" if not title else title

        if exog is not None:
            from ._kernel_estimates import _kernel_cumincidence
            exog = self.exog = array_like(exog, "exog", dtype=np.floating)
            _check_exog_finite(exog)
            x = _kernel_cumincidence(time, status, exog, freq_weights, dimred,
                                     kernel, bw_factor)
            self.times = x[0]
            self.cinc = x[1]
            self.cinc_se = np.full_like(x[1], np.nan)
            return

        x = _calc_incidence_right(time, status, freq_weights)
        self.cinc = x[0]
        self.cinc_se = x[1]
        self.times = x[2]


class SurvfuncRight:
    """
    Estimation and inference for a survival function

    The survival function S(t) = P(T > t) is the probability that an
    event time T is greater than t.

    This class currently only supports right censoring.

    Parameters
    ----------
    time : array_like
        An array of times (censoring times or event times)
    status : array_like
        Status at the event time, status==1 is the 'event'
        (e.g., death, failure), meaning that the event
        occurs at the given value in `time`; status==0
        indicates that censoring has occurred, meaning that
        the event occurs after the given value in `time`.
    entry : array_like, optional
        An array of entry times for handling left truncation (the
        subject is not in the risk set on or before the entry time)
    title : str, optional
        Optional title used for plots and summary output.
    freq_weights : array_like, optional
        Optional frequency weights.  With `exog`, they are only used to
        average the local estimates, see Notes.

        .. versionchanged:: 0.16.0

           With `exog`, each weight is used for its own observation. Before,
           the weights were used in the order of the observations sorted by
           time, which changed the estimate unless `time` was sorted.
    exog : array_like, optional
        Optional, if present used to account for violation of
        independent censoring.  Missing values are not supported: exog
        must not contain NaN or infinite values.

        .. versionchanged:: 0.16.0

           With tied times, the local estimates use the weighted numbers at
           risk and of failures at each time. Before, each of the tied
           observations had its own number at risk, so that the estimates
           depended on the order of the tied observations.

        .. versionchanged:: 0.16.0

           NaN or infinite values (including ``pd.NA``) in exog raise a
           ``ValueError``. Before, NaN raised an unclear ``IndexError``
           and infinite values a ``MissingDataError``.
    bw_factor : float, optional
        Band-width multiplier for kernel-based estimation.  Only used
        if exog is provided.  See Notes for the bandwidth of each kernel.
    kernel : {"sum", "product"}, optional
        The kernel for kernel-based estimation, the sum (the default) or
        the product of a Gaussian kernel in each of the two risk scores.
        Only used if exog is provided.  See Notes.

        .. versionadded:: 0.16.0

    Attributes
    ----------
    surv_prob : ndarray
        The estimated value of the survivor function at each time
        point in `surv_times`.
    surv_prob_se : ndarray
        The standard errors for the values in `surv_prob`, from Greenwood's
        formula.  Not available if exog is provided.

        .. versionchanged:: 0.16.0

           With ``freq_weights``, Greenwood's formula is used with the
           weighted counts, as without weights.  Previously Tsiatis'
           standard error of the cumulative hazard, which is on the log
           scale, was returned.

           At a time when everyone at risk fails the standard error is NaN
           and the survival probability 0, also if rounding makes the
           weighted counts of the risk set and of the events differ
           (fractional weights with ``entry``).
    surv_times : ndarray
        The points where the survival function changes.
    n_risk : ndarray
        The number of subjects at risk just before each time value in
        `surv_times`.  Not available if exog is provided.
    n_events : ndarray
        The number of events (e.g., deaths) that occur at each point
        in `surv_times`.  Not available if exog is provided.

    Notes
    -----
    If exog is None, the standard Kaplan-Meier estimator is used.  If
    exog is not None, a local estimate of the marginal survival
    function around each point is constructed, and these are then
    averaged.  This procedure gives an estimate of the marginal
    survival function that accounts for dependent censoring as long as
    the censoring becomes independent when conditioning on the
    covariates in exog.  See Zeng (2004) for details.

    The local estimate around a point is a Kaplan-Meier estimate in which
    each observation has a kernel weight.  Two proportional hazards
    regressions on exog, one for the events and one for the censoring,
    reduce exog to two risk scores (their linear predictors).  The kernel
    weight of an observation depends on the differences ``d1`` and ``d2``
    between its scores and the scores of the point:

    * ``kernel="sum"`` uses ``exp(-d1**2 / h**2) + exp(-d2**2 / h**2)``, the
      sum of a Gaussian kernel in each score, with bandwidth
      ``h = bw_factor * n**(-1/3)``, where n is the number of observations.
    * ``kernel="product"`` divides the two scores by their standard
      deviations, and uses ``exp(-(d1**2 + d2**2) / h**2)``, the product of
      the two Gaussian kernels, with bandwidth ``h = bw_factor * n**(-1/6)``.
      This is the rate ``n**(-1/(4 + d))`` for ``d = 2`` predictors, which
      balances the bias and the variance of the local estimates.

    Zeng (2004) uses the product kernel, on scores that are not
    standardized, with bandwidths that are multiples of ``n**(-1/3)``;
    ``bw_factor = n**(-1/6)`` gives that rate with ``kernel="product"``.
    That smaller bandwidth is the undersmoothing needed for root-n
    inference on the averaged estimate, and with exog these estimates
    report no standard errors (`surv_prob_se` is NaN).
    The sum kernel gives an observation that is close to the point in one
    score only about half of the largest weight, so its local estimates
    are not local in both scores at once.  In simulations with dependent
    censoring, the product kernel had a smaller bias over most of the
    curve, but more variance late in the curve, where few observations
    remain at risk, and the rate ``n**(-1/3)`` gave a larger error there
    than ``n**(-1/6)``.  The sum kernel averages over more neighbours,
    which gives it less variance, but in the middle of the curve its bias
    shrank only slowly as n grew.

    With exog, the frequency weights are only used to average the local
    estimates.  They do not change the kernel weights, the bandwidth or the
    proportional hazards regressions, so integer weights do not give the
    same estimate as repeating each row.

    .. versionchanged:: 0.16.0

       The arguments are converted to arrays before they are checked. Before,
       a list `exog` raised an ``AttributeError``, and with lists `time` and
       `entry`, an entry time on or after the event time was not detected.
       `exog` is converted to a floating dtype, so that a DataFrame whose
       columns have different dtypes, for example float64 and bool, works
       where it raised a ``TypeError``.

    .. versionchanged:: 0.16.0

       Complex ``time``, ``status``, ``entry`` or ``freq_weights`` with a nonzero
       imaginary part is deprecated and gives a ``FutureWarning``. It will raise a
       ``TypeError`` after statsmodels 0.18 is released.

    .. deprecated:: 0.16.0

       Series or DataFrames `status`, `entry`, `freq_weights` and `exog`
       are paired with `time` by position, with a ``LabelMatchingWarning``
       where matching them by label would change the result. After
       statsmodels 0.18 is released, their index is matched to the index
       of `time`, as it is now with the option ``future.match_labels`` (see
       :ref:`labelled_inputs`).

    References
    ----------
    D. Zeng (2004).  Estimating marginal survival function by
    adjusting for dependent censoring using many covariates.  Annals
    of Statistics 32:4.
    https://arxiv.org/pdf/math/0409180.pdf
    """

    # the value for objects pickled by statsmodels 0.15, which lack it
    freq_weights = None

    def __init__(self, time, status, entry=None, title=None,
                 freq_weights=None, exog=None, bw_factor=1., *,
                 kernel="sum"):

        kernel = string_like(kernel, "kernel", options=("sum", "product"))
        # The rows of the other inputs are the observations of time
        status, entry, freq_weights, exog = _match_to_first(
            time,
            status,
            entry,
            freq_weights,
            exog,
            names=["time", "status", "entry", "freq_weights", "exog"],
            func="SurvfuncRight",
        ).arrays
        # Convert before the checks, which need arrays
        time = self.time = array_like(time, "time", dtype=None, allow_complex=False)
        status = self.status = array_like(
            status, "status", dtype=None, allow_complex=False
        )
        freq_weights = self.freq_weights = array_like(
            freq_weights, "freq_weights", dtype=None, optional=True, allow_complex=False
        )
        entry = array_like(
            entry, "entry", dtype=None, optional=True, allow_complex=False
        )
        exog = array_like(exog, "exog", dtype=np.floating, optional=True)
        _checkargs(time, status, entry, freq_weights, exog)

        if entry is not None:
            self.entry = entry

        self.title = "" if not title else title
        if exog is not None:
            if entry is not None:
                raise ValueError("exog and entry cannot both be present")
            _check_exog_finite(exog)
            from ._kernel_estimates import _kernel_survfunc
            self.exog = exog
            x = _kernel_survfunc(time, status, exog, freq_weights, kernel,
                                 bw_factor)
            self.surv_prob = x[0]
            self.surv_times = x[1]
            self.surv_prob_se = np.full(x[1].shape, np.nan)
            self.n_risk = np.full(x[1].shape, np.nan)
            self.n_events = np.full(x[1].shape, np.nan)

            return

        x = _calc_survfunc_right(time, status, weights=freq_weights,
                                 entry=entry)

        self.surv_prob = x[0]
        self.surv_prob_se = x[1]
        self.surv_times = x[2]
        self.n_risk = x[4]
        self.n_events = x[5]

    def plot(self, ax=None):
        """
        Plot the survival function

        Parameters
        ----------
        ax : AxesSubplot, optional
            An axes on which to draw the graph.  If None, new
            figure and axes objects are created.

        Returns
        -------
        Figure
            The figure on which the plot is drawn.
            In a Jupyter notebook, end the line with ``;`` or assign the result
            to avoid showing the figure twice.

        Examples
        --------
        Change the line color:

        >>> import statsmodels.api as sm
        >>> data = sm.datasets.get_rdataset("flchain", "survival").data
        >>> df = data.loc[data.sex == "F", :]
        >>> sf = sm.SurvfuncRight(df["futime"], df["death"])
        >>> fig = sf.plot()
        >>> ax = fig.get_axes()[0]
        >>> li = ax.get_lines()
        >>> li[0].set_color('purple')
        >>> li[1].set_color('purple')

        Do not show the censoring points:

        >>> fig = sf.plot()
        >>> ax = fig.get_axes()[0]
        >>> li = ax.get_lines()
        >>> li[1].set_visible(False)
        """

        return plot_survfunc(self, ax)

    @_returns_python_scalars
    def quantile(self, p):
        """
        Estimated quantile of a survival distribution

        Parameters
        ----------
        p : float
            The probability point at which the quantile
            is determined.

        Returns
        -------
        float
            The estimated quantile.  It is nan if the survival function
            does not get below 1 - `p`.

        Notes
        -----
        The quantile is the first event time at which the estimated
        survival probability is less than 1 - `p`.  Values within an
        absolute tolerance of ``sqrt(eps)``, about 1.5e-8, of 1 - `p` are
        treated as equal to 1 - `p`.  If the estimated survival function
        equals 1 - `p` at an event time, for example 1/2 at the sixth of
        12 distinct uncensored event times for ``p=0.5``, that time is not
        the quantile and the next event time is returned, not the midpoint
        of the two event times that some definitions use.  For the
        uncensored times 1, ..., 12 and ``p=0.5`` the median is 7, and the
        midpoint would be 6.5.  The result is
        nan if the survival function never gets below 1 - `p`, for example
        if all observations after the last time at which the curve is above
        1 - `p` are censored.

        .. versionchanged:: 0.16.0

           Survival probabilities that equal 1 - `p` up to rounding error
           are treated as equal.  Previously the result could depend on the
           floating point rounding of the estimated survival probability.
        """

        # The survival probabilities are computed as exp(cumsum(log(...))),
        # so a value that is exactly 1 - p (e.g. a Kaplan-Meier value of 1/2)
        # may be stored slightly below it.  The tolerance makes the strict
        # inequality independent of that rounding; it is the default
        # tolerance of R's quantile.survfit.  The rounding error is about
        # 1e-15 (3e-15 for 1e5 observations) so the tolerance is much larger
        # and could hide a genuine deficit smaller than it.  In exact
        # arithmetic checks this occurred only with frequency weights that
        # sum to 1e8 or more.  R returns the midpoint of the two event times
        # at an exact tie, here the next event time is used.
        tol = np.sqrt(np.finfo(float).eps)
        ii = np.flatnonzero(self.surv_prob < 1 - p - tol)

        if len(ii) == 0:
            return np.nan

        return self.surv_times[ii[0]]

    @_returns_python_scalars
    def quantile_ci(self, p, alpha=0.05, method="cloglog"):
        """
        Returns a confidence interval for a survival quantile

        Parameters
        ----------
        p : float
            The probability point for which a confidence interval is
            determined.
        alpha : float, optional
            The confidence interval has nominal coverage probability
            1 - `alpha`.
        method : {"cloglog", "linear", "log", "logit", "asinsqrt"}, optional
            Function to use for g-transformation.

        Returns
        -------
        lb : float
            The lower confidence limit.
        ub : float
            The upper confidence limit.

        Notes
        -----
        The confidence interval is obtained by inverting Z-tests.  The
        finite limits of the confidence interval are always observed
        event times.
        If the confidence interval extends beyond the last event time,
        the upper limit is inf, and if no event time is in the confidence
        interval, both limits are NaN.

        References
        ----------
        The method is based on the approach used in SAS, documented here:

          http://support.sas.com/documentation/cdl/en/statug/68162/HTML/default/viewer.htm#statug_lifetest_details03.htm
        """

        tr = norm.ppf(1 - alpha / 2)

        method = string_like(
            method,
            "method",
            options=("cloglog", "linear", "log", "logit", "asinsqrt"),
        )
        if method == "cloglog":

            def g(x):
                return np.log(-np.log(x))

            def gprime(x):
                return -1 / (x * np.log(x))
        elif method == "linear":

            def g(x):
                return x

            def gprime(x):
                return 1
        elif method == "log":
            g = np.log

            def gprime(x):
                return 1 / x
        elif method == "logit":

            def g(x):
                return np.log(x / (1 - x))

            def gprime(x):
                return 1 / (x * (1 - x))
        else:  # method == "asinsqrt"

            def g(x):
                return np.arcsin(np.sqrt(x))

            def gprime(x):
                return 1 / (2 * np.sqrt(x) * np.sqrt(1 - x))

        r = g(self.surv_prob) - g(1 - p)
        r /= (gprime(self.surv_prob) * self.surv_prob_se)

        ii = np.flatnonzero(np.abs(r) <= tr)
        if len(ii) == 0:
            return np.nan, np.nan

        lb = self.surv_times[ii[0]]

        if ii[-1] == len(self.surv_times) - 1:
            ub = np.inf
        else:
            ub = self.surv_times[ii[-1] + 1]

        return lb, ub

    def summary(self):
        """
        Return a summary of the estimated survival function

        The summary is a dataframe containing the unique event times,
        estimated survival function values, and related quantities.

        Returns
        -------
        DataFrame
            A dataframe containing the unique event times, estimated
            survival function values, and related quantities.
        """

        df = pd.DataFrame(index=self.surv_times)
        df.index.name = "Time"
        df["Surv prob"] = self.surv_prob
        df["Surv prob SE"] = self.surv_prob_se
        df["num at risk"] = self.n_risk
        df["num events"] = self.n_events

        return df

    def simultaneous_cb(self, alpha=0.05, method="hw", transform="log"):
        """
        Returns a simultaneous confidence band for the survival function

        Parameters
        ----------
        alpha : float, optional
            `1 - alpha` is the desired simultaneous coverage
            probability for the confidence region.  Currently alpha
            must be set to 0.05, giving 95% simultaneous intervals.
        method : {"hw"}, optional
            The method used to produce the simultaneous confidence
            band.  Only the Hall-Wellner (hw) method is currently
            implemented.
        transform : {"log", "arcsin"}, optional
            The transform used to produce the interval (note that
            the returned interval is on the survival probability
            scale regardless of which transform is used).

        Returns
        -------
        lcb : ndarray
            The lower confidence limits corresponding to the points
            in `surv_times`.
        ucb : ndarray
            The upper confidence limits corresponding to the points
            in `surv_times`.

        Notes
        -----
        The band follows Hall and Wellner (1980) and Klein and
        Moeschberger (2003), eqs. 4.4.4-4.4.5, with the total sample size
        ``n`` (the sum of ``freq_weights`` if given), the Greenwood
        variance and the critical value 1.3581, the limit of the critical
        value for a band over the whole range of times.  Implementations
        that use a critical value that depends on the range of times
        covered by the band (1.3364 for the ``bmt`` ALL group) give
        slightly different limits.

        With left truncation (``entry`` is given), ``n`` is still the
        number of records (the sum of ``freq_weights`` if given), which
        includes subjects that enter after the early event times, and not
        the number at risk at any time.

        .. versionchanged:: 0.16.0

           The band uses the total sample size ``n`` instead of the number
           at risk at each time, and the Greenwood variance also when
           ``freq_weights`` are given. All limits change.
        """

        _ = string_like(method, "method", options=("hw",))

        if alpha != 0.05:
            raise ValueError("alpha must be set to 0.05")

        transform = string_like(transform, "transform", options=("log", "arcsin"))
        # Greenwood sum, (surv_prob_se / surv_prob)**2.
        n_risk = np.asarray(self.n_risk, dtype=np.float64)
        n_events = np.asarray(self.n_events, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            s2 = n_events / (n_risk * (n_risk - n_events))
        s2[(n_risk == n_events) | (n_risk == 0)] = np.nan
        s2 = np.cumsum(s2)
        # Hall and Wellner (1980); Klein and Moeschberger (2003), eqs.
        # 4.4.3-4.4.5: ``n`` is the total sample size, not the number at
        # risk at each time point.
        freq_weights = self.freq_weights
        if freq_weights is not None:
            nn = float(np.sum(freq_weights))
        else:
            nn = float(len(self.time))
        if transform == "log":
            denom = np.sqrt(nn) * np.log(self.surv_prob)
            theta = 1.3581 * (1 + nn * s2) / denom
            theta = np.exp(theta)
            lcb = self.surv_prob**(1/theta)
            ucb = self.surv_prob**theta
        else:  # transform == "arcsin"
            k = 1.3581
            k *= (1 + nn * s2) / (2 * np.sqrt(nn))
            k *= np.sqrt(self.surv_prob / (1 - self.surv_prob))
            f = np.arcsin(np.sqrt(self.surv_prob))
            v = np.clip(f - k, 0, np.inf)
            lcb = np.sin(v)**2
            v = np.clip(f + k, -np.inf, np.pi/2)
            ucb = np.sin(v)**2

        return lcb, ucb


@_returns_python_scalars
def survdiff(time, status, group, weight_type=None, strata=None,
             entry=None, **kwargs):
    """
    Test for the equality of survival distributions

    Parameters
    ----------
    time : array_like
        The event or censoring times.
    status : array_like
        The censoring status variable, status=1 indicates that the
        event occurred, status=0 indicates that the observation was
        censored.
    group : array_like
        The group labels. There can be two or more groups.
    weight_type : str, optional
        The following weight types are implemented:

        - None (default) : logrank test
        - "fh" : Fleming-Harrington, weights by S^(fh_p), requires exponent
          fh_p to be provided as keyword argument; the weights are derived
          from S defined at the previous event time, and the first weight
          is always 1.
        - gb : Gehan-Breslow, weights by the number at risk
        - tw : Tarone-Ware, weights by the square root of the number at risk

        .. versionchanged:: 0.16.0

           With `entry`, S of the Fleming-Harrington weights is the pooled
           survival function with delayed entry. Before, the weights, the
           statistic and the p-value were NaN.
    strata : array_like, optional
        Optional stratum indicators for a stratified test
    entry : array_like, optional
        Entry times to handle left truncation. The subject is not in
        the risk set on or before the entry time.

        .. versionchanged:: 0.16.0

           With `strata`, each stratum uses the entry times of its own
           subjects. Before, `strata` and `entry` together raised an
           ``IndexError``.
    **kwargs
        Only `fh_p`, the exponent of the Fleming-Harrington weights, which
        is required if `weight_type` is "fh".

    Returns
    -------
    chisq : float
        The test statistic, chi-square distributed with the number of
        groups minus 1 degrees of freedom.
    pvalue : float
        The p-value for the chi^2 test

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``entry`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    .. deprecated:: 0.16.0

       Series `status`, `group`, `strata` and `entry` are paired with `time`
       by position, with a ``LabelMatchingWarning`` where matching them by
       label would change the result. After statsmodels 0.18 is released,
       their index is matched to the index of `time`, as it is now with the
       option ``future.match_labels`` (see :ref:`labelled_inputs`).
    """

    # The rows of the other inputs are the observations of time
    status, group, strata, entry = _match_to_first(
        time,
        status,
        group,
        strata,
        entry,
        names=["time", "status", "group", "strata", "entry"],
        func="survdiff",
    ).arrays
    time = np.asarray(time)
    status = array_like(status, "status", dtype=np.floating)
    entry = array_like(
        entry, "entry", dtype=np.floating, optional=True, allow_complex=False
    )
    group = np.asarray(group)

    gr = np.unique(group)

    if strata is None:
        obs, var = _survdiff(time, status, group, weight_type, gr,
                             entry, **kwargs)
    else:
        strata = array_like(strata, "strata", dtype=None)
        stu = np.unique(strata)
        obs, var = 0., 0.
        for st in stu:
            # could be more efficient?
            ii = (strata == st)
            entry1 = None if entry is None else entry[ii]
            obs1, var1 = _survdiff(time[ii], status[ii], group[ii],
                                   weight_type, gr, entry1, **kwargs)
            obs += obs1
            var += var1

    chisq = obs.dot(np.linalg.solve(var, obs))  # (O - E).T * V^(-1) * (O - E)
    # 1 - chi2.cdf(chisq, df) loses the upper tail to cancellation
    pvalue = chi2.sf(chisq, len(gr)-1)

    return chisq, pvalue


def _survdiff(time, status, group, weight_type, gr, entry=None,
              **kwargs):
    # logrank test for one stratum
    # calculations based on https://web.stanford.edu/~lutian/coursepdf/unit6.pdf
    # formula for variance better to take from https://web.stanford.edu/~lutian/coursepdf/survweek3.pdf

    # Get the unique times.
    if entry is None:
        utimes, rtimes = np.unique(time, return_inverse=True)
    else:
        utimes, rtimes = np.unique(np.concatenate((time, entry)),
                                   return_inverse=True)
        rtimes = rtimes[0:len(time)]

    # Split entry times by group if present (should use pandas groupby)
    tse = [(gr_i, None) for gr_i in gr]
    if entry is not None:
        for k, _ in enumerate(gr):
            ii = (group == gr[k])
            entry1 = entry[ii]
            tse[k] = (gr[k], entry1)

    # Event count and risk set size at each time point, per group and overall.
    # TODO: should use Pandas groupby
    nrisk, obsv = [], []
    ml = len(utimes)
    for g, entry0 in tse:

        mk = (group == g)
        n = np.bincount(rtimes, weights=mk, minlength=ml)

        ob = np.bincount(rtimes, weights=status*mk, minlength=ml)
        obsv.append(ob)

        if entry is not None:
            n = np.cumsum(n) - n
            rentry = np.searchsorted(utimes, entry0, side="left")
            n0 = np.bincount(rentry, minlength=ml)
            n0 = np.cumsum(n0) - n0
            nr = n0 - n
        else:
            nr = np.cumsum(n[::-1])[::-1]

        nrisk.append(nr)

    obs = sum(obsv)
    nrisk_tot = sum(nrisk)
    ix = np.flatnonzero(nrisk_tot > 1)

    weights = None
    if weight_type is not None:
        weight_type = string_like(
            weight_type, "weight_type", options=("gb", "tw", "fh")
        )
        if weight_type == "gb":
            weights = nrisk_tot
        elif weight_type == "tw":
            weights = np.sqrt(nrisk_tot)
        else:  # weight_type == "fh"
            if "fh_p" not in kwargs:
                msg = "weight_type type 'fh' requires specification of fh_p"
                raise ValueError(msg)
            fh_p = kwargs["fh_p"]
            # Calculate the survivor function directly to avoid the
            # overhead of creating a SurvfuncRight object. With entry
            # times nobody is at risk at the first entry time, where
            # there are no events.
            haz = np.divide(
                obs, nrisk_tot, out=np.zeros(ml), where=nrisk_tot > 0
            )
            sp = np.cumprod(1 - haz)
            weights = sp**fh_p
            weights = np.roll(weights, 1)
            weights[0] = 1

    dfs = len(gr) - 1
    r = np.vstack(nrisk) / np.clip(nrisk_tot, 1e-10, np.inf)[None, :]  # each line is timeseries of r's. line per group

    # The variance of event counts in each group.
    groups_oe = []
    groups_var = []

    var_denom = nrisk_tot - 1
    var_denom = np.clip(var_denom, 1e-10, np.inf)

    # use the first group as a reference
    for g in range(1, dfs+1):
        # Difference between observed and  expected number of events in the group # g
        oe = obsv[g] - r[g]*obs

        # build one row of the dfs x dfs variance matrix
        var_tensor_part = r[1:, :].T * (np.eye(1, dfs, g-1).ravel() - r[g, :, None])  # r*(1 - r) in multidim
        var_scalar_part = obs * (nrisk_tot - obs) / var_denom
        var = var_tensor_part * var_scalar_part[:, None]

        if weights is not None:
            oe = weights * oe
            var = (weights**2)[:, None] * var

        # sum over times and store
        groups_oe.append(oe[ix].sum())
        groups_var.append(var[ix].sum(axis=0))

    obs_vec = np.hstack(groups_oe)
    var_mat = np.vstack(groups_var)

    return obs_vec, var_mat


def plot_survfunc(survfuncs, ax=None):
    """
    Plot one or more survivor functions

    Parameters
    ----------
    survfuncs : SurvfuncRight or list of SurvfuncRight
        A single SurvfuncRight object, or a list of SurvfuncRight
        objects that are plotted together.
    ax : AxesSubplot, optional
        An axes on which to draw the graph.  If None, new figure
        and axes objects are created.

    Returns
    -------
    Figure
        A figure instance on which the plot was drawn.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    Notes
    -----
    For each survivor function, a step function and the censoring times are
    drawn. The step function is labeled with the title of the survivor
    function, or "Group k" for the k-th survivor function if it has no
    title, and the censoring times are labeled with the same label and
    " points".

    .. versionchanged:: 0.16.0

       Survivor functions without a title are labeled "Group k". Before, the
       label was empty, so that the step function was not in the legend.

    Examples
    --------
    Add a legend:

    >>> import statsmodels.api as sm
    >>> from statsmodels.duration.survfunc import plot_survfunc
    >>> data = sm.datasets.get_rdataset("flchain", "survival").data
    >>> df = data.loc[data.sex == "F", :]
    >>> sf0 = sm.SurvfuncRight(df["futime"], df["death"])
    >>> sf1 = sm.SurvfuncRight(3.0 * df["futime"], df["death"])
    >>> fig = plot_survfunc([sf0, sf1])
    >>> ax = fig.get_axes()[0]
    >>> ax.set_position([0.1, 0.1, 0.64, 0.8])
    >>> ha, lb = ax.get_legend_handles_labels()
    >>> leg = fig.legend((ha[0], ha[2]), (lb[0], lb[2]), loc='center right')

    Change the line colors:

    >>> fig = plot_survfunc([sf0, sf1])
    >>> ax = fig.get_axes()[0]
    >>> ax.set_position([0.1, 0.1, 0.64, 0.8])
    >>> ha, lb = ax.get_legend_handles_labels()
    >>> ha[0].set_color('purple')
    >>> ha[2].set_color('orange')
    """

    fig, ax = utils.create_mpl_ax(ax)

    # If we have only a single survival function to plot, put it into
    # a list.
    try:
        assert type(survfuncs[0]) is SurvfuncRight
    except TypeError:
        survfuncs = [survfuncs]

    for gx, sf in enumerate(survfuncs):

        # The estimated survival function does not include a point at
        # time 0, include it here for plotting.
        surv_times = np.concatenate(([0], sf.surv_times))
        surv_prob = np.concatenate(([1], sf.surv_prob))

        # If the final times are censoring times they are not included
        # in the survival function so we add them here
        mxt = max(sf.time)
        if mxt > surv_times[-1]:
            surv_times = np.concatenate((surv_times, [mxt]))
            surv_prob = np.concatenate((surv_prob, [surv_prob[-1]]))

        # SurvfuncRight sets title to "" if it is not given
        label = sf.title or f"Group {gx + 1:d}"

        li, = ax.step(surv_times, surv_prob, "-", label=label, lw=2,
                      where="post")

        # Plot the censored points.
        ii = np.flatnonzero(np.logical_not(sf.status))
        ti = np.unique(sf.time[ii])
        jj = np.searchsorted(surv_times, ti) - 1
        sp = surv_prob[jj]
        ax.plot(ti, sp, "+", ms=12, color=li.get_color(),
                label=label + " points")

    ax.set_ylim(0, 1.01)

    return fig
