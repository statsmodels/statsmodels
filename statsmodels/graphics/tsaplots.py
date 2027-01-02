"""Correlation plot functions"""

import calendar
from typing import TYPE_CHECKING
import warnings

import numpy as np
import pandas as pd

from statsmodels.graphics import utils
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    int_like,
    is_int_like,
)
from statsmodels.tools._validation.validation import _check_complex, _to_float
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels
from statsmodels.tsa.stattools import acf, ccf, pacf, pccf

if TYPE_CHECKING:
    from statsmodels.tsa.base.prediction import PredictionResults


def _prepare_data_corr_plot(x, lags, zero):
    """
    Compute the lags to plot and whether they are regularly spaced

    Parameters
    ----------
    x : array_like
        Array of time-series values.
    lags : int, array_like, or None
        An int or array of lag values, or None to use a sensible default
        based on the number of observations in `x`.
    zero : bool
        Flag indicating whether to include the 0-lag value.

    Returns
    -------
    lags : ndarray
        The array of lag values to plot.
    nlags : int
        The maximum lag value.
    irregular : bool
        True if `lags` was given as an explicit, possibly non-contiguous,
        array of lag values.
    """
    zero = bool_like(zero, "zero")
    irregular = False if zero else True
    if lags is None:
        # GH 4663 - use a sensible default value
        nobs = len(x)
        lim = min(int(np.ceil(10 * np.log10(nobs))), nobs // 2)
        lags = np.arange(not zero, lim + 1)
    elif np.isscalar(lags):
        lags = np.arange(not zero, int(lags) + 1)  # +1 for zero lag
    else:
        irregular = True
        lags = np.asanyarray(lags).astype(int)
    nlags = lags.max(0)

    return lags, nlags, irregular


def _plot_corr(
    ax,
    title,
    acf_x,
    confint,
    lags,
    irregular,
    use_vlines,
    vlines_kwargs,
    auto_ylims=False,
    skip_lag0_confint=True,
    **kwargs,
):
    """
    Plot the values in `acf_x`, optionally with vertical lines and a
    confidence band

    Parameters
    ----------
    ax : AxesSubplot
        The subplot to plot in.
    title : str
        Title to place on plot.
    acf_x : ndarray
        The correlation values to plot, one per lag.
    confint : ndarray, optional
        The confidence interval bounds for each lag in `acf_x`, or None
        if no confidence band should be drawn.
    lags : ndarray
        The lag values to use on the horizontal axis.
    irregular : bool
        If True, `acf_x` and `confint` are indexed with `lags` before
        plotting (they contain values for a superset of the requested
        lags).
    use_vlines : bool
        If True, vertical lines and markers are plotted. If False, only
        markers are plotted.
    vlines_kwargs : dict
        Keyword arguments passed to ``ax.vlines``.
    auto_ylims : bool, optional
        If True, adjusts automatically the y-axis limits to the values
        in `acf_x` and `confint`.
    skip_lag0_confint : bool, optional
        If True, the confidence interval is not drawn for the 0 lag.
    **kwargs
        Additional keyword arguments passed to ``ax.plot`` and
        ``ax.axhline``.
    """
    if irregular:
        acf_x = acf_x[lags]
        if confint is not None:
            confint = confint[lags]

    if use_vlines:
        ax.vlines(lags, [0], acf_x, **vlines_kwargs)
        ax.axhline(**kwargs)

    kwargs.setdefault("marker", "o")
    kwargs.setdefault("markersize", 5)
    if "ls" not in kwargs:
        # gh-2369
        kwargs.setdefault("linestyle", "None")
    ax.margins(0.05)
    ax.plot(lags, acf_x, **kwargs)
    ax.set_title(title)

    ax.set_ylim(-1, 1)
    if auto_ylims:
        lower = np.minimum(0, min(acf_x))
        upper = np.maximum(0, max(acf_x))
        if confint is not None:
            lower = np.minimum(lower, min(confint[:, 0] - acf_x))
            upper = np.maximum(upper, max(confint[:, 1] - acf_x))
        if lower == upper:
            lower, upper = -1, 1
        ax.set_ylim(
            1.25 * lower,
            1.25 * upper,
        )

    if confint is not None:
        if skip_lag0_confint and lags[0] == 0:
            lags = lags[1:]
            confint = confint[1:]
            acf_x = acf_x[1:]
        lags = lags.astype(float)
        lags[np.argmin(lags)] -= 0.5
        lags[np.argmax(lags)] += 0.5
        ax.fill_between(lags, confint[:, 0] - acf_x, confint[:, 1] - acf_x, alpha=0.25)


def plot_acf(
    x,
    ax=None,
    lags=None,
    *,
    alpha=0.05,
    use_vlines=True,
    adjusted=False,
    fft=False,
    missing="none",
    title="Autocorrelation",
    zero=True,
    auto_ylims=False,
    bartlett_confint=True,
    vlines_kwargs=None,
    **kwargs,
):
    """
    Plot the autocorrelation function

    Plots lags on the horizontal and the correlations on vertical axis.

    Parameters
    ----------
    x : array_like
        Array of time-series values
    ax : AxesSubplot, optional
        If given, this subplot is used to plot in instead of a new figure being
        created.
    lags : int or array_like, optional
        An int or array of lag values, used on horizontal axis. If an int,
        the lags ``0, 1, ..., lags`` are used (``1, ..., lags`` if `zero` is
        False). If not provided, the lags up to
        ``min(ceil(10 * log10(nobs)), nobs // 2)`` are used.
    alpha : float or None, optional
        If a number is given, the confidence intervals for the given level are
        returned. For instance if alpha=.05, 95 % confidence intervals are
        returned where the standard deviation is computed according to
        Bartlett's formula. The confidence intervals centered at 0 to simplify
        detecting which estimated autocorrelations are significantly
        different from 0. If None, no confidence intervals are plotted.
    use_vlines : bool, optional
        If True, vertical lines and markers are plotted.
        If False, only markers are plotted.  The default marker is 'o'; it can
        be overridden with a ``marker`` kwarg.
    adjusted : bool, optional
        If True, then denominators for autocovariance are n-k, otherwise n
    fft : bool, optional
        If True, computes the ACF via FFT.
    missing : str, optional
        A string in ['none', 'raise', 'conservative', 'drop'] specifying how
        the NaNs are to be treated.
    title : str, optional
        Title to place on plot.  Default is 'Autocorrelation'
    zero : bool, optional
        Flag indicating whether to include the 0-lag autocorrelation.
        Default is True.

        .. deprecated:: 0.16.0

           A value that is not a bool or the integer 0 or 1 gives a
           ``FutureWarning``, and will raise a ``TypeError`` in
           statsmodels 0.18.
    auto_ylims : bool, optional
        If True, adjusts automatically the y-axis limits to ACF values.
    bartlett_confint : bool, optional
        Confidence intervals for ACF values are generally placed at 2
        standard errors around r_k. The formula used for standard error
        depends upon the situation. If the autocorrelations are being used
        to test for randomness of residuals as part of the ARIMA routine,
        the standard errors are determined assuming the residuals are white
        noise. The approximate formula for any lag is that standard error
        of each r_k = 1/sqrt(N). See section 9.4 of [1]_ for more details on
        the 1/sqrt(N) result. For more elementary discussion, see section
        5.3.2 in [2]_.
        For the ACF of raw data, the standard error at a lag k is
        found as if the right model was an MA(k-1). This allows the
        possible interpretation that if all autocorrelations past a
        certain lag are within the limits, the model might be an MA of
        order defined by the last significant autocorrelation. In this
        case, a moving average model is assumed for the data and the
        standard errors for the confidence intervals should be
        generated using Bartlett's formula. For more details on
        Bartlett formula result, see section 7.2 in [1]_.
    vlines_kwargs : dict, optional
        Optional dictionary of keyword arguments that are passed to vlines.
    **kwargs
        Optional keyword arguments that are directly passed on to the
        Matplotlib ``plot`` and ``axhline`` functions.

    Returns
    -------
    Figure
        If `ax` is None, the created figure.  Otherwise the figure to which
        `ax` is connected.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    See Also
    --------
    statsmodels.tsa.stattools.acf
    matplotlib.pyplot.xcorr
    matplotlib.pyplot.acorr

    Notes
    -----
    Adapted from matplotlib's `xcorr`.

    Data are plotted as ``plot(lags, corr, **kwargs)``

    kwargs is used to pass matplotlib optional arguments to both the line
    tracing the autocorrelations and for the horizontal line at 0. These
    options must be valid for a Line2D object.

    vlines_kwargs is used to pass additional optional arguments to the
    vertical lines connecting each autocorrelation to the axis.  These options
    must be valid for a LineCollection object.

    References
    ----------
    .. [1] Brockwell and Davis, 1987. Time Series Theory and Methods
    .. [2] Brockwell and Davis, 2010. Introduction to Time Series and
       Forecasting, 2nd edition.

    Examples
    --------
    >>> import pandas as pd
    >>> import matplotlib.pyplot as plt
    >>> import statsmodels.api as sm

    >>> dta = sm.datasets.sunspots.load_pandas().data
    >>> dta.index = pd.Index(sm.tsa.datetools.dates_from_range('1700', '2008'))
    >>> del dta["YEAR"]
    >>> fig = sm.graphics.tsa.plot_acf(dta.values.squeeze(), lags=40)
    >>> plt.show()

    .. plot:: plots/graphics_tsa_plot_acf.py
    """
    fig, ax = utils.create_mpl_ax(ax)

    lags, nlags, irregular = _prepare_data_corr_plot(x, lags, zero)
    vlines_kwargs = {} if vlines_kwargs is None else vlines_kwargs

    # acf returns fewer values, with a FutureWarning, for lags that cannot be
    # computed, which this plot cannot use
    values = array_like(x, "x")
    nobs = values.shape[0]
    if missing == "drop":
        nobs -= int(np.isnan(values).sum())
    if nlags >= nobs:
        raise ValueError(
            "nlags must be smaller than the number of observations "
            f"({nobs}), got {nlags}"
        )

    acf_res = acf(
        x,
        nlags=nlags,
        alpha=alpha,
        fft=fft,
        bartlett_confint=bartlett_confint,
        adjusted=adjusted,
        missing=missing,
        result_object=True,
    )
    # result_object=True always yields an AcfResult; confint is None when
    # alpha is None.
    acf_x, confint = acf_res.acf, acf_res.confint

    _plot_corr(
        ax,
        title,
        acf_x,
        confint,
        lags,
        irregular,
        use_vlines,
        vlines_kwargs,
        auto_ylims=auto_ylims,
        **kwargs,
    )

    return fig


def plot_pacf(
    x,
    ax=None,
    lags=None,
    alpha=0.05,
    method="ywm",
    use_vlines=True,
    title="Partial Autocorrelation",
    zero=True,
    vlines_kwargs=None,
    **kwargs,
):
    """
    Plot the partial autocorrelation function

    Parameters
    ----------
    x : array_like
        Array of time-series values
    ax : AxesSubplot, optional
        If given, this subplot is used to plot in instead of a new figure being
        created.
    lags : int or array_like, optional
        An int or array of lag values, used on horizontal axis. If an int,
        the lags ``0, 1, ..., lags`` are used (``1, ..., lags`` if `zero` is
        False). If not provided, the lags up to
        ``min(ceil(10 * log10(nobs)), nobs // 2)`` are used.
    alpha : float or None, optional
        If a number is given, the confidence intervals for the given level are
        returned. For instance if alpha=.05, 95 % confidence intervals are
        returned where the standard deviation is computed according to
        1/sqrt(len(x)). If None, no confidence intervals are plotted.
    method : str, optional
        Specifies which method for the calculations to use:

        - "ywm", "ywmle" or "yw_mle" : Yule-Walker without adjustment.
          Default.
        - "yw", "ywa", "ywadjusted" or "yw_adjusted" : Yule-Walker with
          sample-size adjustment in denominator for acovf.
        - "ols" : regression of time series on lags of it and on constant.
        - "ols-inefficient" : regression of time series on lags using a single
          common sample to estimate all pacf coefficients.
        - "ols-adjusted" : regression of time series on lags with a bias
          adjustment.
        - "ld", "lda", "ldadjusted" or "ld_adjusted" : Levinson-Durbin
          recursion with bias correction.
        - "ldb", "ldbiased" or "ld_biased" : Levinson-Durbin recursion
          without bias correction.
        - "burg" : Burg's partial autocorrelation estimator.

    use_vlines : bool, optional
        If True, vertical lines and markers are plotted.
        If False, only markers are plotted.  The default marker is 'o'; it can
        be overridden with a ``marker`` kwarg.
    title : str, optional
        Title to place on plot.  Default is 'Partial Autocorrelation'
    zero : bool, optional
        Flag indicating whether to include the 0-lag partial autocorrelation.
        Default is True.

        .. deprecated:: 0.16.0

           A value that is not a bool or the integer 0 or 1 gives a
           ``FutureWarning``, and will raise a ``TypeError`` in
           statsmodels 0.18.
    vlines_kwargs : dict, optional
        Optional dictionary of keyword arguments that are passed to vlines.
    **kwargs
        Optional keyword arguments that are directly passed on to the
        Matplotlib ``plot`` and ``axhline`` functions.

    Returns
    -------
    Figure
        If `ax` is None, the created figure.  Otherwise the figure to which
        `ax` is connected.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    See Also
    --------
    statsmodels.tsa.stattools.pacf
    matplotlib.pyplot.xcorr
    matplotlib.pyplot.acorr

    Notes
    -----
    Plots lags on the horizontal and the correlations on vertical axis.
    Adapted from matplotlib's `xcorr`.

    Data are plotted as ``plot(lags, corr, **kwargs)``

    kwargs is used to pass matplotlib optional arguments to both the line
    tracing the autocorrelations and for the horizontal line at 0. These
    options must be valid for a Line2D object.

    vlines_kwargs is used to pass additional optional arguments to the
    vertical lines connecting each autocorrelation to the axis.  These options
    must be valid for a LineCollection object.

    Examples
    --------
    >>> import pandas as pd
    >>> import matplotlib.pyplot as plt
    >>> import statsmodels.api as sm

    >>> dta = sm.datasets.sunspots.load_pandas().data
    >>> dta.index = pd.Index(sm.tsa.datetools.dates_from_range('1700', '2008'))
    >>> del dta["YEAR"]
    >>> fig = sm.graphics.tsa.plot_pacf(dta.values.squeeze(), lags=40, method="ywm")
    >>> plt.show()

    .. plot:: plots/graphics_tsa_plot_pacf.py
    """
    fig, ax = utils.create_mpl_ax(ax)
    vlines_kwargs = {} if vlines_kwargs is None else vlines_kwargs
    lags, nlags, irregular = _prepare_data_corr_plot(x, lags, zero)

    result = pacf(
        x, nlags=nlags, alpha=alpha, method=method, result_object=True
    )
    # result_object=True always yields a PacfResult; confint is None when
    # alpha is None.
    acf_x, confint = result.pacf, result.confint

    _plot_corr(
        ax,
        title,
        acf_x,
        confint,
        lags,
        irregular,
        use_vlines,
        vlines_kwargs,
        **kwargs,
    )

    return fig


def plot_ccf(
    x,
    y,
    *,
    ax=None,
    lags=None,
    negative_lags=False,
    alpha=0.05,
    use_vlines=True,
    adjusted=False,
    fft=False,
    title="Cross-correlation",
    auto_ylims=False,
    vlines_kwargs=None,
    **kwargs,
):
    """
    Plot the cross-correlation function

    Correlations between ``x`` and the lags of ``y`` are calculated.

    The lags are shown on the horizontal axis and the correlations
    on the vertical axis.

    Parameters
    ----------
    x, y : array_like
        Arrays of time-series values.
    ax : AxesSubplot, optional
        If given, this subplot is used to plot in, otherwise a new figure with
        one subplot is created.
    lags : int or array_like, optional
        An int or array of lag values, used on the horizontal axis. If an int,
        the lags ``0, 1, ..., lags`` are used. If not provided, the lags up to
        ``min(ceil(10 * log10(nobs)), nobs // 2)`` are used.
    negative_lags : bool, optional
        If True, negative lags are shown on the horizontal axis.
    alpha : float or None, optional
        If a number is given, the confidence intervals for the given level are
        plotted, e.g., if alpha=.05, 95 % confidence intervals are shown.
        If None, confidence intervals are not shown on the plot.
    use_vlines : bool, optional
        If True, shows vertical lines and markers for the correlation values.
        If False, only shows markers.  The default marker is 'o'; it can
        be overridden with a ``marker`` kwarg.
    adjusted : bool, optional
        If True, then denominators for cross-correlations are n-k, otherwise n.
    fft : bool, optional
        If True, computes the CCF via FFT.
    title : str, optional
        Title to place on plot. Default is 'Cross-correlation'.
    auto_ylims : bool, optional
        If True, adjusts automatically the vertical axis limits to CCF values.
    vlines_kwargs : dict, optional
        Optional dictionary of keyword arguments that are passed to vlines.
    **kwargs
        Optional keyword arguments that are directly passed on to the
        Matplotlib ``plot`` and ``axhline`` functions.

    Returns
    -------
    Figure
        The figure where the plot is drawn. This is either an existing figure
        if the `ax` argument is provided, or a newly created figure
        if `ax` is None.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    See Also
    --------
    statsmodels.graphics.tsaplots.plot_acf

    Notes
    -----
    .. versionchanged:: 0.16.0
       With ``negative_lags=True`` and ``lags`` given as a list or an array,
       the cross-correlations of other lags were plotted. They are now those
       of the lags on the horizontal axis.

    Examples
    --------
    >>> import pandas as pd
    >>> import matplotlib.pyplot as plt
    >>> import statsmodels.api as sm

    >>> dta = sm.datasets.macrodata.load_pandas().data
    >>> diffed = dta.diff().dropna()
    >>> fig = sm.graphics.tsa.plot_ccf(diffed["unemp"], diffed["infl"])
    >>> plt.show()
    """
    fig, ax = utils.create_mpl_ax(ax)

    lags, nlags, irregular = _prepare_data_corr_plot(x, lags, True)
    vlines_kwargs = {} if vlines_kwargs is None else vlines_kwargs

    ccf_res = ccf(
        x,
        y,
        adjusted=adjusted,
        fft=fft,
        alpha=alpha,
        nlags=nlags + 1,
        result_object=True,
    )
    # result_object=True always yields a CcfResult; confint is None when
    # alpha is None.
    ccf_xy, confint = ccf_res.ccf, ccf_res.confint
    # Index coefficients with non-negative lags, but label artists with signed lags.
    plot_lags = -lags if negative_lags else lags
    if irregular:
        ccf_xy = ccf_xy[lags]
        if confint is not None:
            confint = confint[lags]

    _plot_corr(
        ax,
        title,
        ccf_xy,
        confint,
        plot_lags,
        False,
        use_vlines,
        vlines_kwargs,
        auto_ylims=auto_ylims,
        skip_lag0_confint=False,
        **kwargs,
    )

    return fig


def plot_pccf(
    x,
    y,
    *,
    ax=None,
    lags=None,
    method="ywm",
    alpha=0.05,
    use_vlines=True,
    title="Partial Cross-correlation",
    auto_ylims=False,
    vlines_kwargs=None,
    **kwargs,
):
    """
    Plot the partial cross-correlation function

    Partial cross-correlations between ``x`` and the lags of ``y``
    are calculated.

    The lags are shown on the horizontal axis and the partial
    cross-correlations on the vertical axis.

    Parameters
    ----------
    x, y : array_like
        Arrays of time-series values.
    ax : AxesSubplot, optional
        If given, this subplot is used to plot in, otherwise a new
        figure with one subplot is created.
    lags : int or array_like, optional
        An int or array of lag values, used on the horizontal axis.
        If an int, the lags ``1, ..., lags`` are used. If not provided, the
        lags up to ``min(ceil(10 * log10(nobs)), nobs // 2)`` are used.
        Lag 0 is never plotted, and values of ``lags`` that are not
        positive are dropped.
    method : str, optional
        Specifies which method for the calculations to use.

        - "ywm", "ywmle" or "yw_mle" : Yule-Walker via the
          multivariate Levinson-Durbin recursion without sample-size
          adjustment in the autocovariance denominator. Default.
        - "yw", "ywa", "ywadjusted" or "yw_adjusted" : Yule-Walker
          via the multivariate Levinson-Durbin recursion with
          sample-size adjustment in the autocovariance denominator.
        - "ols" : OLS regression of x_t and y_{t+h} on all
          intervening observations.
    alpha : float or None, optional
        If a number is given, the confidence intervals for the
        given level are plotted, e.g., if alpha=.05, 95 %
        confidence intervals are shown.
        If None, confidence intervals are not shown on the plot.
    use_vlines : bool, optional
        If True, shows vertical lines and markers for the
        correlation values. If False, only shows markers.  The
        default marker is 'o'; it can be overridden with a
        ``marker`` kwarg.
    title : str, optional
        Title to place on plot. Default is
        'Partial Cross-correlation'.
    auto_ylims : bool, optional
        If True, adjusts automatically the vertical axis limits
        to PCCF values.
    vlines_kwargs : dict, optional
        Optional dictionary of keyword arguments that are passed
        to vlines.
    **kwargs
        Optional keyword arguments that are directly passed on to
        the Matplotlib ``plot`` and ``axhline`` functions.

    Returns
    -------
    Figure
        The figure where the plot is drawn. This is either an
        existing figure if the `ax` argument is provided, or a
        newly created figure if `ax` is None.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    See Also
    --------
    statsmodels.graphics.tsaplots.plot_ccf
    statsmodels.graphics.tsaplots.plot_pacf
    statsmodels.graphics.tsaplots.plot_acf

    Examples
    --------
    >>> import pandas as pd
    >>> import matplotlib.pyplot as plt
    >>> import statsmodels.api as sm

    >>> dta = sm.datasets.macrodata.load_pandas().data
    >>> diffed = dta.diff().dropna()
    >>> fig = sm.graphics.tsa.plot_pccf(
    ...     diffed["unemp"], diffed["infl"]
    ... )
    >>> plt.show()
    """
    fig, ax = utils.create_mpl_ax(ax)

    lags, nlags, irregular = _prepare_data_corr_plot(x, lags, True)
    vlines_kwargs = {} if vlines_kwargs is None else vlines_kwargs

    pccf_res = pccf(
        x, y, alpha=alpha, nlags=nlags, method=method, result_object=True
    )
    # result_object=True always yields a PccfResult; confint is None when
    # alpha is None.
    pccf_xy, confint = pccf_res.pccf, pccf_res.confint

    if irregular:
        lags = lags[lags > 0]
        pccf_xy = pccf_xy[lags - 1]
        if confint is not None:
            confint = confint[lags - 1]
        irregular = False
    else:
        lags = lags[1 : nlags + 1]

    _plot_corr(
        ax,
        title,
        pccf_xy,
        confint,
        lags,
        irregular,
        use_vlines,
        vlines_kwargs,
        auto_ylims=auto_ylims,
        skip_lag0_confint=False,
        **kwargs,
    )

    return fig


def plot_accf_grid(
    x,
    *,
    varnames=None,
    fig=None,
    lags=None,
    negative_lags=True,
    alpha=0.05,
    use_vlines=True,
    adjusted=False,
    fft=False,
    missing="none",
    zero=True,
    auto_ylims=False,
    bartlett_confint=False,
    vlines_kwargs=None,
    **kwargs,
):
    """
    Plot auto/cross-correlation grid

    Plots lags on the horizontal axis and the correlations
    on the vertical axis of each graph.

    Parameters
    ----------
    x : array_like
        2D array of time-series values: rows are observations,
        columns are variables.
    varnames : sequence of str, optional
        Variable names to use in plot titles. If ``x`` is a pandas dataframe
        and ``varnames`` is provided, it overrides the column names
        of the dataframe. If ``varnames`` is not provided and ``x`` is not
        a dataframe, variable names ``x[0]``, ``x[1]``, etc. are generated.
    fig : Figure, optional
        If given, this figure is used to plot in, otherwise a new figure
        is created.
    lags : int or array_like, optional
        An int or array of lag values, used on horizontal axes. If an int,
        the lags ``0, 1, ..., lags`` are used. If not provided, the lags up to
        ``min(ceil(10 * log10(nobs)), nobs // 2)`` are used.
    negative_lags : bool, optional
        If True, negative lags are shown on the horizontal axes of plots
        below the main diagonal.
    alpha : float or None, optional
        If a number is given, the confidence intervals for the given level are
        plotted, e.g., if alpha=.05, 95 % confidence intervals are shown.
        If None, confidence intervals are not shown on the plot.
    use_vlines : bool, optional
        If True, shows vertical lines and markers for the correlation values.
        If False, only shows markers.  The default marker is 'o'; it can
        be overridden with a ``marker`` kwarg.
    adjusted : bool, optional
        If True, then denominators for correlations are n-k, otherwise n.
    fft : bool, optional
        If True, computes the ACF via FFT.
    missing : str, optional
        A string in ['none', 'raise', 'conservative', 'drop'] specifying how
        NaNs are to be treated.
    zero : bool, optional
        Flag indicating whether to include the 0-lag autocorrelations
        (which are always equal to 1) in the plots on the main diagonal.
        The plots of the cross-correlations always include lag 0.
        Default is True.

        .. deprecated:: 0.16.0

           A value that is not a bool or the integer 0 or 1 gives a
           ``FutureWarning``, and will raise a ``TypeError`` in
           statsmodels 0.18.
    auto_ylims : bool, optional
        If True, adjusts automatically the vertical axis limits
        to correlation values.
    bartlett_confint : bool, optional
        If True, use Bartlett's formula to calculate confidence intervals
        in auto-correlation plots. See the description of ``plot_acf`` for
        details. This argument does not affect cross-correlation plots.
    vlines_kwargs : dict, optional
        Optional dictionary of keyword arguments that are passed to vlines.
    **kwargs
        Optional keyword arguments that are directly passed on to the
        Matplotlib ``plot`` and ``axhline`` functions.

    Returns
    -------
    Figure
        If `fig` is None, the created figure.  Otherwise, `fig` is returned.
        Plots on the grid show the cross-correlation of the row variable
        with the lags of the column variable.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    See Also
    --------
    statsmodels.graphics.tsaplots.plot_acf
    statsmodels.graphics.tsaplots.plot_ccf

    Examples
    --------
    >>> import pandas as pd
    >>> import matplotlib.pyplot as plt
    >>> import statsmodels.api as sm

    >>> dta = sm.datasets.macrodata.load_pandas().data
    >>> diffed = dta.diff().dropna()
    >>> fig = sm.graphics.tsa.plot_accf_grid(diffed[["unemp", "infl"]])
    >>> plt.show()
    """
    from statsmodels.tools.data import _is_using_pandas

    x_array = array_like(x, "x", ndim=2)
    m = x_array.shape[1]

    fig = utils.create_mpl_fig(fig)
    gs = fig.add_gridspec(m, m)

    if _is_using_pandas(x, None):
        varnames = varnames or list(x.columns)

        def get_var(i):
            return x.iloc[:, i]

    else:
        varnames = varnames or [f"x[{i}]" for i in range(m)]

        x = x_array

        def get_var(i):
            return x[:, i]

    for i in range(m):
        for j in range(m):
            ax = fig.add_subplot(gs[i, j])
            if i == j:
                plot_acf(
                    get_var(i),
                    ax=ax,
                    title=f"ACF({varnames[i]})",
                    lags=lags,
                    alpha=alpha,
                    use_vlines=use_vlines,
                    adjusted=adjusted,
                    fft=fft,
                    missing=missing,
                    zero=zero,
                    auto_ylims=auto_ylims,
                    bartlett_confint=bartlett_confint,
                    vlines_kwargs=vlines_kwargs,
                    **kwargs,
                )
            else:
                plot_ccf(
                    get_var(i),
                    get_var(j),
                    ax=ax,
                    title=f"CCF({varnames[i]}, {varnames[j]})",
                    lags=lags,
                    negative_lags=negative_lags and i > j,
                    alpha=alpha,
                    use_vlines=use_vlines,
                    adjusted=adjusted,
                    fft=fft,
                    auto_ylims=auto_ylims,
                    vlines_kwargs=vlines_kwargs,
                    **kwargs,
                )

    return fig


def _warn_ylabel_name(func, x, ylabel):
    # After the deprecation, the name of a Series x is the default ylabel
    if ylabel is None and getattr(x, "name", None) is not None:
        warnings.warn(
            f"{func} will use the name of x ({x.name!r}) as the label of the "
            "y-axis when ylabel is not given after statsmodels 0.18 is "
            'released. Pass ylabel to choose the label (ylabel="" keeps the '
            "y-axis unlabeled).",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )


def seasonal_plot(grouped_x, xticklabels, ylabel=None, ax=None):
    """
    Consider using one of month_plot or quarter_plot unless you need
    irregular plotting

    Parameters
    ----------
    grouped_x : iterable of DataFrames
        Should be a GroupBy object (or similar pair of group_names and groups
        as DataFrames) with a DatetimeIndex or PeriodIndex. A group without
        observations is drawn as an empty slot as wide as the largest group.

        .. versionchanged:: 0.16.0

           Groups without observations are allowed. They raised an
           IndexError.
    xticklabels : list of str
        List of season labels, one for each group.
    ylabel : str, optional
        Label for y axis
    ax : AxesSubplot, optional
        If given, this subplot is used to plot in instead of a new figure being
        created.

    Returns
    -------
    Figure
        If `ax` is None, the created figure.  Otherwise the figure to which
        `ax` is connected.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.
    """
    fig, ax = utils.create_mpl_ax(ax)
    groups = [df for _, df in grouped_x]
    width = max((len(df) for df in groups), default=0)
    start = 0
    ticks = []
    for df in groups:
        if len(df) == 0:
            ticks.append(start + (width - 1) / 2)
            start += width
            continue
        df = df.copy()  # or sort balks for series. may be better way
        df = df.sort_index()
        nobs = len(df)
        x_plot = np.arange(start, start + nobs)
        ticks.append(x_plot.mean())
        ax.plot(x_plot, df.values, "k")
        ax.hlines(df.values.mean(), x_plot[0], x_plot[-1], colors="r", linewidth=3)
        start += nobs

    ax.set_xticks(ticks)
    ax.set_xticklabels(xticklabels)
    ax.set_ylabel(ylabel)
    ax.margins(0.1, 0.05)
    return fig


def _series_at_dates(x, dates, freq):
    """
    The values of x for the periods of dates, as a Series

    The values of `x` are used in order. A longer or shorter Series with a
    PeriodIndex that holds all of `dates` is deprecated, and its values at
    `dates` are used, as 0.15.0 did.
    """
    index = pd.PeriodIndex(dates, freq=freq)
    if (
        isinstance(x, pd.Series)
        and len(x) != len(index)
        and isinstance(x.index, pd.PeriodIndex)
        and x.index.is_unique
        and index.isin(x.index).all()
    ):
        warnings.warn(
            "x with a PeriodIndex and dates for a part of it is deprecated and "
            "will raise a ValueError in statsmodels 0.18. The values of x at "
            "dates are plotted. Pass x.loc[dates], or leave dates out.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        x = x.reindex(index)
    return pd.Series(array_like(x, "x", ndim=1), index=index)


def month_plot(x, dates=None, ylabel=None, ax=None, *, all_seasons=False):
    """
    Seasonal plot of monthly data

    Parameters
    ----------
    x : array_like
        Seasonal data to plot. If dates is None, x must be a pandas object
        with a PeriodIndex or DatetimeIndex with a monthly frequency.
    dates : array_like, optional
        If `x` is not a pandas object, then dates must be supplied. If given,
        the values of `x` are used with these dates, also when `x` is a pandas
        object, whatever its index.

        .. versionchanged:: 0.16.0

           The index of a pandas object `x` is ignored. Its values were
           aligned on the dates, and were missing unless its index was a
           PeriodIndex of these dates.

        .. deprecated:: 0.16.0

           A Series with a monthly PeriodIndex that holds `dates` and more or
           fewer values than `dates` gives a ``FutureWarning``, and its values
           at `dates` are used. It will raise a ``ValueError`` in statsmodels
           0.18.
    ylabel : str, optional
        The label for the y-axis. No label is drawn if not given.

        .. versionchanged:: 0.16.0

           A FutureWarning is raised when `ylabel` is not given and `x` has
           a name. After statsmodels 0.18 is released, the name of `x` will
           be the label when `ylabel` is not given.
    ax : Axes, optional
        Existing axes instance.
    all_seasons : bool, optional
        If True, every month has a slot and a label, empty for a month
        without observations. If False (default), only the months with
        observations are plotted, next to each other.

        .. versionadded:: 0.16.0

    Returns
    -------
    Figure
       If `ax` is provided, the Figure instance attached to `ax`. Otherwise
       a new Figure instance.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    Notes
    -----
    .. versionchanged:: 0.16.0
       Only the months that have observations are plotted and labeled. The
       labels of all the months raised a ValueError when some month had no
       observations.

    .. versionchanged:: 0.16.0

       Complex ``x`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> import pandas as pd

    >>> dta = sm.datasets.elnino.load_pandas().data
    >>> dta['YEAR'] = dta.YEAR.astype(int).astype(str)
    >>> dta = dta.set_index('YEAR').T.unstack()
    >>> dates = pd.to_datetime(list(map(lambda x: '-'.join(x) + '-1',
    ...                                 dta.index.values)), format='%Y-%b-%d')
    >>> dta.index = pd.DatetimeIndex(dates, freq='MS')
    >>> fig = sm.graphics.tsa.month_plot(dta)

    .. plot:: plots/graphics_tsa_month_plot.py
    """

    _warn_ylabel_name("month_plot", x, ylabel)
    if dates is None:
        from statsmodels.tools.data import _check_period_index

        _check_period_index(x, freq="M")
        x = _check_complex(_to_float(x), "x")
    else:
        x = _series_at_dates(x, dates, "M")

    # there's no zero month; only the months with observations are plotted
    # unless all_seasons is True
    all_seasons = bool_like(all_seasons, "all_seasons")
    months = range(1, 13) if all_seasons else np.unique(x.index.month)
    groups = dict(list(x.groupby(lambda y: y.month)))
    grouped = [(m, groups.get(m, x.iloc[:0])) for m in months]
    xticklabels = [calendar.month_abbr[m] for m in months]
    return seasonal_plot(grouped, xticklabels, ylabel=ylabel, ax=ax)


def quarter_plot(x, dates=None, ylabel=None, ax=None, *, all_seasons=False):
    """
    Seasonal plot of quarterly data

    Parameters
    ----------
    x : array_like
        Seasonal data to plot. If dates is None, x must be a pandas object
        with a PeriodIndex or DatetimeIndex with a quarterly frequency.
    dates : array_like, optional
        If `x` is not a pandas object, then dates must be supplied. If given,
        the values of `x` are used with these dates, also when `x` is a pandas
        object, whatever its index.

        .. versionchanged:: 0.16.0

           The index of a pandas object `x` is ignored. Its values were
           aligned on the dates, and were missing unless its index was a
           PeriodIndex of these dates.

        .. deprecated:: 0.16.0

           A Series with a quarterly PeriodIndex that holds `dates` and more or
           fewer values than `dates` gives a ``FutureWarning``, and its values
           at `dates` are used. It will raise a ``ValueError`` in statsmodels
           0.18.
    ylabel : str, optional
        The label for the y-axis. No label is drawn if not given.

        .. versionchanged:: 0.16.0

           A FutureWarning is raised when `ylabel` is not given and `x` has
           a name. After statsmodels 0.18 is released, the name of `x` will
           be the label when `ylabel` is not given.
    ax : Axes, optional
        Existing axes instance.
    all_seasons : bool, optional
        If True, every quarter has a slot and a label, empty for a quarter
        without observations. If False (default), only the quarters with
        observations are plotted, next to each other.

        .. versionadded:: 0.16.0

    Returns
    -------
    Figure
       If `ax` is provided, the Figure instance attached to `ax`. Otherwise
       a new Figure instance.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    Notes
    -----
    .. versionchanged:: 0.16.0
       Only the quarters that have observations are plotted and labeled. The
       labels of all the quarters raised a ValueError when some quarter had
       no observations.

    .. versionchanged:: 0.16.0

       Complex ``x`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> import pandas as pd

    >>> dta = sm.datasets.elnino.load_pandas().data
    >>> dta['YEAR'] = dta.YEAR.astype(int).astype(str)
    >>> dta = dta.set_index('YEAR').T.unstack()
    >>> dates = pd.to_datetime(list(map(lambda x: '-'.join(x) + '-1',
    ...                                 dta.index.values)), format='%Y-%b-%d')
    >>> dta.index = dates.to_period('Q')
    >>> fig = sm.graphics.tsa.quarter_plot(dta)

    .. plot:: plots/graphics_tsa_quarter_plot.py
    """

    _warn_ylabel_name("quarter_plot", x, ylabel)
    if dates is None:
        from statsmodels.tools.data import _check_period_index

        _check_period_index(x, freq="Q")
        x = _check_complex(_to_float(x), "x")
    else:
        x = _series_at_dates(x, dates, "Q")

    # only the quarters with observations are plotted unless all_seasons is
    # True
    all_seasons = bool_like(all_seasons, "all_seasons")
    quarters = range(1, 5) if all_seasons else np.unique(x.index.quarter)
    groups = dict(list(x.groupby(lambda y: y.quarter)))
    grouped = [(q, groups.get(q, x.iloc[:0])) for q in quarters]
    xticklabels = [f"q{q}" for q in quarters]
    return seasonal_plot(grouped, xticklabels, ylabel=ylabel, ax=ax)


def plot_predict(
    result,
    start=None,
    end=None,
    dynamic=False,
    alpha=0.05,
    ax=None,
    **predict_kwargs,
):
    """
    Plot forecasts

    Parameters
    ----------
    result : Result
        Any model result supporting ``get_prediction``.
    start : int, str, or datetime, optional
        Zero-indexed observation number at which to start forecasting,
        i.e., the first forecast is start. Can also be a date string to
        parse or a datetime type. Default is the zeroth observation.
    end : int, str, or datetime, optional
        Zero-indexed observation number at which to end forecasting, i.e.,
        the last forecast is end. Can also be a date string to
        parse or a datetime type. However, if the dates index does not
        have a fixed frequency, end must be an integer index if you
        want out of sample prediction. Default is the last observation in
        the sample.
    dynamic : bool, int, str, or datetime, optional
        Integer offset relative to `start` at which to begin dynamic
        prediction. Can also be an absolute date string to parse or a
        datetime type (these are not interpreted as offsets).
        Prior to this observation, true endogenous values will be used for
        prediction; starting with this observation and continuing through
        the end of prediction, forecasted endogenous values will be used
        instead.
    alpha : float or None, optional
        The tail probability not covered by the confidence interval. Must
        be in (0, 1). Confidence interval is constructed assuming normally
        distributed shocks. If None, figure will not show the confidence
        interval.
    ax : AxesSubplot, optional
        matplotlib Axes instance to use
    **predict_kwargs
        Any additional keyword arguments to pass to ``result.get_prediction``.

    Returns
    -------
    Figure
        matplotlib Figure containing the prediction plot.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.
    """
    from statsmodels.graphics.utils import _import_mpl, create_mpl_ax

    _ = _import_mpl()
    fig, ax = create_mpl_ax(ax)

    # use predict so you set dates
    pred: PredictionResults = result.get_prediction(
        start=start, end=end, dynamic=dynamic, **predict_kwargs
    )
    mean = pred.predicted_mean
    if isinstance(mean, (pd.Series, pd.DataFrame)):
        x = mean.index
        mean.plot(ax=ax, label="forecast")
    else:
        x = np.arange(mean.shape[0])
        ax.plot(x, mean, label="forecast")

    if alpha is not None:
        label = f"{1 - alpha:.0%} confidence interval"
        ci = pred.conf_int(alpha=alpha)
        conf_int = np.asarray(ci)

        ax.fill_between(
            x,
            conf_int[:, 0],
            conf_int[:, 1],
            color="gray",
            alpha=0.5,
            label=label,
        )

    ax.legend(loc="best")

    return fig


def seasonal_diagnostic_plot(x, period, subplots=None, labels=None, nrows=1, **kwargs):
    """
    Seasonal-Diagnostic Plot, as described by [1]_

    Parameters
    ----------
    x : DecomposeResult
        The result of your seasonal decomposition.
    period : int
        The length of the period. Should match the `period` parameter used to
        decompose the series.
    subplots : int, list of int, or ndarray of int, optional
        If `period` is large, `subplots` can be used to specify how many should
        be plotted. If `subplots` is an `int`, the periods are selected evenly
        from `range(period)`. If `subplots` is a list or ndarray of `int`, the
        periods with those indices will be selected for the subplots. By
        default, `subplots=period`.

        .. versionchanged:: 0.16.0

           A NumPy integer or a float with an integral value is a number of
           subplots, and an ndarray or a list of NumPy integers selects
           periods. Bools raise a TypeError.

        .. deprecated:: 0.16.0

           True, and True or False in a list that also holds ints, give a
           ``FutureWarning`` and are used as 1 and 0. They will raise a
           ``TypeError`` in statsmodels 0.18.
    labels : sequence of str, optional
        Labels for the displayed period subplots.
    nrows : int, optional
        The number of rows on which to display the plots.
    **kwargs
        Additional keyword arguments passed to ``plt.subplots``, such as
        ``figsize`` or ``ncols``.

    Returns
    -------
    fig : Figure
        Returns a matplotlib object of type Figure with the
        Seasonal-Diagnostic Plot.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    Notes
    -----
    .. versionchanged:: 0.16.0
       The cycle-subseries include the observations of a last cycle that is
       not complete. The last observations of the series were left out of the
       subseries of the first positions of the cycle, unless the number of
       observations was a multiple of `period`.

    .. versionchanged:: 0.16.0
       The result of the decomposition of an array, with arrays as components,
       is accepted: the positions in the series are shown on the horizontal
       axes. It raised an AttributeError.

    Examples
    --------
    >>> from statsmodels.datasets import co2
    >>> from statsmodels.tsa.seasonal import STL
    >>> from statsmodels.graphics.tsaplots import seasonal_diagnostic_plot

    >>> data = (co2.load().data
    ...         .loc[lambda df: df.index.isocalendar().week<53]
    ...         .loc['1986-01-01':]
    ... )

    >>> res = STL(data, period=52, seasonal=21).fit()
    >>> _ = seasonal_diagnostic_plot(res, period=52, subplots=6, nrows=2)

    .. plot:: plots/graphics_tsa_plot_sdp1.py

    >>> from statsmodels.datasets import elnino
    >>> from statsmodels.tsa.seasonal import STL
    >>> from statsmodels.graphics.tsaplots import seasonal_diagnostic_plot
    >>> import pandas as pd

    >>> month_dict = {'JAN':1, 'FEB':2, 'MAR':3, 'APR':4, 'MAY':5, 'JUN':6,
    ...               'JUL':7, 'AUG':8, 'SEP':9, 'OCT':10, 'NOV':11, 'DEC':12}
    >>> data = (elnino.load().data
    ...    .rename(columns=month_dict)
    ...    .melt(id_vars=['YEAR'], var_name='month')
    ...    .assign(day=1,
    ...            date = lambda df: pd.to_datetime(
    ...                    df[['YEAR', 'month', 'day']]))
    ...    .drop(columns=['YEAR', 'month', 'day'])
    ...    .set_index('date')
    ...    .sort_index()
    ...   )

    >>> res = STL(data, period=12, seasonal=53).fit()
    >>> labels=['January', 'February', 'March', 'November']
    >>> _ = seasonal_diagnostic_plot(res, period=12, subplots=[0,1,2,10],
    ...                              labels=labels, nrows=2)

    .. plot:: plots/graphics_tsa_plot_sdp2.py

    References
    ----------
    .. [1] Cleveland, Robert B., William S. Cleveland, Jean E. McRae, Irma
       Terpenning (1990) "STL: A Seasonal-Trend Decomposition Procedure
       Based on Loess". Journal of Official Statistics, 6 (1), 3-33.
    """
    plt = utils._import_mpl()

    def seasonplot(x, period, period_length, ax=None):

        # every period_length-th observation from the position period, also in
        # a last cycle that is not complete
        # the components are arrays when the series that was decomposed is an
        # array: the positions in the series are the index
        seasonal_k = pd.Series(x.seasonal).iloc[period::period_length]
        residual_k = pd.Series(x.resid).iloc[period::period_length]
        mean = seasonal_k.mean()

        ax.plot(seasonal_k.index, seasonal_k + residual_k - mean, ".")
        ax.plot(seasonal_k.index, seasonal_k - mean)
        return ax

    if subplots is None:
        subplots = period

    # 0.15.0 used True as 1, and True and False in a list of ints as 1 and 0.
    # A list of bools only is not read as positions.
    if subplots is True:
        subplots = int_like(subplots, "subplots", bool_deprecated=True)
    elif isinstance(subplots, list) and not all(isinstance(i, bool) for i in subplots):
        subplots = [
            int_like(i, "subplots", bool_deprecated=True) if isinstance(i, bool) else i
            for i in subplots
        ]

    if is_int_like(subplots):
        subplots = int(subplots)
        if subplots > period:
            raise ValueError("subplots cannot be larger than period.")
        p_to_plot = np.floor(np.arange(subplots) * period / subplots).astype(int)
    elif isinstance(subplots, (list, np.ndarray)) and all(
        is_int_like(i, strict=True) for i in subplots
    ):
        p_to_plot = subplots
        subplots = len(p_to_plot)
    else:
        raise TypeError("subplots must be either an int or a list of ints.")

    if labels is None:
        labels = [f"Cycle-subseries {int(i + 1)}" for i in p_to_plot]
    elif len(labels) != subplots:
        raise ValueError(
            "The number of labels does not match the number of periods to plot."
        )

    kwargs.setdefault("ncols", np.ceil(subplots / nrows).astype(int))
    kwargs.setdefault("figsize", (kwargs["ncols"] * 2, nrows * 2 + 0.5))
    fig, axs = plt.subplots(
        sharex=True, sharey=True, squeeze=False, nrows=nrows, **kwargs
    )

    for i, ax in enumerate(fig.get_axes()):
        if i < subplots:
            ax = seasonplot(x, p_to_plot[i], period, ax=ax)
            ax.set_title(str(labels[i]))
            ax.set(xlabel="", ylabel="")
        else:
            fig.delaxes(ax)
            continue

    fig.tight_layout(w_pad=0.1)
    return fig
