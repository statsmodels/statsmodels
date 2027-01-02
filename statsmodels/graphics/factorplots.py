"""
Authors:    Josef Perktold, Skipper Seabold, Denis A. Engemann
"""

from statsmodels.compat.python import lrange

import warnings

import numpy as np
import pandas as pd

from statsmodels.graphics import utils
from statsmodels.graphics.plottools import rainbow
from statsmodels.tools._validation import array_like, is_default_index, string_like
from statsmodels.tools._validation.labels import _match_to_first
from statsmodels.tools._validation.validation import _check_complex, _to_float
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


def _align_subsets(x, trace, response):
    """
    Match Series that are missing rows of the longest one, which is deprecated

    0.15.0 matched them by label, so this was right for filtered data. Other
    input is returned unchanged.
    """
    series = (x, trace, response)
    if not all(isinstance(v, pd.Series) and v.index.is_unique for v in series):
        return series
    longest = max(series, key=len).index
    subsets = [v.index for v in series if len(v) < len(longest)]
    # A default index of a shorter Series need not refer to the same rows
    if (
        not subsets
        or not all(v.index.isin(longest).all() for v in series)
        or any(is_default_index(index) for index in subsets)
    ):
        return series
    warnings.warn(
        "x, trace and response with different rows are deprecated and will "
        "raise a ValueError in statsmodels 0.18. They are matched by label and "
        "only the rows that all three have are used. Pass Series with the same "
        "index.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    rows = x.index.union(trace.index).union(response.index)
    rows = rows[
        rows.isin(x.index) & rows.isin(trace.index) & rows.isin(response.index)
    ]
    return tuple(v.reindex(rows) for v in series)


def interaction_plot(
    x,
    trace,
    response,
    func="mean",
    ax=None,
    plottype="b",
    xlabel=None,
    ylabel=None,
    colors=None,
    markers=None,
    linestyles=None,
    legendloc="best",
    legendtitle=None,
    error_func=None,
    **kwargs,
):
    """
    Interaction plot for factor level statistics

    Parameters
    ----------
    x : array_like
        The `x` factor levels constitute the x-axis. If a `pandas.Series` is
        given its name will be used in `xlabel` if `xlabel` is None.
    trace : array_like
        The `trace` factor levels will be drawn as lines in the plot.
        If `trace` is a `pandas.Series` its name will be used as the
        `legendtitle` if `legendtitle` is None.
    response : array_like
        The response or dependent variable. If a `pandas.Series` is given
        its name will be used in `ylabel` if `ylabel` is None.
    func : str or callable, optional
        Anything accepted by `pandas.DataFrame.aggregate`. This is applied to
        the response variable grouped by the trace levels.
    ax : AxesSubplot, optional
        Matplotlib axes instance
    plottype : {'b', 'both', 'l', 'line', 's', 'scatter'}, optional
        The type of plot to return. Can be 'l', 's', or 'b'
    xlabel : str, optional
        Label to use for `x`. Default is 'X'. If `x` is a `pandas.Series` it
        will use the series names.
    ylabel : str, optional
        Name to use for `response` in the label of the y axis, which is
        '<func> of <name>' with the name of the function `func`. Default
        is the name of `response` if it is a named `pandas.Series` and
        'response' otherwise.
    colors : sequence of color, optional
        If given, must have length == number of levels in trace.
    markers : sequence of str, optional
        If given, must have length == number of levels in trace
    linestyles : sequence of str, optional
        If given, must have length == number of levels in trace.
    legendloc : str or int, optional
        Location passed to the legend command.
    legendtitle : str, optional
        Title of the legend.
    error_func : callable, optional
        Function that returns the half-length of the error bar of a cell, the
        observations with one level of `trace` and one level of `x`, for
        example ``scipy.stats.sem`` for the standard error. It is called with a
        `pandas.Series` of the response values of the cell that are not
        missing, and the bar reaches that far below and above the plotted
        value. If None, no error bars are drawn.

        .. versionadded:: 0.16.0
    **kwargs
        These will be passed to the plot command used either plot or scatter.
        If you want to control the overall plotting options, use kwargs.

    Returns
    -------
    Figure
        The figure given by `ax.figure` or a new instance.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    Notes
    -----
    If categorical factors are supplied levels will be internally
    recoded to integers. This ensures matplotlib compatibility. Uses
    a DataFrame to calculate an `aggregate` statistic for each level of the
    factor or group given by `trace`.

    .. versionchanged:: 0.16.0

       Complex ``response`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    .. versionchanged:: 0.16.0

       Series `x`, `trace` and `response` are matched by label, and paired
       by position with arrays and with a default index (see
       :ref:`labelled_inputs`). Indexes with different labels raise a
       ``ValueError``. Before, pandas aligned them with the union of their
       indexes, which paired the observations wrongly when an array `x`, or
       an unnamed `x` with string levels, was used with Series whose labels
       were in different orders, and raised an unclear ``ValueError`` when
       the indexes had different labels or one was the default index.

    .. deprecated:: 0.16.0

       Series with different rows, all of them rows of the longest one and
       none of the shorter ones with a default index, are still matched by
       label and give a ``FutureWarning``. Only the rows that all three have
       are used. This includes ``response.dropna()``. It will raise a
       ``ValueError`` in statsmodels 0.18.

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.graphics.factorplots import interaction_plot
    >>> rng = np.random.default_rng(12345)
    >>> weight = rng.integers(1, 4, size=60)
    >>> duration = rng.integers(1, 3, size=60)
    >>> days = np.log(rng.integers(1, 30, size=60))
    >>> fig = interaction_plot(weight, duration, days,
    ...             colors=['red','blue'], markers=['D','^'], ms=10)
    >>> import matplotlib.pyplot as plt
    >>> plt.show()

    Add error bars of one standard error of the mean of each cell, or of the
    half-length of its 95% confidence interval

    >>> from scipy import stats
    >>> fig = interaction_plot(weight, duration, days, error_func=stats.sem)
    >>> def half_width(values):
    ...     return stats.t.ppf(0.975, len(values) - 1) * stats.sem(values)
    >>> fig = interaction_plot(weight, duration, days, error_func=half_width)

    .. plot::

       import numpy as np
       from statsmodels.graphics.factorplots import interaction_plot
       rng = np.random.default_rng(12345)
       weight = rng.integers(1, 4, size=60)
       duration = rng.integers(1, 3, size=60)
       days = np.log(rng.integers(1, 30, size=60))
       fig = interaction_plot(weight, duration, days,
                   colors=['red','blue'], markers=['D','^'], ms=10)
       import matplotlib.pyplot as plt
       #plt.show()
    """

    from pandas import DataFrame

    plottype = string_like(
        plottype,
        "plottype",
        options=("b", "both", "l", "line", "s", "scatter"),
        lower=False,
    )
    fig, ax = utils.create_mpl_ax(ax)

    response_name = ylabel or _series_name(response, "response")
    func_name = getattr(func, "__name__", str(func))
    ylabel = f"{func_name} of {response_name}"
    xlabel = xlabel or _series_name(x, "X")
    legendtitle = legendtitle or _series_name(trace, "Trace")

    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)

    x, trace, response = _align_subsets(x, trace, response)
    # The observations are matched by label whatever the option says:
    # pandas aligned them partly by label and partly by position
    trace, response = _match_to_first(
        x,
        trace,
        response,
        names=["x", "trace", "response"],
        func="interaction_plot",
        always=True,
    ).arrays
    x_values = x_levels = None
    x_array = array_like(x, "x", dtype=None, ndim=1)
    if isinstance(x_array[0], str):
        x_levels = np.unique(x_array).tolist()
        x_values = lrange(len(x_levels))
        x = _recode(x, dict(zip(x_levels, x_values, strict=True)))

    response = _check_complex(response, "response")
    # Paired by position, keeping the dtypes of Series
    data = DataFrame(
        {
            "x": _values(x),
            "trace": _values(trace),
            "response": _values(response),
        }
    )
    cells = data.groupby(["trace", "x"])
    plot_data = cells.aggregate(func)
    if error_func is not None:
        plot_data["error"] = cells["response"].apply(
            lambda values: error_func(_to_float(values).dropna())
        )
    plot_data = plot_data.reset_index()

    # return data
    # check plot args
    n_trace = len(plot_data["trace"].unique())

    linestyles = ["-"] * n_trace if linestyles is None else linestyles
    markers = ["."] * n_trace if markers is None else markers
    colors = rainbow(n_trace) if colors is None else colors

    if len(linestyles) != n_trace:
        raise ValueError("Must be a linestyle for each trace level")
    if len(markers) != n_trace:
        raise ValueError("Must be a marker for each trace level")
    if len(colors) != n_trace:
        raise ValueError("Must be a color for each trace level")

    if plottype in {"both", "b"}:
        for i, (_, group) in enumerate(plot_data.groupby("trace")):
            # trace label
            label = str(group["trace"].values[0])
            ax.plot(
                group["x"],
                group["response"],
                color=colors[i],
                marker=markers[i],
                label=label,
                linestyle=linestyles[i],
                **kwargs,
            )
    elif plottype in {"line", "l"}:
        for i, (_, group) in enumerate(plot_data.groupby("trace")):
            # trace label
            label = str(group["trace"].values[0])
            ax.plot(
                group["x"],
                group["response"],
                color=colors[i],
                label=label,
                linestyle=linestyles[i],
                **kwargs,
            )
    else:  # plottype == "scatter" or plottype == "s"
        for i, (_, group) in enumerate(plot_data.groupby("trace")):
            # trace label
            label = str(group["trace"].values[0])
            ax.scatter(
                group["x"],
                group["response"],
                color=colors[i],
                label=label,
                marker=markers[i],
                **kwargs,
            )

    if error_func is not None:
        for i, (_, group) in enumerate(plot_data.groupby("trace")):
            ax.errorbar(
                group["x"],
                group["response"],
                yerr=group["error"],
                fmt="none",
                ecolor=colors[i],
            )

    ax.legend(loc=legendloc, title=legendtitle)
    ax.margins(0.1)

    if all([x_levels, x_values]):
        ax.set_xticks(x_values)
        ax.set_xticklabels(x_levels)
    return fig


def _values(obj):
    """The values of a `pandas.Series`, or `obj` itself"""
    return obj.array if isinstance(obj, pd.Series) else obj


def _series_name(obj, default):
    """The name of a `pandas.Series`, or `default` if there is none"""
    name = getattr(obj, "name", None)
    return default if name is None else name


def _recode(x, levels):
    """
    Recode categorical data to int factor

    Parameters
    ----------
    x : array_like
        Categorically coded data.  If a `Series`, its name and index are
        kept in the result.
    levels : dict
        Mapping of labels to integer codings.

    Returns
    -------
    out : ndarray or Series
        The recoded data as an ndarray, or as a Series with the same name
        and index as `x` if `x` was a `pandas.Series`.
    """
    from pandas import Series

    name = None
    index = None

    if isinstance(x, Series):
        name = x.name
        index = x.index

    x = np.asarray(x)
    out = np.empty(x.shape[0], dtype=int)
    for level, coding in levels.items():
        out[x == level] = coding

    if name:
        out = Series(out, name=name, index=index)

    return out
