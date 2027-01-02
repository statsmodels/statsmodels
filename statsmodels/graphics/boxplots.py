"""Variations on boxplots"""

# Author: Ralf Gommers
# Based on code by Flavio Coelho and Teemu Ikonen.

import numpy as np
from scipy.stats import gaussian_kde

from statsmodels.stats.stattools import medcouple
from statsmodels.tools._validation import array_like, string_like
from statsmodels.tools.rng_qrng import check_random_state

from . import utils

__all__ = ["adjusted_boxplot", "beanplot", "violinplot"]


def adjusted_boxplot(data, ax=None, labels=None, positions=None):
    r"""
    Boxplot of each dataset in a sequence, with fences adjusted for skewness

    The boxplot of Hubert and Vandervieren [1]_. The fences that separate the
    whiskers from the outliers depend on the medcouple, a robust measure of
    skewness, so that skewed data do not give many false outliers in the long
    tail.

    Parameters
    ----------
    data : sequence of array_like
        One-dimensional data arrays, one array per box. Missing and infinite
        values are not allowed.
    ax : AxesSubplot, optional
        If given, this subplot is used to plot in instead of a new figure being
        created.
    labels : sequence of str, optional
        Tick labels for the horizontal axis.  If not given, the positions of the
        boxes are shown.
    positions : array_like, optional
        Positions of the boxes on the horizontal axis.  If not given, integers
        ``1..len(data)`` are used.

    Returns
    -------
    Figure
        If `ax` is None, the created figure.  Otherwise the figure to which
        `ax` is connected.

    See Also
    --------
    statsmodels.stats.stattools.medcouple : Robust measure of skewness.
    violinplot : Violin plot.
    matplotlib.pyplot.boxplot : Standard boxplot.

    Notes
    -----
    A box goes from the lower hinge :math:`Q_1` to the upper hinge :math:`Q_3`,
    with a line at the median.  The hinges are the medians of the lower and the
    upper half of the sorted data, and both halves include the median if the
    number of observations is odd, so they can differ from the quartiles of
    ``matplotlib.pyplot.boxplot``.  With :math:`IQR = Q_3 - Q_1` and the
    medcouple :math:`MC`, the fences are

    .. math::

       [Q_1 - 1.5 e^{-4 MC} IQR, \, Q_3 + 1.5 e^{3 MC} IQR], \quad MC \geq 0

       [Q_1 - 1.5 e^{-3 MC} IQR, \, Q_3 + 1.5 e^{4 MC} IQR], \quad MC < 0

    The whiskers end at the smallest and the largest observation inside the
    fences, and the observations outside of the fences are drawn as points.

    With more than 100 observations, ``adjboxStats`` of the R package
    robustbase computes the medcouple without reflection by default, so that
    its fences can differ slightly.

    .. versionadded:: 0.16.0

    References
    ----------
    .. [1] M. Hubert and E. Vandervieren, "An adjusted boxplot for skewed
       distributions", Computational Statistics & Data Analysis, vol. 52,
       pp. 5186-5201, 2008.

    Examples
    --------
    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> rng = np.random.default_rng(5362)
    >>> data = [rng.lognormal(size=200), rng.normal(size=200)]
    >>> fig = sm.graphics.adjusted_boxplot(data, labels=["lognormal", "normal"])
    """
    data = [
        array_like(values, "data", dtype=np.floating, mindim=0, allow_complex=False)
        for values in data
    ]
    if any(x.ndim != 1 or x.size == 0 or not np.isfinite(x).all() for x in data):
        raise ValueError(
            "data must be a sequence of non-empty 1-d arrays without missing or "
            "infinite values"
        )

    fig, ax = utils.create_mpl_ax(ax)
    if positions is None:
        positions = np.arange(len(data)) + 1

    ax.bxp([_adjusted_box_stats(x) for x in data], positions=positions)
    # Set ticks and tick labels of horizontal axis.
    _set_ticks_labels(ax, data, labels, positions, {})

    return fig


def _adjusted_box_stats(x):
    """The statistics of one box of `adjusted_boxplot`, as used by `Axes.bxp`"""
    x = np.sort(x)
    # Tukey's hinges
    half = (x.size + 1) // 2
    q1, med, q3 = (np.median(part) for part in (x[:half], x, x[-half:]))
    # The exact medcouple needs memory of order n**2.  The fast algorithm is
    # meant for large samples and warns for small ones.
    mc = medcouple(x, use_fast=x.size > 5000) if x.size > 1 else 0.0
    lower, upper = (-4, 3) if mc >= 0 else (-3, 4)
    outside = (x < q1 - 1.5 * np.exp(lower * mc) * (q3 - q1)) | (
        x > q3 + 1.5 * np.exp(upper * mc) * (q3 - q1)
    )
    inside = x[~outside]
    return {
        "med": med,
        "q1": q1,
        "q3": q3,
        "whislo": inside[0],
        "whishi": inside[-1],
        "fliers": x[outside],
    }


def violinplot(
    data,
    ax=None,
    labels=None,
    positions=None,
    side="both",
    show_boxplot=True,
    plot_opts=None,
):
    """
    Make a violin plot of each dataset in the `data` sequence

    A violin plot is a boxplot combined with a kernel density estimate of the
    probability density function per point.

    Parameters
    ----------
    data : sequence of array_like
        Data arrays, one array per value in `positions`.
    ax : AxesSubplot, optional
        If given, this subplot is used to plot in instead of a new figure being
        created.
    labels : sequence of str, optional
        Tick labels for the horizontal axis.  If not given, integers
        ``1..len(data)`` are used.
    positions : array_like, optional
        Position array, used as the horizontal axis of the plot.  If not given,
        spacing of the violins will be equidistant.
    side : {'both', 'left', 'right'}, optional
        How to plot the violin.  Default is 'both'.  The 'left', 'right'
        options can be used to create asymmetric violin plots.
    show_boxplot : bool, optional
        Whether or not to show normal box plots on top of the violins.
        Default is True.
    plot_opts : dict, optional
        A dictionary with plotting options.  Any of the following can be
        provided, if not present in `plot_opts` the defaults will be used::

          - 'violin_fc', MPL color.  Fill color for violins.  Default is '#66c2a5'.
          - 'violin_ec', MPL color.  Edge color for violins.  Default is 'k'.
          - 'violin_lw', scalar.  Edge linewidth for violins.  Default is 1.
          - 'violin_alpha', float.  Transparency of violins.  Default is 0.5.
          - 'cutoff', bool.  If True, limit violin range to data range.
                Default is False.
          - 'cutoff_val', scalar.  Where to cut off violins if `cutoff` is
                True.  Default is 1.5 standard deviations.
          - 'cutoff_type', {'std', 'abs'}.  Whether cutoff value is absolute,
                or in standard deviations.  Default is 'std'.
          - 'violin_width' : float.  Relative width of violins.  Max available
                space is 1, default is 0.8.
          - 'label_fontsize', MPL fontsize.  Adjusts fontsize only if given.
          - 'label_rotation', scalar.  Adjusts label rotation only if given.
                Specify in degrees.
          - 'bw_factor', Adjusts the scipy gaussian_kde kernel. default: None.
                Options for scalar or callable.

    Returns
    -------
    Figure
        If `ax` is None, the created figure.  Otherwise the figure to which
        `ax` is connected.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    See Also
    --------
    beanplot : Bean plot, builds on `violinplot`.
    matplotlib.pyplot.boxplot : Standard boxplot.

    Notes
    -----
    The appearance of violins can be customized with `plot_opts`.  If
    customization of boxplot elements is required, set `show_boxplot` to False
    and plot it on top of the violins by calling the Matplotlib `boxplot`
    function directly.  For example::

        violinplot(data, ax=ax, show_boxplot=False)
        ax.boxplot(data, sym='cv', whis=2.5)

    It can happen that the axis labels or tick labels fall outside the plot
    area, especially with rotated labels on the horizontal axis.  With
    Matplotlib 1.1 or higher, this can easily be fixed by calling
    ``ax.tight_layout()``.  With older Matplotlib one has to use ``plt.rc`` or
    ``plt.rcParams`` to fix this, for example::

        plt.rc('figure.subplot', bottom=0.25)
        violinplot(data, ax=ax)

    .. versionchanged:: 0.16.0

       Integer and boolean data are converted to double. With ``cutoff_type="abs"`` the
       range of small unsigned data, such as uint8, wrapped around, and the violins were
       drawn over the wrong range. Half precision data are also converted to double,
       and so are object arrays of numbers, which raised a ``ValueError``.

       Complex ``data`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    References
    ----------
    J.L. Hintze and R.D. Nelson, "Violin Plots: A Box Plot-Density Trace
    Synergism", The American Statistician, Vol. 52, pp.181-84, 1998.

    Examples
    --------
    We use the American National Election Survey 1996 dataset, which has Party
    Identification of respondents as independent variable and (among other
    data) age as dependent variable.

    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> data = sm.datasets.anes96.load_pandas()
    >>> party_ID = np.arange(7)
    >>> labels = ["Strong Democrat", "Weak Democrat", "Independent-Democrat",
    ...           "Independent-Independent", "Independent-Republican",
    ...           "Weak Republican", "Strong Republican"]

    Group age by party ID, and create a violin plot with it:

    >>> plt.rcParams['figure.subplot.bottom'] = 0.23  # keep labels visible
    >>> age = [data.exog['age'][data.endog == id] for id in party_ID]
    >>> fig = plt.figure()
    >>> ax = fig.add_subplot(111)
    >>> fig = sm.graphics.violinplot(age, ax=ax, labels=labels,
    ...                              plot_opts={'cutoff_val':5, 'cutoff_type':'abs',
    ...                                         'label_fontsize':'small',
    ...                                         'label_rotation':30})
    >>> xlabel = ax.set_xlabel("Party identification of respondent.")
    >>> ylabel = ax.set_ylabel("Age")
    >>> plt.show()

    .. plot:: plots/graphics_boxplot_violinplot.py
    """
    side = string_like(side, "side", options=("both", "left", "right"), lower=False)
    plot_opts = {} if plot_opts is None else plot_opts
    if max([np.size(arr) for arr in data]) == 0:
        msg = "No Data to make Violin: Try again!"
        raise ValueError(msg)

    fig, ax = utils.create_mpl_ax(ax)

    data = [
        array_like(values, "data", dtype=np.floating, mindim=0, allow_complex=False)
        for values in data
    ]
    if positions is None:
        positions = np.arange(len(data)) + 1

    # Determine available horizontal space for each individual violin.
    pos_span = np.max(positions) - np.min(positions)
    width = np.min(
        [0.15 * np.max([pos_span, 1.0]), plot_opts.get("violin_width", 0.8) / 2.0]
    )

    # Plot violins.
    for pos_data, pos in zip(data, positions, strict=True):
        _single_violin(ax, pos, pos_data, width, side, plot_opts)

    if show_boxplot:
        try:
            ax.boxplot(data, notch=1, positions=positions, orientation="vertical")
        except TypeError:
            # Remove after Matplotlib 3.10 is the minimum
            ax.boxplot(data, notch=1, positions=positions, vert=1)

    # Set ticks and tick labels of horizontal axis.
    _set_ticks_labels(ax, data, labels, positions, plot_opts)

    return fig


def _single_violin(ax, pos, pos_data, width, side, plot_opts):
    """Draw a single violin onto `ax` at position `pos`"""
    bw_factor = plot_opts.get("bw_factor", None)

    def _violin_range(pos_data, plot_opts):
        """Return array with correct range, with which violins can be plotted"""
        cutoff = plot_opts.get("cutoff", False)
        cutoff_type = plot_opts.get("cutoff_type", "std")
        cutoff_val = plot_opts.get("cutoff_val", 1.5)

        s = 0.0
        if not cutoff:
            if cutoff_type == "std":
                s = cutoff_val * np.std(pos_data)
            else:
                s = cutoff_val

        x_lower = kde.dataset.min() - s
        x_upper = kde.dataset.max() + s
        return np.linspace(x_lower, x_upper, 100)

    pos_data = np.asarray(pos_data)
    # Kernel density estimate for data at this position.
    kde = gaussian_kde(pos_data, bw_method=bw_factor)

    # Create violin for pos, scaled to the available space.
    xvals = _violin_range(pos_data, plot_opts)
    violin = kde.evaluate(xvals)
    violin = width * violin / violin.max()

    if side == "both":
        envelope_l, envelope_r = (-violin + pos, violin + pos)
    elif side == "right":
        envelope_l, envelope_r = (pos, violin + pos)
    else:  # side == "left"
        envelope_l, envelope_r = (-violin + pos, pos)

    # Draw the violin.
    ax.fill_betweenx(
        xvals,
        envelope_l,
        envelope_r,
        facecolor=plot_opts.get("violin_fc", "#66c2a5"),
        edgecolor=plot_opts.get("violin_ec", "k"),
        lw=plot_opts.get("violin_lw", 1),
        alpha=plot_opts.get("violin_alpha", 0.5),
    )

    return xvals, violin


def _set_ticks_labels(ax, data, labels, positions, plot_opts):
    """Set ticks and labels on horizontal axis"""

    # Set xticks and limits.
    ax.set_xlim([np.min(positions) - 0.5, np.max(positions) + 0.5])
    ax.set_xticks(positions)

    label_fontsize = plot_opts.get("label_fontsize")
    label_rotation = plot_opts.get("label_rotation")
    if label_fontsize or label_rotation:
        from matplotlib.artist import setp

    if labels is not None:
        if not len(labels) == len(data):
            msg = "Length of `labels` should equal length of `data`."
            raise ValueError(msg)

        xticknames = ax.set_xticklabels(labels)
        if label_fontsize:
            setp(xticknames, fontsize=label_fontsize)

        if label_rotation:
            setp(xticknames, rotation=label_rotation)


def beanplot(
    data,
    ax=None,
    labels=None,
    positions=None,
    side="both",
    jitter=False,
    plot_opts=None,
    *,
    rng=None,
):
    """
    Bean plot of each dataset in a sequence

    A bean plot is a combination of a `violinplot` (kernel density estimate of
    the probability density function per point) with a line-scatter plot of all
    individual data points.

    Parameters
    ----------
    data : sequence of array_like
        Data arrays, one array per value in `positions`.
    ax : AxesSubplot, optional
        If given, this subplot is used to plot in instead of a new figure being
        created.
    labels : sequence of str, optional
        Tick labels for the horizontal axis.  If not given, integers
        ``1..len(data)`` are used.
    positions : array_like, optional
        Position array, used as the horizontal axis of the plot.  If not given,
        spacing of the violins will be equidistant.
    side : {'both', 'left', 'right'}, optional
        How to plot the violin.  Default is 'both'.  The 'left', 'right'
        options can be used to create asymmetric violin plots.
    jitter : bool, optional
        If True, jitter markers within violin instead of plotting regular lines
        around the center.  This can be useful if the data is very dense.
    plot_opts : dict, optional
        A dictionary with plotting options.  All the options for `violinplot`
        can be specified, they will simply be passed to `violinplot`.  Options
        specific to `beanplot` are:

          - 'violin_width' : float.  Relative width of violins.  Max available
                space is 1, default is 0.8.
          - 'bean_color', MPL color.  Color of bean plot lines.  Default is 'k'.
                Also used for jitter marker edge color if `jitter` is True.
          - 'bean_size', scalar.  Line length as a fraction of maximum length.
                Default is 0.5.
          - 'bean_lw', scalar.  Linewidth, default is 0.5.
          - 'bean_show_mean', bool.  If True (default), show mean as a line.
          - 'bean_show_median', bool.  If True (default), show median as a
                marker.
          - 'bean_mean_color', MPL color.  Color of mean line.  Default is 'b'.
          - 'bean_mean_lw', scalar.  Linewidth of mean line, default is 2.
          - 'bean_mean_size', scalar.  Line length as a fraction of maximum length.
                Default is 0.5.
          - 'bean_median_color', MPL color.  Color of median marker.  Default
                is 'r'.
          - 'bean_median_marker', MPL marker.  Marker type, default is '+'.
          - 'jitter_marker', MPL marker.  Marker type for ``jitter=True``.
                Default is 'o'.
          - 'jitter_marker_size', int.  Marker size.  Default is 4.
          - 'jitter_fc', MPL color.  Jitter marker face color.  Default is
                'none' (no fill).
          - 'bean_legend_text', str.  If given, add a legend with given text.
    rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
        If `rng` is None, a new ``Generator`` is created using fresh
        entropy from the operating system. If `rng` is an int or array
        of ints, a new ``Generator`` is created, seeded with `rng`. If
        `rng` is already a ``Generator`` or ``RandomState`` instance,
        that instance is used.

    Returns
    -------
    Figure
        If `ax` is None, the created figure.  Otherwise the figure to which
        `ax` is connected.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    See Also
    --------
    violinplot : Violin plot, also used internally in `beanplot`.
    matplotlib.pyplot.boxplot : Standard boxplot.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Integer and boolean data are converted to double. With ``cutoff_type="abs"`` the
       range of small unsigned data, such as uint8, wrapped around, and the violins were
       drawn over the wrong range. Half precision data are also converted to double,
       and so are object arrays of numbers, which raised a ``ValueError``.

       Complex ``data`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    References
    ----------
    P. Kampstra, "Beanplot: A Boxplot Alternative for Visual Comparison of
    Distributions", J. Stat. Soft., Vol. 28, pp. 1-9, 2008.

    Examples
    --------
    We use the American National Election Survey 1996 dataset, which has Party
    Identification of respondents as independent variable and (among other
    data) age as dependent variable.

    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> data = sm.datasets.anes96.load_pandas()
    >>> party_ID = np.arange(7)
    >>> labels = ["Strong Democrat", "Weak Democrat", "Independent-Democrat",
    ...           "Independent-Independent", "Independent-Republican",
    ...           "Weak Republican", "Strong Republican"]

    Group age by party ID, and create a violin plot with it:

    >>> plt.rcParams['figure.subplot.bottom'] = 0.23  # keep labels visible
    >>> age = [data.exog['age'][data.endog == id] for id in party_ID]
    >>> fig = plt.figure()
    >>> ax = fig.add_subplot(111)
    >>> fig = sm.graphics.beanplot(age, ax=ax, labels=labels,
    ...                            plot_opts={'cutoff_val':5, 'cutoff_type':'abs',
    ...                                       'label_fontsize':'small',
    ...                                       'label_rotation':30})
    >>> xlabel = ax.set_xlabel("Party identification of respondent.")
    >>> ylabel = ax.set_ylabel("Age")
    >>> plt.show()

    .. plot:: plots/graphics_boxplot_beanplot.py
    """
    side = string_like(side, "side", options=("both", "left", "right"), lower=False)
    plot_opts = {} if plot_opts is None else plot_opts
    fig, ax = utils.create_mpl_ax(ax)

    data = [
        array_like(values, "data", dtype=np.floating, mindim=0, allow_complex=False)
        for values in data
    ]
    if positions is None:
        positions = np.arange(len(data)) + 1

    # Determine available horizontal space for each individual violin.
    pos_span = np.max(positions) - np.min(positions)
    violin_width = np.min(
        [0.15 * np.max([pos_span, 1.0]), plot_opts.get("violin_width", 0.8) / 2.0]
    )
    bean_width = np.min(
        [0.15 * np.max([pos_span, 1.0]), plot_opts.get("bean_size", 0.5) / 2.0]
    )
    bean_mean_width = np.min(
        [0.15 * np.max([pos_span, 1.0]), plot_opts.get("bean_mean_size", 0.5) / 2.0]
    )

    legend_txt = plot_opts.get("bean_legend_text", None)
    for pos_data, pos in zip(data, positions, strict=True):
        # Draw violins.
        xvals, violin = _single_violin(ax, pos, pos_data, violin_width, side, plot_opts)

        if jitter:
            # Draw data points at random coordinates within violin envelope.
            rng = check_random_state(rng)
            jitter_coord = pos + _jitter_envelope(pos_data, xvals, violin, side, rng)
            ax.plot(
                jitter_coord,
                pos_data,
                ls="",
                marker=plot_opts.get("jitter_marker", "o"),
                ms=plot_opts.get("jitter_marker_size", 4),
                mec=plot_opts.get("bean_color", "k"),
                mew=1,
                mfc=plot_opts.get("jitter_fc", "none"),
                label=legend_txt,
            )
        else:
            # Draw bean lines.
            ax.hlines(
                pos_data,
                pos - bean_width,
                pos + bean_width,
                lw=plot_opts.get("bean_lw", 0.5),
                color=plot_opts.get("bean_color", "k"),
                label=legend_txt,
            )

        # Show legend if required.
        if legend_txt is not None:
            _show_legend(ax)
            legend_txt = None  # ensure we get one entry per call to beanplot

        # Draw mean line.
        if plot_opts.get("bean_show_mean", True):
            ax.hlines(
                np.mean(pos_data),
                pos - bean_mean_width,
                pos + bean_mean_width,
                lw=plot_opts.get("bean_mean_lw", 2.0),
                color=plot_opts.get("bean_mean_color", "b"),
            )

        # Draw median marker.
        if plot_opts.get("bean_show_median", True):
            ax.plot(
                pos,
                np.median(pos_data),
                marker=plot_opts.get("bean_median_marker", "+"),
                color=plot_opts.get("bean_median_color", "r"),
            )

    # Set ticks and tick labels of horizontal axis.
    _set_ticks_labels(ax, data, labels, positions, plot_opts)

    return fig


def _jitter_envelope(pos_data, xvals, violin, side, rng):
    """Determine envelope for jitter markers"""
    if side == "both":
        low, high = (-1.0, 1.0)
    elif side == "right":
        low, high = (0, 1.0)
    else:  # side == "left"
        low, high = (-1.0, 0)

    jitter_envelope = np.interp(pos_data, xvals, violin)
    jitter_coord = jitter_envelope * rng.uniform(low=low, high=high, size=pos_data.size)

    return jitter_coord


def _show_legend(ax):
    """Utility function to show legend"""
    leg = ax.legend(loc=1, shadow=True, fancybox=True, labelspacing=0.2, borderpad=0.15)
    ltext = leg.get_texts()
    llines = leg.get_lines()

    from matplotlib.artist import setp

    setp(ltext, fontsize="small")
    setp(llines, linewidth=1)
