"""
Correlation plots

Author: Josef Perktold
License: BSD-3

example for usage with different options in
statsmodels/sandbox/examples/thirdparty/ex_ratereturn.py
"""
import warnings

import numpy as np

from statsmodels.tools._validation import array_like
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

from . import utils


def plot_corr(dcorr, xnames=None, ynames=None, title=None, normcolor=False,
              ax=None, cmap="RdYlBu_r"):
    """
    Plot correlation of many variables in a tight color grid

    Parameters
    ----------
    dcorr : ndarray
        Correlation matrix, square 2-D array.
    xnames : sequence of str, optional
        Labels for the horizontal axis.  If not given (None), then the
        matplotlib defaults (integers) are used.  If it is an empty list, [],
        then no ticks and labels are added.
    ynames : sequence of str, optional
        Labels for the vertical axis.  Works the same way as `xnames`.
        If not given, the same names as for `xnames` are re-used.  The
        first name is at the top, as the first row of `dcorr`.
    title : str, optional
        The figure title. If None, the default ('Correlation Matrix') is used.
        If ``title=''``, then no title is added.
    normcolor : bool or tuple of float, optional
        If False (default), then the color coding range corresponds to the
        range of `dcorr`.  If True, then the color range is normalized to
        (-1, 1).  If this is a tuple of two numbers, then they define the range
        for the color bar.
    ax : AxesSubplot, optional
        If `ax` is None, then a figure is created. If an axis instance is
        given, then only the main plot but not the colorbar is created.
    cmap : str or Matplotlib Colormap instance, optional
        The colormap for the plot.  Can be any valid Matplotlib Colormap
        instance or name.

    Returns
    -------
    Figure
        If `ax` is None, the created figure.  Otherwise the figure to which
        `ax` is connected.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``dcorr`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    Examples
    --------
    >>> import numpy as np
    >>> import matplotlib.pyplot as plt
    >>> import statsmodels.api as sm
    >>> import statsmodels.graphics.api as smg

    >>> hie_data = sm.datasets.randhie.load_pandas()
    >>> corr_matrix = np.corrcoef(hie_data.data.T)
    >>> fig = smg.plot_corr(corr_matrix, xnames=hie_data.names)
    >>> plt.show()

    .. plot:: plots/graphics_correlation_plot_corr.py
    """
    dcorr = array_like(dcorr, "dcorr", dtype=np.floating, allow_complex=False)
    if ax is None:
        create_colorbar = True
    else:
        create_colorbar = False

    fig, ax = utils.create_mpl_ax(ax)

    nvars = dcorr.shape[0]

    if ynames is None:
        ynames = xnames
    if title is None:
        title = "Correlation Matrix"
    if isinstance(normcolor, tuple):
        vmin, vmax = normcolor
    elif normcolor:
        vmin, vmax = -1.0, 1.0
    else:
        vmin, vmax = None, None

    axim = ax.imshow(dcorr, cmap=cmap, interpolation="nearest",
                     extent=(0, nvars, 0, nvars), vmin=vmin, vmax=vmax)

    # create list of label positions
    labelPos = np.arange(0, nvars) + 0.5

    if isinstance(ynames, list) and len(ynames) == 0:
        ax.set_yticks([])
    elif ynames is not None:
        ax.set_yticks(labelPos)
        ax.set_yticks(labelPos[:-1]+0.5, minor=True)
        ax.set_yticklabels(ynames[::-1], fontsize="small",
                           horizontalalignment="right")

    if isinstance(xnames, list) and len(xnames) == 0:
        ax.set_xticks([])
    elif xnames is not None:
        ax.set_xticks(labelPos)
        ax.set_xticks(labelPos[:-1]+0.5, minor=True)
        ax.set_xticklabels(xnames, fontsize="small", rotation=45,
                           horizontalalignment="right")

    if not title == "":
        ax.set_title(title)

    if create_colorbar:
        fig.colorbar(axim, use_gridspec=True)
    fig.tight_layout()

    ax.tick_params(which="minor", length=0)
    ax.tick_params(direction="out", top=False, right=False)
    ax.grid(True, which="minor", linestyle="-", color="w", lw=1)

    return fig


def plot_corr_grid(dcorrs, titles=None, ncols=None, normcolor=False, xnames=None,
                   ynames=None, fig=None, cmap="RdYlBu_r"):
    """
    Create a grid of correlation plots

    The individual correlation plots are assumed to all have the same
    variables, axis labels can be specified only once.

    Parameters
    ----------
    dcorrs : list or iterable of ndarrays
        List of correlation matrices.
    titles : sequence of str, optional
        List of titles for the subplots.  By default no title are shown.
    ncols : int, optional
        Number of columns in the subplot grid.  If not given, the number of
        columns is determined automatically.
    normcolor : bool or tuple of float, optional
        If False (default), then the color coding range corresponds to the
        range of `dcorr`.  If True, then the color range is normalized to
        (-1, 1).  If this is a tuple of two numbers, then they define the range
        for the color bar.
    xnames : sequence of str, optional
        Labels for the horizontal axis.  If not given (None), then the
        matplotlib defaults (integers) are used.  If it is an empty list, [],
        then no ticks and labels are added.  The labels are shown only under
        the panels in the bottom row.
    ynames : sequence of str, optional
        Labels for the vertical axis.  Works the same way as `xnames`.
        If not given, the same names as for `xnames` are re-used.  The
        labels are shown only for the panels in the left column.
    fig : Figure, optional
        If given, the panels and the colorbar are added to this figure, which
        is also returned.  Otherwise a new figure is created.
    cmap : str or Matplotlib Colormap instance, optional
        The colormap for the plot.  Can be any valid Matplotlib Colormap
        instance or name.

    Returns
    -------
    Figure
        If `fig` is None, the created figure.  Otherwise the figure that was
        passed in.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    Notes
    -----
    With ``normcolor=False`` each panel is colored with the range of its own
    matrix, but the colorbar shows the range of the first panel, which is
    wrong for the other panels if the matrices have different ranges.

    .. versionchanged:: 0.16.0

       With ``normcolor=False`` and matrices with different ranges a
       FutureWarning is raised. After statsmodels 0.18 is released, all
       panels will use the range from the smallest to the largest value in
       all matrices. To get this now, give the limits in `normcolor`.

    Examples
    --------
    >>> import numpy as np
    >>> import matplotlib.pyplot as plt
    >>> import statsmodels.api as sm

    In this example we just reuse the same correlation matrix several times.
    Of course in reality one would show a different correlation (measuring
    another type of correlation, for example Pearson (linear) and Spearman,
    Kendall (nonlinear) correlations) for the same variables.

    >>> hie_data = sm.datasets.randhie.load_pandas()
    >>> corr_matrix = np.corrcoef(hie_data.data.T)
    >>> fig = sm.graphics.plot_corr_grid([corr_matrix] * 8, xnames=hie_data.names)
    >>> plt.show()

    .. plot:: plots/graphics_correlation_plot_corr_grid.py
    """
    dcorrs = list(dcorrs)
    if not normcolor and len(dcorrs) > 1:
        ranges = {(float(np.min(c)), float(np.max(c))) for c in dcorrs}
        if len(ranges) > 1:
            vmin = min(r[0] for r in ranges)
            vmax = max(r[1] for r in ranges)
            warnings.warn(
                "With normcolor=False each panel is colored with the range of "
                "its own matrix, but the colorbar shows the range of the first "
                "panel. After statsmodels 0.18 is released all panels will use "
                "the range of all matrices, from the smallest to the largest "
                f"value. To get this now, use normcolor=({vmin}, {vmax}).",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
    if ynames is None:
        ynames = xnames

    if not titles:
        titles = [""]*len(dcorrs)

    n_plots = len(dcorrs)
    if ncols is not None:
        nrows = int(np.ceil(n_plots / float(ncols)))
    # Determine number of rows and columns, square if possible, otherwise
    # prefer a wide (more columns) over a high layout.
    elif n_plots < 4:
        nrows, ncols = 1, n_plots
    else:
        nrows = int(np.sqrt(n_plots))
        ncols = int(np.ceil(n_plots / float(nrows)))

    # Create a figure with the correct size
    aspect = min(ncols / float(nrows), 1.8)
    vsize = np.sqrt(nrows) * 5
    fig = utils.create_mpl_fig(fig, figsize=(vsize * aspect + 1, vsize))

    for i, c in enumerate(dcorrs):
        ax = fig.add_subplot(nrows, ncols, i+1)
        # Ensure to only plot labels on bottom row and left column
        _xnames = xnames if i + ncols >= n_plots else []
        _ynames = ynames if i % ncols == 0 else []
        plot_corr(c, xnames=_xnames, ynames=_ynames, title=titles[i],
                  normcolor=normcolor, ax=ax, cmap=cmap)

    # Adjust figure margins and add a colorbar
    fig.subplots_adjust(bottom=0.1, left=0.09, right=0.9, top=0.9)
    cax = fig.add_axes([0.92, 0.1, 0.025, 0.8])
    fig.colorbar(fig.axes[0].images[0], cax=cax)

    return fig
