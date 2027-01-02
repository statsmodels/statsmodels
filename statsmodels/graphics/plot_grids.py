"""
Create scatterplot with confidence ellipsis

Author: Josef Perktold
License: BSD-3

TODO: update script to use sharex, sharey, and visible=False
    see https://www.scipy.org/Cookbook/Matplotlib/Multiple_Subplots_with_One_Axis_Label
    for sharex I need to have the ax of the last_row when editing the earlier
    rows. Or you axes_grid1, imagegrid
    http://matplotlib.sourceforge.net/mpl_toolkits/axes_grid/users/overview.html
"""


import numpy as np
from scipy import stats

from statsmodels.tools._validation import array_like

from . import utils

__all__ = ["scatter_ellipse"]


def _make_ellipse(mean, cov, ax, level=0.95, color=None, **kwargs):
    """
    Support function for scatter_ellipse

    Parameters
    ----------
    mean : array_like
        The mean of the data, used as the center of the ellipse.
    cov : array_like
        The covariance matrix of the data, used to determine the shape of
        the ellipse.
    ax : Axes
        The matplotlib axes to draw the ellipse on.
    level : float, optional
        The confidence level of the ellipse.  Default is 0.95.
    color : str, optional
        The color used for the edge of the ellipse.  If None, the default
        matplotlib color is used.
    **kwargs
        Additional keyword arguments passed to the ellipse patch.  They
        override the defaults (no fill, line width 1.5, alpha 0.5) and the
        edge color given by `color`.
    """
    from matplotlib.patches import Ellipse

    v, w = np.linalg.eigh(cov)
    u = w[0] / np.linalg.norm(w[0])
    angle = np.arctan(u[1]/u[0])
    angle = 180 * angle / np.pi  # convert to degrees
    v = 2 * np.sqrt(v * stats.chi2.ppf(level, 2))  # get size corresponding to level
    patch_kwds = dict(facecolor="none", edgecolor=color, linewidth=1.5, alpha=0.5)
    patch_kwds.update(kwargs)
    ell = Ellipse(mean[:2], v[0], v[1], angle=180 + angle, **patch_kwds)
    ell.set_clip_box(ax.bbox)
    ax.add_artist(ell)


def scatter_ellipse(data, level=0.9, varnames=None, ell_kwds=None,
                    plot_kwds=None, add_titles=False, keep_ticks=False,
                    fig=None):
    """
    Create a grid of scatter plots with confidence ellipses

    Parameters
    ----------
    data : array_like
        Input data.
    level : float or sequence of float, optional
        The confidence level(s) of the ellipses to draw.  Default is 0.9.
    varnames : sequence of str, optional
        Variable names.  Used for axis labels, and if `add_titles` is True
        also for titles.  If not given, "var0", "var1", ... are used.
    ell_kwds : dict, optional
        Additional keyword arguments passed to the ellipse patches drawn on
        each subplot.  The default is ``dict(color="k")``, which sets the
        edge color.

        .. versionchanged:: 0.16.0

           Any property of a matplotlib ``Ellipse``, for example ``ls`` or
           ``linewidth``, can be given. Only ``color`` was accepted.
    plot_kwds : dict, optional
        Additional keyword arguments passed to the scatter points plotted on
        each subplot.
    add_titles : bool, optional
        Whether or not to add titles to each subplot.  Default is False.
        Titles are constructed from `varnames`.
    keep_ticks : bool, optional
        If False (default), the panels have axis ticks only on the x axis of
        the bottom row and the y axis of the left column.
    fig : Figure, optional
        If given, the panels are added to this figure, which is also
        returned.  Otherwise a new figure is created.

    Returns
    -------
    Figure
        If `fig` is None, the created figure.  Otherwise `fig` itself.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    Notes
    -----
    Looks reasonable with 5 or 6 variables, becomes too crowded with 8 and
    too sparse with 1.

    .. versionchanged:: 0.16.0

       Complex ``data`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np

    >>> from statsmodels.graphics.plot_grids import scatter_ellipse
    >>> data = sm.datasets.statecrime.load_pandas().data
    >>> fig = plt.figure(figsize=(8,8))
    >>> fig = scatter_ellipse(data, varnames=data.columns, fig=fig)
    >>> plt.show()

    .. plot:: plots/graphics_plot_grids_scatter_ellipse.py
    """
    fig = utils.create_mpl_fig(fig)
    import matplotlib.ticker as mticker

    # needs mean and cov
    data = array_like(data, "data", dtype=np.floating, allow_complex=False)
    nvars = data.shape[1]
    if varnames is None:
        # assuming single digit, nvars<=10  else use 'var%2d'
        varnames = [f"var{i:d}" for i in range(nvars)]

    plot_kwds_ = dict(ls="none", marker=".", color="k", alpha=0.5)
    if plot_kwds:
        plot_kwds_.update(plot_kwds)

    ell_kwds_ = dict(color="k")
    if ell_kwds:
        ell_kwds_.update(ell_kwds)

    dmean = data.mean(0)
    dcov = np.cov(data, rowvar=0)

    for i in range(1, nvars):
        for j in range(i):
            ax = fig.add_subplot(nvars-1, nvars-1, (i-1)*(nvars-1)+j+1)
#                                 # sharey=ax_last) # sharey does not allow empty ticks?
#            if j == 0:
#                ax_last = ax
#                ax.set_ylabel(varnames[i])
            # TODO: make sure we have same xlim and ylim

            formatter = mticker.FormatStrFormatter("% 3.1f")
            ax.yaxis.set_major_formatter(formatter)
            ax.xaxis.set_major_formatter(formatter)

            idx = np.array([j, i])
            ax.plot(*data[:, idx].T, **plot_kwds_)

            if np.isscalar(level):
                level = [level]
            for alpha in level:
                _make_ellipse(
                    dmean[idx], dcov[idx[:, None], idx], ax, level=alpha, **ell_kwds_
                )

            if add_titles:
                ax.set_title(f"{varnames[i]}-{varnames[j]}")
            if not ax.get_subplotspec().is_first_col():
                if not keep_ticks:
                    ax.set_yticks([])
                else:
                    ax.yaxis.set_major_locator(mticker.MaxNLocator(3))
            else:
                ax.set_ylabel(varnames[i])
            if ax.get_subplotspec().is_last_row():
                ax.set_xlabel(varnames[j])
            elif not keep_ticks:
                ax.set_xticks([])
            else:
                ax.xaxis.set_major_locator(mticker.MaxNLocator(3))

            dcorr = np.corrcoef(data, rowvar=0)
            dc = dcorr[idx[:, None], idx]
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()
#            xt = xlim[0] + 0.1 * (xlim[1] - xlim[0])
#            yt = ylim[0] + 0.1 * (ylim[1] - ylim[0])
#            if dc[1,0] < 0 :
#                yt = ylim[0] + 0.1 * (ylim[1] - ylim[0])
#            else:
#                yt = ylim[1] - 0.2 * (ylim[1] - ylim[0])
            yrangeq = ylim[0] + 0.4 * (ylim[1] - ylim[0])
            if dc[1, 0] < -0.25 or (dc[1, 0] < 0.25 and dmean[idx][1] > yrangeq):
                yt = ylim[0] + 0.1 * (ylim[1] - ylim[0])
            else:
                yt = ylim[1] - 0.2 * (ylim[1] - ylim[0])
            xt = xlim[0] + 0.1 * (xlim[1] - xlim[0])
            ax.text(xt, yt, f"$\\rho={dc[1, 0]:0.2f}$")

    for ax in fig.axes:
        if ax.get_subplotspec().is_last_row():  # or ax.is_first_col():
            ax.xaxis.set_major_locator(mticker.MaxNLocator(3))
        if ax.get_subplotspec().is_first_col():
            ax.yaxis.set_major_locator(mticker.MaxNLocator(3))

    return fig
