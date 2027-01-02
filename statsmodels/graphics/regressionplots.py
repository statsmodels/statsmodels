"""
Partial Regression plot and residual plots to find misspecification

Author: Josef Perktold
License: BSD-3
Created: 2011-01-23

update
2011-06-05 : start to convert example to usable functions
2011-10-27 : docstrings
"""

from __future__ import annotations

from statsmodels.compat.python import lrange, lzip

from typing import TYPE_CHECKING, NamedTuple
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.formula._manager import FormulaManager
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.graphics import utils
from statsmodels.nonparametric.smoothers_lowess import lowess
from statsmodels.regression.linear_model import GLS, OLS, WLS, RegressionModel
from statsmodels.tools._validation import array_like, bool_like
from statsmodels.tools.docstring_helpers import Appender
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels
from statsmodels.tools.tools import maybe_unwrap_results

from ._regressionplots_doc import (
    _plot_added_variable_doc,
    _plot_ceres_residuals_doc,
    _plot_influence_doc,
    _plot_leverage_resid2_doc,
    _plot_partial_residuals_doc,
)

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = [
    "PartRegressPlotResult",
    "abline_plot",
    "add_ellipse",
    "add_lowess",
    "added_variable_resids",
    "ceres_resids",
    "influence_plot",
    "partial_resids",
    "plot_added_variable",
    "plot_ccpr",
    "plot_ccpr_grid",
    "plot_ceres_residuals",
    "plot_fit",
    "plot_leverage_resid2",
    "plot_partial_residuals",
    "plot_partregress",
    "plot_partregress_grid",
    "plot_regress_exog",
]


# TODO: consider moving to influence module
def _high_leverage(results):
    # twice the mean of the diagonal of the hat matrix, the rank over nobs
    if isinstance(results.model, RegressionModel):
        # df_model excludes the constant only if there is one
        k_constant = results.model.k_constant
    else:
        # GLM and the discrete models always subtract 1 from the rank
        k_constant = 1
    return 2.0 * (results.df_model + k_constant) / results.nobs


def _obs_prediction_interval(results):
    # 95% prediction interval of a new observation at each fitted value. It
    # uses the t distribution with df_resid degrees of freedom also when
    # use_t is False, as the plots did before they used get_prediction.
    half = stats.t.isf(0.025, results.df_resid) * results.get_prediction().se_obs
    return results.fittedvalues - half, results.fittedvalues + half


def add_lowess(ax, lines_idx=0, frac=0.2, *, exog=None, endog=None, **lowess_kwargs):
    """
    Add Lowess line to a plot

    Parameters
    ----------
    ax : AxesSubplot
        The Axes to which to add the plot.
    lines_idx : int, optional
        This is the line on the existing plot to which you want to add
        a smoothed lowess line.
    frac : float, optional
        The fraction of the points to use when doing the lowess fit.
    exog : array_like, optional
        Data for the x-axis. If None, it will be extracted from the axis lines.
    endog : array_like, optional
        Data for the y-axis. If None, it will be extracted from the axis lines.
    lowess_kwargs
        Additional keyword arguments are passes to lowess.

    Returns
    -------
    Figure
        The figure that holds the instance.
    """
    if exog is None and endog is None:
        y0 = ax.get_lines()[lines_idx]._y
        x0 = ax.get_lines()[lines_idx]._x
    else:
        y0 = np.asarray(endog)
        x0 = np.asarray(exog)

    lres = lowess(y0, x0, frac=frac, **lowess_kwargs)
    ax.plot(lres[:, 0], lres[:, 1], "r", lw=1.5)
    return ax.figure


def add_ellipse(x, y, ax=None, alpha=0.95, **ellipse_kwargs):
    """
    Add a confidence ellipse to a plot axis

    Parameters
    ----------
    x : array_like, 1-dim
        Data for the x-axis.
    y : array_like, 1-dim
        Data for the y-axis.
    ax : AxesSubplot, optional
        The ellipse patch will be added to this axis. If None, a new figure
        with a single axis is created.
    alpha : float, optional
        Confidence level (e.g., 0.95 for 95%).
    ellipse_kwargs
        Additional keyword arguments are passed to the Matplotlib `Ellipse` patch.

    Returns
    -------
    Figure
        The figure that holds the instance.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Complex ``x`` or ``y`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """
    x = array_like(x, "x", dtype=np.floating, allow_complex=False)
    y = array_like(y, "y", dtype=np.floating, allow_complex=False)
    fig, ax = utils.create_mpl_ax(ax)

    if x.size != y.size:
        raise ValueError("x and y must be the same size")

    cov = np.cov(x, y)
    mean_x, mean_y = np.mean(x), np.mean(y)

    # Eigen decomposition
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]

    # Angle of ellipse
    angle = np.degrees(np.arctan2(*vecs[:, 0][::-1]))

    # Chi-squared quantile for 2D
    scale = np.sqrt(chi2.ppf(alpha, df=2))

    # Width and height scaled by chi2 quantile
    width, height = 2 * scale * np.sqrt(vals)

    ellipse_kwds = dict(edgecolor="blue", facecolor="none", linewidth=1.5)
    if ellipse_kwargs:
        ellipse_kwds.update(ellipse_kwargs)

    from matplotlib.patches import Ellipse

    ellipse = Ellipse((mean_x, mean_y), width, height, angle=angle, **ellipse_kwds)
    ax.add_patch(ellipse)
    return ax.figure


def plot_fit(results, exog_idx, y_true=None, ax=None, vlines=True, **kwargs):
    """
    Plot fit against one regressor

    This creates one graph with the scatterplot of observed values
    compared to fitted values.

    Parameters
    ----------
    results : Results
        A result instance with resid, model.endog and model.exog as
        attributes.
    exog_idx : int or str
        Name or index of regressor in exog matrix.
    y_true : array_like, optional
        If this is not None, then the array is added to the plot.

        .. deprecated:: 0.16.0

           A 2-d `y_true` with several columns, each drawn as a line, gives a
           ``FutureWarning``. It will raise a ``ValueError`` in statsmodels
           0.18.
    ax : AxesSubplot, optional
        If given, this subplot is used to plot in instead of a new figure being
        created.
    vlines : bool, optional
        If this is not True, then the uncertainty (pointwise prediction intervals) of
        the fit is not plotted.
    **kwargs
        The keyword arguments are passed to the plot command for the fitted
        values points.

    Returns
    -------
    Figure
        If `ax` is None, the created figure.  Otherwise the figure to which
        `ax` is connected.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    Examples
    --------
    Load the Statewide Crime data set and perform linear regression with
    `poverty` and `hs_grad` as variables and `murder` as the response

    >>> import matplotlib.pyplot as plt
    >>> import statsmodels.api as sm

    >>> data = sm.datasets.statecrime.load_pandas().data
    >>> murder = data['murder']
    >>> X = data[['poverty', 'hs_grad']]

    >>> X["constant"] = 1
    >>> y = murder
    >>> model = sm.OLS(y, X)
    >>> results = model.fit()

    Create a plot just for the variable 'Poverty.'
    Note that vertical bars representing uncertainty are plotted since vlines is true

    >>> fig, ax = plt.subplots()
    >>> fig = sm.graphics.plot_fit(results, 0, ax=ax)
    >>> ylabel = ax.set_ylabel("Murder Rate")
    >>> xlabel = ax.set_xlabel("Poverty Level")
    >>> title = ax.set_title("Linear Regression")

    >>> plt.show()

    .. plot:: plots/graphics_plot_fit_ex.py
    """

    fig, ax = utils.create_mpl_ax(ax)

    exog_name, exog_idx = utils.maybe_name_or_idx(exog_idx, results.model)
    results = maybe_unwrap_results(results)

    # maybe add option for wendog, wexog
    y = results.model.endog
    shape = np.shape(y_true)
    if len(shape) == 2 and shape[0] == len(y) and shape[1] > 1:
        warnings.warn(
            "A 2-d y_true with several columns is deprecated and will raise a "
            "ValueError in statsmodels 0.18. Each column is drawn as a line of "
            "true values. Plot the other columns on the returned axes.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        y_true = array_like(y_true, "y_true", ndim=2)
    else:
        y_true = array_like(
            y_true, "y_true", ndim=1, shape=(len(y),), optional=True
        )
    x1 = results.model.exog[:, exog_idx]
    x1_argsort = np.argsort(x1)
    y = y[x1_argsort]
    x1 = x1[x1_argsort]

    ax.plot(x1, y, "bo", label=results.model.endog_names)
    if y_true is not None:
        ax.plot(x1, y_true[x1_argsort], "b-", label="True values")
    title = f"Fitted values versus {exog_name}"

    ax.plot(
        x1, results.fittedvalues[x1_argsort], "D", color="r", label="fitted", **kwargs
    )
    if vlines is True:
        iv_l, iv_u = _obs_prediction_interval(results)
        ax.vlines(
            x1, iv_l[x1_argsort], iv_u[x1_argsort], linewidth=1, color="k", alpha=0.7
        )
    # ax.fill_between(x1, iv_l[x1_argsort], iv_u[x1_argsort], alpha=0.1,
    #                    color='k')
    ax.set_title(title)
    ax.set_xlabel(exog_name)
    ax.set_ylabel(results.model.endog_names)
    ax.legend(loc="best", numpoints=1)

    return fig


def plot_regress_exog(results, exog_idx, fig=None):
    """
    Plot regression results against one regressor

    This plots four graphs in a 2 by 2 figure: 'endog versus exog',
    'residuals versus exog', 'fitted versus exog' and
    'fitted plus residual versus exog'

    Parameters
    ----------
    results : result instance
        A result instance with resid, model.endog and model.exog as attributes.
    exog_idx : int or str
        Name or index of regressor in exog matrix.
    fig : Figure, optional
        If given, this figure is simply returned.  Otherwise a new figure is
        created.

    Returns
    -------
    Figure
        The value of `fig` if provided. Otherwise a new instance.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    Examples
    --------
    Load the Statewide Crime data set and build a model with regressors
    including the rate of high school graduation (hs_grad), population in urban
    areas (urban), households below poverty line (poverty), and single person
    households (single).  Outcome variable is the murder rate (murder).

    Build a 2 by 2 figure based on poverty showing fitted versus actual murder
    rate, residuals versus the poverty rate, partial regression plot of poverty,
    and CCPR plot for poverty rate.

    >>> import matplotlib.pyplot as plt
    >>> import statsmodels.api as sm
    >>> import statsmodels.formula.api as smf

    >>> fig = plt.figure(figsize=(8, 6))
    >>> crime_data = sm.datasets.statecrime.load_pandas()
    >>> results = smf.ols('murder ~ hs_grad + urban + poverty + single',
    ...                   data=crime_data.data).fit()
    >>> fig = sm.graphics.plot_regress_exog(results, 'poverty', fig=fig)
    >>> plt.show()

    .. plot:: plots/graphics_regression_regress_exog.py
    """

    fig = utils.create_mpl_fig(fig)

    exog_name, exog_idx = utils.maybe_name_or_idx(exog_idx, results.model)
    results = maybe_unwrap_results(results)

    # maybe add option for wendog, wexog
    y_name = results.model.endog_names
    x1 = results.model.exog[:, exog_idx]
    iv_l, iv_u = _obs_prediction_interval(results)

    ax = fig.add_subplot(2, 2, 1)
    ax.plot(x1, results.model.endog, "o", color="b", alpha=0.9, label=y_name)
    ax.plot(x1, results.fittedvalues, "D", color="r", label="fitted", alpha=0.5)
    ax.vlines(x1, iv_l, iv_u, linewidth=1, color="k", alpha=0.7)
    ax.set_title("Y and Fitted vs. X", fontsize="large")
    ax.set_xlabel(exog_name)
    ax.set_ylabel(y_name)
    ax.legend(loc="best")

    ax = fig.add_subplot(2, 2, 2)
    ax.plot(x1, results.resid, "o")
    ax.axhline(y=0, color="black")
    ax.set_title(f"Residuals versus {exog_name}", fontsize="large")
    ax.set_xlabel(exog_name)
    ax.set_ylabel("resid")

    ax = fig.add_subplot(2, 2, 3)
    exog_noti = np.ones(results.model.exog.shape[1], bool)
    exog_noti[exog_idx] = False
    exog_others = results.model.exog[:, exog_noti]
    from pandas import Series

    fig = plot_partregress(
        results.model.data.orig_endog,
        Series(x1, name=exog_name, index=results.model.data.row_labels),
        exog_others,
        obs_labels=False,
        ax=ax,
        result_object=False,
    )
    ax.set_title("Partial regression plot", fontsize="large")
    # ax.set_ylabel("Fitted values")
    # ax.set_xlabel(exog_name)

    ax = fig.add_subplot(2, 2, 4)
    fig = plot_ccpr(results, exog_idx, ax=ax)
    ax.set_title("CCPR Plot", fontsize="large")
    # ax.set_xlabel(exog_name)
    # ax.set_ylabel("Fitted values + resids")

    fig.suptitle(f"Regression Plots for {exog_name}", fontsize="large")

    fig.tight_layout()

    fig.subplots_adjust(top=0.90)
    return fig


class PartRegressPlotResult(NamedTuple):
    """
    Result of :func:`plot_partregress` when ``result_object=True``.

    Parameters
    ----------
    fig : Figure
        If ``ax`` is None, the created figure. Otherwise the figure to
        which ``ax`` is connected.
    coords : tuple of Series or ndarray, or None
        The ``(x_coords, y_coords)`` of the plotted points, i.e., the
        residuals of ``exog_i`` and ``endog`` after partialling out
        ``exog_others``. They are Series if the inputs are pandas objects and
        ndarrays otherwise. These are computed to draw the plot, so they are
        always reported. ``None`` only when there were no other regressors
        to partial out, in which case no residuals exist.
    """

    fig: Figure
    coords: tuple[np.ndarray, np.ndarray] | None


def plot_partregress(
    endog,
    exog_i,
    exog_others,
    data=None,
    title_kwargs=None,
    obs_labels=True,
    label_kwargs=None,
    ax=None,
    ret_coords=False,
    eval_env=1,
    *,
    result_object: bool | None = None,
    **kwargs,
):
    """
    Plot partial regression for a single regressor

    Parameters
    ----------
    endog : array_like or str
        The endogenous or response variable. If string is given, you can use
        arbitrary translations as with a formula.
    exog_i : array_like or str
        The exogenous, explanatory variable. If string is given, you can use
        arbitrary translations as with a formula.
    exog_others : array_like, str, or list[str]
        Any other exogenous, explanatory variables. If a string is given, it
        is used directly as the right-hand side of a formula. If a list of
        strings is given, each item is a term in formula. You can use
        arbitrary translations as with a formula. The effect of these
        variables will be removed by OLS regression.
    data : DataFrame or dict, optional
        Some kind of data structure with names if the other variables are
        given as strings.
    title_kwargs : dict, optional
        Keyword arguments to pass on for the title. The key to control the
        fonts is fontdict.
    obs_labels : bool or array_like, optional
        Whether or not to annotate the plot points with their observation
        labels. If obs_labels is a boolean, the point labels will try to do
        the right thing. First it will try to use the index of data, then
        fall back to the index of exog_i. Alternatively, you may give an
        array-like object corresponding to the observation numbers.
    label_kwargs : dict, optional
        Keyword arguments that control annotate for the observation labels.
    ax : AxesSubplot, optional
        If given, this subplot is used to plot in instead of a new figure being
        created.
    ret_coords : bool, optional
        If True will return the coordinates of the points in the plot. You
        can use this to add your own annotations.
    eval_env : int, optional
        Patsy eval environment if user functions and formulas are used in
        defining endog or exog.
    result_object : bool, optional
        Flag controlling whether a ``PartRegressPlotResult`` NamedTuple is
        returned. When ``ret_coords`` is True a ``PartRegressPlotResult``
        is always returned; it holds the same two elements as the legacy
        ``(fig, coords)`` tuple, so it unpacks and indexes identically.
        Otherwise a bare figure is returned unless
        ``result_object=True``.

        .. deprecated:: 0.15.0

            When ``ret_coords=False``, in release 0.17.0 or after July
            2027, whichever is later, the default will change to return a
            ``PartRegressPlotResult`` rather than a bare figure. Set
            ``result_object=True`` to opt in now, or
            ``result_object=False`` to silence the warning and keep the
            current return type.
    **kwargs
        The keyword arguments passed to plot for the points.

    Returns
    -------
    PartRegressPlotResult or Figure
        When ``ret_coords`` is True (or ``result_object=True``), a
        NamedTuple with fields:

        fig : Figure
            If `ax` is None, the created figure.  Otherwise the figure to
            which `ax` is connected.
        coords : tuple of Series or ndarray, or None
            The ``(x_coords, y_coords)`` of the plotted points; Series for
            pandas inputs, ndarrays otherwise. Always populated, including
            when ``ret_coords=False``, because the residuals are computed to
            draw the plot; ``None`` only when there were no other
            regressors to partial out.

        ``PartRegressPlotResult`` has the same length and contents as the
        plain ``(fig, coords)`` tuple it replaces, so it unpacks and
        indexes identically. See
        :class:`~statsmodels.graphics.regressionplots.PartRegressPlotResult`.

        When ``ret_coords`` is False a bare figure is returned instead.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    See Also
    --------
    plot_partregress_grid : Plot partial regression for a set of regressors.

    Notes
    -----
    The slope of the fitted line is the that of `exog_i` in the full
    multiple regression. The individual points can be used to assess the
    influence of points on the estimated coefficient.

    .. versionchanged:: 0.16.0

       When the variables are formulas evaluated on a DataFrame, only the
       rows without missing values in any of them are used; previously each
       formula dropped only its own incomplete rows, which misaligned the
       points and changed the slope.

    Examples
    --------
    Load the Statewide Crime data set and plot partial regression of the rate
    of high school graduation (hs_grad) on the murder rate(murder).

    The effects of the percent of the population living in urban areas (urban),
    below the poverty line (poverty) , and in a single person household (single)
    are removed by OLS regression.

    >>> import matplotlib.pyplot as plt
    >>> import statsmodels.api as sm

    >>> crime_data = sm.datasets.statecrime.load_pandas()
    >>> res = sm.graphics.plot_partregress(endog='murder', exog_i='hs_grad',
    ...                                    exog_others=['urban', 'poverty', 'single'],
    ...                                    data=crime_data.data, obs_labels=False,
    ...                                    result_object=True)
    >>> plt.show()

    .. plot:: plots/graphics_regression_partregress.py

    More detailed examples can be found in the Regression Plots notebook
    on the examples page.
    """
    # NOTE: there is no interaction between possible missing data and
    # obs_labels yet, so this will need to be tweaked a bit for this case
    result_object = bool_like(result_object, "result_object", optional=True)
    label_kwargs = {} if label_kwargs is None else label_kwargs
    title_kwargs = {} if title_kwargs is None else title_kwargs
    fig, ax = utils.create_mpl_ax(ax)

    mgr = FormulaManager()
    if isinstance(exog_others, list) and all(isinstance(e, str) for e in exog_others):
        exog_others = "+".join(exog_others)
    formulas = [f for f in (endog, exog_i, exog_others) if isinstance(f, str)]
    if len(formulas) > 1 and isinstance(data, pd.DataFrame):
        # Each formula drops the rows with missing values in its own
        # variables. Use only the rows that all formulas keep, so that the
        # points are the observations of one regression.
        rows = pd.RangeIndex(data.shape[0])
        by_position = data.set_axis(rows)
        for formula in formulas:
            kept = mgr.get_matrices(formula, by_position, eval_env=eval_env).index
            rows = rows.intersection(kept)
        data = data.iloc[rows]

    # strings, use patsy to transform to data
    if isinstance(endog, str):
        endog = FormulaManager().get_matrices(
            endog + "-1", data, eval_env=eval_env, pandas=False
        )

    if isinstance(exog_others, str):
        RHS = mgr.get_matrices(exog_others, data, eval_env=eval_env, pandas=False)
    else:
        RHS = exog_others
    RHS_isemtpy = False
    if isinstance(RHS, np.ndarray) and RHS.size == 0:
        RHS_isemtpy = True
    elif isinstance(RHS, pd.DataFrame) and RHS.empty:
        RHS_isemtpy = True
    if isinstance(exog_i, str):
        exog_i = mgr.get_matrices(exog_i + "-1", data, eval_env=eval_env, pandas=False)

    # all arrays or pandas-like

    if RHS_isemtpy:
        endog = np.asarray(endog)
        exog_i = np.asarray(exog_i)
        ax.plot(exog_i, endog, "o", **kwargs)
        fitted_line = OLS(endog, exog_i).fit()
        x_axis_endog_name = "x" if isinstance(exog_i, np.ndarray) else exog_i.name
        y_axis_endog_name = (
            "y" if isinstance(endog, np.ndarray) else endog.model_spec.column_names[0]
        )
    else:
        res_yaxis = OLS(endog, RHS).fit()
        res_xaxis = OLS(exog_i, RHS).fit()
        xaxis_resid = res_xaxis.resid
        yaxis_resid = res_yaxis.resid
        x_axis_endog_name = res_xaxis.model.endog_names
        y_axis_endog_name = res_yaxis.model.endog_names
        ax.plot(xaxis_resid, yaxis_resid, "o", **kwargs)
        fitted_line = OLS(yaxis_resid, xaxis_resid).fit()

    fig = abline_plot(0, np.asarray(fitted_line.params)[0], color="k", ax=ax)

    if x_axis_endog_name == "y":  # for no names regression will just get a y
        x_axis_endog_name = "x"  # this is misleading, so use x
    ax.set_xlabel(f"e({x_axis_endog_name} | X)")
    ax.set_ylabel(f"e({y_axis_endog_name} | X)")
    ax.set_title("Partial Regression Plot", **title_kwargs)

    # NOTE: if we want to get super fancy, we could annotate if a point is
    # clicked using this widget
    # http://stackoverflow.com/questions/4652439/
    # is-there-a-matplotlib-equivalent-of-matlabs-datacursormode/
    # 4674445#4674445
    if obs_labels is True:
        if data is not None:
            obs_labels = data.index
        elif hasattr(exog_i, "index"):
            obs_labels = exog_i.index
        else:
            obs_labels = res_xaxis.model.data.row_labels
        # NOTE: row_labels can be None.
        # Maybe we should fix this to never be the case.
        if obs_labels is None:
            obs_labels = lrange(len(exog_i))

    if obs_labels is not False:  # could be array_like
        if len(obs_labels) != len(exog_i):
            raise ValueError("obs_labels does not match length of exog_i")
        label_kwargs.update(dict(ha="center", va="bottom"))
        ax = utils.annotate_axes(
            lrange(len(obs_labels)),
            obs_labels,
            lzip(res_xaxis.resid, res_yaxis.resid),
            [(0, 5)] * len(obs_labels),
            "x-large",
            ax=ax,
            **label_kwargs,
        )

    # The residuals are already computed to draw the plot, so they are
    # always reported rather than being None-filled.  They only exist when
    # there were other regressors to partial out.
    coords = None if RHS_isemtpy else (res_xaxis.resid, res_yaxis.resid)

    # With ret_coords=True, PartRegressPlotResult has exactly the same
    # length and contents as the legacy (fig, coords) tuple, so it unpacks
    # and indexes identically and is adopted with no deprecation.  Only
    # ret_coords=False changes shape, from a bare figure to the two-field
    # NamedTuple, so that is the only path that warns.
    if result_object is None and not ret_coords:
        warnings.warn(
            "plot_partregress currently returns a bare figure when "
            "ret_coords=False. In release 0.17 or after July 2027, "
            "whichever is later, the default behavior will switch to "
            "always returning a PartRegressPlotResult NamedTuple, which "
            "also carries the coordinates. Set result_object=True to "
            "switch now, or result_object=False to keep the current "
            "behavior and silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    # PartRegressPlotResult has exactly the same length and contents as the
    # legacy (fig, coords) tuple, so it unpacks and indexes identically and
    # is always used when ret_coords=True.  Otherwise a bare figure is
    # returned, as before; pass result_object=True to always get a
    # PartRegressPlotResult.
    if result_object or ret_coords:
        return PartRegressPlotResult(fig, coords)
    return fig


def plot_partregress_grid(results, exog_idx=None, grid=None, fig=None):
    """
    Plot partial regression for a set of regressors

    Parameters
    ----------
    results : Results instance
        A regression model results instance.
    exog_idx : list[int] or list[str], optional
        The indices or column names of the exog used in the plot, default is
        all.
    grid : tuple[int], optional
        If grid is given, then it is used for the arrangement of the subplots.
        The format of grid is (nrows, ncols). If grid is None, then ncols is
        one, if there is only 1 subplot, and the number of columns is two
        otherwise.
    fig : Figure, optional
        If given, this figure is simply returned.  Otherwise a new figure is
        created.

    Returns
    -------
    Figure
        If `fig` is None, the created figure.  Otherwise `fig` itself.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    See Also
    --------
    plot_partregress : Plot partial regression for a single regressor.
    plot_ccpr : Plot CCPR against one regressor

    Notes
    -----
    A subplot is created for each explanatory variable given by exog_idx.
    The partial regression plot shows the relationship between the response
    and the given explanatory variable after removing the effect of all other
    explanatory variables in exog.

    The slope of the line in each subplot is the coefficient of its
    explanatory variable in `results`. For the linear models with weights or
    a covariance matrix of the errors, such as WLS and GLS, the variables are
    the whitened ones, `wendog` and `wexog` of the model. An `offset` of OLS
    is subtracted from the response.

    .. versionchanged:: 0.16.0

       Before, the weights, the covariance matrix and the offset were
       ignored, so that the slopes were those of OLS without an offset.

    References
    ----------
    See http://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/partregr.htm

    Examples
    --------
    Using the state crime dataset separately plot the effect of each
    variable on the outcome, murder rate, while accounting for the effect
    of all other variables in the model visualized with a grid of partial
    regression plots.

    >>> from statsmodels.graphics.regressionplots import plot_partregress_grid
    >>> import matplotlib.pyplot as plt
    >>> import statsmodels.api as sm
    >>> import statsmodels.formula.api as smf

    >>> fig = plt.figure(figsize=(8, 6))
    >>> crime_data = sm.datasets.statecrime.load_pandas()
    >>> results = smf.ols('murder ~ hs_grad + urban + poverty + single',
    ...                   data=crime_data.data).fit()
    >>> fig = plot_partregress_grid(results, fig=fig)
    >>> plt.show()

    .. plot:: plots/graphics_regression_partregress_grid.py
    """

    fig = utils.create_mpl_fig(fig)

    exog_name, exog_idx = utils.maybe_name_or_idx(exog_idx, results.model)

    model = results.model
    if isinstance(model, RegressionModel):
        # The regression that gives results.params
        endog, exog = model.wendog, model.wexog
    else:
        endog, exog = model.endog, model.exog
    y = pd.Series(endog, name=model.endog_names)

    k_vars = exog.shape[1]
    # this function does not make sense if k_vars=1

    nrows = (len(exog_idx) + 1) // 2
    ncols = 1 if nrows == len(exog_idx) else 2
    if grid is not None:
        nrows, ncols = grid

    # for indexing purposes
    other_names = np.array(results.model.exog_names)
    for i, idx in enumerate(exog_idx):
        others = lrange(k_vars)
        others.pop(idx)
        exog_others = pd.DataFrame(exog[:, others], columns=other_names[others])
        ax = fig.add_subplot(nrows, ncols, i + 1)
        plot_partregress(
            y,
            pd.Series(exog[:, idx], name=other_names[idx]),
            exog_others,
            ax=ax,
            obs_labels=False,
            result_object=False,
        )
        ax.set_title("")

    fig.suptitle("Partial Regression Plot", fontsize="large")
    fig.tight_layout()
    fig.subplots_adjust(top=0.95)

    return fig


def plot_ccpr(results, exog_idx, ax=None):
    """
    Plot CCPR against one regressor

    Generates a component and component-plus-residual (CCPR) plot.

    Parameters
    ----------
    results : result instance
        A regression results instance.
    exog_idx : int or str
        Exogenous, explanatory variable. If string is given, it should
        be the variable name that you want to use, and you can use arbitrary
        translations as with a formula.
    ax : AxesSubplot, optional
        If given, it is used to plot in instead of a new figure being
        created.

    Returns
    -------
    Figure
        If `ax` is None, the created figure.  Otherwise the figure to which
        `ax` is connected.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    See Also
    --------
    plot_ccpr_grid : Creates CCPR plot for multiple regressors in a plot grid.

    Notes
    -----
    The CCPR plot provides a way to judge the effect of one regressor on the
    response variable by taking into account the effects of the other
    independent variables. The partial residuals plot is defined as
    Residuals + B_i*X_i versus X_i. The component adds the B_i*X_i versus
    X_i to show where the fitted line would lie. Care should be taken if X_i
    is highly correlated with any of the other independent variables. If this
    is the case, the variance evident in the plot will be an underestimate of
    the true variance.

    References
    ----------
    http://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/ccpr.htm

    Examples
    --------
    Using the state crime dataset plot the effect of the rate of single
    households ('single') on the murder rate while accounting for high school
    graduation rate ('hs_grad'), percentage of people in an urban area, and rate
    of poverty ('poverty').

    >>> import matplotlib.pyplot as plt
    >>> import statsmodels.api as sm
    >>> import statsmodels.formula.api as smf

    >>> crime_data = sm.datasets.statecrime.load_pandas()
    >>> results = smf.ols('murder ~ hs_grad + urban + poverty + single',
    ...                   data=crime_data.data).fit()
    >>> fig = sm.graphics.plot_ccpr(results, 'single')
    >>> plt.show()

    .. plot:: plots/graphics_regression_ccpr.py
    """
    fig, ax = utils.create_mpl_ax(ax)

    exog_name, exog_idx = utils.maybe_name_or_idx(exog_idx, results.model)
    results = maybe_unwrap_results(results)

    x1 = results.model.exog[:, exog_idx]
    # namestr = ' for %s' % self.name if self.name else ''
    x1beta = x1 * results.params[exog_idx]
    ax.plot(x1, x1beta + results.resid, "o")
    from statsmodels.tools.tools import add_constant

    mod = OLS(x1beta, add_constant(x1)).fit()
    params = mod.params
    fig = abline_plot(*params, **dict(ax=ax))
    # ax.plot(x1, x1beta, '-')
    ax.set_title("Component and component plus residual plot")
    ax.set_ylabel(f"Residual + {exog_name}*beta_{exog_idx:d}")
    ax.set_xlabel(f"{exog_name}")

    return fig


def plot_ccpr_grid(results, exog_idx=None, grid=None, fig=None):
    """
    Generate CCPR plots against a set of regressors, plot in a grid

    Generates a grid of component and component-plus-residual (CCPR) plots.

    Parameters
    ----------
    results : result instance
        A results instance with exog and params.
    exog_idx : list[int] or list[str], optional
        The indices or column names of the exog used in the plot.
    grid : tuple[int], optional
        If grid is given, then it is used for the arrangement of the subplots.
        The format of grid is (nrows, ncols). If grid is None, then ncol is
        one, if there are only 2 subplots, and the number of columns is two
        otherwise.
    fig : Figure, optional
        If given, this figure is simply returned.  Otherwise a new figure is
        created.

    Returns
    -------
    Figure
        If `fig` is None, the created figure.  Otherwise `fig` itself.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    See Also
    --------
    plot_ccpr : Creates CCPR plot for a single regressor.

    Notes
    -----
    Partial residual plots are formed as::

        Res + Betahat(i)*Xi versus Xi

    and CCPR adds::

        Betahat(i)*Xi versus Xi

    References
    ----------
    See http://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/ccpr.htm

    Examples
    --------
    Using the state crime dataset separately plot the effect of each
    variable on the outcome, murder rate, while accounting for the effect
    of all other variables in the model.

    >>> import matplotlib.pyplot as plt
    >>> import statsmodels.api as sm
    >>> import statsmodels.formula.api as smf

    >>> fig = plt.figure(figsize=(8, 8))
    >>> crime_data = sm.datasets.statecrime.load_pandas()
    >>> results = smf.ols('murder ~ hs_grad + urban + poverty + single',
    ...                   data=crime_data.data).fit()
    >>> fig = sm.graphics.plot_ccpr_grid(results, fig=fig)
    >>> plt.show()

    .. plot:: plots/graphics_regression_ccpr_grid.py
    """
    fig = utils.create_mpl_fig(fig)

    exog_name, exog_idx = utils.maybe_name_or_idx(exog_idx, results.model)

    if grid is not None:
        nrows, ncols = grid
    elif len(exog_idx) > 2:
        nrows = int(np.ceil(len(exog_idx) / 2.0))
        ncols = 2
    else:
        nrows = len(exog_idx)
        ncols = 1

    seen_constant = 0
    for i, idx in enumerate(exog_idx):
        if results.model.exog[:, idx].var() == 0:
            seen_constant = 1
            continue

        ax = fig.add_subplot(nrows, ncols, i + 1 - seen_constant)
        fig = plot_ccpr(results, exog_idx=idx, ax=ax)
        ax.set_title("")

    fig.suptitle("Component-Component Plus Residual Plot", fontsize="large")

    fig.tight_layout()

    fig.subplots_adjust(top=0.95)
    return fig


def abline_plot(
    intercept=None,
    slope=None,
    horiz=None,
    vert=None,
    model_results=None,
    ax=None,
    **kwargs,
):
    """
    Plot a line given an intercept and slope

    Parameters
    ----------
    intercept : float, optional
        The intercept of the line.
    slope : float, optional
        The slope of the line.
    horiz : float or array_like, optional
        Data for horizontal lines on the y-axis.
    vert : float or array_like, optional
        Data for vertical lines on the x-axis.

        .. deprecated:: 0.16.0

           An empty string as `horiz` or `vert` gives a ``FutureWarning`` and
           draws no line. It will raise a ``ValueError`` in statsmodels 0.18.
    model_results : statsmodels results instance, optional
        Any object that has a two-value `params` attribute. Assumed that it
        is (intercept, slope).
    ax : AxesSubplot, optional
        Matplotlib axes instance.
    **kwargs
        Options passed to matplotlib.pyplot.plt.

    Returns
    -------
    Figure
        The figure given by `ax.figure` or a new instance.
        In a Jupyter notebook, end the line with ``;`` or assign the result
        to avoid showing the figure twice.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import statsmodels.api as sm

    >>> rs = np.random.default_rng(12345)
    >>> X = sm.add_constant(rs.normal(0, 20, size=30))
    >>> y = np.dot(X, [25, 3.5]) + rs.normal(0, 30, size=30)
    >>> mod = sm.OLS(y,X).fit()
    >>> fig = sm.graphics.abline_plot(model_results=mod)
    >>> ax = fig.axes[0]
    >>> points = ax.scatter(X[:, 1], y)
    >>> ax.margins(.1)
    >>> plt.show()

    .. plot:: plots/graphics_regression_abline.py
    """
    # 0.15.0 tested the truth of horiz and vert, so "" drew no line
    empty = [
        name
        for name, value in (("horiz", horiz), ("vert", vert))
        if isinstance(value, str) and not value
    ]
    if empty:
        warnings.warn(
            f"An empty string as {' and '.join(empty)} is deprecated and will "
            "raise a ValueError in statsmodels 0.18. No line is drawn. Pass "
            "None instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        horiz = None if "horiz" in empty else horiz
        vert = None if "vert" in empty else vert
    horiz = array_like(horiz, "horiz", ndim=1, optional=True)
    vert = array_like(vert, "vert", ndim=1, optional=True)
    if ax is not None:  # get axis limits first thing, do not change these
        x = ax.get_xlim()
    else:
        x = None

    fig, ax = utils.create_mpl_ax(ax)

    if model_results:
        intercept, slope = model_results.params
        if x is None:
            x = [
                model_results.model.exog[:, 1].min(),
                model_results.model.exog[:, 1].max(),
            ]
    else:
        if not (intercept is not None and slope is not None):
            raise ValueError("specify slope and intercepty or model_results")
        if x is None:
            x = ax.get_xlim()

    data_y = [x[0] * slope + intercept, x[1] * slope + intercept]
    ax.set_xlim(x)
    # ax.set_ylim(y)

    from matplotlib.lines import Line2D

    class ABLine2D(Line2D):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.id_xlim_callback = None
            self.id_ylim_callback = None

        def remove(self):
            ax = self.axes
            if self.id_xlim_callback is not None:
                ax.callbacks.disconnect(self.id_xlim_callback)
            if self.id_ylim_callback is not None:
                ax.callbacks.disconnect(self.id_ylim_callback)
            super().remove()

        def update_datalim(self, ax):
            ax.set_autoscale_on(False)
            children = ax.get_children()
            ablines = [child for child in children if child is self]
            abline = ablines[0]
            x = ax.get_xlim()
            y = [x[0] * slope + intercept, x[1] * slope + intercept]
            abline.set_data(x, y)
            ax.figure.canvas.draw()

    # TODO: how to intercept something like a margins call and adjust?
    line = ABLine2D(x, data_y, **kwargs)
    ax.add_line(line)
    line.id_xlim_callback = ax.callbacks.connect("xlim_changed", line.update_datalim)
    line.id_ylim_callback = ax.callbacks.connect("ylim_changed", line.update_datalim)

    if horiz is not None:
        for value in horiz:
            ax.axhline(value)
    if vert is not None:
        for value in vert:
            ax.axvline(value)
    return fig


@Appender(
    _plot_influence_doc.format(
        extra_params_doc="results : object\n"
        "        Results for a fitted regression model.\n"
        "    influence : instance\n"
        "        The instance of Influence for model."
    )
)
def _influence_plot(
    results,
    influence,
    external=True,
    alpha=0.05,
    criterion="cooks",
    size=48,
    plot_alpha=0.75,
    ax=None,
    leverage=None,
    resid=None,
    **kwargs,
):
    # leverage and resid kwds are used only internally for MLEInfluence
    if kwargs:
        warnings.warn(
            "Additional keyword arguments are ignored by influence plots. Passing "
            "them is deprecated and will raise a TypeError after statsmodels 0.18 "
            "is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    infl = influence
    fig, ax = utils.create_mpl_ax(ax)

    if criterion.lower().startswith("coo"):
        psize = infl.cooks_distance[0]
    elif criterion.lower().startswith("dff"):
        psize = np.abs(infl.dffits[0])
    else:
        raise ValueError(f"Criterion {criterion} not understood")

    # scale the variables
    # TODO: what is the correct scaling and the assumption here?
    # we want plots to be comparable across different plots
    # so we would need to use the expected distribution of criterion probably
    old_range = np.ptp(psize)
    new_range = size**2 - 8**2

    psize = (psize - psize.min()) * new_range / old_range + 8**2

    if leverage is None:
        leverage = infl.hat_matrix_diag
    if resid is None:
        ylabel = "Studentized Residuals"
        if external:
            resid = infl.resid_studentized_external
        else:
            resid = infl.resid_studentized
    else:
        resid = np.asarray(resid)
        ylabel = "Residuals"

    from scipy import stats

    cutoff = stats.t.ppf(1.0 - alpha / 2, results.df_resid)
    large_resid = np.abs(resid) > cutoff
    large_leverage = leverage > _high_leverage(results)
    large_points = np.logical_or(large_resid, large_leverage)

    ax.scatter(leverage, resid, s=psize, alpha=plot_alpha)

    # add point labels
    labels = results.model.data.row_labels
    if labels is None:
        labels = lrange(len(resid))
    # labels of points in the right half end at the point, to stay in the axes
    offset = (psize / 2) ** 0.5
    right = leverage > np.mean(ax.get_xlim())
    for i in np.where(large_points)[0]:
        ax = utils.annotate_axes(
            [i],
            labels,
            lzip(leverage, resid),
            lzip(np.where(right, offset, -offset), offset),
            "x-large",
            ax,
            ha="right" if right[i] else "left",
        )

    # TODO: make configurable or let people do it ex-post?
    font = {"fontsize": 16, "color": "black"}
    ax.set_ylabel(ylabel, **font)
    ax.set_xlabel("Leverage", **font)
    ax.set_title("Influence Plot", **font)
    return fig


@Appender(
    _plot_influence_doc.format(
        extra_params_doc="results : Results\n"
        "        Results for a fitted regression model."
    )
)
def influence_plot(
    results,
    external=True,
    alpha=0.05,
    criterion="cooks",
    size=48,
    plot_alpha=0.75,
    ax=None,
    **kwargs,
):

    infl = results.get_influence()
    res = _influence_plot(
        results,
        infl,
        external=external,
        alpha=alpha,
        criterion=criterion,
        size=size,
        plot_alpha=plot_alpha,
        ax=ax,
        **kwargs,
    )
    return res


@Appender(
    _plot_leverage_resid2_doc.format(
        extra_params_doc="results : object\n"
        "        Results for a fitted regression model\n"
        "    influence : instance\n"
        "        Instance of Influence for model"
    )
)
def _plot_leverage_resid2(results, influence, alpha=0.05, ax=None, **kwargs):

    from scipy.stats import norm, zscore

    fig, ax = utils.create_mpl_ax(ax)

    infl = influence
    leverage = infl.hat_matrix_diag
    resid = zscore(infl.resid)
    ax.plot(resid**2, leverage, "o", **kwargs)
    ax.set_xlabel("Normalized residuals**2")
    ax.set_ylabel("Leverage")
    ax.set_title("Leverage vs. Normalized residuals squared")

    large_leverage = leverage > _high_leverage(results)
    # norm or t here if standardized?
    cutoff = norm.ppf(1.0 - alpha / 2)
    large_resid = np.abs(resid) > cutoff
    labels = results.model.data.row_labels
    if labels is None:
        labels = lrange(int(results.nobs))
    index = np.where(np.logical_or(large_leverage, large_resid))[0]
    ax = utils.annotate_axes(
        index,
        labels,
        lzip(resid**2, leverage),
        [(0, 5)] * int(results.nobs),
        "large",
        ax=ax,
        ha="center",
        va="bottom",
    )
    ax.margins(0.075, 0.075)
    return fig


@Appender(
    _plot_leverage_resid2_doc.format(
        extra_params_doc="results : object\n"
        "        Results for a fitted regression model"
    )
)
def plot_leverage_resid2(results, alpha=0.05, ax=None, **kwargs):

    infl = results.get_influence()
    return _plot_leverage_resid2(results, infl, alpha=alpha, ax=ax, **kwargs)


@Appender(
    _plot_added_variable_doc
    % {
        "extra_params_doc": "results : object\n"
        "        Results for a fitted regression model"
    }
)
def plot_added_variable(
    results, focus_exog, resid_type=None, use_glm_weights=True, fit_kwargs=None, ax=None
):

    model = results.model

    fig, ax = utils.create_mpl_ax(ax)

    endog_resid, focus_exog_resid = added_variable_resids(
        results,
        focus_exog,
        resid_type=resid_type,
        use_glm_weights=use_glm_weights,
        fit_kwargs=fit_kwargs,
    )

    ax.plot(focus_exog_resid, endog_resid, "o", alpha=0.6)

    ax.set_title("Added variable plot", fontsize="large")

    if isinstance(focus_exog, str):
        xname = focus_exog
    else:
        xname = model.exog_names[focus_exog]
    ax.set_xlabel(xname, size=15)
    ax.set_ylabel(model.endog_names + " residuals", size=15)

    return fig


@Appender(
    _plot_partial_residuals_doc
    % {
        "extra_params_doc": "results : object\n"
        "        Results for a fitted regression model"
    }
)
def plot_partial_residuals(results, focus_exog, ax=None):
    # Docstring attached below

    model = results.model

    focus_exog, focus_col = utils.maybe_name_or_idx(focus_exog, model)

    pr = partial_resids(results, focus_exog)
    focus_exog_vals = results.model.exog[:, focus_col]

    fig, ax = utils.create_mpl_ax(ax)
    ax.plot(focus_exog_vals, pr, "o", alpha=0.6)

    ax.set_title("Partial residuals plot", fontsize="large")

    if isinstance(focus_exog, str):
        xname = focus_exog
    else:
        xname = model.exog_names[focus_exog]
    ax.set_xlabel(xname, size=15)
    ax.set_ylabel("Component plus residual", size=15)

    return fig


@Appender(
    _plot_ceres_residuals_doc
    % {
        "extra_params_doc": "results : Results\n"
        "        Results instance of a fitted regression "
        "model."
    }
)
def plot_ceres_residuals(results, focus_exog, frac=0.66, cond_means=None, ax=None):

    model = results.model

    focus_exog, focus_col = utils.maybe_name_or_idx(focus_exog, model)

    presid = ceres_resids(results, focus_exog, frac=frac, cond_means=cond_means)

    focus_exog_vals = model.exog[:, focus_col]

    fig, ax = utils.create_mpl_ax(ax)
    ax.plot(focus_exog_vals, presid, "o", alpha=0.6)

    ax.set_title("CERES residuals plot", fontsize="large")

    ax.set_xlabel(focus_exog, size=15)
    ax.set_ylabel("Component plus residual", size=15)

    return fig


def ceres_resids(results, focus_exog, frac=0.66, cond_means=None):
    """
    Calculate the CERES residuals (Conditional Expectation Partial
    Residuals) for a fitted model

    Parameters
    ----------
    results : model results instance
        The fitted model for which the CERES residuals are calculated.
    focus_exog : int or str
        The column index of results.model.exog, or the variable name,
        used as the 'focus variable'.
    frac : float, optional
        Lowess smoothing parameter for estimating the conditional
        means.  Not used if `cond_means` is provided.
    cond_means : array_like, optional
        If provided, the columns of this (nobs, k) array are the conditional
        means E[exog | focus exog], where exog ranges over some
        or all of the columns of exog other than focus exog.  If
        this is an empty (nobs, 0) array, the conditional means are
        treated as being zero.  If None, the conditional means are
        estimated.

    Returns
    -------
    ndarray
        The CERES residuals.

    Notes
    -----
    If `cond_means` is not provided, it is obtained by smoothing each
    column of exog (except the focus column) against the focus column.

    Currently only supports GLM, GEE, and OLS models.

    .. versionchanged:: 0.16.0

       Complex ``cond_means`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.
    """

    cond_means = array_like(
        cond_means, "cond_means", dtype=np.floating, optional=True, allow_complex=False
    )
    model = results.model

    if not isinstance(model, (GLM, GEE, OLS)):
        raise ValueError(
            f"ceres residuals not available for {model.__class__.__name__}"
        )

    focus_exog, focus_col = utils.maybe_name_or_idx(focus_exog, model)

    # Indices of non-focus columns
    ix_nf = range(len(results.params))
    ix_nf = list(ix_nf)
    ix_nf.pop(focus_col)
    nnf = len(ix_nf)

    # Estimate the conditional means if not provided.
    if cond_means is None:

        # Below we calculate E[x | focus] where x is each column other
        # than the focus column.  We do not want the intercept when we do
        # this so we remove it here.
        pexog = model.exog[:, ix_nf]
        pexog -= pexog.mean(0)
        u, s, vt = np.linalg.svd(pexog, 0)
        ii = np.flatnonzero(s > 1e-6)
        pexog = u[:, ii]

        fcol = model.exog[:, focus_col]
        cond_means = np.empty((len(fcol), pexog.shape[1]))
        for j in range(pexog.shape[1]):

            # Get the fitted values for column i given the other
            # columns (skip the intercept).
            y0 = pexog[:, j]

            cf = lowess(y0, fcol, frac=frac, return_sorted=False)

            cond_means[:, j] = cf

    new_exog = np.concatenate((model.exog[:, ix_nf], cond_means), axis=1)

    # Refit the model using the adjusted exog values
    klass = model.__class__
    init_kwargs = model._get_init_kwds()
    new_model = klass(model.endog, new_exog, **init_kwargs)
    new_result = new_model.fit()

    # The partial residual, with respect to l(x2) (notation of Cook 1998)
    presid = model.endog - new_result.fittedvalues
    if isinstance(model, (GLM, GEE)):
        presid *= model.family.link.deriv(new_result.fittedvalues)
    if new_exog.shape[1] > nnf:
        presid += np.dot(new_exog[:, nnf:], new_result.params[nnf:])

    return presid


def partial_resids(results, focus_exog):
    """
    Return partial residuals for a fitted model with respect to a
    'focus predictor'

    Parameters
    ----------
    results : results instance
        A fitted regression model.
    focus_exog : int or str
        The column index of model.exog, or the variable name, with
        respect to which the partial residuals are calculated.

    Returns
    -------
    ndarray
        The partial residuals.

    References
    ----------
    .. [1] RD Cook and R Croos-Dabrera (1998).  Partial residual plots in
       generalized linear models.  Journal of the American Statistical
       Association, 93:442.
    """

    # TODO: could be a method of results
    # TODO: see Cook et al (1998) for a more general definition

    # The calculation follows equation (8) from Cook's paper.
    results = maybe_unwrap_results(results)
    model = results.model
    resid = model.endog - results.predict()

    if isinstance(model, (GLM, GEE)):
        resid *= model.family.link.deriv(results.fittedvalues)
    elif isinstance(model, (OLS, GLS, WLS)):
        pass  # No need to do anything
    else:
        raise ValueError(f"Partial residuals for '{type(model)}' not implemented.")

    if type(focus_exog) is str:
        focus_col = model.exog_names.index(focus_exog)
    else:
        focus_col = focus_exog

    focus_val = results.params[focus_col] * model.exog[:, focus_col]

    return focus_val + resid


def added_variable_resids(
    results, focus_exog, resid_type=None, use_glm_weights=True, fit_kwargs=None
):
    """
    Residualize the endog variable and a 'focus' exog variable in a
    regression model with respect to the other exog variables

    Parameters
    ----------
    results : regression results instance
        A fitted model including the focus exog and all other
        predictors of interest.
    focus_exog : int or str
        The column of results.model.exog or a variable name that is
        to be residualized against the other predictors.
    resid_type : str, optional
        The type of residuals to use for the dependent variable.  If
        None, uses `resid_deviance` for GLM/GEE and `resid` otherwise.
    use_glm_weights : bool, optional
        Only used if the model is a GLM or GEE.  If True, the
        residuals for the focus predictor are computed using WLS, with
        the weights obtained from the IRLS calculations for fitting
        the GLM.  If False, unweighted regression is used.
    fit_kwargs : dict, optional
        Keyword arguments to be passed to fit when refitting the
        model.

    Returns
    -------
    endog_resid : ndarray
        The residuals for the original exog
    focus_exog_resid : ndarray
        The residuals for the focus predictor

    Notes
    -----
    The 'focus variable' residuals are always obtained using linear
    regression.

    Currently only GLM, GEE, and OLS models are supported.

    .. versionchanged:: 0.16.0

       The weights of the observations of a GLM (`freq_weights`,
       `var_weights` and the number of binomial trials) are included in
       the weights used for the focus predictor. They were left out.
    """

    results = maybe_unwrap_results(results)
    model = results.model
    if not isinstance(model, (GEE, GLM, OLS)):
        raise ValueError(
            f"model type {model.__class__.__name__} not supported for added variable residuals"
        )

    exog = model.exog
    endog = model.endog

    focus_exog, focus_col = utils.maybe_name_or_idx(focus_exog, model)

    focus_exog_vals = exog[:, focus_col]

    # Default residuals
    if resid_type is None:
        if isinstance(model, (GEE, GLM)):
            resid_type = "resid_deviance"
        else:
            resid_type = "resid"

    ii = range(exog.shape[1])
    ii = list(ii)
    ii.pop(focus_col)
    reduced_exog = exog[:, ii]
    start_params = results.params[ii]

    klass = model.__class__

    kwargs = model._get_init_kwds()
    new_model = klass(endog, reduced_exog, **kwargs)
    args = {"start_params": start_params}
    if fit_kwargs is not None:
        args.update(fit_kwargs)
    new_result = new_model.fit(**args)
    if not getattr(new_result, "converged", True):
        raise ValueError(
            "fit did not converge when calculating added variable residuals"
        )

    try:
        endog_resid = getattr(new_result, resid_type)
    except AttributeError as exc:
        raise ValueError(f"'{resid_type}' residual type not available") from exc

    import statsmodels.regression.linear_model as lm

    if isinstance(model, (GLM, GEE)) and use_glm_weights:
        # GEE subclasses GLM, with iweights and n_trials equal to 1
        weights = model.family.weights(results.fittedvalues)
        weights = weights * model.iweights * model.n_trials
        lm_results = lm.WLS(focus_exog_vals, reduced_exog, weights).fit()
    else:
        lm_results = lm.OLS(focus_exog_vals, reduced_exog).fit()
    focus_exog_resid = lm_results.resid

    return endog_resid, focus_exog_resid


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "wls_prediction_std": (
            "statsmodels.sandbox.regression.predstd:wls_prediction_std",
            (
                "Use `from statsmodels.sandbox.regression.predstd import "
                "wls_prediction_std` instead. wls_prediction_std is deprecated "
                "itself; use the get_prediction method of the results."
            ),
        ),
    },
)
