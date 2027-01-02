"""
Created on Mon Aug 04 08:00:16 2014

Author: Josef Perktold
License: BSD-3

"""

from statsmodels.compat.python import lzip

import difflib
import warnings

import numpy as np
import pandas as pd

from statsmodels.tools._validation import array_like

# _stacklevel_outside_statsmodels is also imported from here by other modules
from statsmodels.tools.sm_exceptions import (
    SpecificationWarning,
    _stacklevel_outside_statsmodels,
)

descriptions = {
    "HC0": "Standard Errors are heteroscedasticity robust (HC0)",
    "HC1": "Standard Errors are heteroscedasticity robust (HC1)",
    "HC2": "Standard Errors are heteroscedasticity robust (HC2)",
    "HC3": "Standard Errors are heteroscedasticity robust (HC3)",
    "HAC": "Standard Errors are heteroscedasticity and autocorrelation "
           "robust (HAC) using {maxlags} lags and "
           "{correction} small sample correction",
    "fixed_scale": "Standard Errors are based on fixed scale",
    "cluster": "Standard Errors are robust to cluster correlation (CRV1)",
    "cluster-crv3": "Standard Errors are robust to cluster correlation (CRV3)",
    "cluster-jk": "Standard Errors are robust to cluster correlation",
    "HAC-Panel": "Standard Errors are robust to "
                 "cluster correlation (HAC-Panel)",
    "HAC-Groupsum": "Driscoll and Kraay Standard Errors are robust to "
                    "cluster correlation (HAC-Groupsum)",
    "none": "Covariance matrix not calculated.",
    "approx": "Covariance matrix calculated using numerical ({approx_type}) "
              "differentiation.",
    "OPG": "Covariance matrix calculated using the outer product of "
           "gradients ({approx_type}).",
    "OIM": "Covariance matrix calculated using the observed information "
           "matrix ({approx_type}) described in Harvey (1989).",
    "robust": "Quasi-maximum likelihood covariance matrix used for "
              "robustness to some misspecifications; calculated using "
              "numerical ({approx_type}) differentiation.",
    "robust-OIM": "Quasi-maximum likelihood covariance matrix used for "
                  "robustness to some misspecifications; calculated using the "
                  "observed information matrix ({approx_type}) described in "
                  "Harvey (1989).",
    "robust-approx": "Quasi-maximum likelihood covariance matrix used for "
                     "robustness to some misspecifications; calculated using "
                     "numerical ({approx_type}) differentiation.",
}


def normalize_cov_type(cov_type):
    """
    Normalize the cov_type string to a canonical version

    Parameters
    ----------
    cov_type : str
        The covariance type to normalize.

    Returns
    -------
    str
        The normalized covariance type.
    """
    if cov_type == "nw-panel":
        cov_type = "hac-panel"
    if cov_type == "nw-groupsum":
        cov_type = "hac-groupsum"
    return cov_type


# The keywords of get_robustcov_results that all robust cov_types share
_ROBUST_COV_KWDS = (
    "maxlags",
    "kernel",
    "weights_func",
    "groups",
    "time",
    "use_correction",
    "df_correction",
)


def _warn_unknown_cov_kwds(kwds, valid):
    """
    Warn about keywords that no covariance estimator of the model uses

    Parameters
    ----------
    kwds : iterable of str
        The keywords that were passed, the keys of ``cov_kwds``.
    valid : sequence of str
        The keywords that the covariance estimators of the model use.

    Warns
    -----
    FutureWarning
        For each keyword that is not in `valid`. The message names the valid
        keyword with the most similar spelling, or all of them if none is
        similar.
    """
    for key in kwds:
        if key in valid:
            continue
        similar = difflib.get_close_matches(str(key).lower(), valid, n=1)
        if similar:
            hint = f"Did you mean {similar[0]!r}?"
        else:
            hint = f"The available keywords are {', '.join(map(repr, valid))}."
        warnings.warn(
            f"{key!r} is not a keyword of the covariance estimators and has no "
            f"effect. {hint} Unknown keywords in cov_kwds are deprecated and "
            "will raise a TypeError after statsmodels 0.18 is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )


def _model_row_labels(model, nrows):
    """
    The labels of the rows of the data of a model that an input refers to

    Parameters
    ----------
    model : Model
        The model.
    nrows : int
        The number of rows of the input.

    Returns
    -------
    Index or None
        The row labels of the observations used by the model if there are
        `nrows` of them, else those of the rows before the rows with missing
        values were dropped if there are `nrows` of them, else None. None
        also if the data of the model have no labels.
    """
    data = getattr(model, "data", None)
    candidates = (
        getattr(data, "row_labels", None),
        # the data of a formula, before rows with missing values are dropped
        getattr(getattr(data, "frame", None), "index", None),
        # endog before rows with missing values are dropped
        getattr(data, "_row_labels_all", None),
    )
    for labels in candidates:
        if isinstance(labels, pd.Index) and len(labels) == nrows:
            return labels
    return None


def _match_model_rows(model, values, func):
    """
    Match pandas inputs with one row for each observation to a model

    Parameters
    ----------
    model : Model
        The model whose rows are the reference, see ``_model_row_labels``.
    values : dict
        The inputs by name. Inputs that are not pandas objects, that have one
        row or whose number of rows has no labels in the model are not
        changed.
    func : str
        The name of the function, for the messages.

    Returns
    -------
    dict
        A copy of `values` with the inputs matched by ``match_by_labels``.
    """
    from statsmodels.base.data import _match_extra_rows

    # the inputs with the same number of rows are matched together
    by_nrows = {}
    for name, value in values.items():
        if isinstance(value, (pd.Series, pd.DataFrame)):
            by_nrows.setdefault(len(value), []).append(name)
    out = dict(values)
    for nrows, names in by_nrows.items():
        reference = _model_row_labels(model, nrows)
        if reference is None:
            continue
        out.update(
            _match_extra_rows(
                func,
                reference,
                {name: values[name] for name in names},
                reference_name="the row labels of the model",
            )
        )
    return out


def _match_cov_kwds_rows(model, kwds):
    """
    Match pandas ``groups`` and ``time`` in the keywords of a covariance type

    They are matched to the row labels of the observations used by the
    model, or, if they have one row for each row before the rows with
    missing values were dropped, to the labels of those rows. `groups` can
    be a list with one array of group labels for each way.
    """
    names = [key for key in ("groups", "time") if key in kwds]
    if not names:
        return kwds
    kwds = dict(kwds)
    func = f"{type(model).__name__}.fit"
    values = {key: kwds[key] for key in names}
    groups = values.get("groups")
    ways = isinstance(groups, (list, tuple)) and any(
        isinstance(way, (pd.Series, pd.DataFrame)) for way in groups
    )
    if ways:
        del values["groups"]
        values.update({f"groups[{i}]": way for i, way in enumerate(groups)})
    values = _match_model_rows(model, values, func)
    if ways:
        values["groups"] = [values.pop(f"groups[{i}]") for i in range(len(groups))]
    kwds.update(values)
    return kwds


def _drop_missing_rows_cov_kwds(model, kwds, cov_type=None):
    """
    Drop the rows removed by ``missing="drop"`` from ``groups`` and ``time``

    Parameters
    ----------
    model : Model
        The model of the results. The positions of the dropped rows are in
        ``model.data.missing_row_idx``.
    kwds : dict
        The keywords of the covariance type.
    cov_type : str, optional
        The covariance type. If given, ``groups`` and ``time`` that it does
        not use can have any length, which is deprecated.

    Returns
    -------
    dict
        A copy of ``kwds`` in which ``groups`` and ``time`` have one row for
        each observation used by the model. An array that has this length
        already is not changed.

    Raises
    ------
    ValueError
        If rows were dropped and ``groups`` or ``time`` has neither the
        number of observations used by the model nor the number of rows
        before the missing values were dropped.
    """
    dropped = getattr(getattr(model, "data", None), "missing_row_idx", None)
    if dropped is None or len(dropped) == 0:
        return kwds
    # endog, since exog can be None in GenericLikelihoodModel
    nobs = model.endog.shape[0]
    nobs_all = nobs + len(dropped)
    keep = np.ones(nobs_all, dtype=bool)
    keep[dropped] = False
    kwds = dict(kwds)
    # the keywords that cov_type does not read
    unused = ()
    if cov_type is not None and cov_type.lower() == "hac":
        unused = ("groups", "time")
    elif cov_type is not None and cov_type.lower().startswith("cluster"):
        unused = ("time",)
    for key in ("groups", "time"):
        value = kwds.get(key)
        if value is None:
            continue
        if (
            key == "groups"
            and np.ndim(value) > 2
            and len(value) == nobs
            and np.squeeze(value).ndim <= 2
        ):
            warnings.warn(
                "groups with more than 2 dimensions is deprecated if "
                "missing='drop' removed rows, and will raise a ValueError in "
                "statsmodels 0.18. The dimensions of length 1 are removed. Pass "
                "a 1-d or 2-d array.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            value = np.squeeze(value)
        if key == "groups" and not hasattr(value, "shape"):
            # a list with one array of group labels for each way
            value = np.asarray([np.squeeze(np.asarray(group)) for group in value]).T
        arr = array_like(value, key, dtype=None, maxdim=2)
        if arr.shape[0] == nobs_all:
            kwds[key] = arr[keep]
        elif arr.shape[0] != nobs:
            if key in unused:
                warnings.warn(
                    f"cov_type {cov_type!r} does not use {key}, which has "
                    f"{arr.shape[0]} rows and not one row for each observation. "
                    "It is ignored. This is deprecated and will raise a "
                    "ValueError in statsmodels 0.18. Do not pass it.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                continue
            raise ValueError(
                f"{key} has {arr.shape[0]} rows. Missing values were dropped "
                f"from the data, so it needs {nobs} rows, one for each "
                f"observation used, or {nobs_all} rows, one for each row of "
                "the data before they were dropped."
            )
    return kwds


def _check_panel_order(groups, time):
    """
    Check that the rows for cov_type "hac-panel" are stacked by panel unit

    Parameters
    ----------
    groups : array_like or None
        The unit of each observation.
    time : array_like or None
        The time period of each observation, used if `groups` is None.

    Raises
    ------
    ValueError
        If there are missing values, if the rows of a unit are not in one
        block, or if the data are stacked by period.
    """
    from statsmodels.stats.sandwich_covariance import _check_no_missing

    if groups is not None:
        groups = np.asarray(groups)
        _check_no_missing(groups, "groups")
        n_blocks = 1 + np.count_nonzero(groups[1:] != groups[:-1])
        if groups.ndim == 1 and n_blocks > len(pd.unique(groups)):
            raise ValueError(
                "the rows of a unit in groups are not in one block. Sort the data "
                "by unit and time, and give every unit its own label."
            )
    elif time is not None:
        time = np.asarray(time)
        _check_no_missing(time, "time")
        if np.any(time[1:] == time[:-1]) and not np.any(time[1:] < time[:-1]):
            raise ValueError(
                "time has the same value in two consecutive observations and "
                "never decreases, so the data are stacked by period, not by "
                "panel unit. Sort the data by unit and time."
            )


def _hac_groupsum_groups(kwds, nobs):
    """
    Return the optional panel units of cov_type "hac-groupsum"

    Parameters
    ----------
    kwds : dict
        The keywords of the covariance type, with the rows that the model
        dropped already removed.
    nobs : int
        The number of observations used by the model.

    Returns
    -------
    ndarray or None
        The ``groups`` keyword as a 1-d array, or None if it is not given.

    Raises
    ------
    ValueError
        If ``groups`` does not have one value for each observation.
    """
    groups = kwds.get("groups")
    if groups is None:
        return None
    groups = array_like(groups, "groups", dtype=None, ndim=1)
    if groups.shape[0] != nobs:
        raise ValueError(
            f"groups must have one value for each of the {nobs} observations, "
            f"got {groups.shape[0]} values."
        )
    from statsmodels.stats.sandwich_covariance import _check_no_missing

    _check_no_missing(groups, "groups")
    return groups


def _hac_groupsum_n_groups(time, groups):
    """
    Return the number of panel units of cov_type "hac-groupsum"

    Parameters
    ----------
    time : array_like
        The time period of each observation.
    groups : ndarray or None
        The panel unit of each observation, or None.

    Returns
    -------
    int
        The number of distinct values of `groups` if it is given. Otherwise,
        one plus the number of times `time` decreases from one observation to
        the next, which is the number of units if the data are stacked by unit
        with `time` increasing within each unit.

    Raises
    ------
    ValueError
        If `groups` is None, two consecutive observations have the same time
        period and `time` never decreases, so that the data are stacked by
        period and the count above is one unit.

    Warns
    -----
    FutureWarning
        If `groups` is None, two consecutive observations have the same time
        period and `time` also decreases. The count above is then right for
        data stacked by unit with several observations in a period, but not
        for data in another order.
    """
    if groups is not None:
        return len(np.unique(groups))
    time = np.asarray(time)
    n_decreases = int(np.count_nonzero(time[1:] < time[:-1]))
    if np.any(time[1:] == time[:-1]):
        if n_decreases == 0:
            raise ValueError(
                "time has the same value in two consecutive observations and "
                "never decreases, so the data are stacked by period, not by "
                "panel unit with time increasing within each unit, and the "
                "number of units for the degrees of freedom cannot be found "
                "from time. Pass the unit of each observation in groups, sort "
                "the data by unit and time, or set df_correction=False."
            )
        warnings.warn(
            "time has the same value in two consecutive observations, so the "
            "number of panel units for the degrees of freedom, one plus the "
            "number of times time decreases from one observation to the "
            "next, is only right if the data are stacked by unit. Pass the "
            "unit of each observation in groups, or set df_correction=False. "
            "Without groups, this will raise a ValueError after statsmodels "
            "0.18 is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    return n_decreases + 1


def get_robustcov_results(self, cov_type="HC1", use_t=None, **kwds):
    """Create new results instance with robust covariance as default

    Parameters
    ----------
    cov_type : str, optional
        The type of robust sandwich estimator to use. See Notes below.
    use_t : bool, optional
        If true, then the t distribution is used for inference.
        If false, then the normal distribution is used.
    kwds : depends on cov_type
        Required or optional arguments for robust covariance calculation.
        See Notes below.

    Returns
    -------
    results : results instance
        This method creates a new results instance with the requested
        robust covariance as the default covariance of the parameters.
        Inferential statistics like p-values and hypothesis tests will be
        based on this covariance matrix.

    Notes
    -----
    Warning: Some of the options and defaults in cov_kwds may be changed in a
    future version.

    The covariance keywords provide an option 'scaling_factor' to adjust the
    scaling of the covariance matrix, that is the covariance is multiplied by
    this factor if it is given and is not `None`. This allows the user to
    adjust the scaling of the covariance matrix to match other statistical
    packages.
    For example, `scaling_factor=(nobs - 1.) / (nobs - k_params)` provides a
    correction so that the robust covariance matrices match those of Stata in
    some models like GLM and discrete Models.

    The following covariance types and required or optional arguments are
    currently available:

    - 'HC0', 'HC1', 'HC2', 'HC3': heteroscedasticity robust covariance

      - no keyword arguments

      HC1, HC2 and HC3 are only available for results classes that
      implement them, i.e. linear regression models. For other models,
      e.g. GLM and discrete models, HC0 is used instead, a
      ``SpecificationWarning`` is issued and ``cov_type`` is set to 'HC0'.
      A small sample correction can be added to HC0 with the
      ``scaling_factor`` keyword in ``cov_kwds``. For example,
      ``scaling_factor=nobs / (nobs - 1.)`` reproduces the robust standard
      errors of Stata for Poisson and GLM.

      .. versionchanged:: 0.16.0

         Requesting HC1, HC2 or HC3 in a model without these options now
         issues a ``SpecificationWarning`` and reports ``cov_type`` 'HC0'.
         Previously, the HC0 covariance was used silently while ``cov_type``
         and the summary reported the requested type. The numerical results
         are unchanged.

    - 'HAC': heteroskedasticity-autocorrelation robust covariance

      ``maxlags`` : int, required
        number of lags to use

      ``kernel`` : callable or str, optional
        Available kernels are 'bartlett' (default), 'uniform',
        and 'quadratic_spectral'.

      ``use_correction``: bool, optional
        If true, use small sample correction

      The rows are the consecutive periods of one time series. With
      frequency weights, such as ``freq_weights`` of GLM, a copy of a row is
      not a later period, so ``maxlags`` other than 0 requires the same
      weight in all rows, and different weights raise a ``ValueError``. Use
      'hac-groupsum' with the period of each row as ``time`` for several
      observations in one period. The small sample correction counts the
      sum of the weights.

      .. versionchanged:: 0.16.0

         With frequency weights, ``maxlags`` other than 0 and weights that
         are not all equal raise a ``ValueError``, and the small sample
         correction counts the sum of the weights instead of the rows.

    - 'cluster': clustered covariance estimator (CRV1)

      ``groups`` : array_like, required
        Labels of the clusters. One column, or a 1-d array, for one-way
        clustering. Two columns, or a list of two 1-d arrays, for two-way
        clustering, in which case the degrees of freedom are based on the
        smaller number of clusters.

        .. versionchanged:: 0.16.0
           Negative integer labels are accepted. They raised a ValueError.

      ``use_correction``: bool, optional
        If True the sandwich covariance is calculated with a small
        sample correction.
        If False the sandwich covariance is calculated without
        small sample correction.

        .. versionchanged:: 0.16.0
           With frequency weights, the number of observations in the
           small sample correction is the sum of the weights. It was the
           number of rows.

      ``df_correction``: bool, optional
        If True (default), then the degrees of freedom for the
        inferential statistics and hypothesis tests, such as
        pvalues, f_pvalue, conf_int, and t_test and f_test, are
        based on the number of groups minus one instead of the
        total number of observations minus the number of explanatory
        variables. `df_resid` of the results instance is also
        adjusted. When `use_t` is also True, then pvalues are
        computed using the Student's t distribution using the
        corrected values. These may differ substantially from
        p-values based on the normal if the number of groups is
        small.
        If False, then `df_resid` of the results instance is not
        adjusted.

    - 'cluster-crv3': clustered covariance estimator (CRV3)

      ``groups`` : array_like of int, required
        Integer-valued index of clusters or groups.

      ``use_correction``: bool, optional
        If True the sandwich covariance is calculated with a small
        sample correction.
        If False the sandwich covariance is calculated without
        small sample correction.

      ``df_correction``: bool, optional
        If True (default), then the degrees of freedom for the
        inferential statistics and hypothesis tests, such as
        pvalues, f_pvalue, conf_int, and t_test and f_test, are
        based on the number of groups minus one instead of the
        total number of observations minus the number of explanatory
        variables. `df_resid` of the results instance is also
        adjusted. When `use_t` is also True, then pvalues are
        computed using the Student's t distribution using the
        corrected values. These may differ substantially from
        p-values based on the normal if the number of groups is
        small.
        If False, then `df_resid` of the results instance is not
        adjusted.

      Currently only supported for linear regression models (OLS, WLS)
      that expose `wexog`/`wendog`; not available for GLM or discrete
      models.

    - 'cluster-jk': clustered covariance estimator via the cluster-jk

      ``groups`` : array_like of int, required
        Integer-valued index of clusters or groups.

      ``use_correction``: bool, optional
        If True the sandwich covariance is calculated with a small
        sample correction.
        If False the sandwich covariance is calculated without
        small sample correction.

      ``df_correction``: bool, optional
        If True (default), then the degrees of freedom for the
        inferential statistics and hypothesis tests, such as
        pvalues, f_pvalue, conf_int, and t_test and f_test, are
        based on the number of groups minus one instead of the
        total number of observations minus the number of explanatory
        variables. `df_resid` of the results instance is also
        adjusted. When `use_t` is also True, then pvalues are
        computed using the Student's t distribution using the
        corrected values. These may differ substantially from
        p-values based on the normal if the number of groups is
        small.
        If False, then `df_resid` of the results instance is not
        adjusted.

      Currently only supported for linear regression models (OLS, WLS)
      that expose `wexog`/`wendog`; not available for GLM or discrete
      models.

    - 'hac-groupsum': Driscoll and Kraay, heteroscedasticity and
      autocorrelation robust covariance for panel data

      ``time`` : array_like, required
        index of time periods
      ``groups`` : array_like, optional
        The panel unit of each observation. It is only used for the degrees
        of freedom of ``df_correction``, and the observations can be in any
        order.

        .. versionadded:: 0.16.0

      ``maxlags`` : int, required
        number of lags to use
      ``kernel`` : callable or str, optional
        Available kernels are 'bartlett' (default), 'uniform',
        and 'quadratic_spectral'.
      ``use_correction`` : {False, 'hac', 'cluster'}, optional
        If False the sandwich covariance is calculated without small
        sample correction. If `use_correction = 'cluster'` (default),
        then the same small sample correction as in the case of
        `covtype='cluster'` is used, with the time periods, the distinct
        values of ``time``, as the clusters, not the panel units.
      ``df_correction`` : bool, optional
        The adjustment to df_resid, see cov_type 'cluster' above. The
        degrees of freedom are the number of panel units minus one, as in
        Stata's ``xtscc``. The units are the distinct values of ``groups`` if
        it is given. Otherwise, the number of units is one plus the number of
        times ``time`` decreases from one observation to the next, so the
        data have to be stacked by unit with ``time`` increasing within each
        unit. Without ``groups``, two consecutive observations with the same
        ``time`` raise a ``ValueError`` if ``time`` never decreases (data
        stacked by period), and issue a ``FutureWarning`` otherwise.

        .. versionchanged:: 0.16.0

           Without ``groups``, two consecutive observations with the same
           ``time`` raise a ``ValueError`` if ``time`` never decreases. Such
           data, stacked by period, were counted as one unit, so that the
           degrees of freedom were 0 and the F test, and with ``use_t=True``
           the p-values and confidence intervals, were nan. If ``time`` also
           decreases, the number of units is counted as before, with a
           ``FutureWarning``: this count is right only for data stacked by
           unit, and such data without ``groups`` will raise a
           ``ValueError`` after statsmodels 0.18 is released.

      With frequency weights, such as ``freq_weights`` of GLM, the results
      are the ones of the data with each row repeated by its weight, the
      copies in the period and the unit of the row.

      .. versionchanged:: 0.16.0

         With frequency weights, the sum of a period adds the score of a row
         times its weight, not times the square root of the weight, and the
         small sample corrections count the sum of the weights instead of the
         rows. The standard errors differed from those of the data with
         repeated rows, also without lags and without correction.

    - 'hac-panel': heteroscedasticity and autocorrelation robust standard
      errors in panel data. The data needs to be sorted in this case, the
      time series for each panel unit or cluster need to be stacked. The
      membership to a time series of an individual or group can be either
      specified by group indicators or by increasing time periods. One of
      ``groups`` or ``time`` is required. # TODO: we need more options here

      .. versionchanged:: 0.16.0

         Missing values in ``groups`` or ``time``, and rows that are not
         stacked by unit, raise a ValueError.

      ``groups`` : array_like
        Labels of the panel units
      ``time`` : array_like
        index of time periods
      ``maxlags`` : int, required
        number of lags to use
      ``kernel`` : callable or str, optional
        Available kernels are 'bartlett' (default), 'uniform',
        and 'quadratic_spectral'.
      ``use_correction`` : {False, 'hac', 'cluster'}, optional
        If False the sandwich covariance is calculated without
        small sample correction.
      ``df_correction`` : bool, optional
        Adjustment to df_resid, see cov_type 'cluster' above

      The rows of a unit are its consecutive periods. With frequency
      weights, such as ``freq_weights`` of GLM, a copy of a row is not a
      later period, so a unit with weight ``w`` stands for ``w`` identical
      units, and the weights have to be the same in all rows of a unit. The
      results, also the number of units of ``use_correction='cluster'`` and
      of ``df_correction``, are the ones of the data with each unit repeated
      by its weight as new units. Weights that differ within a unit raise a
      ``ValueError`` with ``maxlags`` other than 0 or with
      ``use_correction='cluster'``. Otherwise the covariance is the White
      covariance of the data with each row repeated by its weight, and
      ``df_correction`` counts the distinct units.

      .. versionchanged:: 0.16.0

         With frequency weights, the small sample corrections and the
         degrees of freedom count the sum of the weights and the units
         repeated by their weights instead of the rows and the units. With
         weights that are the same in all rows of each unit,
         ``df_resid_inference`` is the sum of the weights of the units minus
         one instead of the number of units minus one. Weights that differ
         within a unit raise a ``ValueError`` with lags or with the cluster
         correction.

      .. deprecated:: 0.16.0

         Frequency weights that differ within a unit with ``df_correction``,
         which then counts the distinct units, issue a ``FutureWarning``.
         They will raise a ``ValueError`` after statsmodels 0.18 is released.
         Give every row of a unit the same weight, use 'hac-groupsum', or
         pass ``df_correction=False``.

    **Reminder**: ``use_correction`` in "hac-groupsum" and "hac-panel" is
    not bool, needs to be in {False, 'hac', 'cluster'}.

    .. deprecated:: 0.16.0

       A keyword that no ``cov_type`` uses, such as a misspelled one, gives
       a ``FutureWarning`` and has no effect. It will raise a ``TypeError``
       after statsmodels 0.18 is released.

    .. versionchanged:: 0.16.0

       If the model dropped rows with missing values (``missing="drop"``),
       ``groups`` and ``time`` can have one row for each row of the data
       before they were dropped. The rows that the model dropped are then
       dropped from them too. Before, they needed one row for each
       observation that the model used, so that an array aligned with the
       original data raised an exception. An array that has one row for each
       observation used is still accepted. Any other length raises a
       ``ValueError``.

    .. deprecated:: 0.16.0

       With ``missing="drop"``, ``groups`` with more than 2 dimensions, and
       ``groups`` or ``time`` of any other length that the ``cov_type`` does
       not use, issue a ``FutureWarning``. They will raise a ``ValueError``
       in 0.18.
    """

    import statsmodels.stats.sandwich_covariance as sw

    cov_type = normalize_cov_type(cov_type)

    use_self = kwds.pop("use_self", False)
    if cov_type.upper() not in ("HC0", "HC1", "HC2", "HC3"):
        # HCx raises if any kwds
        _warn_unknown_cov_kwds(kwds, (*_ROBUST_COV_KWDS, "scaling_factor"))
    if "kernel" in kwds:
        kwds["weights_func"] = kwds.pop("kernel")
    if "weights_func" in kwds and not callable(kwds["weights_func"]):
        kwds["weights_func"] = sw.kernel_dict[kwds["weights_func"]]
    # pop because HCx raises if any kwds

    sc_factor = kwds.pop("scaling_factor", None)
    kwds = _match_cov_kwds_rows(self.model, kwds)
    kwds = _drop_missing_rows_cov_kwds(self.model, kwds, cov_type)

    # TODO: make separate function that returns a robust cov plus info

    if use_self:
        res = self
    else:
        # this does not work for most models, use raw instance instead from fit

        res = self.__class__(
            self.model,
            self.params,
            normalized_cov_params=self.normalized_cov_params,
            scale=self.scale,
        )
    res.cov_type = cov_type
    # use_t might already be defined by the class, and already set

    if use_t is None:
        use_t = self.use_t
    res.cov_kwds = {"use_t": use_t}  # store for information
    res.use_t = use_t

    adjust_df = False
    if cov_type.lower() in [
        "cluster", "cluster-crv3", "cluster-jk", "hac-panel", "hac-groupsum"
    ]:
        df_correction = kwds.get("df_correction", None)
        # TODO: check also use_correction, do I need all combinations?

        if df_correction is not False:  # i.e., in [None, True]:
            # user did not explicitly set it to False

            adjust_df = True
    res.cov_kwds["adjust_df"] = adjust_df

    # verify and set kwds, and calculate cov
    # TODO: this should be outsourced in a function so we can reuse it in
    #       other models
    # TODO: make it DRYer   repeated code for checking kwds

    if cov_type.upper() in ("HC0", "HC1", "HC2", "HC3"):
        if kwds:
            raise ValueError(
                "heteroscedasticity robust covariance does not use keywords"
            )
        hc_type = cov_type.upper()
        res.cov_params_default = getattr(self, "cov_" + hc_type, None)
        if res.cov_params_default is None:
            # results classes that do not have cov_HCx attribute
            # only HC0 is available, see GH#7798
            if hc_type != "HC0":
                warnings.warn(
                    f"cov_type '{cov_type}' was requested for "
                    f"{self.model.__class__.__name__}, but HC1, HC2 and HC3 are "
                    "only implemented for linear regression models. Using 'HC0' "
                    "instead. Use cov_type='HC0' with "
                    "cov_kwds={'scaling_factor': nobs / (nobs - 1)} for a small "
                    "sample correction like the one used by Stata.",
                    SpecificationWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                hc_type = "HC0"
                res.cov_type = hc_type

            res.cov_params_default = sw.cov_white_simple(self, use_correction=False)
        res.cov_kwds["description"] = descriptions[hc_type]
    elif cov_type.lower() == "hac":
        maxlags = kwds["maxlags"]  # required?, default in cov_hac_simple
        res.cov_kwds["maxlags"] = maxlags
        weights_func = kwds.get("weights_func", sw.weights_bartlett)
        res.cov_kwds["weights_func"] = weights_func
        use_correction = kwds.get("use_correction", False)
        res.cov_kwds["use_correction"] = use_correction
        res.cov_kwds["description"] = descriptions["HAC"].format(
            maxlags=maxlags, correction=["without", "with"][use_correction]
        )

        res.cov_params_default = sw.cov_hac_simple(
            self,
            nlags=maxlags,
            weights_func=weights_func,
            use_correction=use_correction,
        )
    elif cov_type.lower() in ("cluster", "cluster-crv3", "cluster-jk"):
        # cluster robust standard errors, one- or two-way

        crv_type = cov_type.lower()

        groups = kwds["groups"]
        if not hasattr(groups, "shape"):
            groups = [np.squeeze(np.asarray(group)) for group in groups]
            groups = np.asarray(groups).T
        if groups.ndim >= 2:
            groups = groups.squeeze()
        res.cov_kwds["groups"] = groups
        use_correction = kwds.get("use_correction", True)
        res.cov_kwds["use_correction"] = use_correction
        if groups.ndim == 1:
            if adjust_df:
                # need to find number of groups
                # duplicate work

                self.n_groups = n_groups = len(np.unique(groups))
            # groups has been matched to the rows already
            res.cov_params_default = sw.cov_cluster(
                self,
                np.asarray(groups),
                use_correction=use_correction,
                crv_type=crv_type,
            )
        elif groups.ndim == 2:
            if hasattr(groups, "values"):
                groups = array_like(groups, "groups", dtype=None)
            if adjust_df:
                # need to find number of groups
                # duplicate work

                n_groups0 = len(np.unique(groups[:, 0]))
                n_groups1 = len(np.unique(groups[:, 1]))
                self.n_groups = (n_groups0, n_groups1)
                n_groups = min(n_groups0, n_groups1)  # use for adjust_df
            # Note: sw.cov_cluster_2groups has 3 returns

            res.cov_params_default = sw.cov_cluster_2groups(
                self, groups, use_correction=use_correction, crv_type=crv_type
            )[0]
        else:
            raise ValueError("only two groups are supported")
        res.cov_kwds["description"] = descriptions[crv_type]
    elif cov_type.lower() == "hac-panel":
        # cluster robust standard errors

        res.cov_kwds["time"] = time = kwds.get("time", None)
        res.cov_kwds["groups"] = groups = kwds.get("groups", None)
        _check_panel_order(groups, time)
        res.cov_kwds["maxlags"] = maxlags = kwds["maxlags"]
        use_correction = kwds.get("use_correction", "hac")
        res.cov_kwds["use_correction"] = use_correction
        weights_func = kwds.get("weights_func", sw.weights_bartlett)
        res.cov_kwds["weights_func"] = weights_func
        # TODO: clumsy time index in cov_nw_panel

        if groups is not None:
            groups = np.asarray(groups)
            tt = (np.nonzero(groups[:-1] != groups[1:])[0] + 1).tolist()
            nobs_ = len(groups)
        elif time is not None:
            # TODO: clumsy time index in cov_nw_panel

            time = np.asarray(time)
            tt = (np.nonzero(time[1:] < time[:-1])[0] + 1).tolist()
            nobs_ = len(time)
        else:
            raise ValueError("either time or groups needs to be given")
        groupidx = lzip([0] + tt, tt + [nobs_])
        # raises for frequency weights that differ within a unit with lags or
        # the cluster correction
        res.cov_params_default = sw.cov_nw_panel(
            self,
            maxlags,
            groupidx,
            weights_func=weights_func,
            use_correction=use_correction,
        )
        # with frequency weights, each unit repeated by its weight
        n_groups = sw._hac_n_series(self, groupidx)
        if n_groups is None:
            # The weights differ within a unit, so the number of units is not
            # defined. Without lags and without the cluster correction, the
            # distinct units are counted, deprecated for df_correction.
            n_groups = len(groupidx)
            if adjust_df:
                warnings.warn(
                    "freq_weights differ within a panel unit, so the number of "
                    "units of df_correction is not defined: a frequency weight "
                    "of a unit stands for identical copies of the whole unit. "
                    "The distinct units are counted. This is deprecated and "
                    "will raise a ValueError after statsmodels 0.18 is "
                    "released. Give every row of a unit the same weight, use "
                    "cov_type='hac-groupsum', or pass df_correction=False.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
        self.n_groups = n_groups
        res.cov_kwds["description"] = descriptions["HAC-Panel"]
    elif cov_type.lower() == "hac-groupsum":
        # Driscoll-Kraay standard errors

        res.cov_kwds["time"] = time = np.asarray(kwds["time"])
        res.cov_kwds["maxlags"] = maxlags = kwds["maxlags"]
        use_correction = kwds.get("use_correction", "cluster")
        res.cov_kwds["use_correction"] = use_correction
        weights_func = kwds.get("weights_func", sw.weights_bartlett)
        res.cov_kwds["weights_func"] = weights_func
        groups = _hac_groupsum_groups(kwds, self.model.endog.shape[0])
        res.cov_kwds["groups"] = groups
        if adjust_df:
            # the number of panel units for the degrees of freedom
            self.n_groups = n_groups = _hac_groupsum_n_groups(time, groups)
        res.cov_params_default = sw.cov_nw_groupsum(
            self,
            maxlags,
            time,
            weights_func=weights_func,
            use_correction=use_correction,
        )
        res.cov_kwds["description"] = descriptions["HAC-Groupsum"]
    else:
        raise ValueError(
            "cov_type not recognized. See docstring for available options and spelling"
        )
    # generic optional factor to scale covariance

    res.cov_kwds["scaling_factor"] = sc_factor
    if sc_factor is not None:
        res.cov_params_default *= sc_factor
    if adjust_df:
        # Note: df_resid is used for scale and others, add new attribute

        res.df_resid_inference = n_groups - 1
    return res
