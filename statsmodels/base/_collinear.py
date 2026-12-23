"""
Results of ``fit_collinear``, the fit without the collinear columns

``LikelihoodModel.fit_collinear`` fits the model to the columns that are not
collinear with preceding columns and returns the results for the original
design. The coefficients of the dropped columns are zero in the results
instance, so that everything that uses the linear predictor, for example
``predict``, ``fittedvalues``, ``resid``, ``get_prediction`` and
``get_influence``, works and is that of the model without the dropped columns.

What users see is different: the dropped coefficients are not estimates, so the
results wrapper that is returned by ``fit_collinear`` reports them as NaN in
``params``, ``bse``, ``tvalues``, ``pvalues``, ``conf_int`` and ``cov_params``.
The wrapper is the only place where the zeros of the results instance are
replaced by NaN. The estimability checks of the hypothesis tests are in the
results class, ``LikelihoodModelResults``, which knows the dropped parameters
from the attribute ``aliased``.
"""

from __future__ import annotations

import re

import numpy as np

__all__ = []


def _fit_collinear(model, tol, fit_kwds):
    """
    Implementation of ``LikelihoodModel.fit_collinear``

    Parameters
    ----------
    model : LikelihoodModel
        The model, which supports ``fit_collinear``.
    tol : float or None
        The tolerance of ``collinear_index``.
    fit_kwds : dict
        Keywords for the fit of the model with the collinear columns removed.

    Returns
    -------
    Results
        The results wrapper of the model.
    """
    # collinear_index is in statsmodels.stats, which imports the base module
    from statsmodels.stats.multicollinearity import collinear_index

    idx_collinear, idx_keep = collinear_index(model._collinear_exog(), tol=tol)
    if idx_keep.size == 0:
        raise ValueError("All columns of exog are collinear, nothing is left to fit.")

    if idx_collinear.size == 0:
        res = model.fit(**fit_kwds)
        raw = res._results
        raw.keep_index = idx_keep
    else:
        res = model._fit_zeros(keep_index=idx_keep, **fit_kwds)
        raw = res._results
        raw.keep_index = np.asarray(raw.keep_index)
    raw.aliased = np.zeros(len(raw.params), dtype=bool)
    raw.aliased[idx_collinear] = True
    raw.aliased_names = [model.exog_names[i] for i in idx_collinear]
    raw.rank = idx_keep.size
    if idx_collinear.size == 0:
        return res

    # The full model holds the results but is not the model that is fit. The
    # attributes of the fit are those of the model without the dropped columns.
    # cov and fit_options are those of RLM, the last five those of QuantReg.
    constrained = raw.results_constrained
    for name in (
        "method",
        "converged",
        "fit_history",
        "cov",
        "fit_options",
        "q",
        "iterations",
        "sparsity",
        "bandwidth",
        "history",
    ):
        if hasattr(constrained, name):
            setattr(raw, name, getattr(constrained, name))
    for name in ("eigenvals", "condition_number"):
        if hasattr(constrained, name):
            raw._cache[name] = getattr(constrained, name)
    # NaN in everything that is computed from the standard errors, for example
    # in the summary
    raw._cache["bse"] = _mask_vector(raw, raw.bse)
    raw._cache["tvalues"] = _mask_vector(raw, raw.tvalues)
    raw._cache["pvalues"] = _mask_vector(raw, raw.pvalues)
    res.__class__ = _wrapper_class(type(res))
    return res


def _mask_vector(raw, values):
    """Copy of values that are by parameter with NaN for aliased parameters"""
    out = np.array(values, dtype=float, copy=True)
    out[raw.aliased] = np.nan
    return out


def _mask_cov(raw, values):
    """Copy of a covariance of the parameters with NaN for aliased rows and columns"""
    out = np.array(values, dtype=float, copy=True)
    out[raw.aliased, :] = np.nan
    out[:, raw.aliased] = np.nan
    return out


def _expand(raw, values):
    """
    Place the values of the model with kept columns into the full parameters

    Parameters
    ----------
    raw : Results
        The results of ``fit_collinear``.
    values : ndarray
        A vector with an element for each kept parameter or a covariance
        matrix of the kept parameters.

    Returns
    -------
    ndarray
        The values with NaN for the aliased parameters.
    """
    values = np.asarray(values, dtype=float)
    k_params = len(raw.aliased)
    keep = raw.keep_index
    if values.ndim == 1:
        out = np.full(k_params, np.nan)
        out[keep] = values
    else:
        out = np.full((k_params, k_params), np.nan)
        out[keep[:, None], keep] = values
    return out


def _note(raw):
    """The note about the dropped columns for the summary"""
    names = ", ".join(raw.aliased_names)
    return (
        f"The columns {names} were dropped because they are collinear with "
        "preceding columns. Their parameters are not estimated and are NaN."
    )


def _aliased_rows(raw, args, kwargs):
    """The aliased parameters among the rows of conf_int, which can select cols"""
    cols = kwargs.get("cols", args[0] if args else None)
    return raw.aliased if cols is None else raw.aliased[np.asarray(cols)]


def _hc_property(name):
    def getter(self):
        raw = self._results
        # AttributeError if the results do not have the attribute
        values = getattr(raw.results_constrained, name)
        return raw.model.data.wrap_output(
            _expand(raw, values), "cov" if np.ndim(values) == 2 else "columns"
        )

    getter.__doc__ = (
        f"{name} of the model fit to the columns that are not dropped, with "
        "NaN for the dropped columns"
    )
    return property(getter)


class _CollinearResultsWrapper:
    """
    Mixin for the results wrapper of ``fit_collinear`` with dropped columns

    The attributes of the results instance that have a value for each
    parameter are replaced by NaN for the dropped columns, the results
    instance itself has zeros, see the module docstring.
    """

    def _wrap_public(self, values, how):
        return self._results.model.data.wrap_output(values, how)

    @property
    def params(self):
        """The parameters with NaN for the dropped columns"""
        raw = self._results
        return self._wrap_public(_mask_vector(raw, raw.params), "columns")

    @property
    def bse(self):
        """The standard errors with NaN for the dropped columns"""
        raw = self._results
        return self._wrap_public(_mask_vector(raw, raw.bse), "columns")

    @property
    def tvalues(self):
        """The t-statistics with NaN for the dropped columns"""
        raw = self._results
        return self._wrap_public(_mask_vector(raw, raw.tvalues), "columns")

    @property
    def pvalues(self):
        """The p-values with NaN for the dropped columns"""
        raw = self._results
        return self._wrap_public(_mask_vector(raw, raw.pvalues), "columns")

    @property
    def normalized_cov_params(self):
        """The normalized covariance with NaN for the dropped columns"""
        raw = self._results
        return self._wrap_public(_mask_cov(raw, raw.normalized_cov_params), "cov")

    cov_HC0 = _hc_property("cov_HC0")
    cov_HC1 = _hc_property("cov_HC1")
    cov_HC2 = _hc_property("cov_HC2")
    cov_HC3 = _hc_property("cov_HC3")
    HC0_se = _hc_property("HC0_se")
    HC1_se = _hc_property("HC1_se")
    HC2_se = _hc_property("HC2_se")
    HC3_se = _hc_property("HC3_se")

    def cov_params(
        self, r_matrix=None, column=None, scale=None, cov_p=None, other=None
    ):
        """
        Compute the covariance of the parameters or of linear combinations

        This is ``cov_params`` of the results class with NaN for the rows and
        columns of the dropped columns. The covariance of a linear combination
        is NaN if it has a nonzero weight on a dropped column.
        """
        raw = self._results
        if cov_p is None:
            cov_p = _mask_cov(raw, raw.cov_params(scale=scale))
        return super().cov_params(
            r_matrix=r_matrix, column=column, scale=scale, cov_p=cov_p, other=other
        )

    def conf_int(self, alpha=0.05, *args, **kwargs):
        """
        Compute the confidence intervals, which are NaN for the dropped columns
        """
        ci = super().conf_int(alpha, *args, **kwargs)
        aliased = _aliased_rows(self._results, args, kwargs)
        if hasattr(ci, "iloc"):
            ci = ci.copy()
            ci.iloc[aliased, :] = np.nan
        else:
            ci = np.array(ci, dtype=float, copy=True)
            ci[aliased] = np.nan
        return ci

    def summary(self, *args, **kwargs):
        """
        Summarize the results, with NaN for the dropped columns and a note

        See the ``summary`` method of the results class for the arguments.
        """
        raw = self._results
        smry = raw.summary(*args, **kwargs)
        table = smry.tables[1]
        if len(table) - 1 == len(raw.aliased):
            # the first row has the headers, the coefficients are in column 1
            for row in np.flatnonzero(raw.aliased) + 1:
                cell = table[row][1]
                cell.data = "nan".rjust(len(cell.data))
        note = _note(raw)
        text = smry.extra_txt
        if text is None:
            smry.add_extra_txt(["Notes:", f"[1] {note}"])
        else:
            numbers = [int(n) for n in re.findall(r"^\[(\d+)\]", text, re.MULTILINE)]
            number = max(numbers, default=0) + 1
            smry.add_extra_txt([*text.split("\n"), f"[{number}] {note}"])
        return smry

    def summary2(self, *args, **kwargs):
        """
        Summarize the results, with NaN for the dropped columns and a note

        See the ``summary2`` method of the results class for the arguments.
        """
        raw = self._results
        smry = raw.summary2(*args, **kwargs)
        table = smry.tables[1]
        if len(table) == len(raw.aliased):
            table.iloc[np.flatnonzero(raw.aliased), 0] = np.nan
        smry.add_text(_note(raw))
        return smry

    def get_influence(self, *args, **kwargs):
        """
        Influence and outlier measures of the model fit to the kept columns

        The measures have a column for each kept column, for example ``dfbeta``.
        See the ``get_influence`` method of the results class for the arguments.
        """
        return self._results.results_constrained.get_influence(*args, **kwargs)

    def get_robustcov_results(self, cov_type="HC1", use_t=None, **kwargs):
        """
        Not available, use the ``cov_type`` keyword of ``fit_collinear``
        """
        raise NotImplementedError(
            "get_robustcov_results is not available for the results of "
            "fit_collinear with dropped columns. Use the cov_type and cov_kwds "
            "keywords of fit_collinear."
        )

    def remove_data(self):
        """
        Remove the data arrays of the results and of the results of the model
        that is fit to the kept columns
        """
        raw = self._results
        raw.remove_data()
        results_constrained = getattr(raw, "results_constrained", None)
        if results_constrained is not None:
            results_constrained.remove_data()

    def __reduce__(self):
        return _rebuild_wrapper, (self._base_wrapper,), self.__getstate__()


_WRAPPERS = {}


def _wrapper_class(base):
    """
    Return the wrapper class of ``fit_collinear`` for a results wrapper class
    """
    cls = _WRAPPERS.get(base)
    if cls is None:
        cls = type(
            f"Collinear{base.__name__}",
            (_CollinearResultsWrapper, base),
            {"_base_wrapper": base, "__module__": __name__},
        )
        _WRAPPERS[base] = cls
    return cls


def _rebuild_wrapper(base):
    """Create an empty wrapper of the class that is made from base, for pickle"""
    cls = _wrapper_class(base)
    return cls.__new__(cls)
