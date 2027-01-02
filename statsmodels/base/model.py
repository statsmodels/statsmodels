from __future__ import annotations

from statsmodels.compat.numpy import np_matrix_rank
from statsmodels.compat.python import lzip

from collections import defaultdict
from functools import reduce
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from statsmodels.base.data import handle_data
from statsmodels.base.optimizer import Optimizer
import statsmodels.base.wrapper as wrap
from statsmodels.formula import handle_formula_data
from statsmodels.formula._manager import (
    FormulaManager,
    _deprecate_bool_eval_env,
    _match_constraint_labels,
)
from statsmodels.stats.contrast import (
    ContrastResults,
    WaldTestResults,
    _apply_future_shape,
    _get_formula_param_offset,
    _warn_future_shape,
    t_test_pairwise,
)
from statsmodels.tools._decorators import (
    _returns_python_scalars,
    cache_readonly,
    cached_data,
    cached_value,
)
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    float_like,
    is_int_like,
    match_by_labels,
)
from statsmodels.tools._validation.validation import _check_complex
from statsmodels.tools.data import _is_using_pandas
from statsmodels.tools.numdiff import _loglike_epsilon, approx_fprime
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import (
    HessianInversionWarning,
    ValueWarning,
    _stacklevel_outside_statsmodels,
)
from statsmodels.tools.tools import nan_dot, recipr

ERROR_INIT_KWARGS = False

_model_params_doc = """Parameters
    ----------
    endog : array_like
        A 1-d endogenous response variable. The dependent variable.
    exog : array_like, optional
        A nobs x k array where `nobs` is the number of observations and `k`
        is the number of regressors. An intercept is not included by default
        and should be added by the user. See
        :func:`statsmodels.tools.add_constant`. The rows of pandas `endog`
        and `exog` are matched by their index, see :ref:`labelled_inputs`.

        .. versionchanged:: 0.16.0

           pandas `endog` and `exog` whose index has the same labels in
           another order are matched by label, and a default index is paired
           by position with the index of the other, with a ``ValueWarning``
           if that index is a shifted one, such as 1, ..., n. Before, any
           difference between the indexes raised an exception."""

_missing_param_doc = """\
missing : str, optional
        Available options are 'none', 'drop', and 'raise'. If 'none', no nan
        checking is done. If 'drop', any observations with nans are dropped.
        If 'raise', an error is raised. Default is 'none'.

        .. deprecated:: 0.16.0

           None, which is read as 'none', is deprecated."""
_extra_param_doc = """
    hasconst : None or bool, optional
        Indicates whether the RHS includes a user-supplied constant. If True,
        a constant is not checked for and k_constant is set to 1 and all
        result statistics are calculated as if a constant is present. If
        False, a constant is not checked for and k_constant is set to 0.
    **kwargs
        Extra arguments that are used to set model properties when using the
        formula interface."""


def _constraint_names(results):
    # The names of the parameters that constraints refer to in t_test,
    # wald_test and cov_params
    if results.params.ndim == 2:
        return [f"y{i[0]}_{i[1]}" for i in results.model.data.cov_names]
    return results.model.data.cov_names


def _max_rank_cluster(results):
    """
    Largest rank of a one-way cluster robust covariance

    Parameters
    ----------
    results : LikelihoodModelResults
        The results instance.

    Returns
    -------
    int or None
        None if the covariance of `results` is not one-way cluster robust.

    Notes
    -----
    The covariance has one outer product for each cluster. The terms add to
    zero, so that one of them is redundant, except with "cluster-crv3".
    """
    cov_type = getattr(results, "cov_type", "nonrobust").lower()
    # "robust" of GEE is clustered by its groups
    if cov_type == "robust" and hasattr(results.model, "num_group"):
        return results.model.num_group - 1
    if not cov_type.startswith("cluster"):
        return None
    groups = getattr(results, "cov_kwds", {}).get("groups")
    if np.ndim(groups) != 1:
        return None
    return len(np.unique(groups)) - int(cov_type != "cluster-crv3")


def _pinv_truncated(a, rank):
    """
    Pseudo-inverse of `a` that uses its `rank` largest singular values
    """
    u, s, vt = np.linalg.svd(a)
    return (vt[:rank].T / s[:rank]) @ u[:, :rank].T


def _pinv_rank_restrictions(cov, scale, exog, max_rank):
    """
    Pseudo-inverse and rank of the covariance of linear restrictions

    Parameters
    ----------
    cov : ndarray
        The covariance matrix of the restrictions.
    scale : ndarray
        The units of the restrictions, such as their standard deviations. A
        restriction with a unit of zero is not scaled.
    exog : ndarray or None
        The exog of the model.
    max_rank : int or None
        A known upper bound of the rank of `cov`, or None.

    Returns
    -------
    ndarray
        The pseudo-inverse of `cov`.
    int
        The rank of `cov`.

    Notes
    -----
    A restriction is not dropped because its variance is in much smaller units
    than another: rank and pseudo-inverse are those of `cov` divided by the
    outer product of `scale` if that matrix clearly has full rank, or clearly
    a larger rank than `cov`. They are those of `cov` itself otherwise, and if
    the rank is larger but the columns of `exog` are collinear, since rounding
    error in the covariance of the parameters can then look like a restriction.

    If `max_rank` is smaller than the number of restrictions, `cov` is
    singular, and rounding error can exceed the cutoffs of ``matrix_rank`` and
    ``pinv``. Neither rank is then larger than `max_rank`, and the
    pseudo-inverse uses that many of the largest singular values.
    """
    # Smaller singular values can be rounding error, which reaches 1e-12 of
    # the largest one in a cluster covariance with few clusters
    rtol = 1e-11
    scale = np.where(scale > 0, scale, 1.0)
    scale = np.outer(scale, scale)
    singular_values = np.linalg.svd(cov / scale, compute_uv=False)
    rank = np.sum(singular_values > rtol * singular_values.max(initial=0))
    rank_unscaled = np.linalg.matrix_rank(cov)
    bounded = max_rank is not None and max_rank < len(cov)
    if bounded:
        rank = min(rank, max_rank)
        rank_unscaled = min(rank_unscaled, max_rank)
    use_scaled = rank == len(cov) or rank > rank_unscaled
    if rank > rank_unscaled and exog is not None:
        norm = np.linalg.norm(exog, axis=0)
        norm = np.where(norm > 0, norm, 1.0)
        use_scaled = np_matrix_rank(exog / norm) == exog.shape[1]
    if bounded:
        if use_scaled:
            return _pinv_truncated(cov / scale, rank) / scale, rank
        return _pinv_truncated(cov, rank_unscaled), rank_unscaled
    if use_scaled:
        return np.linalg.pinv(cov / scale, rcond=rtol) / scale, rank
    return np.linalg.pinv(cov), rank_unscaled


def _conf_int_alpha(alpha, se):
    """
    Validate the significance level of a confidence interval

    Parameters
    ----------
    alpha : float
        The significance level. 0, 1 and an array with one level for each
        value of `se` are deprecated.
    se : array_like
        The standard errors of the values that get an interval.

    Returns
    -------
    float or ndarray
        The significance level.
    """
    if (
        isinstance(alpha, np.ndarray)
        and alpha.size > 1
        and alpha.shape == np.shape(se)
        and alpha.dtype.kind == "f"
        and np.all((alpha > 0) & (alpha < 1))
    ):
        warnings.warn(
            "An array alpha is deprecated and will raise a TypeError in "
            "statsmodels 0.18. Each interval uses its own level. Pass a float "
            "and compute the interval once for each level.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return alpha
    alpha = float_like(alpha, "alpha")
    if 0 < alpha < 1:
        return alpha
    # The limit intervals need positive, finite standard errors, 0 * inf is nan
    if alpha in (0, 1) and np.all(np.isfinite(se) & (np.asarray(se) > 0)):
        warnings.warn(
            "alpha equal to 0 or 1 is deprecated and will raise a ValueError in "
            "statsmodels 0.18. The limit interval is returned. Use a value in "
            "(0, 1).",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return alpha
    raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")


def _exog_is_one_column(model):
    # Whether the exog of model has one column, so that 1-d exog in predict
    # holds one value per observation. remove_data deletes exog and keeps
    # _k_exog_cols. exog is read while the model has it: models pickled by
    # an earlier version have no _k_exog_cols, and NonlinearLS, which does
    # not call Model.__init__, keeps a 1-d exog.
    if model.exog is None:
        # models pickled by statsmodels 0.15 have no _k_exog_cols: 1-d exog
        # is then one observation
        return getattr(model, "_k_exog_cols", None) == 1
    return model.exog.ndim == 1 or model.exog.shape[1] == 1


def _exog_row_labels(exog, one_row):
    """
    The labels of the rows of the exog given to ``predict`` or ``get_prediction``

    Parameters
    ----------
    exog : array_like
        The exog given to ``get_prediction``, after the formula transform.
    one_row : bool
        True if a 1-d `exog` is one row, the values of the explanatory
        variables of one observation, and not one column.

    Returns
    -------
    Index, list or None
        The index of a DataFrame or of a Series that is a column. A Series
        that is one row, whose index holds the names of the explanatory
        variables, is labelled by its name, or by position (None) if it has
        no name. None for other inputs.
    """
    if isinstance(exog, pd.Series) and one_row:
        return None if exog.name is None else [exog.name]
    row_labels = getattr(exog, "index", None)
    if callable(row_labels):
        # list.index
        row_labels = None
    return row_labels


def _match_params(model, values, func, name="start_params"):
    """
    Match the index of a Series of parameter values to the parameter names

    With the option ``future.match_labels`` off, the values are returned
    unchanged, with a ``LabelMatchingWarning`` where matching would change
    them. Values that are not a Series, and models without parameter names,
    are returned unchanged.
    """
    if not isinstance(values, pd.Series):
        return values
    names = getattr(getattr(model, "data", None), "param_names", None)
    if names is None:
        return values
    return match_by_labels(
        values,
        names=[name],
        func=func,
        reference=pd.Index(list(names)),
        reference_name="the parameter names",
        stacklevel=None,
    ).arrays[0]


def _select_predict_exog(model, exog, func):
    """
    Select the columns of exog for a model created by ``fit_collinear``

    The model has no formula and fewer columns than the design that it was
    created from. Labelled columns are always selected by name: the data of
    the formula or the full design can have as many columns as the model, and
    using them by position would give wrong predictions.
    """
    names = model._exog_labels
    # 1-d exog is one row, unless the model has one column
    is_row = np.ndim(exog) == 1 and not _exog_is_one_column(model)
    if names is not None and (
        isinstance(exog, pd.DataFrame) or (is_row and isinstance(exog, pd.Series))
    ):
        labels = exog.index if is_row else exog.columns
        missing = [name for name in names if name not in labels]
        if missing:
            raise ValueError(
                f"{func}: exog does not have the columns {missing}. The model "
                "created by fit_collinear has no formula, so exog must have "
                f"the columns of its design matrix, {names}."
            )
        exog = exog[names]
    if (is_row or np.ndim(exog) == 2) and np.shape(exog)[-1] != model._k_exog_cols:
        raise ValueError(
            f"{func}: exog has {np.shape(exog)[-1]} columns, but the model "
            f"created by fit_collinear has {model._k_exog_cols}. It does not "
            f"have the dropped columns {model.dropped_names}."
        )
    return exog


def _match_predict_exog(model, exog, func):
    """
    Match the columns of a pandas exog for prediction to those of the model

    The reference is the columns of the pandas exog of the model. A model
    whose exog was an array has no labels, and its exog for prediction is
    used by position. A Series is one row whose index is matched, unless the
    model has one column of exog, where it holds the rows.
    """
    if exog is not None and hasattr(model, "dropped_names"):
        exog = _select_predict_exog(model, exog, func)
    if not isinstance(exog, (pd.Series, pd.DataFrame)):
        return exog
    if hasattr(model, "exog_orig"):
        # OrdinalGEE and NominalGEE expand the exog that they are given
        orig_exog = model.exog_orig
    else:
        orig_exog = getattr(getattr(model, "data", None), "orig_exog", None)
    if not isinstance(orig_exog, pd.DataFrame):
        return exog
    if isinstance(exog, pd.Series) and _exog_is_one_column(model):
        return exog
    return match_by_labels(
        exog,
        names=["exog"],
        func=func,
        reference=orig_exog.columns,
        reference_name="the columns of exog of the model",
        axis=1 if isinstance(exog, pd.DataFrame) else 0,
        stacklevel=None,
    ).arrays[0]


def _predict_row_labels(model, exog):
    """
    The row labels of the exog of a prediction

    The index of a DataFrame exog, or of a Series exog of a model with one
    column, or the row labels of the model if exog is None. None for arrays
    and for a Series that is one row of exog. Labels given with
    ``row_labels`` only relabel the output and are not used.
    """
    if exog is None:
        labels = getattr(model.data, "row_labels", None)
    elif isinstance(exog, pd.DataFrame) or (
        isinstance(exog, pd.Series) and _exog_is_one_column(model)
    ):
        labels = exog.index
    else:
        labels = None
    return labels if isinstance(labels, pd.Index) else None


def _match_predict_rows(kwargs, row_labels, func):
    """
    Match the index of pandas offset and exposure to the rows of a prediction

    `row_labels` is the index of the exog of the prediction, or of the model
    if exog is not given, see ``_predict_row_labels``; None, as for array
    exog, pairs them by position. The values in `kwargs` are replaced, by
    arrays if they are matched.
    """
    if row_labels is None or not isinstance(row_labels, pd.Index):
        return kwargs
    keys = [
        key
        for key in ("offset", "exposure")
        if isinstance(kwargs.get(key), (pd.Series, pd.DataFrame))
    ]
    if not keys:
        return kwargs
    kwargs = dict(kwargs)
    for key in keys:
        kwargs[key] = match_by_labels(
            kwargs[key],
            names=[key],
            func=func,
            reference=row_labels,
            reference_name="the rows of exog",
            stacklevel=None,
        ).arrays[0]
    return kwargs


class Model:
    __doc__ = f"""
    A (predictive) statistical model. Intended to be subclassed, not used
    directly

    {_model_params_doc}
    {_missing_param_doc + _extra_param_doc}

    Attributes
    ----------
    exog_names
    endog_names

    Notes
    -----
    `endog` and `exog` are references to any data provided.  So if the data is
    already stored in numpy arrays and it is changed then `endog` and `exog`
    will change as well.
    """

    # The names of the inputs other than endog and exog that have one row for
    # each observation, whose labels from_formula matches to the rows of the
    # data
    _row_inputs = ()

    # Maximum number of endogenous variables when using a formula
    # Default is 1, which is more common. Override in models when needed
    # Set to None to skip check
    _formula_max_endog = 1
    # kwargs that are generically allowed, maybe not supported in all models
    _kwargs_allowed = [
        "missing",
        "missing_idx",
        "formula",
        "model_spec",
        "hasconst",
    ]
    # Complex endog and exog give a FutureWarning; models whose computations
    # support complex data set this to True
    _allow_complex_data = False

    def __init__(self, endog, exog=None, **kwargs):
        missing = kwargs.pop("missing", "none")
        hasconst = kwargs.pop("hasconst", None)
        # RollingWLS calls Model.__init__ without subclassing Model
        if not getattr(self, "_allow_complex_data", False):
            endog = _check_complex(endog, "endog")
            exog = _check_complex(exog, "exog")
        self.data = self._handle_data(endog, exog, missing, hasconst, **kwargs)
        self.k_constant = self.data.k_constant
        self.exog = self.data.exog
        self.endog = self.data.endog
        # predict reads the number of exog columns to tell whether 1-d exog
        # is one observation or one column; remove_data keeps it
        self._k_exog_cols = 0 if self.exog is None else self.exog.shape[1]
        self._data_attr = []
        self._data_attr.extend(["exog", "endog", "data.exog", "data.endog"])
        if "formula" not in kwargs:  # will not be able to unpickle without these
            self._data_attr.extend(["data.orig_endog", "data.orig_exog"])
        # store keys for extras if we need to recreate model instance
        # we do not need 'missing', maybe we need 'hasconst'
        self._init_keys = list(kwargs.keys())
        if hasconst is not None:
            self._init_keys.append("hasconst")

    def _get_init_kwds(self):
        """Return dictionary with extra keys used in model.__init__"""
        kwds = {key: getattr(self, key, None) for key in self._init_keys}

        return kwds

    def _check_kwargs(self, kwargs, keys_extra=None, error=ERROR_INIT_KWARGS):

        kwargs_allowed = [
            "missing",
            "missing_idx",
            "formula",
            "model_spec",
            "hasconst",
        ]
        if keys_extra:
            kwargs_allowed.extend(keys_extra)

        kwargs_invalid = [i for i in kwargs if i not in kwargs_allowed]
        if kwargs_invalid:
            msg = "unknown kwargs " + repr(kwargs_invalid)
            if error is False:
                warnings.warn(
                    msg, ValueWarning, stacklevel=_stacklevel_outside_statsmodels()
                )
            else:
                raise ValueError(msg)

    def _handle_data(self, endog, exog, missing, hasconst, **kwargs):
        data = handle_data(endog, exog, missing, hasconst, **kwargs)
        index = getattr(endog, "index", None)
        nobs = getattr(data.endog, "shape", (None,))[0]
        if isinstance(index, pd.Index) and len(index) != nobs:
            # the labels of the rows before the rows with missing values were
            # dropped, which groups for the covariance can refer to
            data._row_labels_all = index
        # kwargs arrays could have changed, easier to just attach here
        for key in kwargs:
            if key in ["model_spec", "formula"]:  # leave attached to data
                continue
            # pop so we do not start keeping all these twice or references
            try:
                setattr(self, key, data.__dict__.pop(key))
            except KeyError:  # panel already pops keys in data handling
                pass
        return data

    @classmethod
    def _formula_categorical_endog(cls, endog, kwargs):
        """
        Convert a categorical response from a formula to the model's endog

        Called by ``from_formula`` for models that accept two response columns
        when the response is categorical. The default keeps the indicator
        columns of the formula engine.

        Parameters
        ----------
        endog : DataFrame
            The indicator columns, one for each level of the response.
        kwargs : dict
            The keyword arguments that are passed to the model.

        Returns
        -------
        DataFrame or Series
            The response to use in the model.
        """
        return endog

    @classmethod
    def from_formula(cls, formula, data, subset=None, drop_cols=None, *args, **kwargs):
        """
        Create a Model from a formula and dataframe

        Parameters
        ----------
        formula : str or generic Formula object
            The formula specifying the model.
        data : array_like
            The data for the model. See Notes.
        subset : array_like, optional
            An array-like object of booleans, integers, or index values that
            indicate the subset of df to use in the model. Assumes df is a
            `pandas.DataFrame`.
        drop_cols : array_like, optional
            Columns to drop from the design matrix.  Cannot be used to
            drop terms involving categoricals.
        *args
            Additional positional argument that are passed to the model.
        **kwargs
            These are passed to the model with one exception: ``eval_env``,
            the namespace in which variables of the formula that are not in
            ``data`` are looked up. None (the default) or 1 is the namespace
            that calls ``from_formula``, and an integer k is the namespace k
            stack frames above ``from_formula``. -1 is an empty namespace,
            and a dict maps names to values.

            .. versionchanged:: 0.16.0

               ``eval_env`` means the same in every model. Before, an
               integer referred to one stack frame lower in models whose
               ``from_formula`` calls their parent's (for example GEE, PHReg
               and MixedLM, where 2 was the calling namespace) and one frame
               higher in ``RollingOLS`` (where 0 was). A 0-d integer array
               is the integer it holds.

            .. deprecated:: 0.16.0

               A bool ``eval_env`` gives a FutureWarning and is used as 1 or
               0. It will raise a TypeError in statsmodels 0.18.

        Returns
        -------
        model
            The model instance.

        Notes
        -----
        data must define __getitem__ with the keys in the formula terms
        args and kwargs are passed on to the model instantiation. E.g.,
        a numpy structured or rec array, a dictionary, or a pandas DataFrame.
        """
        # TODO: provide a docs template for args/kwargs from child models
        # TODO: subset could use syntax. issue #469.
        mgr = FormulaManager()
        # converted here too, since data is stored as data.frame below
        data = _check_complex(data, "data")
        if subset is not None:
            data = data.loc[subset]
        eval_env = _deprecate_bool_eval_env(kwargs.pop("eval_env", None))
        if eval_env is None:
            eval_env = 2
        elif eval_env == -1:
            eval_env = mgr.get_empty_eval_env()
        elif is_int_like(eval_env, strict=True):
            eval_env = int(eval_env) + 1  # we're going down the stack again
        missing = kwargs.get("missing", "drop")
        if missing == "none":  # with patsy it's drop or raise. let's raise.
            missing = "raise"

        tmp = handle_formula_data(data, None, formula, depth=eval_env, missing=missing)
        (endog, exog), missing_idx, model_spec = tmp
        max_endog = cls._formula_max_endog
        if max_endog is not None and endog.ndim > 1 and endog.shape[1] > max_endog:
            raise ValueError(
                "endog has evaluated to an array with multiple "
                f"columns that has shape {endog.shape}. This occurs when "
                "the variable converted to endog is non-numeric"
                " (e.g., bool or str)."
            )
        if max_endog == 2 and endog.ndim == 2 and mgr.is_categorical(endog):
            # A categorical response is expanded to one indicator column per
            # level, which would be read as (successes, failures).
            endog = cls._formula_categorical_endog(endog, kwargs)
        if drop_cols is not None and len(drop_cols) > 0:
            cols = [x for x in exog.columns if x not in drop_cols]
            if len(cols) < len(exog.columns):
                exog = exog[cols]
                spec_cols = list(mgr.get_term_names(model_spec))
                for col in drop_cols:
                    try:
                        if mgr.engine == "formulaic" and col == "Intercept":
                            col = "1"
                        spec_cols.remove(col)
                    except ValueError:
                        pass  # OK if not present
                model_spec = model_spec.subset(spec_cols)

        kwargs.update(
            {
                "missing_idx": missing_idx,
                "missing": missing,
                "formula": formula,  # attach formula for unpckling
                "model_spec": model_spec,
            }
        )
        row_inputs = [name for name in cls._row_inputs if name in kwargs]
        if row_inputs:
            # The inputs with a row for each observation are matched to the
            # rows of the data, before rows with missing values are dropped
            from statsmodels.base.data import _match_extra_rows

            kwargs.update(
                _match_extra_rows(
                    f"{cls.__name__}.from_formula",
                    data,
                    {name: kwargs[name] for name in row_inputs},
                    square=("sigma",),
                )
            )
        mod = cls(endog, exog, *args, **kwargs)
        mod.formula = formula
        # since we got a dataframe, attach the original
        mod.data.frame = data
        return mod

    @property
    def endog_names(self):
        """Names of endogenous variables"""
        return self.data.ynames

    @property
    def exog_names(self) -> list[str] | None:
        """Names of exogenous variables"""
        return self.data.xnames

    def fit(self):
        """Fit a model to data"""
        raise NotImplementedError

    def predict(self, params, exog=None, *args, **kwargs):
        """
        After a model has been fit, predict returns the fitted values

        This is a placeholder intended to be overwritten by individual models.

        Parameters
        ----------
        params : array_like
            The model parameters.
        exog : array_like, optional
            The values for which you want to predict.
        *args
            Additional positional arguments to pass to the model.
        **kwargs
            Additional keyword arguments to pass to the model.
        """
        raise NotImplementedError


class LikelihoodModel(Model):
    """Likelihood model is a subclass of Model"""

    def __init__(self, endog, exog=None, **kwargs):
        super().__init__(endog, exog, **kwargs)
        self.initialize()

    def initialize(self):
        """
        Initialize (possibly re-initialize) a Model instance

        For example, if the design matrix of a linear model changes then
        initialize can be used to recompute values using the modified design
        matrix.
        """

    # TODO: if the intent is to re-initialize the model with new data then this
    # method needs to take inputs...

    def loglike(self, params):
        """
        Log-likelihood of model

        Parameters
        ----------
        params : ndarray
            The model parameters used to compute the log-likelihood.

        Returns
        -------
        float
            The log-likelihood value evaluated at `params`.

        Notes
        -----
        Must be overridden by subclasses.
        """
        raise NotImplementedError

    def score(self, params):
        """
        Score vector of model

        The gradient of logL with respect to each parameter.

        Parameters
        ----------
        params : ndarray
            The parameters to use when evaluating the score.

        Returns
        -------
        ndarray
            The score vector evaluated at the parameters.
        """
        raise NotImplementedError

    def information(self, params):
        """
        Fisher information matrix of model

        Returns -1 * Hessian of the log-likelihood evaluated at params.

        Parameters
        ----------
        params : ndarray
            The model parameters.

        Returns
        -------
        ndarray
            The information matrix evaluated at the parameters.
        """
        raise NotImplementedError

    def hessian(self, params):
        """
        The Hessian matrix of the model

        Parameters
        ----------
        params : ndarray
            The parameters to use when evaluating the Hessian.

        Returns
        -------
        ndarray
            The hessian evaluated at the parameters.
        """
        raise NotImplementedError

    def fit(
        self,
        start_params=None,
        method="newton",
        maxiter=100,
        full_output=True,
        disp=True,
        fargs=(),
        callback=None,
        retall=False,
        skip_hessian=False,
        **kwargs,
    ):
        """
        Fit method for likelihood based models

        Parameters
        ----------
        start_params : array_like, optional
            Initial guess of the solution for the loglikelihood maximization.
            The default is an array of zeros. The index of a Series is
            matched to the parameter names, see :ref:`labelled_inputs`.
        method : str, optional
            The `method` determines which solver from `scipy.optimize`
            is used, and it can be chosen from among the following strings:

            - 'newton' for Newton-Raphson, 'nm' for Nelder-Mead
            - 'bfgs' for Broyden-Fletcher-Goldfarb-Shanno (BFGS)
            - 'lbfgs' for limited-memory BFGS with optional box constraints
            - 'powell' for modified Powell's method
            - 'cg' for conjugate gradient
            - 'ncg' for Newton-conjugate gradient
            - 'basinhopping' for global basin-hopping solver
            - 'minimize' for generic wrapper of scipy minimize (BFGS by default)

            The explicit arguments in `fit` are passed to the solver,
            with the exception of the basin-hopping solver. Each
            solver has several optional arguments that are not the same across
            solvers. See the notes section below (or scipy.optimize) for the
            available arguments and for the list of explicit arguments that the
            basin-hopping solver supports.
        maxiter : int, optional
            The maximum number of iterations to perform.
        full_output : bool, optional
            Set to True to have all available output in the Results object's
            mle_retvals attribute. The output is dependent on the solver.
            See LikelihoodModelResults notes section for more information.
        disp : bool, optional
            Set to True to print convergence messages.
        fargs : tuple, optional
            Extra arguments passed to the likelihood function, i.e.,
            loglike(x,*args), and to its score and Hessian, also to the
            Hessian computed after the optimization. The results do not keep
            `fargs`, so ``llf`` and the robust covariances chosen with
            ``cov_type`` evaluate the model without them.

            .. versionchanged:: 0.16.0

               The Hessian computed after the optimization is evaluated with
               `fargs`. Before, it was evaluated without them, so that the
               covariance of the parameters was wrong when the Hessian
               depends on them, or the fit raised when they are required.
        callback : callable callback(xk), optional
            Called after each iteration, as callback(xk), where xk is the
            current parameter vector.
        retall : bool, optional
            Set to True to return list of solutions at each iteration.
            Available in Results object's mle_retvals attribute.
        skip_hessian : bool, optional
            If False (default), then the negative inverse hessian is calculated
            after the optimization. If True, then the hessian will not be
            calculated. However, it will be available in methods that use the
            hessian in the optimization (currently only with `"newton"`).
        **kwargs
            All kwargs are passed to the chosen solver with one exception. The
            following keyword controls what happens after the fit::

                warn_convergence : bool, optional
                    If True, checks the model for the converged flag. If the
                    converged flag is False, a ConvergenceWarning is issued.

            .. versionchanged:: 0.16.0

               A keyword argument that the solver does not use raises a
               ``TypeError``. It issued a ``FutureWarning`` before.

        Returns
        -------
        LikelihoodModelResults
            The fitted model results.

        Notes
        -----
        The 'basinhopping' solver ignores `maxiter`, `retall`, `full_output`
        explicit arguments.

        Optional arguments for solvers (see returned Results.mle_settings)::

            'newton'
                tol : float
                    Relative error in params acceptable for convergence.
                step_halving : {True, False, "finite"}
                    What is done with a Newton step that gives a log-likelihood
                    that is not finite or lower than the current one. True,
                    the default, halves such a step up to 30 times, "finite"
                    halves only a step with a log-likelihood that is not
                    finite, and False takes the full step. If no step is
                    found, the iteration stops at the last parameters, the
                    `warnflag` of the results is 2, `converged` is False and
                    a ConvergenceWarning is issued.
            'nm' -- Nelder Mead
                xtol : float
                    Relative error in params acceptable for convergence
                ftol : float
                    Relative error in loglike(params) acceptable for
                    convergence
                maxfun : int
                    Maximum number of function evaluations to make.
            'bfgs'
                gtol : float
                    Stop when norm of gradient is less than gtol.
                norm : float
                    Order of norm (np.inf is max, -np.inf is min)
                epsilon
                    If fprime is approximated, use this value for the step
                    size. Only relevant if LikelihoodModel.score is None.
            'lbfgs'
                m : int
                    This many terms are used for the Hessian approximation.
                factr : float
                    A stop condition that is a variant of relative error.
                pgtol : float
                    A stop condition that uses the projected gradient.
                epsilon
                    If fprime is approximated, use this value for the step
                    size. Only relevant if LikelihoodModel.score is None.
                maxfun : int
                    Maximum number of function evaluations to make.
                bounds : sequence
                    (min, max) pairs for each element in x,
                    defining the bounds on that parameter.
                    Use None for one of min or max when there is no bound
                    in that direction.
            'cg'
                gtol : float
                    Stop when norm of gradient is less than gtol.
                norm : float
                    Order of norm (np.inf is max, -np.inf is min)
                epsilon : float
                    If fprime is approximated, use this value for the step
                    size. Can be scalar or vector.  Only relevant if
                    Likelihoodmodel.score is None.
            'ncg'
                fhess_p : callable f'(x,*args)
                    Function which computes the Hessian of f times an arbitrary
                    vector, p.  Should only be supplied if
                    LikelihoodModel.hessian is None.
                avextol : float
                    Stop when the average relative error in the minimizer
                    falls below this amount.
                epsilon : float or ndarray
                    If fhess is approximated, use this value for the step size.
                    Only relevant if Likelihoodmodel.hessian is None.
            'powell'
                xtol : float
                    Line-search error tolerance
                ftol : float
                    Relative error in loglike(params) for acceptable for
                    convergence.
                maxfun : int
                    Maximum number of function evaluations to make.
                start_direc : ndarray
                    Initial direction set.
            'basinhopping'
                niter : int
                    The number of basin hopping iterations.
                niter_success : int
                    Stop the run if the global minimum candidate remains the
                    same for this number of iterations.
                T : float
                    The "temperature" parameter for the accept or reject
                    criterion. Higher "temperatures" mean that larger jumps
                    in function value will be accepted. For best results
                    `T` should be comparable to the separation (in function
                    value) between local minima.
                stepsize : float
                    Initial step size for use in the random displacement.
                interval : int
                    The interval for how often to update the `stepsize`.
                rng : int, numpy.random.Generator or numpy.random.RandomState
                    The random number generator of the random displacements,
                    or an integer that seeds a ``Generator``. If neither `rng`
                    nor `seed` is given, the global ``RandomState`` of NumPy
                    is used. `rng` was ignored before 0.16.0.
                seed : int, numpy.random.Generator or numpy.random.RandomState
                    The same as `rng`, except that an integer seeds a
                    ``RandomState``. Only one of `rng` and `seed` can be given.

                    .. deprecated:: 0.16.0

                       ``seed=np.random`` is deprecated and will raise in 0.18.

                minimizer : dict
                    Extra keyword arguments to be passed to the minimizer
                    `scipy.optimize.minimize()`, for example 'method' - the
                    minimization method (e.g., 'L-BFGS-B'), or 'tol' - the
                    tolerance for termination. Other arguments are mapped from
                    explicit argument of `fit`:
                      - `args` <- `fargs`
                      - `jac` <- `score`
                      - `hess` <- `hess`
            'minimize'
                min_method : str, optional
                    Name of minimization method to use.
                    Any method specific arguments can be passed directly.
                    For a list of methods and their arguments, see
                    documentation of `scipy.optimize.minimize`.
                    If no method is specified, then BFGS is used.

        .. versionchanged:: 0.16.0

           Added the option ``step_halving`` of ``method="newton"``. Before,
           a Newton step that gave a log-likelihood that is not finite
           continued with nan parameters and `converged` was True.
        """
        if not full_output:
            warnings.warn(
                "full_output=False is deprecated and has no effect; fit always "
                "computes the full optimizer output, which is required to know "
                "whether the optimizer converged. This argument will be removed "
                "in a future version.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            full_output = True

        Hinv = None  # JP error if full_output=0, Hinv not defined

        start_params = _match_params(self, start_params, f"{type(self).__name__}.fit")
        if start_params is None:
            if hasattr(self, "start_params"):
                start_params = self.start_params
            elif self.exog is not None:
                # fails for shape (K,)?
                start_params = [0.0] * self.exog.shape[1]
            else:
                raise ValueError(
                    "If exog is None, then start_params should be specified"
                )

        # TODO: separate args from nonarg taking score and hessian, ie.,
        # user-supplied and numerically evaluated estimate frprime does not take
        # args in most (any?) of the optimize function

        nobs = self.endog.shape[0]

        def f(params, *args):
            return -self.loglike(params, *args) / nobs

        def score(params, *args):
            return -self.score(params, *args) / nobs

        def hess(params, *args):
            return -self.hessian(params, *args) / nobs

        warn_convergence = kwargs.pop("warn_convergence", True)
        # Improves the estimate of the optimizer, see DiscreteModel.fit
        polish_func = kwargs.pop("_polish_func", None)

        # Remove covariance args before calling fit to allow strict checking
        if "cov_type" in kwargs:
            kwds = {
                "cov_type": kwargs.pop("cov_type"),
                "cov_kwds": kwargs.pop("cov_kwds", {}),
            }
        else:
            kwds = {}
        if "use_t" in kwargs:
            kwds["use_t"] = kwargs["use_t"]
            del kwargs["use_t"]

        optimizer = Optimizer()
        xopt, retvals, optim_settings = optimizer._fit(
            f,
            score,
            start_params,
            fargs,
            kwargs,
            hessian=hess,
            method=method,
            disp=disp,
            maxiter=maxiter,
            callback=callback,
            retall=retall,
            full_output=full_output,
        )
        if polish_func is not None:
            xopt = polish_func(xopt, retvals, fargs, start_params)
        # Restore cov_type, cov_kwds and use_t
        optim_settings.update(kwds)
        # NOTE: this is for fit_regularized and should be generalized
        cov_params_func = kwargs.setdefault("cov_params_func", None)
        if cov_params_func:
            Hinv = cov_params_func(self, xopt, retvals)
        elif method == "newton" and full_output:
            try:
                Hinv = np.linalg.inv(retvals["Hessian"]) / nobs
            except np.linalg.LinAlgError:
                # a singular Hessian only matters if the inverse is wanted
                if not skip_hessian:
                    raise
        elif not skip_hessian:
            H = -1 * self.hessian(xopt, *fargs)
            invertible = False
            if np.all(np.isfinite(H)):
                # Decompose H scaled to a unit diagonal. The small eigenvalues
                # of H are not accurate if the units of the regressors differ
                # by orders of magnitude. The signs of the eigenvalues do not
                # change.
                d = np.sqrt(np.abs(np.diag(H)))
                d[d == 0] = 1
                eigvals, eigvecs = np.linalg.eigh(H / np.outer(d, d))
                if np.min(eigvals) > 0:
                    invertible = True

            if invertible:
                Hinv = eigvecs.dot(np.diag(1.0 / eigvals)).dot(eigvecs.T)
                Hinv /= np.outer(d, d)
                Hinv = np.asfortranarray((Hinv + Hinv.T) / 2.0)
            else:
                warnings.warn(
                    "Inverting hessian failed, no bse or cov_params available",
                    HessianInversionWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                Hinv = None

        # TODO: add Hessian approximation and change the above if needed
        mlefit = LikelihoodModelResults(self, xopt, Hinv, scale=1.0, **kwds)

        # TODO: hardcode scale?
        mlefit.mle_retvals = retvals
        if isinstance(retvals, dict):
            if warn_convergence and not retvals["converged"]:
                from statsmodels.tools.sm_exceptions import ConvergenceWarning

                warnings.warn(
                    "Maximum Likelihood optimization failed to "
                    "converge. Check mle_retvals",
                    ConvergenceWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )

        mlefit.mle_settings = optim_settings
        return mlefit

    def _fit_zeros(
        self,
        keep_index=None,
        start_params=None,
        return_auxiliary=False,
        k_params=None,
        init_kwds=None,
        **fit_kwds,
    ):
        """
        Experimental, fit the model subject to zero constraints

        Intended for internal use cases until we know what we need.
        API will need to change to handle models with two exog.
        This is not yet supported by all model subclasses.

        This is essentially a simplified version of `fit_constrained`, and
        does not need to use `offset`.

        The estimation creates a new model with transformed design matrix,
        exog, and converts the results back to the original parameterization.

        Some subclasses could use a more efficient calculation than using a
        new model.

        Parameters
        ----------
        keep_index : array_like (int or bool) or slice, optional
            variables that should be dropped.
        start_params : array_like, optional
            starting values for the optimization. `start_params` needs to be
            given in the original parameter space and are internally
            transformed.
        return_auxiliary : bool, optional
            If True, then return the auxiliary results. Currently not used.
        k_params : int or None, optional
            If None, then we try to infer from start_params or model.
        init_kwds : dict, optional
            Keyword arguments of the auxiliary model that replace those of
            the model, for example a penalty restricted to the kept
            parameters.
        **fit_kwds : keyword arguments
            fit_kwds are used in the optimization of the transformed model.

        Returns
        -------
        results : Results instance
        """
        # we need to append index of extra params to keep_index as in
        # NegativeBinomial
        if hasattr(self, "k_extra") and self.k_extra > 0:
            # we cannot change the original, TODO: should we add keep_index_params?
            keep_index = np.array(keep_index, copy=True)
            k = self.exog.shape[1]
            extra_index = np.arange(k, k + self.k_extra)
            keep_index_p = np.concatenate((keep_index, extra_index))
        else:
            keep_index_p = keep_index

        # not all models support start_params, drop if None, hide them in fit_kwds
        if start_params is not None:
            fit_kwds["start_params"] = start_params[keep_index_p]
            k_params = len(start_params)
            # ignore k_params in this case, or verify consisteny?

        # build auxiliary model and fit
        kwds_constr = self._get_init_kwds()
        if init_kwds is not None:
            kwds_constr.update(init_kwds)
        mod_constr = self.__class__(self.endog, self.exog[:, keep_index], **kwds_constr)
        res_constr = mod_constr.fit(**fit_kwds)
        # switch name, only need keep_index for params below
        keep_index = keep_index_p

        if k_params is None:
            k_params = self.exog.shape[1]
            k_params += getattr(self, "k_extra", 0)

        params_full = np.zeros(k_params)
        params_full[keep_index] = res_constr.params

        # create dummy results Instance, TODO: wire up properly
        # TODO: this could be moved into separate private method if needed
        # discrete L1 fit_regularized doens't reestimate AFAICS
        # RLM does not have method, disp nor warn_convergence keywords
        # OLS, WLS swallows extra kwds with **kwargs, but does not have method='nm'
        dummy_kwds = dict(
            maxiter=0,
            disp=0,
            method="nm",
            skip_hessian=True,
            warn_convergence=False,
            start_params=params_full,
        )
        try:
            # Note: addding full_output=False causes exceptions
            res = self.fit(**dummy_kwds)
            # we get a wrapper back
        except (TypeError, ValueError):
            if hasattr(self, "scaletype") and self.df_resid <= 0:
                # GLM: this fit cannot estimate a scale when the full model
                # has no residual degrees of freedom, so it uses a fixed
                # scale, which is replaced below. scaletype is reset as a fit
                # without a scale leaves it.
                res = self.fit(scale=1.0, **dummy_kwds)
                self.scaletype = None
            else:
                res = self.fit()

        # Warning: make sure we are not just changing the wrapper instead of
        # results #2400
        if hasattr(res_constr.model, "scale"):
            # Note: res.model is self
            # GLM problem, see #2399,
            # TODO: remove from model if not needed anymore
            res.model.scale = res._results.scale = res_constr.model.scale
        elif hasattr(self, "scaletype"):
            # GLM fits with an optimizer do not set model.scale
            res._results.scale = res_constr.scale

        if hasattr(res_constr, "mle_retvals"):
            res._results.mle_retvals = res_constr.mle_retvals
            # not available for not scipy optimization, e.g., glm irls
            # TODO: what retvals should be required?
            # res.mle_retvals['fcall'] = res_constr.mle_retvals.get('fcall', np.nan)
            # res.mle_retvals['iterations'] = res_constr.mle_retvals.get(
            #                                                 'iterations', np.nan)
            # res.mle_retvals['converged'] = res_constr.mle_retvals['converged']
        # overwrite all mle_settings
        if hasattr(res_constr, "mle_settings"):
            res._results.mle_settings = res_constr.mle_settings

        res._results.params = params_full
        if (
            not hasattr(res._results, "normalized_cov_params")
            or res._results.normalized_cov_params is None
        ):
            res._results.normalized_cov_params = np.zeros((k_params, k_params))
        else:
            res._results.normalized_cov_params[...] = 0

        # fancy indexing requires integer array
        keep_index = np.array(keep_index)
        res._results.normalized_cov_params[keep_index[:, None], keep_index] = (
            res_constr.normalized_cov_params
        )
        k_constr = res_constr.df_resid - res._results.df_resid
        if hasattr(res_constr, "cov_params_default"):
            res._results.cov_params_default = np.zeros((k_params, k_params))
            res._results.cov_params_default[keep_index[:, None], keep_index] = (
                res_constr.cov_params_default
            )
        if hasattr(res_constr, "cov_type"):
            res._results.cov_type = res_constr.cov_type
            res._results.cov_kwds = res_constr.cov_kwds

        res._results.keep_index = keep_index
        res._results.df_resid = res_constr.df_resid
        res._results.df_model = res_constr.df_model

        res._results.k_constr = k_constr
        res._results.results_constrained = res_constr

        # special temporary workaround for RLM
        # need to be able to override robust covariances
        if hasattr(res.model, "M"):
            del res._results._cache["resid"]
            del res._results._cache["fittedvalues"]
            del res._results._cache["sresid"]
            cov = res._results._cache["bcov_scaled"]
            # inplace adjustment
            cov[...] = 0
            cov[keep_index[:, None], keep_index] = res_constr.bcov_scaled
            res._results.cov_params_default = cov

        return res

    # Models that can be created again without some of the columns of exog, from
    # their data and `_get_init_kwds`. The keywords must include all arguments
    # of the model, and exog must be its only design matrix.
    _fit_collinear_supported = False

    def _collinear_columns(self, tol):
        """
        Find the collinear columns of the design matrix

        Parameters
        ----------
        tol : float
            The tolerance of ``collinear_index``.

        Returns
        -------
        dropped : ndarray of int
            The positions of the columns that are collinear with preceding
            columns.
        kept : ndarray of int
            The positions of the other columns.
        """
        # lazy import, the stats package imports this module
        from statsmodels.stats.multicollinearity import collinear_index

        # The linear models use the whitened design, which can have more
        # collinear columns than exog, for example if weights are zero
        exog = getattr(self, "wexog", self.exog)
        # R of the QR decomposition has the same collinear columns as exog
        return collinear_index(np.linalg.qr(exog, mode="r"), tol=tol)

    def _drop_exog_columns(self, dropped, kept):
        """
        Create the model again without some of the columns of exog

        Parameters
        ----------
        dropped : ndarray of int
            The positions of the columns of exog to drop.
        kept : ndarray of int
            The positions of the other columns.

        Returns
        -------
        Model
            A new model of the same class, without a formula.
        """
        # the data without the rows with missing values, with their labels
        exog = self.data.orig_exog
        is_frame = isinstance(exog, pd.DataFrame)
        names = list(exog.columns if is_frame else self.exog_names)
        # 1-d exog is one column that is kept
        if np.ndim(exog) == 2:
            exog = exog.iloc[:, kept] if is_frame else np.asarray(exog)[:, kept]
        kwds = self._get_init_kwds()
        for key in ("formula", "model_spec"):
            kwds.pop(key, None)
        # not an attribute of the model, so not in the keywords
        kwds["hasconst"] = self.data._hasconst
        model = type(self)(self.data.orig_endog, exog, **kwds)

        # groups for the covariance can include the rows with missing values
        for key in ("missing_row_idx", "_row_labels_all"):
            if hasattr(self.data, key):
                setattr(model.data, key, getattr(self.data, key))
        # the keywords are arrays, keep the names that the summary shows
        for key in ("offset", "exposure", "freq_weights", "var_weights"):
            if hasattr(self, f"_{key}_name"):
                setattr(model, f"_{key}_name", getattr(self, f"_{key}_name"))
        model.dropped_names = [names[i] for i in dropped]
        # predict selects columns by name, also after remove_data
        model._exog_labels = [names[i] for i in kept] if is_frame else None
        if not is_frame:
            # the names of array columns are numbered, keep those of this model
            model.exog_names[: len(kept)] = [names[i] for i in kept]
        return model

    def fit_collinear(self, collinear_tol=1e-7, **fit_kwds):
        """
        Fit a new model without the columns that are collinear with others

        The columns of the design matrix are processed in order. A column that
        is a linear combination of the preceding columns that are kept, up to
        the tolerance `collinear_tol`, is dropped. The results are those of a
        new model that is created from the columns that are kept.

        .. versionadded:: 0.16.0

        Parameters
        ----------
        collinear_tol : float, optional
            A column is dropped if the norm of its residuals in the regression
            on the preceding columns is less than or equal to `collinear_tol`
            times the norm of the column. The linear regression models use the
            columns of the whitened design matrix.
        **fit_kwds
            Keyword arguments of the ``fit`` method of the new model, for
            example ``cov_type``. ``start_params`` needs one value for each
            parameter of the new model.

        Returns
        -------
        Results
            The results of the ``fit`` method of the new model, which is
            ``results.model``. ``results.model.dropped_names`` is a list with
            the names of the columns that were dropped.

        Raises
        ------
        NotImplementedError
            If the model does not support dropping columns. The linear
            regression models, GLM, GEE, RLM and the discrete models are
            supported, except for zero-inflated and hurdle models. Additive
            models (GAM), OrdinalGEE, NominalGEE, TheilGLS and all other models
            are not supported.

        See Also
        --------
        statsmodels.stats.multicollinearity.collinear_index
            Find the collinear columns without fitting a model.

        Notes
        -----
        Only the last column of each linear dependency is dropped, so which
        columns are dropped, and the parameters of the columns that are kept,
        depend on the order of the columns. The fitted values and the degrees
        of freedom do not.

        The new model does not know about the dropped columns. Its results have
        no parameters for them, unlike the results of ``lm`` in R, which have
        missing values. All methods, and all functions that use the results or
        the model, are those of a model that was created without the columns.

        The new model has no formula, also if this model was created with one
        and if no column was dropped. ``predict`` needs the columns of the
        design matrix of the new model. The columns of a DataFrame are selected
        by name, other columns are ignored. Functions that need the terms of a
        formula, for example ``anova_lm`` for a single model, are not
        available, and ``wald_test_terms`` tests each column.

        The tolerance is relative to the norm of the column, so that the result
        does not depend on the units of the columns. The norm includes the
        mean. A column that varies very little compared with its mean, for
        example times within a minute in seconds since 1970, is collinear with
        the constant. Subtract the mean of such a column, or use a smaller
        `collinear_tol`.

        Examples
        --------
        >>> import numpy as np
        >>> import statsmodels.api as sm
        >>> rng = np.random.default_rng(0)
        >>> x = rng.standard_normal((100, 2))
        >>> exog = sm.add_constant(np.column_stack((x, x[:, 0] + x[:, 1])))
        >>> y = exog[:, :3] @ [1.0, 0.5, -0.3] + rng.standard_normal(100)
        >>> res = sm.OLS(y, exog).fit_collinear()
        >>> res.model.dropped_names
        ['x3']
        >>> res.params.round(4)
        array([ 0.8367,  0.3917, -0.1253])
        """
        if not self._fit_collinear_supported:
            raise NotImplementedError(
                f"fit_collinear is not implemented for {type(self).__name__}."
            )
        collinear_tol = float_like(collinear_tol, "collinear_tol")
        if not collinear_tol >= 0:
            raise ValueError("collinear_tol must be non-negative.")
        dropped, kept = self._collinear_columns(collinear_tol)
        if kept.size == 0:
            raise ValueError(
                "All columns of exog are collinear, nothing is left to fit."
            )
        return self._drop_exog_columns(dropped, kept).fit(**fit_kwds)


# TODO: the below is unfinished
class GenericLikelihoodModel(LikelihoodModel):
    """
    Allows the fitting of any likelihood function via maximum likelihood

    A subclass needs to specify at least the log-likelihood
    If the log-likelihood is specified for each observation, then results that
    require the Jacobian will be available. (The other case is not tested yet.)

    Parameters
    ----------
    endog : array_like
        A 1-d endogenous response variable. The dependent variable.
    exog : array_like, optional
        A nobs x k array where `nobs` is the number of observations and `k`
        is the number of regressors. An intercept is not included by default
        and should be added by the user.
    loglike : callable, optional
        Log-likelihood function. If provided, it is used instead of the
        class's `loglike`/`loglikeobs` methods for this instance.
    score : callable, optional
        Score (gradient) function. If provided, it is used instead of the
        class's `score` method for this instance.
    hessian : callable, optional
        Hessian function. If provided, it is used instead of the class's
        `hessian` method for this instance.
    missing : str, optional
        Available options are 'none', 'drop', and 'raise'. If 'none', no nan
        checking is done. If 'drop', any observations with nans are dropped.
        If 'raise', an error is raised. Default is 'none'.
    extra_params_names : list of str, optional
        Names for additional parameters that are not part of exog, appended
        to `exog_names`.
    **kwds
        Extra arguments that are used to set model properties when using the
        formula interface.

    Notes
    -----
    Optimization methods that require only a likelihood function are 'nm' and
    'powell'

    Optimization methods that require a likelihood function and a
    score/gradient are 'bfgs', 'cg', and 'ncg'. A function to compute the
    Hessian is optional for 'ncg'.

    Optimization method that require a likelihood function, a score/gradient,
    and a Hessian is 'newton'

    If they are not overwritten by a subclass, then numerical gradient,
    Jacobian and Hessian of the log-likelihood are calculated by numerical
    forward differentiation. This might results in some cases in precision
    problems, and the Hessian might not be positive definite. Even if the
    Hessian is not positive definite the covariance matrix of the parameter
    estimates based on the outer product of the Jacobian might still be valid.

    If `exog` has values larger than 100 in absolute value, then the steps of
    the numerical derivatives are reduced for the parameters for which the
    default steps change the log-likelihood too much, for example for the
    coefficient of income in dollars. The parameters do not need to correspond
    to the columns of `exog`.

    .. versionchanged:: 0.16.0

       The standard errors of models that use these derivatives are corrected
       for regressors with large values. The default steps did not depend on
       the units of the data.


    Examples
    --------
    See also subclasses in directory miscmodels

    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> data = sm.datasets.spector.load()
    >>> data.exog = sm.add_constant(data.exog)
    >>> from statsmodels.base.model import GenericLikelihoodModel
    >>> probit_mod = sm.Probit(data.endog, data.exog)
    >>> probit_res = probit_mod.fit(disp=False)
    >>> loglike = probit_mod.loglike
    >>> score = probit_mod.score
    >>> mod = GenericLikelihoodModel(data.endog, data.exog, loglike, score)
    >>> res = mod.fit(method="nm", maxiter=500, disp=False)
    >>> np.allclose(res.params, probit_res.params, rtol=1e-3)
    True
    """

    def __init__(
        self,
        endog,
        exog=None,
        loglike=None,
        score=None,
        hessian=None,
        missing="none",
        extra_params_names=None,
        **kwds,
    ):
        # let them be none in case user wants to use inheritance
        if loglike is not None:
            self.loglike = loglike
        if score is not None:
            self.score = score
        if hessian is not None:
            self.hessian = hessian

        hasconst = kwds.pop("hasconst", None)
        self.__dict__.update(kwds)

        # TODO: data structures?

        # TODO temporary solution, force approx normal
        # self.df_model = 9999
        # somewhere: CacheWriteWarning: 'df_model' cannot be overwritten
        super().__init__(endog, exog, missing=missing, hasconst=hasconst, **kwds)

        # this will not work for ru2nmnl, maybe np.ndim of a dict?
        if exog is not None:
            self.nparams = exog.shape[1] if np.ndim(exog) == 2 else 1

        if extra_params_names is not None:
            self._set_extra_params_names(extra_params_names)

    def _set_extra_params_names(self, extra_params_names):
        # check param_names
        if extra_params_names is not None:
            if self.exog is not None:
                self.exog_names.extend(extra_params_names)
            else:
                self.data.xnames = extra_params_names

            self.k_extra = len(extra_params_names)
            if hasattr(self, "df_resid"):
                self.df_resid -= self.k_extra

        self.nparams = len(self.exog_names)

    # this is redundant and not used when subclassing
    def initialize(self):
        """
        Initialize (possibly re-initialize) a Model instance. For
        instance, the design matrix of a linear model may change
        and some things must be recomputed
        """
        # Initialize is called by
        # statsmodels.model.LikelihoodModel.__init__
        # and should contain any preprocessing that needs to be done for a model
        if self.exog is not None:
            # assume constant
            er = np_matrix_rank(self.exog)
            self.df_model = float(er - 1)
            self.df_resid = float(self.exog.shape[0] - er)
        else:
            self.df_model = np.nan
            self.df_resid = np.nan
        super().initialize()

    def expandparams(self, params):
        """
        Expand to full parameter array when some parameters are fixed

        Parameters
        ----------
        params : ndarray
            Reduced parameter array.

        Returns
        -------
        paramsfull : ndarray
            Expanded parameter array where fixed parameters are included.

        Notes
        -----
        Calling this requires that self.fixed_params and self.fixed_paramsmask
        are defined.

        *developer notes:*

        This can be used in the log-likelihood to ...

        This could also be replaced by a more general parameter
        transformation.
        """
        paramsfull = self.fixed_params.copy()
        paramsfull[self.fixed_paramsmask] = params
        return paramsfull

    def reduceparams(self, params):
        """Reduce parameters"""
        return params[self.fixed_paramsmask]

    def loglike(self, params):
        """Log-likelihood of model at params"""
        return self.loglikeobs(params).sum(0)

    def nloglike(self, params):
        """Negative log-likelihood of model at params"""
        return -self.loglikeobs(params).sum(0)

    def loglikeobs(self, params):
        """
        Log-likelihood of the model for all observations at params

        Parameters
        ----------
        params : array_like
            The parameters of the model.

        Returns
        -------
        loglike : array_like
            The log likelihood of the model evaluated at `params`.
        """
        return -self.nloglikeobs(params)

    def score(self, params):
        """Gradient of log-likelihood evaluated at params"""
        epsilon = _loglike_epsilon(params, 3, self.loglike, self.exog)
        return approx_fprime(
            params, self.loglike, epsilon=epsilon, centered=True
        ).ravel()

    def score_obs(self, params, **kwds):
        """
        Jacobian/Gradient of log-likelihood evaluated at params for each
        observation

        Parameters
        ----------
        params : array_like
            The parameters of the model.
        **kwds
            Additional keyword arguments passed to the numerical
            derivative function, e.g., `centered` or `epsilon`.

        Returns
        -------
        ndarray
            The Jacobian of the log-likelihood evaluated at `params` for
            each observation.
        """
        # kwds.setdefault('epsilon', 1e-4)
        kwds.setdefault("centered", True)
        if "epsilon" not in kwds:
            s = 3 if kwds["centered"] else 2
            kwds["epsilon"] = _loglike_epsilon(params, s, self.loglike, self.exog)
        return approx_fprime(params, self.loglikeobs, **kwds)

    def hessian(self, params):
        """Hessian of log-likelihood evaluated at params"""
        from statsmodels.tools.numdiff import approx_hess

        # need options for hess (epsilon)
        epsilon = _loglike_epsilon(params, 4, self.loglike, self.exog)
        return approx_hess(params, self.loglike, epsilon=epsilon)

    def hessian_factor(self, params, scale=None, observed=True):
        """
        Weights for calculating Hessian

        Parameters
        ----------
        params : ndarray
            Parameter at which Hessian is evaluated.
        scale : None or float, optional
            If scale is None, then the default scale will be calculated.
            Default scale is defined by `self.scaletype` and set in fit.
            If scale is not None, then it is used as a fixed scale.
        observed : bool, optional
            If True, then the observed Hessian is returned. If false then the
            expected information matrix is returned.

        Returns
        -------
        hessian_factor : ndarray, 1d
            A 1d weight vector used in the calculation of the Hessian.
            The hessian is obtained by `(exog.T * hessian_factor).dot(exog)`
            up to the sign and the scaling that the model uses, see the
            ``hessian_factor`` of the model. For example, the factors of
            ``OLS``, ``WLS`` and ``GLS`` are not divided by the scale and
            ignore `scale` and `observed`.
        """

        raise NotImplementedError

    def fit(
        self,
        start_params=None,
        method="nm",
        maxiter=500,
        full_output=1,
        disp=1,
        callback=None,
        retall=False,
        **kwargs,
    ):
        """
        Fit the model via maximum likelihood

        Parameters
        ----------
        start_params : array_like, optional
            Initial guess of the solution for the loglikelihood maximization.
            The default is an array of 0.1 for each parameter.
        method : str, optional
            The `method` determines which solver from `scipy.optimize`
            is used. See `LikelihoodModel.fit` for the available methods.
        maxiter : int, optional
            The maximum number of iterations to perform.
        full_output : bool, optional
            Set to True to have all available output in the Results object's
            mle_retvals attribute.
        disp : bool, optional
            Set to True to print convergence messages.
        callback : callable callback(xk), optional
            Called after each iteration, as callback(xk), where xk is the
            current parameter vector.
        retall : bool, optional
            Set to True to return list of solutions at each iteration.
            Available in Results object's mle_retvals attribute.
        **kwargs
            Additional keyword arguments passed to `LikelihoodModel.fit`.

        Returns
        -------
        GenericLikelihoodModelResults
            The fitted model results.

        Notes
        -----
        .. versionchanged:: 0.16.0

           The parameters without names in ``exog_names`` are named before
           the results are created, so that every fit counts them once, as
           extra parameters, in ``df_model``, ``df_resid``, ``aic`` and
           ``bic``. Before, without exog the first fit counted them in
           ``df_model`` too, which doubled their number in ``aic`` and
           ``bic``, and later fits subtracted them twice from ``df_resid``.
           With exog the first fit did not subtract them from ``df_resid``.
           If the model counted them in ``k_extra`` and ``df_resid``, later
           fits subtracted them twice from ``df_resid``.
        """
        if start_params is None:
            if hasattr(self, "start_params"):
                start_params = self.start_params
            else:
                start_params = 0.1 * np.ones(self.nparams)

        if "cov_type" not in kwargs:
            # this will add default cov_type name and description
            kwargs["cov_type"] = "nonrobust"

        fit_method = super().fit
        mlefit = fit_method(
            start_params=start_params,
            method=method,
            maxiter=maxiter,
            full_output=full_output,
            disp=disp,
            callback=callback,
            retall=retall,
            **kwargs,
        )

        # amend param names before the results are created, so that the
        # parameters without names are counted once, as extra parameters, in
        # df_model and df_resid of this and later fits
        exog_names = [] if (self.exog_names is None) else self.exog_names
        k_miss = len(exog_names) - len(mlefit.params)
        if not k_miss == 0:
            if k_miss < 0:
                # a subclass that sets k_extra to count the parameters without
                # names has subtracted them from df_resid
                k_counted = getattr(self, "k_extra", 0)
                self._set_extra_params_names([f"par{i:d}" for i in range(-k_miss)])
                self.df_resid += k_counted
            else:
                # I do not want to raise after we have already fit()
                warnings.warn(
                    "more exog_names than parameters",
                    ValueWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )

        results_class = getattr(self, "results_class", GenericLikelihoodModelResults)
        genericmlefit = results_class(self, mlefit)

        return genericmlefit


class Results:
    """
    Class to contain model results

    Parameters
    ----------
    model : class instance
        The previously specified model instance.
    params : ndarray
        Parameter estimates from the fit model.
    **kwd
        Additional keyword arguments used to initialize the results
        instance.
    """

    def __init__(self, model, params, **kwd):
        self.__dict__.update(kwd)
        self.initialize(model, params, **kwd)
        self._data_attr = []
        # Variables to clear from cache
        self._data_in_cache = ["fittedvalues", "resid", "wresid"]

    def initialize(self, model, params, **kwargs):
        """
        Initialize (possibly re-initialize) a Results instance

        Parameters
        ----------
        model : Model
            The model instance.
        params : ndarray
            The model parameters.
        **kwargs
            Any additional keyword arguments required to initialize the model.
        """
        self.params = params
        self.model = model
        if hasattr(model, "k_constant"):
            self.k_constant = model.k_constant

    def _transform_predict_exog(self, exog, transform=True, func=None):

        exog = _check_complex(exog, "exog")
        is_pandas = _is_using_pandas(exog, None)
        exog_index = None
        if is_pandas:
            # a Series that is one row is labelled by its name or by position
            exog_index = _exog_row_labels(
                exog, one_row=not _exog_is_one_column(self.model)
            )
            if exog_index is None:
                exog_index = pd.RangeIndex(1)

        if not (transform and hasattr(self.model, "formula")):
            # the formula matches the columns by name
            func = func or f"{type(self).__name__}.predict"
            exog = _match_predict_exog(self.model, exog, func)
        if transform and hasattr(self.model, "formula") and (exog is not None):
            # allow both location of model_spec, see #7043
            model_spec = (
                getattr(self.model, "model_spec", None) or self.model.data.model_spec
            )
            mgr = FormulaManager()
            if isinstance(exog, pd.Series):
                # we are guessing whether it should be column or row
                if (
                    hasattr(exog, "name")
                    and isinstance(exog.name, str)
                    and exog.name in mgr.get_description(model_spec)
                ):
                    # assume we need one column
                    exog = pd.DataFrame(exog)
                else:
                    # assume we need a row
                    exog = pd.DataFrame(exog).T
                exog_index = exog.index
            orig_exog_len = len(exog)
            is_dict = isinstance(exog, dict)
            try:
                exog = mgr.get_matrices(model_spec, exog, pandas=True, prediction=True)
            except Exception as exc:
                msg = (
                    "predict requires that you use a DataFrame when "
                    "predicting from a model\nthat was created using the "
                    "formula api. \n\nThe original error message returned "
                    f"by {mgr.engine} is:\n {str(exc)!s}"
                )
                raise exc.__class__(msg) from exc
            if orig_exog_len > len(exog) and not is_dict:
                if exog_index is None:
                    warnings.warn(
                        "nan values have been dropped",
                        ValueWarning,
                        stacklevel=_stacklevel_outside_statsmodels(),
                    )
                else:
                    exog = exog.reindex(exog_index)
            exog_index = exog.index

        if exog is not None:
            try:
                exog = array_like(exog, "exog", dtype=np.floating)
            except (TypeError, ValueError) as exc:
                exog = self._deprecated_predict_exog(exog, exc)
            if exog.ndim == 1 and _exog_is_one_column(self.model):
                exog = exog[:, None]
            exog = np.atleast_2d(exog)  # needed in count model shape[1]

        return exog, exog_index

    def _deprecated_predict_exog(self, exog, error):
        """
        Keep exog that cannot be converted to float, if it predicted before

        An object array with pd.NA gets NaN instead, and the predict method
        of a model that is not part of statsmodels gets exog as it is. Other
        input raises `error`.
        """
        values = np.asarray(exog, dtype=object)
        is_na = np.frompyfunc(lambda value: value is pd.NA, 1, 1)(values)
        is_na = np.asarray(is_na, dtype=bool)
        if isinstance(error, TypeError) and is_na.any():
            values = np.where(is_na, np.nan, values)
            exog = array_like(values, "exog", dtype=np.floating)
            what, action = "pd.NA in an object exog", "It is treated as NaN"
            instead = "Use NaN or a float array"
        elif not type(self.model).predict.__module__.startswith("statsmodels."):
            exog = np.asarray(exog)
            what = "exog that cannot be converted to float"
            action = "It is passed to the predict method of the model as it is"
            instead = "Call model.predict to predict with other data"
        else:
            raise error
        warnings.warn(
            f"{what} is deprecated and will raise a {type(error).__name__} in "
            f"statsmodels 0.18. {action}. {instead}.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return exog

    def predict(self, exog=None, transform=True, *args, **kwargs):
        """
        Call self.model.predict with self.params as the first argument

        Parameters
        ----------
        exog : array_like, optional
            The values for which you want to predict. see Notes below. If
            the model was not created from a formula, the columns of a
            DataFrame are matched to the columns of the exog of the model,
            and the index of a Series ``offset`` or ``exposure`` in
            `kwargs` to the index of `exog`, see :ref:`labelled_inputs`.

            .. versionchanged:: 0.16.0

               The prediction for a Series that is one row of exog, with the
               names of the explanatory variables as its index, is labelled
               by the name of the Series, or 0 if it has no name, as in
               ``get_prediction``. Before, it was labelled by the name of the
               index of the Series, which is usually None.
        transform : bool, optional
            If the model was fit via a formula, do you want to pass
            exog through the formula. Default is True. E.g., if you fit
            a model y ~ log(x1) + log(x2), and transform is True, then
            you can pass a data structure that contains x1 and x2 in
            their original form. Otherwise, you'd need to log the data
            first.
        *args
            Additional arguments to pass to the model, see the
            predict method of the model for the details.
        **kwargs
            Additional keywords arguments to pass to the model, see the
            predict method of the model for the details.

        Returns
        -------
        ndarray or pandas object
            See self.model.predict. The predictions for a pandas `exog` are a
            Series or DataFrame with the row labels of `exog`. So are those
            for the data of the model if `exog` is None, these are pandas
            objects and the option ``future.pandas_predict`` is True. Without
            the option they are an ndarray.

            .. versionchanged:: 0.16.0

               The option ``future.pandas_predict`` was added. The
               predictions for the data of the model are pandas objects with
               the option, and in statsmodels 0.18, if the data are.

            .. deprecated:: 0.16.0

               An ndarray for the data of a model with pandas data gives a
               ``FutureWarning``.

        Notes
        -----
        .. deprecated:: 0.16.0

           ``pd.NA`` in an object array `exog`, which is treated as NaN, and
           `exog` that cannot be converted to float for models defined
           outside of statsmodels are deprecated and will raise in 0.18.

        The types of exog that are supported depends on whether a formula
        was used in the specification of the model.

        If a formula was used, then exog is processed in the same way as
        the original data. This transformation needs to have key access to the
        same variable names, and can be a pandas DataFrame or a dict like
        object that contains numpy arrays.

        If no formula was used, then the provided exog needs to have the
        same number of columns as the original exog in the model. No
        transformation of the data is performed except converting it to
        a numpy array. In this case the columns are matched by position and
        not by name, so a DataFrame must have its columns in the same order
        as the exog used to fit the model; its column labels are ignored.
        This differs from the formula case above, where the variables are
        matched by name and the column order does not matter.

        Row indices as in pandas data frames are supported, and added to the
        returned prediction.

        .. versionchanged:: 0.16.0

           Complex ``exog`` with a nonzero imaginary part is deprecated and gives a
           ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
           released.
        """
        row_labels = _predict_row_labels(self.model, exog)
        exog, exog_index = self._transform_predict_exog(exog, transform=transform)
        if not hasattr(self.model, "formula"):
            kwargs = _match_predict_rows(
                kwargs, row_labels, f"{type(self).__name__}.predict"
            )

        predict_results = self.model.predict(self.params, exog, *args, **kwargs)

        if exog_index is not None and not hasattr(predict_results, "predicted_values"):
            if predict_results.ndim == 1:
                return pd.Series(predict_results, index=exog_index)
            else:
                return pd.DataFrame(predict_results, index=exog_index)
        else:
            return predict_results

    def summary(self):
        """Summary of Results, not implemented"""
        raise NotImplementedError


# TODO: public method?
class LikelihoodModelResults(Results):
    """
    Class to contain results from likelihood models

    Parameters
    ----------
    model : LikelihoodModel instance or subclass instance
        LikelihoodModelResults holds a reference to the model that is fit.
    params : ndarray
        Parameter estimates from estimated model. Models with several
        equations, such as MNLogit, have 2-dim params.
    normalized_cov_params : ndarray, optional
        Normalized (before scaling) covariance of params. (dot(X.T,X))**-1
    scale : float, optional
        For (some subset of models) scale will typically be the
        mean square error from the estimated model (sigma^2).
    **kwargs
        The keyword arguments ``use_t``, ``cov_type`` and ``cov_kwds`` of
        the fit of the model, which set the distribution of the test
        statistics and the covariance of the parameters.

    Attributes
    ----------
    mle_retvals : dict
        Contains the values returned from the chosen optimization method if
        full_output is True during the fit.  Available only if the model
        is fit by maximum likelihood.  See notes below for the output from
        the different methods.
    mle_settings : dict
        Contains the arguments passed to the chosen optimization method.
        Available if the model is fit by maximum likelihood.  See
        LikelihoodModel.fit for more information.
    model : model instance
        LikelihoodResults contains a reference to the model that is fit.
    params : ndarray
        The parameters estimated for the model.
    scale : float
        The scaling factor of the model given during instantiation.
    tvalues : ndarray
        The t-values of the standard errors.


    Notes
    -----
    The covariance of params is given by scale times normalized_cov_params.

    Every solver returns ``message``, a str with the reason why it stopped.
    For 'lbfgs' it is the task of L-BFGS-B, which also tells which test
    stopped a converged run, the norm of the projected gradient (`pgtol`) or
    the relative reduction of the objective (`factr`).

    .. versionadded:: 0.16.0

       ``message``.

    Return values by solver if full_output is True during fit:

        'newton'
            fopt : float
                The value of the (negative) loglikelihood at its
                minimum.
            iterations : int
                Number of iterations performed.
            score : ndarray
                The score vector at the optimum.
            Hessian : ndarray
                The Hessian at the optimum.
            warnflag : int
                1 if maxiter is exceeded. 0 if successful convergence.
            converged : bool
                True: converged. False: did not converge.
            allvecs : list
                List of solutions at each iteration.
        'nm'
            fopt : float
                The value of the (negative) loglikelihood at its
                minimum.
            iterations : int
                Number of iterations performed.
            warnflag : int
                1: Maximum number of function evaluations made.
                2: Maximum number of iterations reached.
            converged : bool
                True: converged. False: did not converge.
            allvecs : list
                List of solutions at each iteration.
        'bfgs'
            fopt : float
                Value of the (negative) loglikelihood at its minimum.
            gopt : float
                Value of gradient at minimum, which should be near 0.
            Hinv : ndarray
                value of the inverse Hessian matrix at minimum.  Note
                that this is just an approximation and will often be
                different from the value of the analytic Hessian.
            fcalls : int
                Number of calls to loglike.
            gcalls : int
                Number of calls to gradient/score.
            warnflag : int
                1: Maximum number of iterations exceeded. 2: Gradient
                and/or function calls are not changing.
            converged : bool
                True: converged.  False: did not converge.
            allvecs : list
                Results at each iteration.
        'lbfgs'
            fopt : float
                Value of the (negative) loglikelihood at its minimum.
            gopt : float
                Value of gradient at minimum, which should be near 0.
            fcalls : int
                Number of calls to loglike.
            warnflag : int
                Warning flag:

                - 0 if converged
                - 1 if too many function evaluations or too many iterations
                - 2 if stopped for another reason

            converged : bool
                True: converged.  False: did not converge.
        'powell'
            fopt : float
                Value of the (negative) loglikelihood at its minimum.
            direc : ndarray
                Current direction set.
            iterations : int
                Number of iterations performed.
            fcalls : int
                Number of calls to loglike.
            warnflag : int
                1: Maximum number of function evaluations. 2: Maximum number
                of iterations.
            converged : bool
                True : converged. False: did not converge.
            allvecs : list
                Results at each iteration.
        'cg'
            fopt : float
                Value of the (negative) loglikelihood at its minimum.
            fcalls : int
                Number of calls to loglike.
            gcalls : int
                Number of calls to gradient/score.
            warnflag : int
                1: Maximum number of iterations exceeded. 2: Gradient and/
                or function calls not changing.
            converged : bool
                True: converged. False: did not converge.
            allvecs : list
                Results at each iteration.
        'ncg'
            fopt : float
                Value of the (negative) loglikelihood at its minimum.
            fcalls : int
                Number of calls to loglike.
            gcalls : int
                Number of calls to gradient/score.
            hcalls : int
                Number of calls to hessian.
            warnflag : int
                1: Maximum number of iterations exceeded.
            converged : bool
                True: converged. False: did not converge.
            allvecs : list
                Results at each iteration.
    """

    # by default we use normal distribution
    # can be overwritten by instances or subclasses

    def __init__(self, model, params, normalized_cov_params=None, scale=1.0, **kwargs):
        super().__init__(model, params)
        self.normalized_cov_params = normalized_cov_params
        self.scale = scale
        self._use_t = False
        # robust covariance
        # We put cov_type in kwargs so subclasses can decide in fit whether to
        # use this generic implementation
        if "use_t" in kwargs:
            use_t = kwargs["use_t"]
            self.use_t = use_t if use_t is not None else False
        if "cov_type" in kwargs:
            cov_type = kwargs.get("cov_type", "nonrobust")
            cov_kwds = kwargs.get("cov_kwds", {})

            if cov_type == "nonrobust":
                self.cov_type = "nonrobust"
                self.cov_kwds = {
                    "description": "Standard Errors assume that the covariance matrix "
                    "of the errors is correctly specified."
                }
            else:
                from statsmodels.base.covtype import get_robustcov_results

                if cov_kwds is None:
                    cov_kwds = {}
                use_t = self.use_t
                # TODO: we should not need use_t in get_robustcov_results
                get_robustcov_results(
                    self, cov_type=cov_type, use_self=True, use_t=use_t, **cov_kwds
                )

    def normalized_cov_params(self):
        """See specific model class docstring"""
        raise NotImplementedError

    def _get_robustcov_results(
        self, cov_type="nonrobust", use_self=True, use_t=None, **cov_kwds
    ):
        if use_self is False:
            raise ValueError("use_self should have been removed long ago.  See GH#4401")
        from statsmodels.base.covtype import get_robustcov_results

        if cov_kwds is None:
            cov_kwds = {}

        if cov_type == "nonrobust":
            self.cov_type = "nonrobust"
            self.cov_kwds = {
                "description": "Standard Errors assume that the covariance matrix "
                "of the errors is correctly specified."
            }
            # Honor an explicitly requested Student-t inference under the
            # default (nonrobust) covariance, consistent with robust types.
            if use_t is not None:
                self.use_t = use_t
        else:
            # TODO: we should not need use_t in get_robustcov_results
            get_robustcov_results(
                self, cov_type=cov_type, use_self=True, use_t=use_t, **cov_kwds
            )

    @property
    def use_t(self):
        """
        Flag indicating to use the Student's distribution in inference

        .. deprecated:: 0.16.0

           Setting a value that is not a bool, None or the integer 0 or 1
           gives a ``FutureWarning``, and will raise a ``TypeError`` in
           statsmodels 0.18.
        """
        return self._use_t

    @use_t.setter
    def use_t(self, value):
        # None uses the normal distribution, like False
        self._use_t = bool(bool_like(value, "use_t", optional=True))

    @cached_value
    def llf(self):
        """Log-likelihood of model"""
        return self.model.loglike(self.params)

    @cached_value
    def bse(self):
        """The standard errors of the parameter estimates"""
        # Issue 3299
        if (not hasattr(self, "cov_params_default")) and (
            self.normalized_cov_params is None
        ):
            bse_ = np.empty(len(self.params))
            bse_[:] = np.nan
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                bse_ = np.sqrt(np.diag(self.cov_params()))
        return bse_

    @cached_value
    def tvalues(self):
        """Return the t-statistic for a given parameter estimate"""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return self.params / self.bse

    @cached_value
    def pvalues(self):
        """The two-tailed p values for the t-stats of the params"""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            if self.use_t:
                df_resid = getattr(self, "df_resid_inference", self.df_resid)
                return stats.t.sf(np.abs(self.tvalues), df_resid) * 2
            else:
                return stats.norm.sf(np.abs(self.tvalues)) * 2

    @_returns_python_scalars
    def cov_params(
        self, r_matrix=None, column=None, scale=None, cov_p=None, other=None
    ):
        """
        Compute the variance/covariance matrix

        The variance/covariance matrix can be of a linear contrast of the
        estimated parameters or all params multiplied by scale which will
        usually be an estimate of sigma^2.  Scale is assumed to be a scalar.

        Parameters
        ----------
        r_matrix : array_like, optional
            Can be 1d, or 2d.  Can be used alone or with other. The columns
            of a DataFrame, or the index of a Series, are matched to the
            parameter names, see :ref:`labelled_inputs`.
        column : array_like, optional
            Must be used on its own.  Can be 0d or 1d see below.
        scale : float, optional
            Can be specified or not.  Default is None, which means that
            the scale argument is taken from the model.
        cov_p : ndarray, optional
            The covariance of the parameters. If not provided, this value is
            read from `self.normalized_cov_params` or
            `self.cov_params_default`.
        other : array_like, optional
            Can be used when r_matrix is specified. The columns of a
            DataFrame, or the index of a Series, are matched to the parameter
            names.

        Returns
        -------
        ndarray
            The covariance matrix of the parameter estimates or of linear
            combination of parameter estimates. See Notes.

        Notes
        -----
        (The below are assumed to be in matrix notation.)

        If no argument is specified returns the covariance matrix of a model
        ``(scale)*(X.T X)^(-1)``

        If contrast is specified it pre and post-multiplies as follows
        ``(scale) * r_matrix (X.T X)^(-1) r_matrix.T``

        If contrast and other are specified returns
        ``(scale) * r_matrix (X.T X)^(-1) other.T``

        If column is specified returns
        ``(scale) * (X.T X)^(-1)[column,column]`` if column is 0d

        OR

        ``(scale) * (X.T X)^(-1)[column][:,column]`` if column is 1d
        """
        if getattr(self, "mle_settings", None) and self.mle_settings["optimizer"] in [
            "l1",
            "l1_cvxopt_cp",
        ]:
            dot_fun = nan_dot
        else:
            dot_fun = np.dot

        if (
            cov_p is None
            and self.normalized_cov_params is None
            and not hasattr(self, "cov_params_default")
        ):
            raise ValueError(
                "need covariance of parameters for computing "
                "(unnormalized) covariances"
            )
        if column is not None and (r_matrix is not None or other is not None):
            raise ValueError("Column should be specified without other arguments.")
        if other is not None and r_matrix is None:
            raise ValueError("other can only be specified with r_matrix")

        if cov_p is None:
            if hasattr(self, "cov_params_default"):
                cov_p = self.cov_params_default
            else:
                if scale is None:
                    scale = self.scale
                cov_p = self.normalized_cov_params * scale

        if column is not None:
            column = np.asarray(column)
            if column.shape == ():
                return cov_p[column, column]
            else:
                return cov_p[column[:, None], column]
        elif r_matrix is not None:
            labelled = (pd.Series, pd.DataFrame)
            if isinstance(r_matrix, labelled) or isinstance(other, labelled):
                names = _constraint_names(self)
                func = f"{type(self).__name__}.cov_params"
                r_matrix = _match_constraint_labels(r_matrix, names, func, "r_matrix")
                other = _match_constraint_labels(other, names, func, "other")
            r_matrix = np.asarray(r_matrix)
            if r_matrix.shape == ():
                raise ValueError("r_matrix should be 1d or 2d")
            if other is None:
                other = r_matrix
            else:
                other = np.asarray(other)
            if np.isnan(np.asarray(cov_p)).any():
                # nan only propagates to restrictions that use the parameter.
                # nan_dot requires 2-D arrays, reshape to the np.dot result.
                tmp = nan_dot(
                    np.atleast_2d(r_matrix),
                    nan_dot(cov_p, np.atleast_2d(other).T),
                )
                if other.ndim == 1:
                    tmp = tmp[:, 0]
                if r_matrix.ndim == 1:
                    tmp = tmp[0]
                return tmp
            tmp = dot_fun(r_matrix, dot_fun(cov_p, np.transpose(other)))
            return tmp
        else:  # if r_matrix is None and column is None:
            return cov_p

    def t_test(self, r_matrix, cov_p=None, use_t=None, *, future_shape=None):
        """
        Compute a t-test for each linear hypothesis of the form Rb = q

        Parameters
        ----------
        r_matrix : array_like, str, or tuple
            One of:

            - array : If an array is given, a p x k 2d array or length k 1d
              array specifying the linear restrictions. It is assumed
              that the linear combination is equal to zero.
            - str : The full hypotheses to test can be given as a string.
              See the examples.
            - tuple : A tuple of arrays in the form (R, q). If q is given,
              can be either a scalar or a length p row vector.

            The columns of a DataFrame R, or the index of a Series R, are
            matched to the parameter names, and the index of a pandas q to the
            index of a DataFrame R, see :ref:`labelled_inputs`.

        cov_p : array_like, optional
            An alternative estimate for the parameter covariance matrix.
            If None is given, self.normalized_cov_params is used.
        use_t : bool, optional
            If use_t is None, then the default of the model is used. If use_t
            is True, then the p-values are based on the t distribution. If
            use_t is False, then the p-values are based on the normal
            distribution.
        future_shape : bool, optional
            The shapes of ``sd``, ``tvalue``, ``statistic`` and ``pvalue`` for
            a single restriction. If True, they are 1-d arrays of shape (1,),
            as ``effect``. If False, ``sd``, ``tvalue`` and ``statistic`` have
            shape (1, 1) and ``pvalue`` is a 0-d array. None, the default,
            gives the same shapes as False with a ``FutureWarning``. With
            several restrictions, `future_shape` has no effect.

            .. versionadded:: 0.16.0

        Returns
        -------
        ContrastResults
            The results for the test are attributes of this results instance.
            The available results have the same elements as the parameter table
            in `summary()`. With several restrictions, ``effect``, ``sd``,
            ``tvalue``, ``statistic`` and ``pvalue`` are 1-d arrays with one
            element for each restriction. With one restriction, their shapes
            depend on `future_shape`.

        See Also
        --------
        tvalues : Individual t statistics for the estimated parameters.
        f_test : Perform an F tests on model parameters.
        patsy.DesignInfo.linear_constraint : Specify a linear constraint.

        Notes
        -----
        .. deprecated:: 0.16.0

           With a single restriction, the shapes (1, 1) of ``sd``, ``tvalue``
           and ``statistic`` and the 0-d ``pvalue`` are deprecated. In
           statsmodels 0.18 these will be 1-d arrays of shape (1,), which
           ``future_shape=True`` returns now.

        Examples
        --------
        >>> import numpy as np
        >>> import statsmodels.api as sm
        >>> data = sm.datasets.longley.load()
        >>> data.exog = sm.add_constant(data.exog)
        >>> results = sm.OLS(data.endog, data.exog).fit()
        >>> r = np.zeros_like(results.params)
        >>> r[5:] = [1,-1]
        >>> print(r)
        [ 0.  0.  0.  0.  0.  1. -1.]

        r tests that the coefficients on the 5th and 6th independent
        variable are the same.

        >>> T_test = results.t_test(r, future_shape=True)
        >>> print(T_test)
                                     Test for Constraints
        ==============================================================================
                         coef    std err          t      P>|t|      [0.025      0.975]
        ------------------------------------------------------------------------------
        c0         -1829.2026    455.391     -4.017      0.003   -2859.368    -799.037
        ==============================================================================
        >>> T_test.effect
        array([-1829.2026])
        >>> T_test.sd
        array([455.3908])
        >>> T_test.tvalue
        array([-4.0168])
        >>> T_test.pvalue
        array([0.003033])

        Alternatively, you can specify the hypothesis tests using a string

        >>> from statsmodels.formula.api import ols
        >>> dta = sm.datasets.longley.load_pandas().data
        >>> formula = 'TOTEMP ~ GNPDEFL + GNP + UNEMP + ARMED + POP + YEAR'
        >>> results = ols(formula, dta).fit()
        >>> hypotheses = 'GNPDEFL = GNP, UNEMP = 2, YEAR/1829 = 1'
        >>> t_test = results.t_test(hypotheses)
        >>> print(t_test)
                                     Test for Constraints
        ==============================================================================
                         coef    std err          t      P>|t|      [0.025      0.975]
        ------------------------------------------------------------------------------
        c0            15.0977     84.937      0.178      0.863    -177.042     207.238
        c1            -2.0202      0.488     -8.231      0.000      -3.125      -0.915
        c2             1.0001      0.249      0.000      1.000       0.437       1.563
        ==============================================================================
        """
        use_t = bool_like(use_t, "use_t", strict=True, optional=True)
        future_shape = bool_like(
            future_shape, "future_shape", strict=True, optional=True
        )
        names = _constraint_names(self)
        mgr = FormulaManager()
        lc = mgr.get_linear_constraints(
            r_matrix, names, func=f"{type(self).__name__}.t_test"
        )
        r_matrix, q_matrix = lc.constraint_matrix, lc.constraint_values
        num_ttests = r_matrix.shape[0]
        num_params = r_matrix.shape[1]

        if (
            cov_p is None
            and self.normalized_cov_params is None
            and not hasattr(self, "cov_params_default")
        ):
            raise ValueError("Need covariance of parameters for computing T statistics")
        params = self.params.ravel(order="F")
        if num_params != params.shape[0]:
            raise ValueError("r_matrix and params are not aligned")
        if q_matrix is None:
            q_matrix = np.zeros(num_ttests)
        else:
            q_matrix = np.asarray(q_matrix)
            q_matrix = q_matrix.squeeze()
        if q_matrix.size > 1:
            if q_matrix.shape[0] != num_ttests:
                raise ValueError(
                    "r_matrix and q_matrix must have the same number of rows"
                )

        if use_t is None:
            # switch to use_t false if undefined
            use_t = hasattr(self, "use_t") and self.use_t

        _effect = np.dot(r_matrix, params)

        # Perform the test
        _sd = np.sqrt(np.diag(self.cov_params(r_matrix=r_matrix, cov_p=cov_p)))
        _t = (_effect - q_matrix) * recipr(_sd)

        if use_t:
            df_resid = getattr(self, "df_resid_inference", self.df_resid)
            res = ContrastResults(effect=_effect, t=_t, sd=_sd, df_denom=df_resid)
        else:
            # do not use df_resid, some results do not have it
            res = ContrastResults(
                effect=_effect,
                statistic=_t,
                sd=_sd,
                distribution="norm",
            )
        if num_ttests == 1:
            res = _apply_future_shape(res, future_shape, "t_test")
        return res

    def f_test(self, r_matrix, cov_p=None, invcov=None):
        """
        Compute the F-test for a joint linear hypothesis

        This is a special case of `wald_test` that always uses the F
        distribution.

        Parameters
        ----------
        r_matrix : array_like, str, or tuple
            One of:

            - array : An r x k array where r is the number of restrictions to
              test and k is the number of regressors. It is assumed
              that the linear combination is equal to zero.
            - str : The full hypotheses to test can be given as a string.
              See the examples.
            - tuple : A tuple of arrays in the form (R, q), ``q`` can be
              either a scalar or a length k row vector.

            The columns of a DataFrame R, or the index of a Series R, are
            matched to the parameter names, and the index of a pandas q to the
            index of a DataFrame R, see :ref:`labelled_inputs`.

        cov_p : array_like, optional
            An alternative estimate for the parameter covariance matrix.
            If None is given, self.normalized_cov_params is used.
        invcov : array_like, optional
            A q x q array to specify an inverse covariance matrix based on a
            restrictions matrix.

        Returns
        -------
        ContrastResults
            The results for the test are attributes of this results instance.

        See Also
        --------
        t_test : Perform a single hypothesis test.
        wald_test : Perform a Wald-test using a quadratic form.
        statsmodels.stats.contrast.ContrastResults : Test results.
        patsy.DesignInfo.linear_constraint : Specify a linear constraint.

        Notes
        -----
        The matrix `r_matrix` is assumed to be non-singular. More precisely,

        r_matrix (pX pX.T) r_matrix.T

        is assumed invertible. Here, pX is the generalized inverse of the
        design matrix of the model. There can be problems in non-OLS models
        where the rank of the covariance of the noise is not full.

        .. versionchanged:: 0.16.0

           The p-value of the F test is that of the chi-square test if the
           residual degrees of freedom are infinite. Before, it was nan.

        Examples
        --------
        >>> import numpy as np
        >>> import statsmodels.api as sm
        >>> data = sm.datasets.longley.load()
        >>> data.exog = sm.add_constant(data.exog)
        >>> results = sm.OLS(data.endog, data.exog).fit()
        >>> A = np.identity(len(results.params))
        >>> A = A[1:,:]

        This tests that each coefficient is jointly statistically
        significantly different from zero.

        >>> print(results.f_test(A))
        <F test: F=330.2853, p=4.984e-10, df_denom=9, df_num=6>

        Compare this to

        >>> results.fvalue
        330.2853
        >>> results.f_pvalue
        4.984e-10

        >>> B = np.array(([0,0,1,-1,0,0,0],[0,0,0,0,0,1,-1]))

        This tests that the coefficient on the 2nd and 3rd regressors are
        equal and jointly that the coefficient on the 5th and 6th regressors
        are equal.

        >>> print(results.f_test(B))
        <F test: F=9.7405, p=0.005605, df_denom=9, df_num=2>

        Alternatively, you can specify the hypothesis tests using a string

        >>> from statsmodels.datasets import longley
        >>> from statsmodels.formula.api import ols
        >>> dta = longley.load_pandas().data
        >>> formula = 'TOTEMP ~ GNPDEFL + GNP + UNEMP + ARMED + POP + YEAR'
        >>> results = ols(formula, dta).fit()
        >>> hypotheses = '(GNPDEFL = GNP), (UNEMP = 2), (YEAR/1829 = 1)'
        >>> f_test = results.f_test(hypotheses)
        >>> print(f_test)
        <F test: F=144.1798, p=6.322e-08, df_denom=9, df_num=3>
        """
        parts = r_matrix if isinstance(r_matrix, tuple) else (r_matrix,)
        if any(isinstance(part, (pd.Series, pd.DataFrame)) for part in parts):
            # matched here, so that the messages name f_test
            r_matrix = _match_constraint_labels(
                r_matrix, _constraint_names(self), f"{type(self).__name__}.f_test"
            )
        res = self.wald_test(
            r_matrix, cov_p=cov_p, invcov=invcov, use_f=True, scalar=True
        )
        return res

    def wald_test(
        self,
        r_matrix,
        cov_p=None,
        invcov=None,
        use_f=None,
        df_constraints=None,
        scalar=True,
        *,
        future_shape=None,
    ):
        """
        Compute a Wald-test for a joint linear hypothesis

        Parameters
        ----------
        r_matrix : array_like, str, or tuple
            One of:

            - array : An r x k array where r is the number of restrictions to
              test and k is the number of regressors. It is assumed that the
              linear combination is equal to zero.
            - str : The full hypotheses to test can be given as a string.
              See the examples.
            - tuple : A tuple of arrays in the form (R, q), ``q`` can be
              either a scalar or a length p row vector.

            The columns of a DataFrame R, or the index of a Series R, are
            matched to the parameter names, and the index of a pandas q to the
            index of a DataFrame R, see :ref:`labelled_inputs`.

        cov_p : array_like, optional
            An alternative estimate for the parameter covariance matrix.
            If None is given, self.normalized_cov_params is used.
        invcov : array_like, optional
            A q x q array to specify an inverse covariance matrix based on a
            restrictions matrix.
        use_f : bool, optional
            If True, then the F-distribution is used. If False, then the
            asymptotic distribution, chisquare is used. If use_f is None, then
            the F distribution is used if the model specifies that use_t is True.
            The test statistic is proportionally adjusted for the distribution
            by the number of constraints in the hypothesis.
        df_constraints : int, optional
            The number of constraints. If not provided the number of
            constraints is determined from r_matrix.
        scalar : bool, optional
            Flag indicating whether the Wald test statistic and its p-value
            should be returned as floats (the default) or as arrays, see
            `future_shape`.
        future_shape : bool, optional
            The shapes of the statistic and the p-value with ``scalar=False``.
            If True, they are 1-d arrays of shape (1,). If False, the
            statistic has shape (1, 1) and the p-value is a 0-d array. None,
            the default, gives the same shapes as False with a
            ``FutureWarning``. With ``scalar=True``, `future_shape` has no
            effect.

            .. versionadded:: 0.16.0

        Returns
        -------
        ContrastResults
            The results for the test are attributes of this results instance.

        See Also
        --------
        f_test : Perform an F tests on model parameters.
        t_test : Perform a single hypothesis test.
        statsmodels.stats.contrast.ContrastResults : Test results.
        patsy.DesignInfo.linear_constraint : Specify a linear constraint.

        Notes
        -----
        The matrix `r_matrix` is assumed to be non-singular. More precisely,

        r_matrix (pX pX.T) r_matrix.T

        is assumed invertible. Here, pX is the generalized inverse of the
        design matrix of the model. There can be problems in non-OLS models
        where the rank of the covariance of the noise is not full.

        .. versionchanged:: 0.16.0

           The p-value of the F test is that of the chi-square test if the
           residual degrees of freedom are infinite. Before, it was nan.

        .. versionchanged:: 0.16.0

           With ``scalar=True``, the p-value is a Python float instead of a
           NumPy scalar.

        .. versionchanged:: 0.16.0

           The rank of the covariance of the restrictions does not depend on
           the units of the variables where it can be decided reliably.
           Before, restrictions of variables in very different units could be
           dropped, which changed the statistic and its degrees of freedom.

        .. versionchanged:: 0.16.0

           With one-way clustering, and with the robust covariance of GEE,
           the rank is at most the number of clusters minus one (the number of
           clusters with "cluster-crv3"). Before, rounding error could be
           counted as rank if there were more restrictions than that, and the
           statistic was arbitrary.

        .. deprecated:: 0.16.0

           With ``scalar=False``, the shape (1, 1) of the statistic and the
           0-d p-value are deprecated. In statsmodels 0.18 both will be 1-d
           arrays of shape (1,), which ``future_shape=True`` returns now.
        """
        use_f = bool_like(use_f, "use_f", strict=True, optional=True)
        scalar = bool_like(scalar, "scalar", strict=True)
        future_shape = bool_like(
            future_shape, "future_shape", strict=True, optional=True
        )
        if use_f is None:
            # switch to use_t false if undefined
            use_f = hasattr(self, "use_t") and self.use_t

        names = _constraint_names(self)
        params = self.params.ravel(order="F")

        mgr = FormulaManager()
        lc = mgr.get_linear_constraints(
            r_matrix, names, func=f"{type(self).__name__}.wald_test"
        )
        r_matrix, q_matrix = lc.constraint_matrix, lc.constraint_values

        if (
            self.normalized_cov_params is None
            and cov_p is None
            and invcov is None
            and not hasattr(self, "cov_params_default")
        ):
            raise ValueError("need covariance of parameters for computing F statistics")

        cparams = np.dot(r_matrix, params[:, None])
        J = float(r_matrix.shape[0])  # number of restrictions

        if q_matrix is None:
            q_matrix = np.zeros(J)
        else:
            q_matrix = np.asarray(q_matrix)
        if q_matrix.ndim == 1:
            q_matrix = q_matrix[:, None]
            if q_matrix.shape[0] != J:
                raise ValueError(
                    "r_matrix and q_matrix must have the same number of rows"
                )
        Rbq = cparams - q_matrix
        if invcov is None:
            # The standard deviations without a robust covariance. They give
            # the units of the restrictions, and unlike the diagonal of the
            # covariance of the restrictions they are not rounding noise for
            # a restriction that has no variance.
            unscaled = self.normalized_cov_params
            # None, or a number in some results, for example those of UECM
            if np.shape(unscaled) != (r_matrix.shape[1],) * 2:
                unscaled = self.cov_params(cov_p=cov_p)
            sd = np.sqrt(np.nan_to_num(np.abs(np.diag(unscaled))))
            scale = np.abs(r_matrix) @ sd
            # not for a covariance that the caller provides
            max_rank = _max_rank_cluster(self) if cov_p is None else None
            cov_p = self.cov_params(r_matrix=r_matrix, cov_p=cov_p)
            if np.isnan(cov_p).max():
                raise ValueError(
                    "r_matrix performs f_test for using "
                    "dimensions that are asymptotically "
                    "non-normal or have nan covariance"
                )
            exog = getattr(self.model, "exog", None)
            invcov, J_ = _pinv_rank_restrictions(cov_p, scale, exog, max_rank)
            if J_ < J:
                warnings.warn(
                    "covariance of constraints does not have full "
                    f"rank. The number of constraints is {int(J):d}, but "
                    f"rank is {J_:d}",
                    ValueWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                J = J_

        # TODO streamline computation, we do not need to compute J if given
        if df_constraints is not None:
            # let caller override J by df_constraint
            J = df_constraints

        if getattr(self, "mle_settings", None) and self.mle_settings["optimizer"] in [
            "l1",
            "l1_cvxopt_cp",
        ]:
            F = nan_dot(nan_dot(Rbq.T, invcov), Rbq)
        else:
            F = np.dot(np.dot(Rbq.T, invcov), Rbq)

        if F.size == 1:
            F = float(np.squeeze(F)) if scalar else F.reshape(1)
        if use_f:
            # Defer since only needed in F test
            if hasattr(self, "df_resid_inference"):
                df_resid = self.df_resid_inference
            else:
                # some results do not have df_resid, their inference is
                # asymptotic
                df_resid = getattr(self, "df_resid", np.inf)

            F /= J
            res = ContrastResults(F=F, df_denom=df_resid, df_num=J)
        else:
            res = ContrastResults(
                chi2=F, df_denom=J, statistic=F, distribution="chi2", dist_args=(J,)
            )
        if not scalar:
            res = _apply_future_shape(res, future_shape, "wald_test")
        return res

    def wald_test_terms(
        self,
        skip_single=False,
        extra_constraints=None,
        combine_terms=None,
        scalar=True,
        *,
        future_shape=None,
    ):
        """
        Compute a sequence of Wald tests for terms over multiple columns

        This computes joined Wald tests for the hypothesis that all
        coefficients corresponding to a `term` are zero.
        `Terms` are defined by the underlying formula. Without a formula,
        every parameter is a term of its own, named by the model's
        ``param_names`` if the model has them (for example, state space
        models) and otherwise by the names of the exog columns.

        .. versionchanged:: 0.16.0

           Without a formula, the terms of models that have ``param_names``
           are their parameters. Before, the names of the exog columns were
           used as the names of the first parameters, which mislabelled the
           tests if the coefficients of exog were not the first parameters,
           and models without exog raised.

        .. versionchanged:: 0.16.0

           With a formula, zero-inflated and hurdle models test the
           coefficients of the term's columns. Before, the positions of the
           columns were taken as positions in the parameters, which start
           with those of the inflation or zero model.

        .. versionchanged:: 0.16.0

           A term of a model with several equations, ``MNLogit`` for example,
           has the coefficients of its columns in all equations. These models
           raised.

        Parameters
        ----------
        skip_single : bool, optional
            If true, then terms that consist only of a single column and,
            therefore, refers only to a single parameter is skipped.
            If false, then all terms are included.
        extra_constraints : list of tuple, optional
            Additional constraints to test, given as a list of (name,
            constraint_matrix) tuples in the same form as the automatically
            generated term constraints. Note that this input has not been
            tested.
        combine_terms : list of str, optional
            Each string in this list is matched to the name of the terms or
            the name of the exogenous variables. All columns whose name
            includes that string are combined in one joint test.
        scalar : bool, optional
            Flag indicating whether the Wald test statistic should be
            returned as a scalar float (the default) or as an array.
        future_shape : bool, optional
            The shapes of the statistic and the p-value of each term with
            ``scalar=False``. If True, they are 1-d arrays of shape (1,). If
            False, the statistic has shape (1, 1) and the p-value is a 0-d
            array. None, the default, gives the same shapes as False with a
            ``FutureWarning``. With ``scalar=True``, `future_shape` has no
            effect.

            .. versionadded:: 0.16.0

        Returns
        -------
        WaldTestResults
            The result instance contains `table` which is a pandas DataFrame
            with the test results: test statistic, degrees of freedom and
            pvalues.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from statsmodels.api import Poisson
        >>> from statsmodels.formula.api import ols

        Days in hospital of kidney patients by duration of treatment (1, 2) and
        weight gain (1, 2, 3), with 10 patients in each cell.

        >>> days = [[0, 2, 1, 3, 0, 2, 0, 5, 6, 8],
        ...         [2, 4, 7, 12, 15, 4, 3, 1, 5, 20],
        ...         [15, 10, 8, 5, 25, 16, 7, 30, 3, 27],
        ...         [0, 1, 1, 0, 4, 2, 7, 4, 0, 3],
        ...         [5, 3, 2, 0, 1, 1, 3, 6, 7, 9],
        ...         [10, 8, 12, 3, 7, 15, 4, 9, 6, 1]]
        >>> data = pd.DataFrame({"Days": np.ravel(days),
        ...                      "Duration": np.repeat([1, 2], 30),
        ...                      "Weight": np.tile(np.repeat([1, 2, 3], 10), 2)})

        Drop three observations, so that the design is unbalanced.

        >>> data = data.iloc[3:]
        >>> res_ols = ols("np.log(Days+1) ~ C(Duration, Sum)*C(Weight, Sum)", data).fit()
        >>> res_ols.wald_test_terms()
        <class 'statsmodels.stats.contrast.WaldTestResults'>
                                                 F           P>F df constraint df denom
        Intercept                       279.754525  2.379855e-22             1     51.0
        C(Duration, Sum)                  5.367071  2.457384e-02             1     51.0
        C(Weight, Sum)                   12.432445  3.999431e-05             2     51.0
        C(Duration, Sum):C(Weight, Sum)   0.176002  8.391231e-01             2     51.0

        >>> res_poi = Poisson.from_formula("Days ~ C(Weight) * C(Duration)",
        ...     data).fit(cov_type='HC0', disp=False)
        >>> wt = res_poi.wald_test_terms(skip_single=False,
        ...     combine_terms=['Duration', 'Weight'])
        >>> print(wt)
                                    chi2    P>chi2  df constraint
        Intercept              15.695625  0.000074              1
        C(Weight)              16.132616  0.000314              2
        C(Duration)             1.009147  0.315107              1
        C(Weight):C(Duration)   0.216694  0.897316              2
        Duration               11.187849  0.010752              3
        Weight                 30.263368  0.000004              4
        """
        # lazy import
        mgr = FormulaManager()
        future_shape = bool_like(
            future_shape, "future_shape", strict=True, optional=True
        )

        result = self
        if extra_constraints is None:
            extra_constraints = []
        if combine_terms is None:
            combine_terms = []
        model_spec = getattr(result.model.data, "model_spec", None)

        identity = np.eye(len(result.params))
        if np.ndim(result.params) == 2:
            # the coefficients of a term in all equations, MNLogit for example.
            # wald_test stacks the columns of params
            k_eq = np.shape(result.params)[1]
        else:
            k_eq = 1
        constraints = []
        combined = defaultdict(list)
        if model_spec is not None:
            offset = _get_formula_param_offset(result, model_spec)
            for term in model_spec.terms:
                cols = mgr.get_slice(model_spec, term)
                cols = slice(cols.start + offset, cols.stop + offset)
                name = mgr.get_term_name(term)
                constraint_matrix = np.kron(np.eye(k_eq), identity[cols])

                # check if in combined
                for cname in combine_terms:
                    if cname in name:
                        combined[cname].append(constraint_matrix)

                k_constraint = constraint_matrix.shape[0]
                if skip_single:
                    if k_constraint == 1:
                        continue

                constraints.append((name, constraint_matrix))

            combined_constraints = []
            for cname in combine_terms:
                combined_constraints.append((cname, np.vstack(combined[cname])))
        else:
            # Without formula info, every parameter is a term. Models whose
            # parameters are not only the coefficients of exog (state space
            # models, for example) name them in param_names.
            param_names = getattr(result.model, "param_names", None)
            if param_names is None or k_eq > 1:
                param_names = result.model.exog_names
            for col, name in enumerate(param_names):
                constraint_matrix = np.kron(np.eye(k_eq), identity[[col]])

                # check if in combined
                for cname in combine_terms:
                    if cname in name:
                        combined[cname].append(constraint_matrix)

                if skip_single and k_eq == 1:
                    continue

                constraints.append((name, constraint_matrix))

            combined_constraints = []
            for cname in combine_terms:
                combined_constraints.append((cname, np.vstack(combined[cname])))

        use_t = result.use_t
        distribution = ["chi2", "F"][use_t]

        res_wald = []
        index = []
        for name, constraint in constraints + combined_constraints + extra_constraints:
            # the warning for the default is given once below
            wt = result.wald_test(
                constraint, scalar=scalar, future_shape=bool(future_shape)
            )
            # Use rank-adjusted df from wald_test instead of
            # constraint.shape[0] which ignores rank deficiency.
            if use_t:
                df_c = int(wt.df_num)
            else:
                df_c = int(wt.df_denom)
            row = [wt.statistic, wt.pvalue, df_c]
            if use_t:
                row.append(wt.df_denom)
            res_wald.append(row)
            index.append(name)

        # distribution nerutral names
        col_names = ["statistic", "pvalue", "df_constraint"]
        if use_t:
            col_names.append("df_denom")
        # TODO: maybe move DataFrame creation to results class
        from pandas import DataFrame

        table = DataFrame(res_wald, index=index, columns=col_names)
        res = WaldTestResults(None, distribution, None, table=table)
        if not scalar and future_shape is None:
            _warn_future_shape("wald_test_terms")
        return res

    def t_test_pairwise(self, term_name, method="hs", alpha=0.05, factor_labels=None):
        """
        Perform pairwise t_test with multiple testing corrected p-values

        This uses the formula's model_spec encoding contrast matrix and should
        work for all encodings of a main effect.

        Parameters
        ----------
        term_name : str
            The name of the term for which pairwise comparisons are computed.
            Term names for categorical effects are created by patsy and
            correspond to the main part of the exog names.
        method : str or list of str, optional
            The multiple testing p-value correction to apply. The default is
            'hs'. See stats.multipletesting.
        alpha : float, optional
            The significance level for multiple testing reject decision.
        factor_labels : list of str, optional
            Labels for the factor levels used for pairwise labels. If not
            provided, then the labels from the formula's model_spec are used.

        Returns
        -------
        MultiCompResult
            The results are stored as attributes, the main attributes are the
            following two. Other attributes are added for debugging purposes
            or as background information.

            - result_frame : pandas DataFrame with t_test results and multiple
              testing corrected p-values.
            - contrasts : matrix of constraints of the null hypothesis in the
              t_test.

        Notes
        -----
        Status: experimental. Currently only checked for treatment coding with
        and without specified reference level.

        Currently there are no multiple testing corrected confidence intervals
        available.

        Interaction terms are not supported. If the factor of `term_name` also
        appears in an interaction term, the comparisons use only the
        coefficients of `term_name`, so they depend on the coding of the other
        variables of the interaction. With treatment coding, they compare the
        levels at the reference levels of the other factors. A
        HypothesisTestWarning says so.

        .. versionchanged:: 0.16.0

           A main effect whose factor also appears in an interaction term
           gives a HypothesisTestWarning.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from statsmodels.formula.api import ols

        Days in hospital of kidney patients by duration of treatment (1, 2) and
        weight gain (1, 2, 3), with 10 patients in each cell.

        >>> days = [[0, 2, 1, 3, 0, 2, 0, 5, 6, 8],
        ...         [2, 4, 7, 12, 15, 4, 3, 1, 5, 20],
        ...         [15, 10, 8, 5, 25, 16, 7, 30, 3, 27],
        ...         [0, 1, 1, 0, 4, 2, 7, 4, 0, 3],
        ...         [5, 3, 2, 0, 1, 1, 3, 6, 7, 9],
        ...         [10, 8, 12, 3, 7, 15, 4, 9, 6, 1]]
        >>> data = pd.DataFrame({"Days": np.ravel(days),
        ...                      "Duration": np.repeat([1, 2], 30),
        ...                      "Weight": np.tile(np.repeat([1, 2, 3], 10), 2)})
        >>> res = ols("np.log(Days+1) ~ C(Weight) + C(Duration)", data).fit()
        >>> pw = res.t_test_pairwise("C(Weight)")
        >>> pw.result_frame.loc[:, :"P>|t|"]
                 coef   std err         t         P>|t|
        2-1  0.632315  0.230003  2.749157  8.028083e-03
        3-1  1.302555  0.230003  5.663201  5.331513e-07
        3-2  0.670240  0.230003  2.914044  5.119126e-03
        >>> pw.result_frame.loc[:, "Conf. Int. Low":]
             Conf. Int. Low  Conf. Int. Upp.  pvalue-hs  reject-hs
        2-1        0.171563         1.093067   0.010212       True
        3-1        0.841803         1.763307   0.000002       True
        3-2        0.209488         1.130992   0.010212       True
        """
        res = t_test_pairwise(
            self, term_name, method=method, alpha=alpha, factor_labels=factor_labels
        )
        return res

    def _get_wald_nonlinear(self, func, deriv=None):
        """
        Experimental method for nonlinear prediction and tests

        Parameters
        ----------
        func : callable, f(params)
            Nonlinear function of the estimation parameters. The return of
            the function can be vector valued, i.e., a 1-D array.
        deriv : function or None
            First derivative or Jacobian of func. If deriv is None, then a
            numerical derivative will be used. If func returns a 1-D array,
            then the `deriv` should have rows corresponding to the elements
            of the return of func.

        Returns
        -------
        nl : instance of `NonlinearDeltaCov` with attributes and methods to
            calculate the results for the prediction or tests

        """
        from statsmodels.stats._delta_method import NonlinearDeltaCov

        func_args = None  # TODO: not yet implemented, maybe skip - use partial
        nl = NonlinearDeltaCov(
            func, self.params, self.cov_params(), deriv=deriv, func_args=func_args
        )

        return nl

    def conf_int(self, alpha=0.05):
        """
        Construct confidence interval for the fitted parameters

        Parameters
        ----------
        alpha : float, optional
            The significance level for the confidence interval. The default
            `alpha` = .05 returns a 95% confidence interval.

            .. deprecated:: 0.16.0

               0, 1 and an array with one level for each parameter are
               deprecated and will raise in 0.18.

        Returns
        -------
        ndarray
            Each row contains [lower, upper] limits of the confidence interval
            for the corresponding parameter. The first column contains all
            lower, the second column contains all upper limits.

        Notes
        -----
        The confidence interval is based on the standard normal distribution
        if self.use_t is False. If self.use_t is True, then uses a Student's t
        with self.df_resid_inference (or self.df_resid if df_resid_inference is
        not defined) degrees of freedom.

        Examples
        --------
        >>> import statsmodels.api as sm
        >>> data = sm.datasets.longley.load()
        >>> data.exog = sm.add_constant(data.exog)
        >>> results = sm.OLS(data.endog, data.exog).fit()
        >>> results.conf_int()
                            0             1
        const   -5.496529e+06 -1.467988e+06
        GNPDEFL -1.770290e+02  2.071528e+02
        GNP     -1.115811e-01  3.994274e-02
        UNEMP   -3.125067e+00 -9.153930e-01
        ARMED   -1.517949e+00 -5.485050e-01
        POP     -5.625172e-01  4.603090e-01
        YEAR     7.987875e+02  2.859515e+03

        >>> results.conf_int()[2:4]
                      0         1
        GNP   -0.111581  0.039943
        UNEMP -3.125067 -0.915393
        """
        bse = self.bse

        alpha = _conf_int_alpha(alpha, bse)

        if self.use_t:
            dist = stats.t
            df_resid = getattr(self, "df_resid_inference", self.df_resid)
            q = dist.ppf(1 - alpha / 2, df_resid)
        else:
            dist = stats.norm
            q = dist.ppf(1 - alpha / 2)

        params = self.params
        lower = params - q * bse
        upper = params + q * bse
        return np.asarray(lzip(lower, upper))

    def save(self, fname, remove_data=False):
        """
        Save a pickle of this instance

        Parameters
        ----------
        fname : str or handle
            A string filename or a file handle.
        remove_data : bool, optional
            If False (default), then the instance is pickled without changes.
            If True, then all arrays with length nobs are set to None before
            pickling. See the remove_data method.
            In some cases not all arrays will be set to None.

        Notes
        -----
        If remove_data is true and the model result does not implement a
        remove_data method then this will raise an exception.
        """

        from statsmodels.iolib.smpickle import save_pickle

        if remove_data:
            self.remove_data()

        save_pickle(self, fname)

    @classmethod
    def load(cls, fname):
        """
        Load a pickled results instance

        .. warning::

           Loading pickled models is not secure against erroneous or
           maliciously constructed data. Never unpickle data received from
           an untrusted or unauthenticated source.

        Parameters
        ----------
        fname : str, handle, or pathlib.Path
            A string filename or a file handle.

        Returns
        -------
        Results
            The unpickled results instance.
        """

        from statsmodels.iolib.smpickle import load_pickle

        return load_pickle(fname)

    def remove_data(self):
        """
        Remove data arrays, all nobs arrays from result and model

        This reduces the size of the instance, so it can be pickled with less
        memory. Currently tested for use with predict from an unpickled
        results and model instance.

        .. warning::

           Any data-dependent statistics needed for displaying a model summary
           can be calculated and memoized by calling ``summary()`` prior to
           calling ``remove_data()``. In general, if ``summary()`` is not
           called before ``remove_data()``, ``summary()`` will fail.

        .. warning::

           Since data and some intermediate results have been removed
           calculating new statistics that require them will raise exceptions.
           The exception will occur the first time an attribute is accessed
           that has been set to None.

        Not fully tested for time series models, tsa, and might delete too much
        for prediction or not all that would be possible.

        The lists of arrays to delete are maintained as attributes of
        the result and model instance, except for cached values. These
        lists could be changed before calling remove_data.

        The attributes to remove are named in:

        model._data_attr : arrays attached to both the model instance
            and the results instance with the same attribute name.

        result._data_in_cache : arrays that may exist as values in
            result._cache

        result._data_attr_model : arrays attached to the model
            instance but not to the results instance
        """
        # The cached attributes of the results class itself, and those that a
        # base class marks as data with cached_data. The cached values of the
        # base classes are kept otherwise, so that the statistics computed by
        # summary() before remove_data() remain available. The class
        # dictionaries are read because getattr would call the descriptors.
        cls = self.__class__
        data_attrs = [
            name for name, attr in vars(cls).items() if isinstance(attr, cache_readonly)
        ]
        seen = set(vars(cls))
        for base in cls.__mro__[1:]:
            for name, attr in vars(base).items():
                if name not in seen and isinstance(attr, cached_data):
                    data_attrs.append(name)
            seen.update(vars(base))
        # Delete the cached values. Storing None would not reset them, because
        # cache_readonly caches None like any other value
        for name in data_attrs:
            # results do not have a cache before the first cached value
            getattr(self, "_cache", {}).pop(name, None)

        def wipe(obj, att):
            # get to last element in attribute path
            p = att.split(".")
            att_ = p.pop(-1)
            try:
                obj_ = reduce(getattr, [obj] + p)
                if hasattr(obj_, att_):
                    setattr(obj_, att_, None)
            except AttributeError:
                pass

        model_only = ["model." + i for i in getattr(self, "_data_attr_model", [])]
        model_attr = ["model." + i for i in self.model._data_attr]
        for att in self._data_attr + model_attr + model_only:
            if att in data_attrs:
                # these have been handled above, and trying to call wipe
                # would raise an Exception anyway, so skip these
                continue
            wipe(self, att)

        for key in self._data_in_cache:
            try:
                self._cache.pop(key, None)
            except (AttributeError, KeyError):
                pass

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Before 0.16.0, remove_data stored None in the cache for the values
        # it removed, and cache_readonly computed a value cached as None again.
        # cache_readonly now caches None, so results pickled by an earlier
        # version would read the removed values as None. Dropping them means
        # they are computed again, as before. A new dict is needed because
        # copy.copy passes the __dict__ of the original as state.
        cache = self.__dict__.get("_cache")
        if isinstance(cache, dict) and any(val is None for val in cache.values()):
            self._cache = {key: val for key, val in cache.items() if val is not None}

    def _summary_cache(self, key, compute):
        """
        Compute and memoize a value that must survive remove_data().

        ``cache_readonly`` values are unconditionally cleared by
        ``remove_data()`` (see its docstring), so anything a `summary()`
        (or similar) implementation needs after `remove_data()` has been
        called must be memoized some other way. This stores the result of
        ``compute()`` in a plain dict on the instance, keyed by ``key`` --
        untouched by ``remove_data()`` -- and only calls ``compute()`` the
        first time a given ``key`` is requested.

        Parameters
        ----------
        key : str
            Name under which to cache the computed value.
        compute : callable
            Zero-argument callable that computes the value; only invoked
            on the first call for a given ``key``.

        Returns
        -------
        The cached (or newly computed) value.
        """
        cache = self.__dict__.setdefault("_summary_statistics_cache", {})
        if key not in cache:
            cache[key] = compute()
        return cache[key]


class LikelihoodResultsWrapper(wrap.ResultsWrapper):
    _attrs = {
        "params": "columns",
        "bse": "columns",
        "pvalues": "columns",
        "tvalues": "columns",
        "resid": "rows",
        "fittedvalues": "rows",
        "normalized_cov_params": "cov",
        "cov_params_default": "cov",
    }

    _wrap_attrs = _attrs
    _wrap_methods = {"cov_params": "cov", "conf_int": "columns"}


wrap.populate_wrapper(LikelihoodResultsWrapper, LikelihoodModelResults)


class ResultMixin:

    @cache_readonly
    def df_modelwc(self):
        """Model WC"""
        # collect different ways of defining the number of parameters, used for
        # aic, bic
        k_extra = getattr(self.model, "k_extra", 0)
        if hasattr(self, "df_model"):
            if hasattr(self, "k_constant"):
                hasconst = self.k_constant
            elif hasattr(self, "hasconst"):
                hasconst = self.hasconst
            else:
                # default assumption
                hasconst = 1
            return self.df_model + hasconst + k_extra
        else:
            return self.params.size

    @cache_readonly
    def aic(self):
        """Akaike information criterion"""
        return -2 * self.llf + 2 * (self.df_modelwc)

    @cache_readonly
    def bic(self):
        """Bayesian information criterion"""
        return -2 * self.llf + np.log(self.nobs) * (self.df_modelwc)

    @cache_readonly
    def score_obsv(self):
        """
        Cached Jacobian of log-likelihood

        .. versionchanged:: 0.16.0

           A DataFrame with pandas data for ``OrderedModel``, ``BetaModel`` and
           ``QuantRegSmoothed``. It was an array.
        """
        return self.model.score_obs(self.params)

    @cache_readonly
    def hessv(self):
        """
        Cached Hessian of log-likelihood

        .. versionchanged:: 0.16.0

           A DataFrame with pandas data for ``OrderedModel``, ``BetaModel`` and
           ``QuantRegSmoothed``. It was an array.
        """
        return self.model.hessian(self.params)

    @cache_readonly
    def covjac(self):
        """
        Covariance of parameters based on outer product of jacobian of
        log-likelihood

        .. versionchanged:: 0.16.0

           A DataFrame with pandas data for ``OrderedModel``, ``BetaModel`` and
           ``QuantRegSmoothed``. It was an array.
        """
        #  if not hasattr(self, '_results'):
        #      raise ValueError('need to call fit first')
        #      # self.fit()
        #  self.jacv = jacv = self.jac(self._results.params)
        jacv = self.score_obsv
        return np.linalg.inv(np.dot(jacv.T, jacv))

    @cache_readonly
    def covjhj(self):
        """
        Covariance of parameters based on HJJH

        dot product of Hessian, Jacobian, Jacobian, Hessian of likelihood

        name should be covhjh

        .. versionchanged:: 0.16.0

           A DataFrame with pandas data for ``OrderedModel``, ``BetaModel`` and
           ``QuantRegSmoothed``. It was an array.
        """
        jacv = self.score_obsv
        hessv = self.hessv
        hessinv = np.linalg.inv(hessv)
        #  self.hessinv = hessin = self.cov_params()
        return np.dot(hessinv, np.dot(np.dot(jacv.T, jacv), hessinv))

    @cache_readonly
    def bsejhj(self):
        """
        Standard deviation of parameter estimates based on covHJH

        .. versionchanged:: 0.16.0

           A Series with pandas data for ``OrderedModel``, ``BetaModel`` and
           ``QuantRegSmoothed``. It was an array.
        """
        return np.sqrt(np.diag(self.covjhj))

    @cache_readonly
    def bsejac(self):
        """
        Standard deviation of parameter estimates based on covjac

        .. versionchanged:: 0.16.0

           A Series with pandas data for ``OrderedModel``, ``BetaModel`` and
           ``QuantRegSmoothed``. It was an array.
        """
        return np.sqrt(np.diag(self.covjac))

    def bootstrap(self, nrep=100, method="nm", disp=0, store=1, rng=None):
        """
        Simple bootstrap to get mean and variance of estimator

        See notes

        Parameters
        ----------
        nrep : int, optional
            Number of bootstrap replications.
        method : str, optional
            Optimization method to use.
        disp : bool, optional
            If true, then optimization prints results.
        store : bool, optional
            If true, then parameter estimates for all bootstrap iterations
            are attached in self.bootstrap_results.
        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            If `rng` is None, a new ``Generator`` is created using fresh
            entropy from the operating system. If `rng` is an int or array
            of ints, a new ``Generator`` is created, seeded with `rng`. If
            `rng` is already a ``Generator`` or ``RandomState`` instance,
            that instance is used.

        Returns
        -------
        mean : ndarray
            Mean of parameter estimates over bootstrap replications.
        std : ndarray
            Standard deviation of parameter estimates over bootstrap
            replications.
        results : ndarray
            Parameter estimates for each bootstrap replication.

        Raises
        ------
        NotImplementedError
            If the loglike function was given to the model, as in
            ``GenericLikelihoodModel(endog, exog, loglike=loglike)``. It
            depends only on the parameters and cannot be evaluated on the
            resampled data.

        Notes
        -----
        This was mainly written to compare estimators of the standard errors of
        the parameter estimates.  It uses independent random sampling from the
        original endog and exog, and therefore is only correct if observations
        are independently distributed.

        Arrays in the keyword arguments of the model whose first dimension is
        the number of observations, such as an offset, are resampled with the
        same rows as endog and exog. The names of the extra parameters, given
        as ``extra_params_names`` or added by ``fit``, are copied to the
        models of the replications.

        This will be moved to apply only to models with independently
        distributed observations.

        .. versionchanged:: 0.16.0

           The arrays of the observations in the keyword arguments of the
           model are resampled. Before, they were passed to the models of the
           bootstrap replications unchanged, so that their rows did not match
           those of the resampled endog and exog.

           The names of the extra parameters are copied to the models of the
           replications. Before, these models lacked the extra parameters
           whose names the model class does not set, and their fit failed
           unless the model class defines ``start_params``.
        """
        results = []
        hascloneattr = True if hasattr(self.model, "cloneattr") else False
        for _ in range(nrep):
            rng = check_random_state(rng)
            if isinstance(rng, np.random.Generator):
                rvsind = rng.integers(self.nobs, size=self.nobs)
            else:
                assert isinstance(rng, np.random.RandomState)
                rvsind = rng.randint(self.nobs, size=self.nobs)
            # this needs to set startparam and get other defining attributes
            # need a clone method on model
            if self.exog is not None:
                exog_resamp = self.exog[rvsind, :]
            else:
                exog_resamp = None
            # build auxiliary model and fit
            init_kwds = self.model._get_init_kwds()
            # resample the extra arrays of the observations, such as an offset,
            # with the same rows as endog and exog
            for key, value in init_kwds.items():
                if (
                    isinstance(value, (np.ndarray, pd.Series, pd.DataFrame))
                    and value.ndim > 0
                    and value.shape[0] == self.nobs
                ):
                    if isinstance(value, np.ndarray):
                        init_kwds[key] = value[rvsind]
                    else:
                        init_kwds[key] = value.iloc[rvsind]
            fitmod = self.model.__class__(
                self.endog[rvsind], exog=exog_resamp, **init_kwds
            )
            if "loglike" in vars(self.model) and "loglike" not in vars(fitmod):
                # A loglike function given to GenericLikelihoodModel depends
                # only on params, so that it would give the estimate of the
                # original data in every replication.
                raise NotImplementedError(
                    "bootstrap is not available if the loglike function is "
                    "given to the model, because it cannot be evaluated on "
                    "the resampled data. Subclass GenericLikelihoodModel and "
                    "compute the loglikelihood from endog and exog instead."
                )
            # the names of extra parameters, given as extra_params_names or
            # added by fit, are not constructor arguments of the model
            k_names = len(fitmod.exog_names or [])
            extra_names = self.model.exog_names[k_names:]
            if extra_names:
                # as in fit, extra parameters that the model counts in k_extra
                # are already subtracted from df_resid
                k_counted = getattr(fitmod, "k_extra", 0)
                fitmod._set_extra_params_names(extra_names)
                fitmod.df_resid += k_counted
            if hascloneattr:
                for attr in self.model.cloneattr:
                    setattr(fitmod, attr, getattr(self.model, attr))

            fitres = fitmod.fit(method=method, disp=disp)
            results.append(fitres.params)
        results = np.array(results)
        if store:
            self.bootstrap_results = results
        return results.mean(0), results.std(0), results

    def get_nlfun(self, fun):
        """Get delta-method function for nonlinear tests, not implemented"""
        # I think this is supposed to get the delta method that is currently
        # in miscmodels count (as part of Poisson example)
        raise NotImplementedError


class _LLRMixin:
    """Mixin class for Null model and likelihood ratio"""

    # methods copied from DiscreteResults, adjusted pseudo R2

    @_returns_python_scalars
    def pseudo_rsquared(self, kind="mcf"):
        """McFadden's pseudo-R-squared. `1 - (llf / llnull)`"""
        kind = kind.lower()
        if kind.startswith("mcf"):
            prsq = 1 - np.divide(self.llf, self.llnull)
        elif kind.startswith("cox") or kind in ["cs", "lr"]:
            prsq = 1 - np.exp((self.llnull - self.llf) * (2 / self.nobs))
        else:
            raise ValueError("only McFadden and Cox-Snell are available")
        return prsq

    @cache_readonly
    def llr(self):
        """Likelihood ratio chi-squared statistic; `-2*(llnull - llf)`"""
        return -2 * (self.llnull - self.llf)

    @cache_readonly
    def llr_pvalue(self):
        """
        The chi-squared probability of getting a log-likelihood ratio
        statistic greater than llr.  llr has a chi-squared distribution
        with degrees of freedom `df_model`
        """
        # see also RegressionModel compare_lr_test
        llr = self.llr
        df_full = self.df_resid
        df_restr = self.df_resid_null
        lrdf = df_restr - df_full
        self.df_lr_null = lrdf
        return stats.distributions.chi2.sf(llr, lrdf)

    def set_null_options(self, llnull=None, attach_results=True, **kwargs):
        """
        Set the fit options for the Null (constant-only) model

        This resets the cache for related attributes which is potentially
        fragile. This only sets the option, the null model is estimated
        when llnull is accessed, if llnull is not yet in cache.

        Parameters
        ----------
        llnull : float, optional
            If llnull is not None, then the value will be directly assigned to
            the cached attribute "llnull".
        attach_results : bool, optional
            Sets an internal flag whether the results instance of the null
            model should be attached. By default without calling this method,
            the null model results are not attached and only the loglikelihood
            value llnull is stored.
        **kwargs
            Additional keyword arguments used as fit keyword arguments for the
            null model. These override the model default values.

        Notes
        -----
        Modifies attributes of this instance, and so has no return.
        """
        # reset cache, note we need to add here anything that depends on
        # llnull or the null model. If something is missing, then the attribute
        # might be incorrect.
        self._cache.pop("llnull", None)
        self._cache.pop("llr", None)
        self._cache.pop("llr_pvalue", None)
        self._cache.pop("prsquared", None)
        if hasattr(self, "res_null"):
            del self.res_null

        if llnull is not None:
            self._cache["llnull"] = llnull
        self._attach_nullmodel = attach_results
        self._optim_kwds_null = kwargs

    @cache_readonly
    def llnull(self):
        """Value of the constant-only loglikelihood"""
        model = self.model
        kwds = model._get_init_kwds().copy()
        for key in getattr(model, "_null_drop_keys", []):
            del kwds[key]
        mod_null = model.__class__(model.endog, np.ones(self.nobs), **kwds)
        # TODO: consider catching and warning on convergence failure?
        # in the meantime, try hard to converge. see
        # TestPoissonConstrained1a.test_smoke

        optim_kwds = getattr(self, "_optim_kwds_null", {}).copy()

        if "start_params" in optim_kwds:
            # user provided
            sp_null = optim_kwds.pop("start_params")
        elif hasattr(model, "_get_start_params_null"):
            # get moment estimates if available
            sp_null = model._get_start_params_null()
        else:
            sp_null = None

        opt_kwds = dict(method="bfgs", warn_convergence=False, maxiter=10000, disp=0)
        opt_kwds.update(optim_kwds)

        if optim_kwds:
            res_null = mod_null.fit(start_params=sp_null, **opt_kwds)
        else:
            # this should be a reasonably method case across versions
            res_null = mod_null.fit(
                start_params=sp_null,
                method="nm",
                warn_convergence=False,
                maxiter=10000,
                disp=0,
            )
            res_null = mod_null.fit(
                start_params=res_null.params,
                method="bfgs",
                warn_convergence=False,
                maxiter=10000,
                disp=0,
            )

        if getattr(self, "_attach_nullmodel", False) is not False:
            self.res_null = res_null

        self.k_null = len(res_null.params)
        self.df_resid_null = res_null.df_resid
        return res_null.llf


class GenericLikelihoodModelResults(LikelihoodModelResults, ResultMixin):
    """
    A results class for the discrete dependent variable models

    Parameters
    ----------
    model : GenericLikelihoodModel instance
        The fitted model instance.
    mlefit : LikelihoodModelResults instance
        This contains the numerical optimization results as returned by
        LikelihoodModel.fit(), in a superclass of GenericLikelihoodModels.

    Attributes
    ----------
    aic : float
        Akaike information criterion.  -2*(`llf` - p) where p is the number
        of regressors including the intercept.
    bic : float
        Bayesian information criterion. -2*`llf` + ln(`nobs`)*p where p is the
        number of regressors including the intercept.
    bse : ndarray
        The standard errors of the coefficients.
    df_resid : float
        See model definition.
    df_model : float
        See model definition.
    fittedvalues : ndarray
        Linear predictor XB.
    llf : float
        Value of the loglikelihood
    llnull : float
        Value of the constant-only loglikelihood
    llr : float
        Likelihood ratio chi-squared statistic; -2*(`llnull` - `llf`)
    llr_pvalue : float
        The chi-squared probability of getting a log-likelihood ratio
        statistic greater than llr.  llr has a chi-squared distribution
        with degrees of freedom `df_model`.
    prsquared : float
        McFadden's pseudo-R-squared. 1 - (`llf`/`llnull`)
    """

    def __init__(self, model, mlefit):
        self.model = model
        self.endog = model.endog
        self.exog = model.exog
        self.nobs = model.endog.shape[0]
        # Does not call Results.__init__, so set these directly; needed for
        # remove_data() to work (it assumes both attributes exist).
        self._data_attr = ["endog", "exog"]
        self._data_in_cache = ["fittedvalues", "resid", "wresid"]

        # TODO: possibly move to model.fit()
        #       and outsource together with patching names
        k_extra = getattr(self.model, "k_extra", 0)
        if hasattr(model, "df_model") and not np.isnan(model.df_model):
            self.df_model = model.df_model
        else:
            df_model = len(mlefit.params) - self.model.k_constant - k_extra
            self.df_model = df_model
            # retrofitting the model, used in t_test TODO: check design
            self.model.df_model = df_model

        if hasattr(model, "df_resid") and not np.isnan(model.df_resid):
            self.df_resid = model.df_resid
        else:
            self.df_resid = self.endog.shape[0] - self.df_model - k_extra
            # retrofitting the model, used in t_test TODO: check design
            self.model.df_resid = self.df_resid

        self._cache = {}
        self.__dict__.update(mlefit.__dict__)

        k_params = len(mlefit.params)
        # checks mainly for adding new models or subclassing

        if self.df_model + self.model.k_constant + k_extra != k_params:
            warnings.warn(
                "df_model + k_constant + k_extra differs from k_params",
                UserWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        if self.df_resid != self.nobs - k_params:
            warnings.warn(
                "df_resid differs from nobs - k_params",
                stacklevel=_stacklevel_outside_statsmodels(),
            )

    def get_prediction(
        self,
        exog=None,
        which="mean",
        transform=True,
        row_labels=None,
        average=False,
        agg_weights=None,
        **kwargs,
    ):
        """
        Compute prediction results when endpoint transformation is valid

        Parameters
        ----------
        exog : array_like, optional
            The values for which you want to predict. If None, then the
            model's exog together with the offset and exposure stored in
            the model are used, as in ``predict``. If exog is given, then
            the stored offset and exposure are not used unless they are
            passed explicitly.

            .. versionchanged:: 0.16.0

               Without exog, the stored offset and exposure are now used.
        which : str, optional
            Which statistic is to be predicted. Default is "mean".
            The available statistics and options depend on the model.
            See the model.predict docstring.
        transform : bool, optional
            If the model was fit via a formula, do you want to pass
            exog through the formula. Default is True. E.g., if you fit
            a model y ~ log(x1) + log(x2), and transform is True, then
            you can pass a data structure that contains x1 and x2 in
            their original form. Otherwise, you'd need to log the data
            first.
        row_labels : list of str or None, optional
            If row_labels are provided, then they will replace the generated
            labels.
        average : bool, optional
            If average is True, then the mean prediction is computed, that is,
            predictions are computed for individual exog and then the average
            over observation is used.
            If average is False, then the results are the predictions for all
            observations, i.e., same length as ``exog``.

            .. versionchanged:: 0.16.0

               The average of a statistic with one value for each
               observation has shape (1,). It was a scalar.
        agg_weights : ndarray, optional
            Aggregation weights, only used if average is True.
            The weights are not normalized.
        **kwargs
            Some models can take additional keyword arguments, such as offset,
            exposure or additional exog in multi-part models like zero inflated
            models.
            See the predict method of the model for the details.

        Returns
        -------
        prediction_results : PredictionResults
            The prediction results instance contains prediction and prediction
            variance and can on demand calculate confidence intervals and
            summary dataframe for the prediction.

        Notes
        -----
        Status: new in 0.14, experimental

        The confidence intervals use the t distribution if ``use_t`` is True,
        with ``df_resid_inference`` degrees of freedom if the results have it
        (``n_groups - 1`` with ``cov_type="cluster"``, for example) and
        ``df_resid`` otherwise. They use the normal distribution if ``use_t``
        is False, if ``average`` is True and if ``which`` is not "mean" or
        "linear".

        .. versionchanged:: 0.16.0

           The t distribution uses ``df_resid_inference`` instead of
           ``df_resid`` if the results have it.

        .. versionchanged:: 0.16.0

           ``average`` and ``agg_weights`` are used with ``which="linear"``.
           They were ignored.
        """
        from statsmodels.base._prediction_inference import get_prediction

        pred_kwds = kwargs

        res = get_prediction(
            self,
            exog=exog,
            which=which,
            transform=transform,
            row_labels=row_labels,
            average=average,
            agg_weights=agg_weights,
            pred_kwds=pred_kwds,
        )
        return res

    def summary(self, yname=None, xname=None, title=None, alpha=0.05):
        """
        Summarize the Regression Results

        Parameters
        ----------
        yname : str, optional
            Default is `y`
        xname : list of str, optional
            Names for the exogenous variables, default is "var_xx".
            Must match the number of parameters in the model
        title : str, optional
            Title for the top table. If not None, then this replaces the
            default title
        alpha : float, optional
            significance level for the confidence intervals

        Returns
        -------
        smry : Summary instance
            this holds the summary tables and text, which can be printed or
            converted to various output formats.

        See Also
        --------
        statsmodels.iolib.summary.Summary : class to hold summary results
        """

        top_left = [
            ("Dep. Variable:", None),
            ("Model:", None),
            ("Method:", ["Maximum Likelihood"]),
            ("Date:", None),
            ("Time:", None),
            ("No. Observations:", None),
            ("Df Residuals:", None),
            ("Df Model:", None),
        ]

        top_right = [
            ("Log-Likelihood:", None),
            ("AIC:", [f"{self.aic:#8.4g}"]),
            ("BIC:", [f"{self.bic:#8.4g}"]),
        ]

        if title is None:
            title = self.model.__class__.__name__ + " " + "Results"

        # create summary table instance
        from statsmodels.iolib.summary import Summary

        smry = Summary()
        smry.add_table_2cols(
            self,
            gleft=top_left,
            gright=top_right,
            yname=yname,
            title=title,
        )
        smry.add_table_params(
            self, yname=yname, xname=xname, alpha=alpha, use_t=self.use_t
        )

        return smry
