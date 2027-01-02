# Splitting out maringal effects to see if they can be generalized

from statsmodels.compat.python import lzip

import warnings

import numpy as np
from scipy.stats import norm

from statsmodels.stats.weightstats import DescrStatsW
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._validation import array_like, string_like
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels
from statsmodels.tools.tools import nan_dot

# margeff helper functions ####


def _check_margeff_args(at, method):
    """
    Checks valid options for margeff

    Parameters
    ----------
    at : str
        Value of the `at` option for marginal effects. See `get_margeff`
        for the allowed values. The case is ignored.
    method : str
        Value of the `method` option for marginal effects. See
        `get_margeff` for the allowed values. The case is ignored.

    Returns
    -------
    at : str
        The value of `at` in lower case.
    method : str
        The value of `method` in lower case.

    Raises
    ------
    TypeError
        If `at` or `method` is not a string.
    ValueError
        If `at` or `method` is not one of the allowed values.
    """
    at = string_like(at, "at", options=("overall", "mean", "median", "zero", "all"))
    method = string_like(method, "method", options=("dydx", "eyex", "dyex", "eydx"))
    return at, method


def _check_discrete_args(at, method):
    """
    Checks the arguments for margeff if the exogenous variables are discrete.

    Parameters
    ----------
    at : str
        Value of the `at` option for marginal effects. See `get_margeff`
        for the allowed values.
    method : str
        Value of the `method` option for marginal effects. See
        `get_margeff` for the allowed values.

    Raises
    ------
    ValueError
        If `method` is "dyex" or "eyex", or if `at` is "median" or "zero",
        none of which are valid for discrete variables.
    """
    if method in ["dyex", "eyex"]:
        raise ValueError(f"{method} not allowed for discrete variables")
    if at in ["median", "zero"]:
        raise ValueError(f"{at} not allowed for discrete variables")


def _get_const_index(exog):
    """
    Returns a boolean array of non-constant column indices in exog and
    a scalar array of where the constant is or None

    Parameters
    ----------
    exog : ndarray
        Two-dimensional array of exogenous regressors.

    Returns
    -------
    effects_idx : ndarray
        Boolean array that is True for columns of `exog` that are not
        constant.
    const_idx : ndarray or None
        Array containing the column index of the constant column, or None
        if `exog` does not contain a constant column.
    """
    effects_idx = exog.var(0) != 0
    if np.any(~effects_idx):
        const_idx = np.where(~effects_idx)[0]
    else:
        const_idx = None
    return effects_idx, const_idx


def _isdummy(X):
    """
    Given an array X, returns the column indices for the dummy variables.

    Parameters
    ----------
    X : array_like
        A 2d array of numbers.

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.discrete.discrete_margins import _isdummy
    >>> rng = np.random.default_rng(12345)
    >>> X = rng.integers(0, 2, size=(15,5)).astype(float)
    >>> X[:,1:3] = rng.standard_normal((15,2))
    >>> ind = _isdummy(X)
    >>> ind
    array([0, 3, 4])
    """
    X = np.asarray(X)
    max = np.max(X, axis=0) == 1
    min = np.min(X, axis=0) == 0
    remainder = np.all(X % 1.0 == 0, axis=0)
    ind = min & max & remainder
    return np.where(ind)[0]


def _get_dummy_index(X, const_idx):
    """
    Returns the column indices of dummy variables in `X`.

    Parameters
    ----------
    X : array_like
        A 2d array of numbers.
    const_idx : ndarray or None
        Unused. Present for a consistent signature with
        `_get_count_index`.

    Returns
    -------
    dummy_ind : ndarray or None
        Column indices of the dummy variables in `X`, or None if `X`
        contains no dummy variables.
    dummy : bool
        True if `X` contains at least one dummy variable.
    """
    dummy_ind = _isdummy(X)
    dummy = True

    if dummy_ind.size == 0:  # do not waste your time
        dummy = False
        dummy_ind = None  # this gets passed to stand err func
    return dummy_ind, dummy


def _iscount(X):
    """
    Given an array X, returns the column indices for count variables.

    Parameters
    ----------
    X : array_like
        A 1d or 2d array of numbers

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.discrete.discrete_margins import _iscount
    >>> rng = np.random.default_rng(12345)
    >>> X = rng.integers(0, 10, size=(15,5)).astype(float)
    >>> X[:,1:3] = rng.standard_normal((15,2))
    >>> ind = _iscount(X)
    >>> ind
    array([0, 3, 4])
    """
    X = np.asarray(X)
    remainder = np.logical_and(
        np.logical_and(np.all(X % 1.0 == 0, axis=0), X.var(0) != 0),
        np.all(X >= 0, axis=0),
    )
    dummy = _isdummy(X)
    remainder = np.where(remainder)[0].tolist()
    for idx in dummy:
        remainder.remove(idx)
    return np.array(remainder)


def _get_count_index(X, const_idx):
    """
    Returns the column indices of count variables in `X`.

    Parameters
    ----------
    X : array_like
        A 1d or 2d array of numbers.
    const_idx : ndarray or None
        Unused. Present for a consistent signature with
        `_get_dummy_index`.

    Returns
    -------
    count_ind : ndarray or None
        Column indices of the count variables in `X`, or None if `X`
        contains no count variables.
    count : bool
        True if `X` contains at least one count variable.
    """
    count_ind = _iscount(X)
    count = True

    if count_ind.size == 0:  # do not waste your time
        count = False
        count_ind = None  # for stand err func
    return count_ind, count


def _get_margeff_exog(exog, at, atexog, ind, weights=None):
    """
    Builds the exog array at which marginal effects are evaluated.

    Parameters
    ----------
    exog : ndarray
        Exogenous regressors as a 2-dimensional array.
    at : str
        One of "overall", "mean", "median", "zero", or "all". See
        `get_margeff` for details. Only "mean", "median", and "zero" have
        an effect here.
    atexog : dict or array_like, optional
        User-supplied values to substitute into `exog` before applying
        `at`. If a dict, keys are the zero-indexed columns of `exog` and
        values are the replacement values, which are also used if `at` is
        "zero". If array_like, it replaces `exog` outright, a 1-dim array is
        a single observation.
    ind : ndarray
        Boolean array that is True for the non-constant columns of
        `exog`. Used when `at` is "zero" to leave the constant column
        equal to one.
    weights : ndarray or None, optional
        Frequency weights of the observations, used for the mean and the
        median.
        None gives every observation the same weight.

    Returns
    -------
    exog : ndarray
        The exogenous regressors evaluated at the requested `at` option.
    """
    if atexog is not None:  # user supplied
        if isinstance(atexog, dict):
            # assumes values are singular or of len(exog)
            for key in atexog:
                exog[:, key] = atexog[key]
        else:
            atexog = np.atleast_2d(array_like(atexog, "atexog", maxdim=2))
            if atexog.shape[1] != exog.shape[1]:
                raise ValueError(
                    "atexog does not have the same number of variables as exog"
                )
            exog = atexog

    # NOTE: we should fill in atexog after we process at
    if at == "mean":
        exog = np.atleast_2d(np.average(exog, axis=0, weights=weights))
    elif at == "median":
        if weights is None:
            exog = np.atleast_2d(np.median(exog, axis=0))
        else:
            # the median of the data with each row repeated by its weight, a
            # row with zero weight is not in these data
            keep = weights > 0
            descr = DescrStatsW(exog[keep], weights=weights[keep])
            exog = descr.quantile([0.5], return_pandas=False)
    elif at == "zero":
        exog = np.zeros((1, exog.shape[1]))
        exog[0, ~ind] = 1
        if isinstance(atexog, dict):
            for key in atexog:
                exog[:, key] = atexog[key]
    return exog


def _get_count_effects(effects, exog, count_ind, method, model, params):
    """
    If there's a count variable, the predicted difference is taken by
    subtracting one and adding one to exog then averaging the difference

    Parameters
    ----------
    effects : ndarray
        Marginal effects to be updated in place for the count columns.
    exog : ndarray
        Exogenous regressors at which the effects are evaluated.
    count_ind : array_like of int
        Column indices of `exog` that are count variables.
    method : str
        One of "dydx", "eyex", "dyex", or "eydx". See `get_margeff` for
        details.
    model : model instance
        The fitted model whose `predict` method is used to compute the
        effect.
    params : ndarray
        Estimated model parameters.

    Returns
    -------
    effects : ndarray
        The `effects` array with the columns in `count_ind` replaced by
        the count marginal effects.
    """
    # this is the index for the effect and the index for count col in exog
    for i in count_ind:
        exog0 = exog.copy()
        exog0[:, i] -= 1
        effect0 = model.predict(params, exog0)
        exog0[:, i] += 2
        effect1 = model.predict(params, exog0)
        # NOTE: done by analogy with dummy effects but untested bc
        # stata does not handle both count and eydx anywhere
        if "ey" in method:
            effect0 = np.log(effect0)
            effect1 = np.log(effect1)
        effects[:, i] = (effect1 - effect0) / 2
    return effects


def _get_dummy_effects(effects, exog, dummy_ind, method, model, params):
    """
    If there's a dummy variable, the predicted difference is taken at
    0 and 1

    Parameters
    ----------
    effects : ndarray
        Marginal effects to be updated in place for the dummy columns.
    exog : ndarray
        Exogenous regressors at which the effects are evaluated.
    dummy_ind : array_like of int
        Column indices of `exog` that are dummy variables.
    method : str
        One of "dydx", "eyex", "dyex", or "eydx". See `get_margeff` for
        details.
    model : model instance
        The fitted model whose `predict` method is used to compute the
        effect.
    params : ndarray
        Estimated model parameters.

    Returns
    -------
    effects : ndarray
        The `effects` array with the columns in `dummy_ind` replaced by
        the dummy marginal effects.
    """
    # this is the index for the effect and the index for dummy col in exog
    for i in dummy_ind:
        exog0 = exog.copy()  # only copy once, can we avoid a copy?
        exog0[:, i] = 0
        effect0 = model.predict(params, exog0)
        # fittedvalues0 = np.dot(exog0,params)
        exog0[:, i] = 1
        effect1 = model.predict(params, exog0)
        if "ey" in method:
            effect0 = np.log(effect0)
            effect1 = np.log(effect1)
        effects[:, i] = effect1 - effect0
    return effects


def _effects_at(effects, at, weights=None):
    """
    Reduces `effects` according to the `at` option.

    Parameters
    ----------
    effects : ndarray
        Marginal effects with observations in rows.
    at : str
        One of "overall", "mean", "median", "zero", or "all". See
        `get_margeff` for details.
    weights : ndarray or None, optional
        Frequency weights of the observations, used for the average if
        `at` is "overall".
        None gives every observation the same weight.

    Returns
    -------
    ndarray
        `effects` unchanged if `at` is "all", averaged over observations
        if `at` is "overall", or the single row of `effects` otherwise.
    """
    if at == "all":
        return effects
    elif at == "overall":
        return np.average(effects, axis=0, weights=weights)
    else:
        return effects[0, :]


def _margeff_cov_params_dummy(
    model, cov_margins, params, exog, dummy_ind, method, J, weights=None
):
    r"""
    Returns the Jacobian for discrete regressors for use in margeff_cov_params.

    For discrete regressors the marginal effect is

    \Delta F = F(XB) | d = 1 - F(XB) | d = 0

    The row of the Jacobian for this variable is given by

    f(XB)*X | d = 1 - f(XB)*X | d = 0

    Where F is the default prediction of the model.

    Parameters
    ----------
    model : model instance
        The model that returned the fitted results. Its
        `_derivative_predict` method is used to compute the Jacobian.
    cov_margins : ndarray
        Jacobian of the marginal effects with respect to the parameters,
        updated in place for the columns in `dummy_ind`.
    params : ndarray
        Estimated model parameters.
    exog : ndarray
        Exogenous regressors at which the Jacobian is evaluated.
    dummy_ind : array_like of int
        Column indices of `exog` that are dummy variables.
    method : str
        One of "dydx", "eyex", "dyex", or "eydx". See `get_margeff` for
        details.
    J : int
        The number of response categories of the model. This is 1 except
        for multinomial and ordinal models.
    weights : ndarray or None, optional
        Frequency weights of the observations, used for the average over
        the rows of `exog`.
        None gives every observation the same weight.

    Returns
    -------
    cov_margins : ndarray
        The `cov_margins` array with the rows for `dummy_ind` replaced by
        the Jacobian for the dummy variables.
    """
    for i in dummy_ind:
        exog0 = exog.copy()
        exog1 = exog.copy()
        exog0[:, i] = 0
        exog1[:, i] = 1
        dfdb0 = model._derivative_predict(params, exog0, method)
        dfdb1 = model._derivative_predict(params, exog1, method)
        dfdb = np.average(dfdb1 - dfdb0, axis=0, weights=weights)
        if J > 1:
            # the effects are stacked by choice, K per choice
            K = cov_margins.shape[0] // J
            cov_margins[i::K, :] = dfdb
        else:
            # dfdb could be too short if there are extra params, k_extra > 0
            cov_margins[i, : len(dfdb)] = dfdb  # how each F changes with change in B
    return cov_margins


def _margeff_cov_params_count(
    model, cov_margins, params, exog, count_ind, method, J, weights=None
):
    r"""
    Returns the Jacobian for discrete regressors for use in margeff_cov_params.

    For discrete regressors the marginal effect is

    \Delta F = F(XB) | d += 1 - F(XB) | d -= 1

    The row of the Jacobian for this variable is given by

    (f(XB)*X | d += 1 - f(XB)*X | d -= 1) / 2

    where F is the default prediction for the model.

    Parameters
    ----------
    model : model instance
        The model that returned the fitted results. Its
        `_derivative_predict` method is used to compute the Jacobian.
    cov_margins : ndarray
        Jacobian of the marginal effects with respect to the parameters,
        updated in place for the columns in `count_ind`.
    params : ndarray
        Estimated model parameters.
    exog : ndarray
        Exogenous regressors at which the Jacobian is evaluated.
    count_ind : array_like of int
        Column indices of `exog` that are count variables.
    method : str
        One of "dydx", "eyex", "dyex", or "eydx". See `get_margeff` for
        details.
    J : int
        The number of response categories of the model. This is 1 except
        for multinomial and ordinal models.
    weights : ndarray or None, optional
        Frequency weights of the observations, used for the average over
        the rows of `exog`.
        None gives every observation the same weight.

    Returns
    -------
    cov_margins : ndarray
        The `cov_margins` array with the rows for `count_ind` replaced by
        the Jacobian for the count variables.
    """
    for i in count_ind:
        exog0 = exog.copy()
        exog0[:, i] -= 1
        dfdb0 = model._derivative_predict(params, exog0, method)
        exog0[:, i] += 2
        dfdb1 = model._derivative_predict(params, exog0, method)
        dfdb = np.average(dfdb1 - dfdb0, axis=0, weights=weights) / 2
        if J > 1:
            # the effects are stacked by choice, K per choice
            K = cov_margins.shape[0] // J
            cov_margins[i::K, :] = dfdb
        else:
            # dfdb could be too short if there are extra params, k_extra > 0
            cov_margins[i, : len(dfdb)] = dfdb  # how each F changes with change in B
    return cov_margins


def margeff_cov_params(
    model,
    params,
    exog,
    cov_params,
    at,
    derivative,
    dummy_ind,
    count_ind,
    method,
    J,
    weights=None,
):
    """
    Computes the variance-covariance of marginal effects by the delta method.

    Parameters
    ----------
    model : model instance
        The model that returned the fitted results. Its
        `_derivative_predict` method is used for computing the Jacobian of
        discrete variables in dummy_ind and count_ind
    params : ndarray
        estimated model parameters
    exog : ndarray
        exogenous variables at which to calculate the derivative
    cov_params : array_like
        The variance-covariance of the parameters
    at : {"overall", "mean", "median", "zero", "all"}
       Options are:

        - 'overall', The average of the marginal effects at each
          observation.
        - 'mean', The marginal effects at the mean of each regressor.
        - 'median', The marginal effects at the median of each regressor.
        - 'zero', The marginal effects at zero for each regressor.
        - 'all', The marginal effects at each observation.

        Only overall has any effect here.

    derivative : callable or array_like
        If callable, it returns the marginal effects of the model with
        respect to the exogenous variables evaluated at exog. Expected to be
        called derivative(params, exog, method). This will be numerically
        differentiated. Otherwise, it can be the Jacobian of the marginal
        effects with respect to the parameters.
    dummy_ind : array_like of int or None
        Indices of the columns of exog that contain dummy variables. If None,
        then there are no dummy variables.
    count_ind : array_like of int or None
        Indices of the columns of exog that contain count variables. If None,
        then there are no count variables.
    method : {"dydx", "eyex", "dyex", "eydx"}
        Method to use for the marginal effect. See `get_margeff` for details.
    J : int
        The number of response categories of the model. This is 1 except
        for multinomial and ordinal models.
    weights : ndarray or None, optional
        Frequency weights of the observations, used for the average if
        `at` is "overall".
        None gives every observation the same weight.

    Returns
    -------
    ndarray
        The covariance of the marginal effects.

    Notes
    -----
    For continuous regressors, the variance-covariance is given by

    Asy. Var[MargEff] = [d margeff / d params] V [d margeff / d params]'

    where V is the parameter variance-covariance.

    The outer Jacobians are computed via numerical differentiation if
    derivative is a function. For ``at="overall"`` the average of the
    marginal effects is differentiated, so that the Jacobian has shape
    (k_effects, k_params) and its size does not depend on the number of
    observations.
    """
    if callable(derivative):
        from statsmodels.tools.numdiff import approx_fprime_cs

        params = params.ravel("F")  # for Multinomial
        if at == "overall":
            # Differentiate the average marginal effect directly instead of
            # averaging the Jacobian of the effect at each observation, which
            # would have shape (k_effects, nobs, k_params), GH#4158.
            def func(params, exog, method):
                effects = derivative(params, exog, method)
                return np.average(effects, axis=0, weights=weights)

        else:
            func = derivative
        try:
            jacobian_mat = approx_fprime_cs(params, func, args=(exog, method))
        except TypeError:  # norm.cdf does not take complex values
            from statsmodels.tools.numdiff import EPS, approx_fprime

            # The default step, EPS**0.5 * max(abs(params), 0.1), is too large
            # for a small parameter of a regressor with large values. The
            # standard error of such a parameter is very small. A parameter
            # that is fixed has a standard error of 0 or nan.
            bse = np.sqrt(np.abs(np.diag(cov_params)))
            floor = np.where(bse > 0, np.minimum(1000 * bse, 0.1), 0.1)
            epsilon = EPS**0.5 * np.maximum(np.abs(params), floor)
            jacobian_mat = approx_fprime(
                params, func, epsilon=epsilon, args=(exog, method)
            )
        if at != "overall":
            jacobian_mat = jacobian_mat.squeeze()  # exog was 2d row vector
        if dummy_ind is not None:
            jacobian_mat = _margeff_cov_params_dummy(
                model, jacobian_mat, params, exog, dummy_ind, method, J, weights
            )
        if count_ind is not None:
            jacobian_mat = _margeff_cov_params_count(
                model, jacobian_mat, params, exog, count_ind, method, J, weights
            )
    else:
        jacobian_mat = derivative

    # NOTE: this will not go through for at == 'all'
    # the covariance of a dispersion parameter fixed at 0 is nan
    return nan_dot(nan_dot(jacobian_mat, cov_params), jacobian_mat.T)


def margeff_cov_with_se(
    model,
    params,
    exog,
    cov_params,
    at,
    derivative,
    dummy_ind,
    count_ind,
    method,
    J,
    weights=None,
):
    """
    See margeff_cov_params.

    Same function but returns both the covariance of the marginal effects
    and their standard errors.

    Returns
    -------
    cov_me : ndarray
        The covariance of the marginal effects.
    se : ndarray
        The standard errors of the marginal effects, the square root of
        the diagonal of `cov_me`.
    """
    cov_me = margeff_cov_params(
        model,
        params,
        exog,
        cov_params,
        at,
        derivative,
        dummy_ind,
        count_ind,
        method,
        J,
        weights=weights,
    )
    return cov_me, np.sqrt(np.diag(cov_me))


def margeff():
    """
    Placeholder that is not implemented.

    .. deprecated:: 0.16.0

       ``margeff`` has never been implemented, it only raises. It will be
       removed after statsmodels 0.18 is released. Use the ``get_margeff``
       method of the results of a discrete model.

    Raises
    ------
    NotImplementedError
        Always.
    """
    warnings.warn(
        "margeff is a placeholder that is not implemented. It is deprecated "
        "and will be removed after statsmodels 0.18 is released. Use the "
        "get_margeff method of the results of a discrete model.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    raise NotImplementedError


def _k_choices(model):
    # The number of columns of the marginal effects: J of a multinomial
    # model, k_levels of an ordinal model, and 1 for other models.
    if hasattr(model, "J"):
        return int(model.J)
    return int(getattr(model, "k_levels", 1))


def _check_at_is_all(method):
    """
    Raises if the marginal effects were computed with `at="all"`.

    Parameters
    ----------
    method : dict
        The `margeff_options` dict of the `DiscreteMargins` instance,
        which contains the `at` option used to compute the effects.

    Raises
    ------
    ValueError
        If ``method["at"]`` is "all".
    """
    if method["at"] == "all":
        raise ValueError(
            "Only margeff are available when `at` is "
            "'all'. Please input specific points if you would "
            "like to do inference."
        )


_transform_names = dict(
    dydx="dy/dx", eyex="d(lny)/d(lnx)", dyex="dy/d(lnx)", eydx="d(lny)/dx"
)


class Margins:
    """
    Mostly a do nothing class. Lays out the methods expected of a sub-class.

    This is just a sketch of what we may want out of a general margins class.
    I (SS) need to look at details of other models.

    .. deprecated:: 0.16.0

       ``Margins`` is not used by any model and cannot be used directly, since
       its ``get_margeff`` calls itself. It will be removed after
       statsmodels 0.18 is released. Use the ``get_margeff`` method of the
       results of a discrete model, which returns a ``DiscreteMargins``
       instance.
    """

    def __init__(self, results, get_margeff, derivative, dist=None, margeff_args=()):
        warnings.warn(
            "Margins is a sketch that is not used by any model. It is "
            "deprecated and will be removed after statsmodels 0.18 is "
            "released. Use the get_margeff method of the results of a "
            "discrete model.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        self._cache = {}
        self.results = results
        self.dist = dist
        self.get_margeff(margeff_args)

    def _reset(self):
        self._cache = {}

    def get_margeff(self, *args, **kwargs):
        self._reset()
        self.margeff = self.get_margeff(*args)

    @cache_readonly
    def tvalues(self):
        raise NotImplementedError

    @cache_readonly
    def cov_margins(self):
        raise NotImplementedError

    @cache_readonly
    def margins_se(self):
        raise NotImplementedError

    def summary_frame(self):
        raise NotImplementedError

    @cache_readonly
    def pvalues(self):
        raise NotImplementedError

    def conf_int(self, alpha=0.05):
        raise NotImplementedError

    def summary(self, alpha=0.05):
        raise NotImplementedError


# class DiscreteMargins(Margins):
class DiscreteMargins:
    """
    Get marginal effects of a Discrete Choice model

    Parameters
    ----------
    results : DiscreteResults instance
        The results instance of a fitted discrete choice model
    args : tuple
        Args are passed to `get_margeff`. This is the same as
        results.get_margeff. See there for more information.
    kwargs : dict, optional
        Keyword args are passed to `get_margeff`. This is the same as
        results.get_margeff. See there for more information.
    weights : ndarray, optional
        Frequency weights of the observations of the model. They are used for
        the averages over the observations and for the mean and the median of
        the regressors, but not if `atexog` replaces the exog of the model.

        .. versionadded:: 0.16.0

    Attributes
    ----------
    margeff : ndarray
        The marginal effects of the variables that are not constant. The shape
        is (k_effects,), or (k_effects, k_choices) for multinomial models and
        OrderedModel, with one column per choice or level of endog. If
        `at` is "all", then the shape has the number of observations as
        additional first dimension.
    margeff_se : ndarray
        The standard errors of the marginal effects, with the same shape as
        `margeff`. It is not available if `at` is "all".
    margeff_cov : ndarray
        The covariance matrix of the marginal effects, which is stacked by
        choice for multinomial models and OrderedModel. It is not available
        if `at` is "all".
    """

    def __init__(self, results, args, kwargs=None, weights=None):
        kwargs = {} if kwargs is None else kwargs
        self._cache = {}
        self.results = results
        self._weights = weights
        self.get_margeff(*args, **kwargs)

    def _reset(self):
        self._cache = {}

    @cache_readonly
    def tvalues(self):
        """
        The z-statistics of the marginal effects.

        The marginal effects divided by their standard errors. They are not
        available if `at` is "all".
        """
        _check_at_is_all(self.margeff_options)
        return self.margeff / self.margeff_se

    def summary_frame(self, alpha=0.05):
        """
        Returns a DataFrame summarizing the marginal effects.

        Parameters
        ----------
        alpha : float, optional
            Number between 0 and 1. The confidence intervals have the
            probability 1-alpha.

        Returns
        -------
        frame : DataFrame
            A DataFrame summarizing the marginal effects.

        Notes
        -----
        The dataframe is created on each call and not cached, as are the
        tables built in `summary()`.
        """
        _check_at_is_all(self.margeff_options)
        results = self.results
        model = self.results.model
        from pandas import DataFrame, MultiIndex

        names = [
            _transform_names[self.margeff_options["method"]],
            "Std. Err.",
            "z",
            "Pr(>|z|)",
            "Conf. Int. Low",
            "Conf. Int. Hi.",
        ]
        ind = self.results.model.exog.var(0) != 0  # True if not a constant
        exog_names = self.results.model.exog_names
        k_extra = getattr(model, "k_extra", 0)
        if k_extra > 0:
            exog_names = exog_names[:-k_extra]
        var_names = [name for i, name in enumerate(exog_names) if ind[i]]

        if self.margeff.ndim == 2:
            # MNLogit case
            ci = self.conf_int(alpha)
            table = np.column_stack(
                [
                    i.ravel("F")
                    for i in [
                        self.margeff,
                        self.margeff_se,
                        self.tvalues,
                        self.pvalues,
                        ci[:, 0, :],
                        ci[:, 1, :],
                    ]
                ]
            )

            _, yname_list = results._get_endog_name(model.endog_names, None, all=True)
            ynames = np.repeat(yname_list, len(var_names))
            xnames = np.tile(var_names, len(yname_list))
            index = MultiIndex.from_tuples(
                list(zip(ynames, xnames, strict=True)), names=["endog", "exog"]
            )
        else:
            table = np.column_stack(
                (
                    self.margeff,
                    self.margeff_se,
                    self.tvalues,
                    self.pvalues,
                    self.conf_int(alpha),
                )
            )
            index = var_names

        return DataFrame(table, columns=names, index=index)

    @cache_readonly
    def pvalues(self):
        """
        The p-values of the two-sided tests that the marginal effects are zero.

        The p-values use the standard normal distribution. They are not
        available if `at` is "all".
        """
        _check_at_is_all(self.margeff_options)
        return norm.sf(np.abs(self.tvalues)) * 2

    def conf_int(self, alpha=0.05):
        """
        Returns the confidence intervals of the marginal effects

        Parameters
        ----------
        alpha : float, optional
            Number between 0 and 1. The confidence intervals have the
            probability 1-alpha.

        Returns
        -------
        conf_int : ndarray
            An array with lower, upper confidence intervals for the marginal
            effects. The array has shape (k_effects, 2), or (k_effects, 2,
            k_choices) for multinomial models and OrderedModel.
        """
        _check_at_is_all(self.margeff_options)
        me_se = self.margeff_se
        q = norm.ppf(1 - alpha / 2)
        lower = self.margeff - q * me_se
        upper = self.margeff + q * me_se
        return np.asarray(lzip(lower, upper))

    def summary(self, alpha=0.05):
        """
        Returns a summary table for marginal effects

        Parameters
        ----------
        alpha : float, optional
            Number between 0 and 1. The confidence intervals have the
            probability 1-alpha.

        Returns
        -------
        Summary
            Class that holds the summary tables and text, which can be printed
            or converted to various output formats.

        See Also
        --------
        statsmodels.iolib.summary.Summary : Class that holds summary results.
        """
        _check_at_is_all(self.margeff_options)
        results = self.results
        model = results.model
        title = model.__class__.__name__ + " Marginal Effects"
        method = self.margeff_options["method"]
        top_left = [
            ("Dep. Variable:", [model.endog_names]),
            ("Method:", [method]),
            ("At:", [self.margeff_options["at"]]),
        ]

        from statsmodels.iolib.summary import (
            Summary,
            summary_params,
            table_extend,
        )

        exog_names = model.exog_names[:]  # copy
        smry = Summary()

        # TODO: sigh, we really need to hold on to this in _data...
        _, const_idx = _get_const_index(model.exog)
        if const_idx is not None:
            exog_names.pop(const_idx[0])
        if getattr(model, "k_extra", 0) > 0:
            exog_names = exog_names[: -model.k_extra]

        J = _k_choices(model)
        if J > 1:
            yname, yname_list = results._get_endog_name(
                model.endog_names, None, all=True
            )
        else:
            yname = model.endog_names

        smry.add_table_2cols(
            self, gleft=top_left, gright=[], yname=yname, title=title
        )

        # NOTE: add_table_params is not general enough yet for margeff
        # could use a refactor with getattr instead of hard-coded params
        # tvalues etc.
        table = []
        conf_int = self.conf_int(alpha)
        margeff = self.margeff
        margeff_se = self.margeff_se
        tvalues = self.tvalues
        pvalues = self.pvalues
        if J > 1:
            for eq in range(J):
                restup = (
                    results,
                    margeff[:, eq],
                    margeff_se[:, eq],
                    tvalues[:, eq],
                    pvalues[:, eq],
                    conf_int[:, :, eq],
                )
                tble = summary_params(
                    restup,
                    xname=exog_names,
                    alpha=alpha,
                    use_t=False,
                    skip_header=True,
                )
                tble.title = yname_list[eq]
                # overwrite coef with method name
                header = [
                    "",
                    _transform_names[method],
                    "std err",
                    "z",
                    "P>|z|",
                    "[" + str(alpha / 2),
                    str(1 - alpha / 2) + "]",
                ]
                tble.insert_header_row(0, header)
                table.append(tble)

            table = table_extend(table, keep_headers=True)
        else:
            restup = (results, margeff, margeff_se, tvalues, pvalues, conf_int)
            table = summary_params(
                restup,
                xname=exog_names,
                alpha=alpha,
                use_t=False,
                skip_header=True,
            )
            header = [
                "",
                _transform_names[method],
                "std err",
                "z",
                "P>|z|",
                "[" + str(alpha / 2),
                str(1 - alpha / 2) + "]",
            ]
            table.insert_header_row(0, header)

        smry.tables.append(table)
        return smry

    def get_margeff(
        self, at="overall", method="dydx", atexog=None, dummy=False, count=False
    ):
        """
        Get marginal effects of the fitted model

        Parameters
        ----------
        at : {"overall", "mean", "median", "zero", "all"}, optional
            Options are:

            - 'overall', The average of the marginal effects at each
              observation.
            - 'mean', The marginal effects at the mean of each regressor.
            - 'median', The marginal effects at the median of each regressor.
            - 'zero', The marginal effects at zero for each regressor.
            - 'all', The marginal effects at each observation. If `at` is all
              only margeff will be available.

            Note that if `atexog` is specified, then marginal effects for all
            variables not specified by `atexog` are calculated using the `at`
            option.
        method : {"dydx", "eyex", "dyex", "eydx"}, optional
            Options are:

            - 'dydx' - dy/dx - No transformation is made and marginal effects
              are returned.  This is the default.
            - 'eyex' - estimate elasticities of variables in `exog` --
              d(lny)/d(lnx)
            - 'dyex' - estimate semi-elasticity -- dy/d(lnx)
            - 'eydx' - estimate semi-elasticity -- d(lny)/dx

            Note that transformations are done after each observation is
            calculated.  Semi-elasticities for binary variables are computed
            using the midpoint method. 'dyex' and 'eyex' do not make sense
            for discrete variables.
        atexog : dict or array_like, optional
            Optionally, you can provide the exogenous variables over which to
            get the marginal effects. If this is a dictionary, then the key is
            the zero-indexed column number and the value of the dictionary is
            the value of that variable, a scalar or one value for each
            observation. If this is array_like, then it replaces the exog of
            the model, each row is an observation and a 1-dim array is a single
            observation. The other variables are set according to `at`.
            Default is None for all independent variables less the constant.

            .. versionchanged:: 0.16.0

               The dictionary is also used with ``at="zero"``, and array_like
               other than ndarray, for example a list or a pandas DataFrame,
               are used. They were ignored before.
        dummy : bool, optional
            If False, treats binary variables (if present) as continuous.  This
            is the default.  Else if True, treats binary variables as
            changing from 0 to 1.  Note that any variable that is either 0 or 1
            is treated as binary.  Each binary variable is treated separately
            for now.
        count : bool, optional
            If False, treats count variables (if present) as continuous.  This
            is the default.  Else if True, the marginal effect of a count
            variable is half the change of the prediction (of its log for
            "eyex" and "eydx") between one below and one above its value.

        Notes
        -----
        The method replaces the results of the instance, it has no return. The
        marginal effects, their standard errors and covariance are stored in
        the attributes `margeff`, `margeff_se` and `margeff_cov`.

        When using after Poisson, returns the expected number of events
        per period, assuming that the model is loglinear.
        """
        self._reset()  # always reset the cache when this is called
        # TODO: if at is not all or overall, we can also put atexog values
        # in summary table head
        at, method = _check_margeff_args(at, method)
        self.margeff_options = dict(method=method, at=at)
        results = self.results
        model = results.model
        params = results.params
        exog = model.exog.copy()  # copy because values are changed
        effects_idx, const_idx = _get_const_index(exog)

        if dummy:
            _check_discrete_args(at, method)
            dummy_idx, dummy = _get_dummy_index(exog, const_idx)
        else:
            dummy_idx = None

        if count:
            _check_discrete_args(at, method)
            count_idx, count = _get_count_index(exog, const_idx)
        else:
            count_idx = None

        # attach dummy_idx and cout_idx
        self.dummy_idx = dummy_idx
        self.count_idx = count_idx

        # the weights belong to the observations of the model, which an array
        # atexog replaces
        replaced = atexog is not None and not isinstance(atexog, dict)
        weights = None if replaced else self._weights

        # get the exogenous variables
        exog = _get_margeff_exog(exog, at, atexog, effects_idx, weights)

        # get base marginal effects, handled by sub-classes
        effects = model._derivative_exog(params, exog, method, dummy_idx, count_idx)

        J = _k_choices(model)
        # the number of effects of each choice, without the constant
        K = int(effects_idx.sum())
        effects_idx = np.tile(effects_idx, J)  # adjust for multi-equation.

        effects = _effects_at(effects, at, weights)

        if at == "all":
            if J > 1:
                self.margeff = effects[:, effects_idx].reshape(-1, K, J, order="F")
            else:
                self.margeff = effects[:, effects_idx]
        else:
            # Set standard error of the marginal effects by Delta method.
            margeff_cov, margeff_se = margeff_cov_with_se(
                model,
                params,
                exog,
                results.cov_params(),
                at,
                model._derivative_exog,
                dummy_idx,
                count_idx,
                method,
                J,
                # exog has one row unless the effects are averaged
                weights=weights if at == "overall" else None,
            )

            # reshape for multi-equation
            if J > 1:
                self.margeff = effects[effects_idx].reshape(K, J, order="F")
                self.margeff_se = margeff_se[effects_idx].reshape(K, J, order="F")
                self.margeff_cov = margeff_cov[effects_idx][:, effects_idx]
            else:
                # do not care about at constant
                # hack truncate effects_idx again if necessary
                # if eyex, then effects is truncated to be without extra params
                effects_idx = effects_idx[: len(effects)]
                self.margeff_cov = margeff_cov[effects_idx][:, effects_idx]
                self.margeff_se = margeff_se[effects_idx]
                self.margeff = effects[effects_idx]
