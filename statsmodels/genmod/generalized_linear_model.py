"""
Generalized linear models currently supports estimation using the one-parameter
exponential families

References
----------
Gill, Jeff. 2000. Generalized Linear Models: A Unified Approach.
    SAGE QASS Series.

Green, PJ. 1984.  "Iteratively reweighted least squares for maximum
    likelihood estimation, and some robust and resistant alternatives."
    Journal of the Royal Statistical Society, Series B, 46, 149-192.

Hardin, J.W. and Hilbe, J.M. 2007.  "Generalized Linear Models and
    Extensions."  2nd ed.  Stata Press, College Station, TX.

McCullagh, P. and Nelder, J.A.  1989.  "Generalized Linear Models." 2nd ed.
    Chapman & Hall, Boca Rotan.
"""

from statsmodels.compat.numpy import np_matrix_rank

import copy
from decimal import Decimal
import inspect
import warnings

import numpy as np
from numpy.linalg import LinAlgError
import pandas as pd

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.base import _prediction_inference as pred
import statsmodels.base._parameter_inference as pinfer
from statsmodels.base._prediction_inference import PredictionResultsMean
from statsmodels.base.elastic_net import _match_alpha
import statsmodels.base.model as base
import statsmodels.base.wrapper as wrap
from statsmodels.graphics._regressionplots_doc import (
    _plot_added_variable_doc,
    _plot_ceres_residuals_doc,
    _plot_partial_residuals_doc,
)
import statsmodels.regression._tools as reg_tools
import statsmodels.regression.linear_model as lm
from statsmodels.tools._decorators import (
    _returns_python_scalars,
    cache_readonly,
    cached_data,
    cached_value,
)
from statsmodels.tools._validation import (
    array_like,
    float_like,
    is_float_like,
    match_by_labels,
    string_like,
)
from statsmodels.tools.data import _as_array_with_name
from statsmodels.tools.docstring import Docstring
from statsmodels.tools.docstring_helpers import Appender
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    DomainWarning,
    HessianInversionWarning,
    LabelMatchingWarning,
    PerfectSeparationWarning,
    SpecificationWarning,
    _stacklevel_outside_statsmodels,
)

# need import in module instead of lazily to copy `__doc__`
from . import families

__all__ = ["GLM", "PredictionResultsMean"]


def _check_convergence(criterion, iteration, atol, rtol):
    return np.allclose(
        criterion[iteration], criterion[iteration + 1], atol=atol, rtol=rtol
    )


def _one_column_as_1d(value, name):
    # An offset or exposure with one column, such as df[["off"]], is used as
    # the 1d array, as in GEE. Other values are returned unchanged.
    if np.shape(value)[1:] == (1,):
        return array_like(value, name, ndim=1)
    return value


def _check_distribution_exposure(exposure):
    # predict accepts an exposure of 0 for now, but the distribution with a
    # mean of 0 is nan for some families, so get_distribution keeps rejecting it
    if exposure is None:
        return
    exposure = array_like(
        _one_column_as_1d(exposure, "exposure"),
        "exposure",
        dtype=np.floating,
        mindim=None,
        allow_complex=False,
    )
    if np.any(exposure <= 0):
        raise ValueError("exposure must be positive, got non-positive values")


class GLM(base.LikelihoodModel):
    __doc__ = f"""
    Generalized Linear Models

    GLM inherits from statsmodels.base.model.LikelihoodModel

    Parameters
    ----------
    endog : array_like
        1d array of endogenous response variable.  This array can be 1d or 2d.
        Binomial family models accept a 2d array with two columns. If
        supplied, each observation is expected to be [success, failure].
    exog : array_like
        A nobs x k array where `nobs` is the number of observations and `k`
        is the number of regressors. An intercept is not included by default
        and should be added by the user (models specified using a formula
        include an intercept by default). See `statsmodels.tools.add_constant`.
    family : Family, optional
        The default is Gaussian.  To specify the binomial distribution, use
        family = sm.families.Binomial().
        Each family can take a link instance as an argument.  See
        sm.families.family for more information.

        .. versionchanged:: 0.16.0

           A ``Binomial`` instance is copied, so that each model keeps its
           own number of trials. Before, a ``Binomial`` instance used in a
           model with a two-column endog kept those trials, and a later
           model with the same instance, or with the family of the fitted
           model (``res.model.family``), used them.
    offset : array_like, optional
        An offset to be included in the model.  If provided, must be
        an array whose length is the number of rows in exog.
    exposure : array_like, optional
        Log(exposure) will be added to the linear prediction in the model.
        Exposure is only valid if the log link is used. If provided, it must be
        an array with the same length as endog.

        .. versionchanged:: 0.16.0

           An ``offset`` or ``exposure`` with one column, such as
           ``df[["log_pop"]]``, is used as a 1d array. Before, ``fit``
           raised a ``ValueError``.
    freq_weights : array_like, optional
        1d array of frequency weights. The default is None. If None is selected
        or a blank value, then the algorithm will replace with an array of 1's
        with length equal to the endog.
        WARNING: Using weights is not verified yet for all possible options
        and results, see Notes.
    var_weights : array_like, optional
        1d array of variance (analytic) weights. The default is None. If None
        is selected or a blank value, then the algorithm will replace with an
        array of 1's with length equal to the endog.
        WARNING: Using weights is not verified yet for all possible options
        and results, see Notes.
    {base._missing_param_doc}

    Attributes
    ----------
    df_model : float
        Model degrees of freedom is equal to p - 1, where p is the number
        of regressors.  Note that the intercept is not reported as a
        degree of freedom.
    df_resid : float
        Residual degrees of freedom is equal to the number of observation n
        minus the number of regressors p. With frequency weights this uses
        the sum of the weights in place of n.

        .. versionchanged:: 0.16.0

           A Pearson or deviance scale raises a ``ValueError`` when
           ``df_resid`` is zero or negative. Frequency weights that sum to
           no more than the number of parameters gave an infinite or
           negative scale, and the standard errors were infinite or NaN. A
           numeric ``scale``, and the default scale of 1 for Poisson,
           Binomial and Negative Binomial, are unchanged.
    endog : ndarray
        See Notes.  Note that `endog` is a reference to the data so that if
        data is already an array and it is changed, then `endog` changes
        as well.
    exposure : ndarray or None
        Include ln(exposure) in model with coefficient constrained to 1. Can
        only be used if the link is the logarithm function.
    exog : ndarray
        See Notes.  Note that `exog` is a reference to the data so that if
        data is already an array and it is changed, then `exog` changes
        as well.
    freq_weights : ndarray
        See Notes. Note that `freq_weights` is a reference to the data so that
        if data is already an array and it is changed, then `freq_weights`
        changes as well.
    var_weights : ndarray
        See Notes. Note that `var_weights` is a reference to the data so that
        if data is already an array and it is changed, then `var_weights`
        changes as well.
    family : Family
        The distribution family of the model. Can be any family in
        sm.families.  Default is Gaussian. For ``Binomial``, a copy of the
        instance that was passed.
    mu : ndarray
        The mean response of the transformed variable.  `mu` is the value of
        the inverse of the link function at lin_pred, where lin_pred is the
        linear predicted value of the WLS fit of the transformed variable.
        `mu` is only available after fit is called.  See
        sm.families.family.fitted of the distribution family for more
        information.
    n_trials : ndarray
        See Notes. Note that `n_trials` is a reference to the data so that if
        data is already an array and it is changed, then `n_trials` changes
        as well. `n_trials` is the number of binomial trials and only available
        with that distribution. See sm.families.Binomial for more
        information.
    offset : ndarray or None
        Include offset in model with coefficient constrained to 1.
    scale : float
        The estimate of the scale / dispersion of the model fit.  Only
        available after fit is called.  See GLM.fit and GLM.estimate_scale
        for more information.
    scaletype : str, float, or None
        The scaling used for fitting the model.  This is only available after
        fit is called.  The default is None.  See GLM.fit for more information.
    weights : ndarray
        The value of the weights after the last iteration of fit.  Only
        available after fit is called.  See sm.families.family for
        the specific distribution weighting functions.

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> data = sm.datasets.scotland.load()
    >>> data.exog = sm.add_constant(data.exog)

    Instantiate a gamma family model with the default link function. The
    default inverse power link does not keep the mean positive, so that a
    ``DomainWarning`` is issued.

    >>> gamma_model = sm.GLM(data.endog, data.exog,
    ...                      family=sm.families.Gamma())

    >>> gamma_results = gamma_model.fit()
    >>> gamma_results.params
    const                -1.776527e-02
    COUTAX                4.961768e-05
    UNEMPF                2.034423e-03
    MOR                  -7.181429e-05
    ACT                   1.118520e-04
    GDP                  -1.467515e-07
    AGE                  -5.186831e-04
    COUTAX_FEMALEUNEMP   -2.427175e-06
    dtype: float64
    >>> gamma_results.scale
    0.0035842831
    >>> gamma_results.deviance
    0.087388516
    >>> gamma_results.pearson_chi2
    0.086022796
    >>> gamma_results.llf
    -83.017202

    See Also
    --------
    statsmodels.genmod.families.family.Family
    :ref:`families`
    :ref:`links`

    Notes
    -----
    Note: PerfectSeparationError exception has been converted to a
    PerfectSeparationWarning and perfect separation or perfect prediction will
    not raise an exception by default. (changed in version 0.14)

    Only the following combinations make sense for family and link:

     ============= ===== === ===== ====== ======= === ==== ====== ====== ====
     Family        ident log logit probit cloglog pow opow nbinom loglog logc
     ============= ===== === ===== ====== ======= === ==== ====== ====== ====
     Gaussian      x     x   x     x      x       x   x     x      x
     inv Gaussian  x     x                        x
     binomial      x     x   x     x      x       x   x           x      x
     Poisson       x     x                        x
     neg binomial  x     x                        x        x
     gamma         x     x                        x
     Tweedie       x     x                        x
     ============= ===== === ===== ====== ======= === ==== ====== ====== ====

    Not all of these link functions are currently available.

    Endog and exog are references so that if the data they refer to are already
    arrays and these arrays are changed, endog and exog will change.

    When the model is created with ``from_formula`` and the response is a
    categorical variable with two levels, for example a bool or str column, the
    ``Binomial`` family models the probability of the second level. The first
    level is the failure and the second level is the success. The levels of a
    bool column are ``False`` and ``True``, those of a str column are sorted,
    and those of a pandas ``Categorical`` or of ``C(y, levels=[...])`` are in
    the order of the categories or ``levels``. ``endog_names`` shows the
    modeled level, for example ``"y[True]"``. Other families raise a
    ``ValueError`` for a categorical response.

    statsmodels supports two separate definitions of weights: frequency weights
    and variance weights.

    Frequency weights produce the same results as repeating observations by the
    frequencies (if those are integers). Frequency weights will keep the number
    of observations consistent, but the degrees of freedom will change to
    reflect the new weights.

    Variance weights (referred to in other packages as analytic weights) are
    used when ``endog`` represents an average or mean. This relies on the
    assumption that the inverse variance scales proportionally to the
    weight--an observation that is deemed more credible should have less
    variance and therefore have more weight. For the ``Poisson`` family--which
    assumes that occurrences scale proportionally with time--a natural practice
    would be to use the amount of time as the variance weight and set ``endog``
    to be a rate (occurrences per period of time). Similarly, using a
    compound Poisson family, namely ``Tweedie``, makes a similar assumption
    about the rate (or frequency) of occurrences having variance proportional to
    time.

    Both frequency and variance weights are verified for all basic results with
    nonrobust or heteroscedasticity robust ``cov_type``. Other robust
    covariance types have not yet been verified with variance weights, and
    issue a ``SpecificationWarning``. With frequency weights, the robust
    covariance types and their small sample corrections, which are based on
    the total frequency count, are those of the data with each row repeated
    by its weight, the copies in the cluster and the period of the row. The
    HAC covariances take the rows of a time series as consecutive periods,
    and a copy of a row cannot be a later period. Therefore
    ``cov_type="HAC"`` with lags requires the same weight in all rows, and
    ``cov_type="hac-panel"`` the same weight in all rows of a panel unit,
    which then stands for as many identical units: the results are those of
    the data with each unit repeated by its weight as new units. Other
    frequency weights raise a ``ValueError`` there, for "hac-panel" only with
    lags or the cluster correction; its df correction then counts the
    distinct units with a ``FutureWarning``. Without lags, "HAC" is the White
    covariance and accepts any frequency weights.
    ``cov_type="hac-groupsum"``, which sums the scores within periods,
    accepts any frequency weights.

    .. versionchanged:: 0.16.0

       The small sample corrections of the robust covariance types are based
       on the total frequency count. They were based on the number of rows,
       except for ``cov_type="cluster"``. With frequency weights,
       ``cov_type="hac-groupsum"`` gives the standard errors of the data with
       repeated rows (they were too small), "HAC" with lags and "hac-panel"
       raise a ``ValueError`` for weights that the time series cannot
       repeat, and the robust covariance types no longer issue a
       ``SpecificationWarning``.

    Currently, all residuals are not weighted by frequency, although they may
    incorporate ``n_trials`` for ``Binomial`` and ``var_weights``

    +---------------+----------------------------------+
    | Residual Type | Applicable weights               |
    +===============+==================================+
    | Anscombe      | ``var_weights``                  |
    +---------------+----------------------------------+
    | Deviance      | ``var_weights``                  |
    +---------------+----------------------------------+
    | Pearson       | ``var_weights`` and ``n_trials`` |
    +---------------+----------------------------------+
    | Reponse       | ``n_trials``                     |
    +---------------+----------------------------------+
    | Working       | ``n_trials``                     |
    +---------------+----------------------------------+

    A ``DomainWarning`` is issued if ``endog`` is outside of the support of the
    distribution of the family: ``Binomial`` requires proportions in [0, 1]
    (or successes and failures that give such proportions), ``Poisson`` and
    ``NegativeBinomial`` require a nonnegative and ``Gamma`` and
    ``InverseGaussian`` a positive ``endog``. The log-likelihood, the deviance
    and the results based on them are not valid outside of the support.

    .. versionchanged:: 0.16.0

       The ``DomainWarning`` for ``endog`` outside of the support was added.
       Before, such data were fit without a warning.

    .. versionchanged:: 0.16.0

       A Pearson or deviance scale raises a ``ValueError`` when
       ``df_resid`` is zero or negative. Frequency weights that sum to no
       more than the number of parameters gave an infinite or negative
       scale, and the standard errors were infinite or NaN. A numeric
       ``scale``, and the default scale of 1 for Poisson, Binomial and
       Negative Binomial, are unchanged.

    .. versionchanged:: 0.16.0

       Integer and boolean ``offset``, ``exposure``, ``freq_weights`` and
       ``var_weights``, also the ``exposure`` of ``predict``, are converted
       to double. The log of a small integer exposure, such as int8, was
       computed in half precision, the products of the weights overflowed,
       and unsigned ``var_weights`` wrapped around in the log-likelihood.

       Complex ``offset``, ``exposure``, ``freq_weights`` and ``var_weights``, also the
       ``exposure`` of ``predict``, with a nonzero imaginary part are deprecated and
       give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18
       is released.

    WARNING: Log-likelihood and deviance are not valid in models where
    scale is equal to 1 (i.e., ``Binomial``, ``NegativeBinomial``, and
    ``Poisson``). If variance weights are specified, then results such as
    ``loglike`` and ``deviance`` are based on a quasi-likelihood
    interpretation. The log-likelihood is not correctly specified in this case,
    and statistics based on it, such AIC or likelihood ratio tests, are not
    appropriate.
    """

    # inputs with one row for each observation, see Model._row_inputs
    _row_inputs = ("offset", "exposure", "freq_weights", "var_weights")

    # Maximum number of endogenous variables when using a formula
    _formula_max_endog = 2

    @classmethod
    def _formula_categorical_endog(cls, endog, kwargs):
        name = endog.columns[0]
        if endog.shape[1] == 1:
            raise ValueError(
                f"The categorical response {name} has a single level in the "
                "data. A response with two levels is needed."
            )
        if not isinstance(kwargs.get("family"), families.Binomial):
            raise ValueError(
                "A categorical response, such as a bool or str column, can "
                "only be used with the Binomial family, which models the "
                "second level as the success. Use a numeric response for "
                "other families."
            )
        # The first level is the failure and the second the success, as in
        # the glm function of R.
        return endog.iloc[:, 1]

    def __init__(
        self,
        endog,
        exog,
        family=None,
        offset=None,
        exposure=None,
        freq_weights=None,
        var_weights=None,
        missing="none",
        **kwargs,
    ):

        if type(self) is GLM:
            self._check_kwargs(kwargs, ["n_trials"])
        from statsmodels.base.data import _match_extra_rows

        extras = _match_extra_rows(
            type(self).__name__,
            endog,
            {
                "offset": offset,
                "exposure": exposure,
                "freq_weights": freq_weights,
                "var_weights": var_weights,
            },
            kwargs,
        )
        offset, exposure = extras["offset"], extras["exposure"]
        freq_weights, var_weights = extras["freq_weights"], extras["var_weights"]

        if (family is not None) and not isinstance(
            family.link, tuple(family.safe_links)
        ):

            warnings.warn(
                (
                    f"The {type(family.link).__name__} link function "
                    "does not respect the domain of the "
                    f"{type(family).__name__} family."
                ),
                DomainWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        self._exposure_name = None
        self._offset_name = None
        self._freq_weights_name = None
        self._var_weights_name = None

        if exposure is not None:
            exposure_array, self._exposure_name = _as_array_with_name(
                _one_column_as_1d(exposure, "exposure"), "exposure"
            )
            exposure = np.log(exposure_array)
        if offset is not None:  # this should probably be done upstream
            offset, self._offset_name = _as_array_with_name(
                _one_column_as_1d(offset, "offset"), "offset"
            )

        if freq_weights is not None:
            freq_weights, self._freq_weights_name = _as_array_with_name(
                freq_weights, "freq_weights"
            )
        if var_weights is not None:
            var_weights, self._var_weights_name = _as_array_with_name(
                var_weights, "var_weights"
            )

        self.freq_weights = freq_weights
        self.var_weights = var_weights

        super().__init__(
            endog,
            exog,
            missing=missing,
            offset=offset,
            exposure=exposure,
            freq_weights=freq_weights,
            var_weights=var_weights,
            **kwargs,
        )
        self._check_inputs(
            family,
            self.offset,
            self.exposure,
            self.endog,
            self.freq_weights,
            self.var_weights,
        )
        # Track whether offset/exposure were actually provided, since
        # `self.offset`/`self.exposure` are always set (possibly to None)
        # by the base class's generic kwargs handling.
        self._has_offset = offset is not None
        self._has_exposure = exposure is not None

        self.nobs = self.endog.shape[0]

        # things to remove_data
        self._data_attr.extend(
            [
                "weights",
                "mu",
                "freq_weights",
                "var_weights",
                "iweights",
                "_offset_exposure",
                "n_trials",
                "_tmp_like_exog",
            ]
        )
        # register kwds for __init__, offset and exposure are added by super
        self._init_keys.append("family")

        self._setup_binomial(kwargs.get("n_trials"))
        self._check_endog_domain()
        # internal usage for recreating a model
        if "n_trials" in kwargs:
            self.n_trials = kwargs["n_trials"]

        # Construct a combined offset/exposure term.  Note that
        # exposure has already been logged if present.
        offset_exposure = 0.0
        if self._has_offset:
            offset_exposure = self.offset
        if self._has_exposure:
            offset_exposure = offset_exposure + self.exposure
        self._offset_exposure = offset_exposure

        self.scaletype = None

        # Scratch state used by `hessian` when fitting with a gradient-based
        # optimizer (see `fit`/`_fit_gradient`). Initialized here so that
        # `fit` never needs to delete them afterwards.
        self._optim_hessian = None
        self._tmp_like_exog = np.empty_like(self.exog, dtype=float)

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "_has_offset" in state:
            return
        # Models pickled by statsmodels 0.14 deleted offset and exposure when
        # they were not given, and lack the attributes below, which __init__
        # has set since 0.15.0
        self.offset = state.get("offset")
        self.exposure = state.get("exposure")
        self._has_offset = self.offset is not None
        self._has_exposure = self.exposure is not None
        self._exposure_name = None
        self._offset_name = None
        self._freq_weights_name = None
        self._var_weights_name = None
        self._optim_hessian = None
        exog = state.get("exog")
        # exog is None after remove_data
        if exog is None:
            self._tmp_like_exog = None
        else:
            self._tmp_like_exog = np.empty_like(exog, dtype=float)

    def initialize(self):
        """
        Initialize a generalized linear model.
        """
        self.df_model = np_matrix_rank(self.exog) - 1

        if (self.freq_weights is not None) and (
            self.freq_weights.shape[0] == self.endog.shape[0]
        ):
            self.wnobs = self.freq_weights.sum()
            self.df_resid = self.wnobs - self.df_model - 1
        else:
            self.wnobs = self.exog.shape[0]
            self.df_resid = self.exog.shape[0] - self.df_model - 1

    def _check_inputs(self, family, offset, exposure, endog, freq_weights, var_weights):

        # Default family is Gaussian
        if family is None:
            family = families.Gaussian()
        self.family = family

        if exposure is not None:
            if not isinstance(self.family.link, families.links.Log):
                raise ValueError("exposure can only be used with the log link function")
            elif exposure.shape[0] != endog.shape[0]:
                raise ValueError("exposure is not the same length as endog")

        if offset is not None:
            if offset.shape[0] != endog.shape[0]:
                raise ValueError("offset is not the same length as endog")

        if freq_weights is not None:
            if freq_weights.shape[0] != endog.shape[0]:
                raise ValueError("freq weights not the same length as endog")
            if len(freq_weights.shape) > 1:
                raise ValueError("freq weights has too many dimensions")

        # internal flag to store whether freq_weights were not None
        self._has_freq_weights = self.freq_weights is not None
        if self.freq_weights is None:
            self.freq_weights = np.ones(endog.shape[0])

        if var_weights is not None:
            if var_weights.shape[0] != endog.shape[0]:
                raise ValueError("var weights not the same length as endog")
            if len(var_weights.shape) > 1:
                raise ValueError("var weights has too many dimensions")

        # internal flag to store whether var_weights were not None
        self._has_var_weights = var_weights is not None
        if var_weights is None:
            self.var_weights = np.ones(endog.shape[0])
        self.iweights = np.asarray(self.freq_weights * self.var_weights)

    def _get_init_kwds(self):
        # this is a temporary fixup because exposure has been transformed
        # see #1609, copied from discrete_model.CountModel
        kwds = super()._get_init_kwds()
        if "exposure" in kwds and kwds["exposure"] is not None:
            kwds["exposure"] = np.exp(kwds["exposure"])
        return kwds

    def loglike_mu(self, mu, scale=1.0):
        """
        Evaluate the log-likelihood for a generalized linear model.

        Parameters
        ----------
        mu : array_like
            The mean of `endog` for each observation.
        scale : float, optional
            The scale parameter. The default is 1.

        Returns
        -------
        float
            The log-likelihood, including the `var_weights` and
            `freq_weights` of the model.
        """
        scale = float_like(scale, "scale")
        return self.family.loglike(
            self.endog, mu, self.var_weights, self.freq_weights, scale
        )

    def loglike(self, params, scale=None):
        """
        Evaluate the log-likelihood for a generalized linear model.

        Parameters
        ----------
        params : array_like
            Parameter at which the log-likelihood is evaluated.
        scale : float, optional
            If scale is None, then the default scale will be calculated.
            Default scale is defined by `self.scaletype` and set in fit.
            If scale is not None, then it is used as a fixed scale.

        Returns
        -------
        float
            The log-likelihood, including the `var_weights` and
            `freq_weights` of the model.
        """
        scale = float_like(scale, "scale", optional=True)
        lin_pred = np.dot(self.exog, params) + self._offset_exposure
        expval = self.family.link.inverse(lin_pred)
        if scale is None:
            scale = self.estimate_scale(expval)
        llf = self.family.loglike(
            self.endog, expval, self.var_weights, self.freq_weights, scale
        )
        return llf

    def score_obs(self, params, scale=None):
        """
        Score first derivative of the log-likelihood for each observation

        Parameters
        ----------
        params : array_like
            Parameter at which score is evaluated.
        scale : float, optional
            If scale is None, then the default scale will be calculated.
            Default scale is defined by `self.scaletype` and set in fit.
            If scale is not None, then it is used as a fixed scale.

        Returns
        -------
        score_obs : ndarray, 2d
            The first derivative of the log-likelihood function evaluated at
            params for each observation.
        """
        scale = float_like(scale, "scale", optional=True)
        score_factor = self.score_factor(params, scale=scale)
        return score_factor[:, None] * self.exog

    def score(self, params, scale=None):
        """
        Score, first derivative of the log-likelihood function

        Parameters
        ----------
        params : array_like
            Parameter at which score is evaluated.
        scale : float, optional
            If scale is None, then the default scale will be calculated.
            Default scale is defined by `self.scaletype` and set in fit.
            If scale is not None, then it is used as a fixed scale.

        Returns
        -------
        score : ndarray, 1d
            The first derivative of the log-likelihood function calculated as
            the sum of `score_obs`
        """
        scale = float_like(scale, "scale", optional=True)
        score_factor = self.score_factor(params, scale=scale)
        return np.dot(score_factor, self.exog)

    def score_factor(self, params, scale=None):
        """
        Weights for score for each observation

        This can be considered as score residuals.

        Parameters
        ----------
        params : array_like
            parameter at which score is evaluated
        scale : float, optional
            If scale is None, then the default scale will be calculated.
            Default scale is defined by `self.scaletype` and set in fit.
            If scale is not None, then it is used as a fixed scale.

        Returns
        -------
        score_factor : ndarray, 1d
            A 1d weight vector used in the calculation of the score_obs.
            The score_obs are obtained by `score_factor[:, None] * exog`
        """
        scale = float_like(scale, "scale", optional=True)
        mu = self.predict(params)
        if scale is None:
            scale = self.estimate_scale(mu)

        score_factor = (self.endog - mu) / self.family.link.deriv(mu)
        score_factor /= self.family.variance(mu)
        score_factor *= self.iweights * self.n_trials

        if not scale == 1:
            score_factor /= scale

        return score_factor

    def hessian_factor(self, params, scale=None, observed=True):
        """
        Weights of the negative Hessian of the log-likelihood

        Parameters
        ----------
        params : array_like
            parameter at which Hessian is evaluated
        scale : float, optional
            If scale is None, then the default scale will be calculated.
            Default scale is defined by `self.scaletype` and set in fit.
            If scale is not None, then it is used as a fixed scale.
        observed : bool, optional
            If True, then the weights of the observed information matrix, the
            negative Hessian, are returned. If false then the weights of the
            expected information matrix are returned.

        Returns
        -------
        hessian_factor : ndarray, 1d
            A 1d weight vector used in the calculation of the Hessian.
            The hessian is obtained by `-(exog.T * hessian_factor).dot(exog)`
        """

        # calculating eim_factor
        mu = self.predict(params)
        if scale is None:
            scale = self.estimate_scale(mu)

        eim_factor = 1 / (self.family.link.deriv(mu) ** 2 * self.family.variance(mu))
        eim_factor *= self.iweights * self.n_trials

        if not observed:
            if not scale == 1:
                eim_factor /= scale
            return eim_factor

        # calculating oim_factor, eim_factor is with scale=1

        score_factor = self.score_factor(params, scale=1.0)

        tmp = self.family.variance(mu) * self.family.link.deriv2(mu)
        tmp += self.family.variance.deriv(mu) * self.family.link.deriv(mu)

        tmp = score_factor * tmp
        # correct for duplicatee iweights in oim_factor and score_factor
        tmp /= self.iweights * self.n_trials
        oim_factor = eim_factor * (1 + tmp)

        if not scale == 1:
            oim_factor /= scale

        return oim_factor

    def hessian(self, params, scale=None, observed=None):
        """
        Hessian, second derivative of log-likelihood function

        Parameters
        ----------
        params : array_like
            parameter at which Hessian is evaluated
        scale : float, optional
            If scale is None, then the default scale will be calculated.
            Default scale is defined by `self.scaletype` and set in fit.
            If scale is not None, then it is used as a fixed scale.
        observed : bool, optional
            If True, then the observed Hessian is returned (default).
            If False, then the expected information matrix is returned.

        Returns
        -------
        hessian : ndarray
            Hessian, i.e., observed information, or expected information matrix.
        """
        if observed is None:
            if self._optim_hessian == "eim":
                observed = False
            else:
                observed = True
        scale = float_like(scale, "scale", optional=True)
        tmp = self._tmp_like_exog

        factor = self.hessian_factor(params, scale=scale, observed=observed)
        np.multiply(self.exog.T, factor, out=tmp.T)
        return -tmp.T.dot(self.exog)

    def information(self, params, scale=None):
        """
        Fisher information matrix.

        Returns -1 * Hessian of the log-likelihood evaluated at params,
        i.e. the expected information matrix, which is positive definite.

        Parameters
        ----------
        params : array_like
            Parameter at which the information is evaluated.
        scale : float, optional
            If scale is None, then the default scale will be calculated.
            Default scale is defined by `self.scaletype` and set in fit.
            If scale is not None, then it is used as a fixed scale.

        Returns
        -------
        ndarray
            The expected information matrix, ``X' W X / scale``. This is
            ``-hessian(params, scale, observed=False)``. It differs from
            ``-hessian(params, scale)``, which is the observed information
            by default, unless the link is the canonical link of the family.
        """
        scale = float_like(scale, "scale", optional=True)
        return -self.hessian(params, scale=scale, observed=False)

    def _derivative_exog(
        self,
        params,
        exog=None,
        transform="dydx",
        dummy_idx=None,
        count_idx=None,
        offset=None,
        exposure=None,
    ):
        """
        Derivative of mean, expected endog with respect to the parameters
        """
        if exog is None:
            exog = self.exog
        if (offset is not None) or (exposure is not None):
            raise NotImplementedError("offset and exposure not supported")

        lin_pred = self.predict(
            params, exog, which="linear", offset=offset, exposure=exposure
        )

        k_extra = getattr(self, "k_extra", 0)
        params_exog = params if k_extra == 0 else params[:-k_extra]

        margeff = self.family.link.inverse_deriv(lin_pred)[:, None] * params_exog
        if "ex" in transform:
            margeff *= exog
        if "ey" in transform:
            mean = self.family.link.inverse(lin_pred)
            margeff /= mean[:, None]

        return self._derivative_exog_helper(
            margeff, params, exog, dummy_idx, count_idx, transform
        )

    def _derivative_exog_helper(
        self, margeff, params, exog, dummy_idx, count_idx, transform
    ):
        """
        Helper for _derivative_exog to wrap results appropriately
        """
        from statsmodels.discrete.discrete_margins import (
            _get_count_effects,
            _get_dummy_effects,
        )

        if count_idx is not None:
            margeff = _get_count_effects(
                margeff, exog, count_idx, transform, self, params
            )
        if dummy_idx is not None:
            margeff = _get_dummy_effects(
                margeff, exog, dummy_idx, transform, self, params
            )

        return margeff

    def _derivative_predict(
        self, params, exog=None, transform="dydx", offset=None, exposure=None
    ):
        """
        Derivative of the expected endog with respect to the parameters.

        Parameters
        ----------
        params : ndarray
            parameter at which score is evaluated
        exog : ndarray, optional
            Explanatory variables at which derivative are computed.
            If None, then the estimation exog is used.
        transform : str, optional
            The marginal effects transformation.
        offset, exposure : None
            Not yet implemented.

        Returns
        -------
        The value of the derivative of the expected endog with respect
        to the parameter vector.
        """
        # core part is same as derivative_mean_params
        # additionally handles exog and transform
        if exog is None:
            exog = self.exog
        if (
            (offset is not None)
            or (exposure is not None)
            or (getattr(self, "offset", None) is not None)
        ):
            raise NotImplementedError("offset and exposure not supported")

        lin_pred = self.predict(params, exog=exog, which="linear")
        idl = self.family.link.inverse_deriv(lin_pred)
        dmat = exog * idl[:, None]
        if "ey" in transform:
            mean = self.family.link.inverse(lin_pred)
            dmat /= mean[:, None]

        return dmat

    def _deriv_mean_dparams(self, params):
        """
        Derivative of the expected endog with respect to the parameters.

        Parameters
        ----------
        params : ndarray
            parameter at which score is evaluated

        Returns
        -------
        The value of the derivative of the expected endog with respect
        to the parameter vector.
        """
        lin_pred = self.predict(params, which="linear")
        idl = self.family.link.inverse_deriv(lin_pred)
        dmat = self.exog * idl[:, None]
        return dmat

    def _deriv_score_obs_dendog(self, params):
        """
        Derivative of score_obs w.r.t. endog

        Parameters
        ----------
        params : ndarray
            parameter at which score is evaluated

        Returns
        -------
        derivative : ndarray, 2d
            The derivative of the score_obs with respect to endog at the
            scale defined by `self.scaletype`. This is given by
            `score_factor0[:, None] * exog` where `score_factor0` is the
            score_factor without the residual.
        """
        mu = self.predict(params)
        scale = self.estimate_scale(mu)

        score_factor = 1 / self.family.link.deriv(mu)
        score_factor /= self.family.variance(mu)
        score_factor *= self.iweights * self.n_trials

        if not scale == 1:
            score_factor /= scale

        return score_factor[:, None] * self.exog

    def score_test(
        self, params_constrained, k_constraints=None, exog_extra=None, observed=True
    ):
        """
        Score test for restrictions or for omitted variables

        The covariance matrix for the score is based on the Hessian, i.e.
        observed information matrix or optionally on the expected information
        matrix..

        Parameters
        ----------
        params_constrained : array_like
            estimated parameter of the restricted model. This can be the
            parameter estimate for the current when testing for omitted
            variables.
        k_constraints : int, optional
            Number of constraints that were used in the estimation of params
            restricted relative to the number of exog in the model.
            This must be provided if no exog_extra are given. If exog_extra is
            not None, then k_constraints is assumed to be zero if it is None.
        exog_extra : array_like, optional
            Explanatory variables that are jointly tested for inclusion in the
            model, i.e., omitted variables. Columns that are linear
            combinations of other columns of `exog_extra` or of `exog`, for
            example the linear term in a spline basis, do not add a
            constraint, see Notes.
        observed : bool, optional
            If True, then the observed Hessian is used in calculating the
            covariance matrix of the score. If false then the expected
            information matrix is used.

        Returns
        -------
        chi2_stat : float
            chisquare statistic for the score test.
        pvalue : float
            P-value of the score test based on the chisquare distribution.
        df : int
            Degrees of freedom used in the p-value calculation. This is equal
            to the number of constraints. With `exog_extra` it is
            `k_constraints` plus the rank of `exog_extra` given `exog`.

        Notes
        -----
        not yet verified for case with scale not equal to 1.

        The number of constraints of `exog_extra` is its rank after
        projecting out `exog`. The rank is the number of singular values
        larger than 1e-7 of the matrix of the residuals of this projection,
        with each column divided by the norm of the corresponding column of
        `exog_extra`. For a single column, the column is redundant if the
        norm of its residual is less than 1e-7 times its norm. For several
        columns this is not the sequential rule of a pivoted QR
        decomposition with the same tolerance, which drops a column if the
        norm of its residual after projecting out `exog` and the columns
        kept before it is less than 1e-7 times its norm, so a column can be
        dropped here that the sequential rule keeps and the other way round.
        A tighter tolerance, such as 1e-11, keeps columns that are linearly
        dependent on other columns up to noise of relative size 1e-9 or
        1e-8, which are dropped here.

        If `exog_extra` has redundant columns, it is replaced by an
        orthonormal basis of its columns after projecting out `exog`. The
        test statistic is invariant to this change of basis, and the number
        of constraints is the rank of the basis. If all columns of
        `exog_extra` are in the span of `exog`, a ValueError is raised.

        The projection is not weighted. If the model has `freq_weights` or
        `var_weights`, a column that differs from the span of `exog` only on
        observations with weights close to zero, for example 1e-12, adds no
        information to the statistic but is not redundant here, so it is
        counted in the degrees of freedom.

        .. versionchanged:: 0.16.0

            With `exog_extra`, the number of constraints is the rank of
            `exog_extra` after projecting out `exog` instead of its number
            of columns, and the statistic is computed from a basis of the
            independent part, so both change if columns of `exog_extra` are
            redundant. A ValueError is raised if all columns are redundant,
            if `exog_extra` has nan or infinite values or if it does not
            have as many rows as `exog`.

            The statistic and the p-value are floats. Before, they were
            arrays of shape (1,).
        """

        if exog_extra is None:
            if k_constraints is None:
                raise ValueError(
                    "if exog_extra is None, then k_constraints needs to be given"
                )

            score = self.score(params_constrained)
            hessian = self.hessian(params_constrained, observed=observed)

        else:
            if k_constraints is None:
                k_constraints = 0

            # the number of constraints is the rank of exog_extra given exog,
            # and redundant columns are replaced by a basis, GH#5364
            exog_extra, k_extra = pinfer._full_rank_exog_extra(self.exog, exog_extra)
            ex = np.column_stack((self.exog, exog_extra))
            k_constraints += k_extra

            score_factor = self.score_factor(params_constrained)
            score = (score_factor[:, None] * ex).sum(0)
            hessian_factor = self.hessian_factor(params_constrained, observed=observed)
            hessian = -np.dot(ex.T * hessian_factor, ex)

        from scipy import stats

        # TODO check sign, why minus?
        chi2stat = -float(score.dot(np.linalg.solve(hessian, score)))
        pval = float(stats.chi2.sf(chi2stat, k_constraints))
        # return a stats results instance instead?  Contrast?
        return chi2stat, pval, k_constraints

    def _unscaled_deviance(self, mu):
        """Deviance with a scale of 1, which is comparable across iterations"""
        return self.family.deviance(
            self.endog, mu, self.var_weights, self.freq_weights, 1.0
        )

    def _finite_deviance(self, mu):
        """
        The deviance with scale 1 if the step is finite, or None

        The mean, the deviance and the IRLS weights have to be finite.
        """
        if not np.all(np.isfinite(mu)):
            return None
        if not np.all(np.isfinite(self.family.weights(mu))):
            return None
        dev = self._unscaled_deviance(mu)
        return float(dev) if np.isfinite(dev) else None

    def _mean_in_domain(self, mu):
        """
        True if no mean of a family with a positive mean is negative

        The deviance clips the ratio of endog and the mean, so that it is
        finite for a negative mean, for example of the Gamma family with the
        inverse power link. Zero is included, since the inverse of the log
        link can be zero by underflow.
        """
        positive = (
            families.Poisson,
            families.Gamma,
            families.InverseGaussian,
            families.NegativeBinomial,
        )
        if isinstance(self.family, positive):
            return bool(np.all(mu >= 0))
        return True

    def _canonical_link(self):
        """True if the link of the family is its canonical link"""
        family = self.family
        link = family.link
        links = families.links
        canonical = (
            (families.Poisson, links.Log),
            (families.Binomial, links.Logit),
            (families.Gaussian, links.Identity),
            (families.Gamma, links.InversePower),
            (families.InverseGaussian, links.InverseSquared),
            (families.NegativeBinomial, links.NegativeBinomial),
        )
        # Probit, Cauchy, CLogLog and LogLog subclass Logit, so that isinstance
        # takes them for the canonical link of the binomial family. The class
        # of the link is the first class in its MRO of the classes below.
        not_canonical = (
            links.CDFLink,
            links.Probit,
            links.Cauchy,
            links.CLogLog,
            links.LogLog,
        )
        known = tuple(lnk for _, lnk in canonical) + not_canonical
        link_class = next((c for c in type(link).__mro__ if c in known), None)
        for fam, lnk in canonical:
            if isinstance(family, fam) and link_class is lnk:
                if lnk is links.NegativeBinomial:
                    # the link is only canonical for the alpha of the family
                    return bool(np.array_equal(link.alpha, family.alpha))
                return True
        return False

    def _halve_irls_step(
        self, params, params_prev, lin_pred, mu, dev_prev=None, check_domain=False
    ):
        """
        Halve an IRLS step that gives a non-finite or a larger deviance, or a
        negative mean of a family with a positive mean

        Parameters
        ----------
        params : ndarray
            Parameters after the full IRLS step.
        params_prev : ndarray
            Parameters before the step.
        lin_pred : ndarray
            Linear predictor after the full step.
        mu : ndarray
            Mean after the full step.
        dev_prev : float, optional
            Deviance with scale 1 before the step. A step that increases the
            deviance is only halved if it is given.
        check_domain : bool, optional
            If True, a step that gives a negative mean of a family with a
            positive mean is halved as well.

        Returns
        -------
        params : ndarray
            The parameters of the accepted step.
        lin_pred : ndarray
            The linear predictor of the accepted step.
        mu : ndarray
            The mean of the accepted step.
        dev : float
            Deviance with scale 1 of the accepted step.
        halved : bool
            True if the step was shortened.

        Notes
        -----
        The full step is used if its deviance and IRLS weights are finite, its
        mean is not negative for a family with a positive mean if
        `check_domain` is True, and the deviance does not increase if
        `dev_prev` is given, apart from a small relative tolerance. Otherwise
        the step is halved up to 30 times towards the previous parameters. If
        no such step is found, the first step with a finite deviance is used.
        A ValueError is raised if there is no step with a finite deviance.
        """
        max_halvings = 30
        finite_prev = dev_prev is not None and np.isfinite(dev_prev)
        # relative tolerance for the rounding error of the deviance
        tol = 1e-12 * abs(dev_prev) if finite_prev else 0.0
        first_finite = None
        with np.errstate(all="ignore"):
            for k in range(max_halvings + 1):
                if k > 0:
                    params = 0.5 * (params + params_prev)
                    lin_pred = np.dot(self.exog, params) + self._offset_exposure
                    mu = self.family.fitted(lin_pred)
                dev = self._finite_deviance(mu)
                if dev is None:
                    continue
                in_domain = not check_domain or self._mean_in_domain(mu)
                if in_domain and (not finite_prev or dev <= dev_prev + tol):
                    return params, lin_pred, mu, dev, k > 0
                if first_finite is None:
                    first_finite = (params, lin_pred, mu, dev, k > 0)
        if first_finite is not None:
            return first_finite
        raise ValueError(
            "The IRLS step could not be halved to a step with a finite "
            "deviance. Provide better start_params."
        )

    def _halve_start_step(self, lin_pred, lin_pred_prev):
        """
        Halve a step from the starting values of the mean to a negative mean

        Parameters
        ----------
        lin_pred : ndarray
            Linear predictor after the full IRLS step.
        lin_pred_prev : ndarray
            Linear predictor before the step, which gives a mean that is not
            negative.

        Returns
        -------
        lin_pred : ndarray
            The linear predictor of the halved step.
        mu : ndarray
            The mean of the halved step.

        Notes
        -----
        The starting values of the mean are not a fit of the model, so that
        there are no previous parameters. The step is halved on the scale of
        the linear predictor, up to 30 times, until the mean is not negative.
        The next IRLS step starts from that mean, as from starting values.
        """
        with np.errstate(all="ignore"):
            for _ in range(30):
                lin_pred = 0.5 * (lin_pred + lin_pred_prev)
                mu = self.family.fitted(lin_pred)
                if self._mean_in_domain(mu):
                    break
        return lin_pred, mu

    def _update_history(self, tmp_result, mu, history):
        """
        Helper method to update history during iterative fit.
        """
        history["params"].append(tmp_result.params)
        history["deviance"].append(
            self.family.deviance(
                self.endog, mu, self.var_weights, self.freq_weights, self.scale
            )
        )
        return history

    def estimate_scale(self, mu):
        """
        Estimate the dispersion/scale.

        Type of scale can be chosen in the fit method.

        Parameters
        ----------
        mu : ndarray
            mu is the mean response estimate

        Returns
        -------
        float
            Estimate of scale

        See Also
        --------
        statsmodels.genmod.generalized_linear_model.GLM.fit

        Notes
        -----
        The default scale for Binomial, Poisson and Negative Binomial
        families is 1.  The default for the other families is Pearson's
        Chi-Square estimate divided by ``df_resid``.

        .. versionchanged:: 0.16.0

           The Pearson (``X2``) and deviance (``dev``) estimates raise a
           ``ValueError`` when ``df_resid`` is zero or negative. They were
           infinite or negative, and the standard errors were infinite or
           NaN. A numeric scale and the default scale of 1 are unchanged.
        """
        if not self.scaletype:
            if isinstance(
                self.family,
                (families.Binomial, families.Poisson, families.NegativeBinomial),
            ):
                return 1.0
            else:
                return self._estimate_x2_scale(mu)

        if is_float_like(self.scaletype):
            return float(self.scaletype)

        if isinstance(self.scaletype, str):
            scaletype = string_like(self.scaletype, "scaletype", options=("x2", "dev"))
            if scaletype == "x2":
                return self._estimate_x2_scale(mu)
            else:  # scaletype == "dev"
                self._check_df_resid_for_scale()
                deviance = self.family.deviance(
                    self.endog, mu, self.var_weights, self.freq_weights, 1.0
                )
                # item, unlike float, keeps the complex mu of a derivative
                return np.divide(deviance, self.df_resid).item()
        else:
            raise ValueError(
                f"Scale {self.scaletype} with type {type(self.scaletype)} not understood"
            )

    def _check_df_resid_for_scale(self):
        # Pearson and deviance scales divide by df_resid. A negative value
        # makes the scale negative and the standard errors NaN, and zero
        # makes both infinite.
        if self.df_resid <= 0:
            raise ValueError(
                "df_resid is not positive, so the Pearson or deviance scale "
                "cannot be estimated. This happens when the observations, "
                "or the freq_weights, sum to no more than the number of "
                "parameters. Use var_weights when the weights are not "
                "frequencies, or pass a numeric scale."
            )

    def _estimate_x2_scale(self, mu):
        # endog of a Binomial model with (successes, failures) columns is the
        # proportion of successes, so the squared residuals are weighted by
        # the number of trials, as in pearson_chi2
        self._check_df_resid_for_scale()
        resid = np.power(self.endog - mu, 2) * self.iweights * self.n_trials
        # item, unlike float, keeps the complex mu of a derivative
        return np.divide(
            np.sum(resid / self.family.variance(mu)), self.df_resid
        ).item()

    def estimate_tweedie_power(self, mu, method="brentq", low=1.01, high=5.0):
        """
        Tweedie specific function to estimate scale and the variance parameter.
        The variance parameter is also referred to as p, xi, or shape.

        Parameters
        ----------
        mu : ndarray
            Fitted mean response variable
        method : str, optional
            Scipy optimizer used to solve the Pearson equation. Only brentq
            currently supported. The default is 'brentq'.
        low : float, optional
            Low end of the bracketing interval [a,b] to be used in the search
            for the power. Defaults to 1.01.
        high : float, optional
            High end of the bracketing interval [a,b] to be used in the search
            for the power. Defaults to 5.

        Returns
        -------
        power : float
            The estimated shape or power.
        """
        if method == "brentq":
            from scipy.optimize import brentq

            def psi_p(power, mu):
                scale = (
                    self.iweights * (self.endog - mu) ** 2 / (mu**power)
                ).sum() / self.df_resid
                return (
                    np.sum(
                        self.iweights
                        * ((self.endog - mu) ** 2 / (scale * (mu**power)) - 1)
                        * np.log(mu)
                    )
                    / self.freq_weights.sum()
                )

            power = brentq(psi_p, low, high, args=(mu))
        else:
            raise NotImplementedError("Only brentq can currently be used")
        return power

    def predict(
        self, params, exog=None, exposure=None, offset=None, which="mean"
    ):
        """
        Return predicted values for a design matrix

        Parameters
        ----------
        params : array_like
            Parameters / coefficients of a GLM.
        exog : array_like, optional
            Design / exogenous data. If exog is None, model exog is used.
        exposure : array_like, optional
            Exposure time values, only can be used with the log link
            function.  See notes for details.
        offset : array_like, optional
            Offset values.  See notes for details.
        which : {'mean', 'linear', 'var_unscaled'}, optional
            Statistic to predict. Default is 'mean'.

            - 'mean' returns the conditional expectation of endog E(y | x),
              i.e., inverse of the model's link function of linear predictor.
            - 'linear' returns the linear predictor of the mean function.
            - 'var_unscaled' variance of endog implied by the likelihood model.
              This does not include scale or var_weights.

        Returns
        -------
        ndarray
            An array of fitted values

        Notes
        -----
        Any `exposure` and `offset` provided here take precedence over
        the `exposure` and `offset` used in the model fit.  If `exog`
        is passed as an argument here, then any `exposure` and
        `offset` values in the fit will be ignored.

        Exposure values must be strictly positive.

        .. deprecated:: 0.16.0

           An exposure of 0, whose predicted mean is 0, gives a
           ``FutureWarning``, except with ``which="linear"``, which raises a
           ``ValueError``. It will raise a ``ValueError`` after statsmodels
           0.18 is released. ``get_distribution`` raises a ``ValueError`` for
           an exposure of 0.

        .. versionchanged:: 0.16.0

           An ``offset`` or ``exposure`` with one column, such as
           ``df[["log_pop"]]``, is used as a 1d array. Before, the
           prediction was an array of shape (nobs, nobs), or a
           ``DataFrame`` offset raised a ``ValueError``.

        .. versionchanged:: 0.16.0

           With an ``offset`` Series, ``which="linear"`` returns an ndarray,
           as the other values of ``which`` do. Before, it returned a Series
           with the index of the offset, and the results' ``predict``
           returned NaN where that index differed from the index of ``exog``.
        """
        # Use fit offset if appropriate
        if offset is None and exog is None and self._has_offset:
            offset = self.offset
        elif offset is None:
            offset = 0.0
        else:
            offset = array_like(
                _one_column_as_1d(offset, "offset"),
                "offset",
                dtype=np.floating,
                mindim=None,
                allow_complex=False,
            )

        if exposure is not None and not isinstance(
            self.family.link, families.links.Log
        ):
            raise ValueError("exposure can only be used with the log link function")

        # Use fit exposure if appropriate
        if exposure is None and exog is None and self._has_exposure:
            # Already logged
            exposure = self.exposure
        elif exposure is None:
            exposure = 0.0
        else:
            exposure = array_like(
                _one_column_as_1d(exposure, "exposure"),
                "exposure",
                dtype=np.floating,
                mindim=None,
                allow_complex=False,
            )
            zero = exposure == 0
            # the linear predictor of a zero exposure is -inf
            if np.any(exposure < 0) or (np.any(zero) and which == "linear"):
                raise ValueError(
                    "exposure must be positive, got non-positive values"
                )
            if np.any(zero):
                warnings.warn(
                    "An exposure of 0 is deprecated and will raise a ValueError "
                    "in statsmodels 0.18. The mean of these rows is 0. Pass a "
                    "positive exposure, and use 0 for the predicted mean of the "
                    "rows without exposure.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
            with np.errstate(divide="ignore"):
                exposure = np.log(exposure)

        which = string_like(
            which, "which", options=("mean", "linear", "var_unscaled"), lower=False
        )
        if exog is None:
            exog = self.exog
        else:
            exog = array_like(exog, "exog", dtype=np.floating)

        linpred = np.dot(exog, params) + offset + exposure

        if which == "mean":
            return self.family.fitted(linpred)
        elif which == "linear":
            return linpred
        else:  # which == "var_unscaled"
            mean = self.family.fitted(linpred)
            var_ = self.family.variance(mean)
            return var_

    def get_distribution(
        self,
        params,
        scale=None,
        exog=None,
        exposure=None,
        offset=None,
        var_weights=1.0,
        n_trials=1.0,
    ):
        """
        Return a instance of the predictive distribution.

        Parameters
        ----------
        params : array_like
            The model parameters.
        scale : float, optional
            The scale parameter.
        exog : array_like, optional
            The predictor variable matrix.
        offset : array_like, optional
            Offset variable for predicted mean.
        exposure : array_like, optional
            Log(exposure) will be added to the linear prediction.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        n_trials : int or array_like, optional
            Number of trials for the binomial distribution, the same for all
            observations or one for each. The default is 1 which corresponds
            to a Bernoulli random variable.

        Returns
        -------
        gen
            Instance of a scipy frozen distribution based on estimated
            parameters.
            Use the ``rvs`` method to generate random values.

        Notes
        -----
        Due to the behavior of ``scipy.stats.distributions objects``, the
        returned random number generator must be called with ``gen.rvs(n)``
        where ``n`` is the number of observations in the data set used
        to fit the model.  If any other value is used for ``n``, misleading
        results will be produced.
        """
        scale = float_like(scale, "scale", optional=True)
        # use scale=1, independent of QMLE scale for discrete
        if isinstance(
            self.family,
            (families.Binomial, families.Poisson, families.NegativeBinomial),
        ):
            scale = 1.0

        _check_distribution_exposure(exposure)
        mu = self.predict(params, exog, exposure, offset, which="mean")

        kwds = {}
        if np.any(n_trials != 1) and isinstance(self.family, families.Binomial):

            kwds["n_trials"] = n_trials

        distr = self.family.get_distribution(mu, scale, var_weights=var_weights, **kwds)
        return distr

    def _check_endog_domain(self):
        # warn if endog is outside of the support of the distribution of the
        # family, the loglikelihood and the deviance are then not valid
        family = self.family
        if isinstance(family, families.Binomial):
            # endog is the proportion of successes after _setup_binomial
            outside = (self.endog < 0) | (self.endog > 1)
            support = "in the interval [0, 1]"
        elif isinstance(family, (families.Poisson, families.NegativeBinomial)):
            outside = self.endog < 0
            support = "nonnegative"
        elif isinstance(family, (families.Gamma, families.InverseGaussian)):
            outside = self.endog <= 0
            support = "positive"
        else:
            return
        n_outside = int(np.count_nonzero(outside))
        if n_outside > 0:
            warnings.warn(
                f"endog has {n_outside} values outside of the support of the "
                f"{type(family).__name__} family, which requires endog to be "
                f"{support}. The log-likelihood, the deviance and the "
                "results based on them are not valid.",
                DomainWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

    def _setup_binomial(self, n_trials=None):
        # this checks what kind of data is given for Binomial.
        # family will need a reference to endog if this is to be removed from
        # preprocessing
        self.n_trials = np.ones(self.endog.shape[0])  # For binomial
        if isinstance(self.family, families.Binomial):
            # initialize stores the number of trials in the family, so each
            # model gets its own copy of a family instance that is shared
            self.family = copy.copy(self.family)
            # The family of another model, such as res.model.family, has the
            # trials of that model. initialize sets them for a two-column
            # endog, and a model rebuilt from a fitted one passes n_trials.
            self.family.n = 1 if n_trials is None else n_trials
            tmp = self.family.initialize(self.endog, self.freq_weights)
            self.endog = tmp[0]
            self.n_trials = tmp[1]
            self._init_keys.append("n_trials")

    def fit(
        self,
        start_params=None,
        maxiter=100,
        method="IRLS",
        tol=1e-8,
        scale=None,
        cov_type="nonrobust",
        cov_kwds=None,
        use_t=None,
        full_output=True,
        disp=False,
        max_start_irls=3,
        **kwargs,
    ):
        """
        Fits a generalized linear model for a given family.

        Parameters
        ----------
        start_params : array_like, optional
            Initial guess of the solution for the log-likelihood maximization.
            The index of a Series is matched to the parameter names, see
            :ref:`labelled_inputs`.
            The default is family-specific and is given by the
            ``family.starting_mu(endog)``. If start_params is given then the
            initial mean will be calculated as ``np.dot(exog, start_params)``.
            A ``ValueError`` is raised for IRLS if the mean or the IRLS
            weights at start_params are not finite, for example if the
            exponential of the linear predictor overflows.
        maxiter : int, optional
            Default is 100.
        method : str, optional
            Default is 'IRLS' for iteratively reweighted least squares.
            Otherwise gradient optimization is used.
        tol : float, optional
            Convergence tolerance.  Default is 1e-8.
        scale : {'X2', 'dev'} or float, optional
            `scale` can be 'X2', 'dev', or a float
            The default value is None, which uses `X2` for Gamma, Gaussian,
            and Inverse Gaussian.
            `X2` is Pearson's chi-square divided by `df_resid`.
            The default is 1 for the Binomial and Poisson families.
            `dev` is the deviance divided by df_resid

            .. versionchanged:: 0.16.0

               For a Binomial model with a two-column (successes, failures)
               endog, `X2` uses Pearson's chi-square of the counts,
               ``pearson_chi2``. Before, it left out the number of trials,
               so that the scale and the standard errors were too small.

            .. deprecated:: 0.16.0

               A ``Decimal`` or bytes ``scale`` is converted to a float with a
               ``FutureWarning``. It will raise a ``TypeError`` after
               statsmodels 0.18 is released.
        cov_type : str, optional
            The type of parameter estimate covariance matrix to compute.
            "HC1", "HC2" and "HC3" are not implemented for GLM and fall back
            to "HC0" with a ``SpecificationWarning``.
            The robust (sandwich) covariance types use the inverse of the
            observed information as the bread. With ``optim_hessian="eim"``
            and a method other than "IRLS", for example ``method="newton"``,
            they use the inverse of the expected information instead. The two
            agree for canonical links and can differ for non-canonical links,
            such as the log link with Gamma.
        cov_kwds : dict-like, optional
            Extra arguments for calculating the covariance of the parameter
            estimates.
        use_t : bool, optional
            If True, the Student t-distribution is used for inference.
        full_output : bool, optional
            Deprecated: False has no effect and issues a ``FutureWarning``.
            The output of the optimizer is in the Results object's
            mle_retvals attribute. The output is dependent on the solver.
            See LikelihoodModelResults notes section for more information.
            Not used if method is IRLS.

            .. versionchanged:: 0.16.0

               ``mle_retvals`` is also set with ``full_output=False``.
               Before, it was missing.
        disp : bool, optional
            Set to True to print convergence messages.  Not used if method is
            IRLS.
        max_start_irls : int, optional
            The number of IRLS iterations used to obtain starting
            values for gradient optimization.  Only relevant if
            `method` is set to something other than 'IRLS'.
        atol : float, optional
            (available with IRLS fits) The absolute tolerance criterion that
            must be satisfied. Defaults to ``tol``. Convergence is attained
            when: :math:`rtol * prior + atol > abs(current - prior)`
        rtol : float, optional
            (available with IRLS fits) The relative tolerance criterion that
            must be satisfied. Defaults to 0 which means ``rtol`` is not used.
            Convergence is attained when:
            :math:`rtol * prior + atol > abs(current - prior)`
        tol_criterion : {"deviance", "params"}, optional
            (available with IRLS fits) Defaults to ``'deviance'``. Can
            optionally be ``'params'``.
        wls_method : {"lstsq", "pinv", "qr"}, optional
            (available with IRLS fits) options are 'lstsq', 'pinv' and 'qr'
            specifies which linear algebra function to use for the irls
            optimization. Default is `lstsq` which uses the same underlying
            svd based approach as 'pinv', but is faster during iterations.
            'lstsq' and 'pinv' regularize the estimate in singular and
            near-singular cases by truncating small singular values based
            on `rcond` of the respective numpy.linalg function. 'qr' is
            only valid for cases that are not singular nor near-singular.
        optim_hessian : {'eim', 'oim'}, optional
            (available with scipy optimizer fits) When 'oim'--the default--the
            observed Hessian is used in fitting. 'eim' is the expected Hessian.
            This may provide more stable fits, but adds assumption that the
            Hessian is correctly specified.
        step_halving : {True, False, "finite"}, optional
            (available with ``method="newton"``) What is done with a step of
            Newton's method that gives a log-likelihood that is not finite or
            lower. The default is True, which halves such a step up to 30
            times, if the link is the canonical link of the family. For the
            other links the default is ``"finite"``, which halves only a step
            that gives a log-likelihood that is not finite. A step that gives
            a lower log-likelihood is kept for these links, since for some of
            them, for example the square root link, the score and the Hessian
            are not the derivatives of the log-likelihood where the linear
            predictor is negative. False takes the full step. See Notes of
            `LikelihoodModel.fit`.

            .. versionadded:: 0.16.0

        Returns
        -------
        GLMResults
            The results of the fit.

        Notes
        -----
        If method is 'IRLS', then an additional keyword 'attach_wls' is
        available. This is currently for internal use only and might change
        in future versions. If attach_wls' is true, then the final WLS
        instance of the IRLS iteration is attached to the results instance
        as `results_wls` attribute.

        A step of the IRLS iteration that gives a mean, IRLS weights or a
        deviance that are not finite is halved towards the previous parameters,
        up to 30 times, so that the fit converges from starting values for
        which the full step overflows. For the canonical link of the family,
        where IRLS is Newton's method, a step that increases the deviance is
        halved as well, and so is a step that gives a negative mean of a
        family with a positive mean, for example of the Gamma family with the
        inverse power link, if a step with a mean that is not negative is
        found. The first step, from the starting values of the mean, is then
        halved on the scale of the linear predictor, towards the linear
        predictor of the starting values, and IRLS starts again from that
        mean. The convergence is not tested after a halved step. If there is
        no finite step a ``ValueError`` is raised, and a ``ValueError`` is
        raised if the mean or the weights at start_params are not finite.

        .. versionchanged:: 0.16.0

           Steps of IRLS and of Newton's method are halved. Before, a step
           that was not finite gave nan parameters with ``converged`` True for
           Newton's method, and the IRLS fit raised a ``ValueError`` that did
           not mention start_params. Steps of IRLS that give a negative mean
           for a canonical link are halved, so that the fit of the Gamma
           family with its inverse power link no longer ends with negative
           fitted values.
        """
        if isinstance(scale, str):
            scale = string_like(scale, "scale", options=("x2", "dev"))
        elif scale is not None:
            if isinstance(scale, (Decimal, bytes)):
                number = float(scale)
                warnings.warn(
                    f"Passing scale of type {type(scale).__name__} is deprecated "
                    "and will raise a TypeError in statsmodels 0.18. It is "
                    "converted to a float. Pass scale as a float instead.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                scale = number
            # GH-6627
            scale = float_like(scale, "scale")
            if not scale > 0:
                raise ValueError(f"scale must be positive, got {scale}")
        self.scaletype = scale
        start_params = base._match_params(
            self, start_params, f"{type(self).__name__}.fit"
        )

        if method.lower() == "irls":
            if cov_type.lower() == "eim":
                cov_type = "nonrobust"
            return self._fit_irls(
                start_params=start_params,
                maxiter=maxiter,
                tol=tol,
                scale=scale,
                cov_type=cov_type,
                cov_kwds=cov_kwds,
                use_t=use_t,
                **kwargs,
            )
        else:
            self._optim_hessian = kwargs.get("optim_hessian")
            if self._optim_hessian is not None:
                del kwargs["optim_hessian"]
            self._tmp_like_exog = np.empty_like(self.exog, dtype=float)
            fit_ = self._fit_gradient(
                start_params=start_params,
                method=method,
                maxiter=maxiter,
                tol=tol,
                scale=scale,
                full_output=full_output,
                disp=disp,
                cov_type=cov_type,
                cov_kwds=cov_kwds,
                use_t=use_t,
                max_start_irls=max_start_irls,
                **kwargs,
            )
            # NOTE: `_optim_hessian`/`_tmp_like_exog` are reset (not deleted)
            # to their __init__ defaults so `hessian` behaves consistently
            # for anyone calling it directly after this fit() call.
            self._optim_hessian = None
            self._tmp_like_exog = np.empty_like(self.exog, dtype=float)
            return fit_

    def _fit_gradient(
        self,
        start_params=None,
        method="newton",
        maxiter=100,
        tol=1e-8,
        full_output=True,
        disp=True,
        scale=None,
        cov_type="nonrobust",
        cov_kwds=None,
        use_t=None,
        max_start_irls=3,
        **kwargs,
    ):
        """
        Fits a generalized linear model for a given family iteratively
        using the scipy gradient optimizers.
        """

        # fix scale during optimization, see #4616
        scaletype = self.scaletype
        self.scaletype = 1.0

        if (max_start_irls > 0) and (start_params is None):
            irls_rslt = self._fit_irls(
                start_params=start_params,
                maxiter=max_start_irls,
                tol=tol,
                scale=1.0,
                cov_type="nonrobust",
                cov_kwds=None,
                use_t=None,
                **kwargs,
            )
            start_params = irls_rslt.params
            del irls_rslt
        fit_kwargs = dict(kwargs)
        if method == "newton" and "step_halving" not in fit_kwargs:
            if not self._canonical_link():
                # For some other links, for example Sqrt, the score and the
                # Hessian are not the derivatives of the log-likelihood where
                # the mean is outside of its domain, so that a step is only
                # halved if it is not finite.
                fit_kwargs["step_halving"] = "finite"
        # bfgs, cg and ncg do not return the number of iterations, it is
        # counted from the solutions that retall collects
        count_iterations = method.lower() in ("bfgs", "cg", "ncg")
        retall = fit_kwargs.pop("retall", False)
        rslt = super().fit(
            start_params=start_params,
            maxiter=maxiter,
            full_output=full_output,
            method=method,
            disp=disp,
            retall=retall or count_iterations,
            **fit_kwargs,
        )

        # reset scaletype to original
        self.scaletype = scaletype

        mu = self.predict(rslt.params)
        scale = self.estimate_scale(mu)

        if cov_type.lower() == "eim":
            oim = False
            cov_type = "nonrobust"
        else:
            oim = True

        try:
            hessian = -self.hessian(rslt.params, observed=oim)
            cov_p = np.linalg.inv(hessian) / scale
        except LinAlgError:
            warnings.warn(
                "Inverting hessian failed, no bse or cov_params available",
                HessianInversionWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            # computed with scale = 1, so it does not include the scale
            cov_p = rslt.normalized_cov_params

        results_class = getattr(self, "_results_class", GLMResults)
        results_class_wrapper = getattr(
            self, "_results_class_wrapper", GLMResultsWrapper
        )
        glm_results = results_class(
            self,
            rslt.params,
            cov_p,
            scale,
            cov_type=cov_type,
            cov_kwds=cov_kwds,
            use_t=use_t,
        )

        history = {"iteration": 0}
        # LikelihoodModel.fit always returns the optimizer output, also with
        # the deprecated full_output=False
        glm_results.mle_retvals = rslt.mle_retvals
        if "iterations" in rslt.mle_retvals:
            history["iteration"] = rslt.mle_retvals["iterations"]
        elif count_iterations:
            # the first solution is start_params
            history["iteration"] = len(rslt.mle_retvals["allvecs"]) - 1
            if not retall:
                del rslt.mle_retvals["allvecs"]
        glm_results.converged = rslt.mle_retvals["converged"]
        glm_results.method = method
        glm_results.fit_history = history

        return results_class_wrapper(glm_results)

    def _fit_irls(
        self,
        start_params=None,
        maxiter=100,
        tol=1e-8,
        scale=None,
        cov_type="nonrobust",
        cov_kwds=None,
        use_t=None,
        **kwargs,
    ):
        """
        Fits a generalized linear model for a given family using
        iteratively reweighted least squares (IRLS).
        """
        attach_wls = kwargs.pop("attach_wls", False)
        atol = kwargs.get("atol")
        rtol = kwargs.get("rtol", 0.0)
        tol_criterion = kwargs.get("tol_criterion", "deviance")
        wls_method = kwargs.get("wls_method", "lstsq")
        atol = tol if atol is None else atol

        endog = self.endog
        wlsexog = self.exog
        # The parameters and the deviance of the last step, used to halve a
        # step that gives a non-finite or a larger deviance. They are not
        # known if the iteration starts from starting values of the mean, since
        # that mean is not a fit of the model.
        params_prev = None
        dev_prev = None
        # IRLS is Newton's method for a canonical link, and a step that
        # increases the deviance is halved. For the other links the iterates
        # are not monotone, so that only a step that is not finite is halved.
        monotone = self._canonical_link()
        if start_params is None:
            start_params = np.zeros(self.exog.shape[1])
            mu = self.family.starting_mu(self.endog)
            lin_pred = self.family.predict(mu)
        else:
            lin_pred = np.dot(wlsexog, start_params) + self._offset_exposure
            with np.errstate(all="ignore"):
                mu = self.family.fitted(lin_pred)
                start_weights = self.family.weights(mu)
            if not (np.all(np.isfinite(mu)) and np.all(np.isfinite(start_weights))):
                raise ValueError(
                    "The mean or the IRLS weights at start_params are not "
                    "finite. Provide other start_params."
                )
            params_prev = np.asarray(start_params, dtype=float)
            if monotone:
                dev_prev = self._unscaled_deviance(mu)
        self.scale = self.estimate_scale(mu)
        dev = self.family.deviance(
            self.endog, mu, self.var_weights, self.freq_weights, self.scale
        )
        if np.isnan(dev):
            raise ValueError(
                "The first guess on the deviance function "
                "returned a nan.  This could be a boundary "
                " problem and should be reported."
            )

        # first guess on the deviance is assumed to be scaled by 1.
        # params are none to start, so they line up with the deviance
        history = dict(params=[np.inf, start_params], deviance=[np.inf, dev])
        converged = False
        last_halved = False
        criterion = history[tol_criterion]
        # This special case is used to get the likelihood for a specific
        # params vector.
        if maxiter == 0:
            mu = self.family.fitted(lin_pred)
            self.scale = self.estimate_scale(mu)
            wls_results = lm.RegressionResults(self, start_params, None)
            iteration = 0
        for iteration in range(maxiter):
            self.weights = self.iweights * self.n_trials * self.family.weights(mu)
            wlsendog = (
                lin_pred
                + self.family.link.deriv(mu) * (self.endog - mu)
                - self._offset_exposure
            )
            wls_mod = reg_tools._MinimalWLS(
                wlsendog, wlsexog, self.weights, check_endog=True, check_weights=True
            )
            wls_results = wls_mod.fit(method=wls_method)
            lin_pred_prev = lin_pred
            lin_pred = np.dot(self.exog, wls_results.params)
            lin_pred += self._offset_exposure
            halved = False
            restarted = False
            if params_prev is not None:
                # a step that gives a non-finite deviance (or a larger one or
                # a negative mean, for a canonical link) is halved towards the
                # last parameters
                with np.errstate(all="ignore"):
                    mu = self.family.fitted(lin_pred)
                params, lin_pred, mu, dev, halved = self._halve_irls_step(
                    wls_results.params,
                    params_prev,
                    lin_pred,
                    mu,
                    dev_prev,
                    check_domain=monotone,
                )
                if monotone:
                    dev_prev = dev
                if halved:
                    wls_results.params = params
            else:
                mu = self.family.fitted(lin_pred)
                if not np.all(np.isfinite(mu)):
                    raise ValueError(
                        "The IRLS step from the starting values of the mean "
                        "gave a non-finite linear predictor or mean. Provide "
                        "start_params."
                    )
                if monotone and not self._mean_in_domain(mu):
                    # there are no previous parameters, so the step is halved
                    # towards the previous linear predictor, which restarts
                    # IRLS from a mean that is not negative
                    lin_pred, mu = self._halve_start_step(lin_pred, lin_pred_prev)
                    restarted = True
                if monotone:
                    dev_prev = self._unscaled_deviance(mu)
            last_halved = halved
            # the linear predictor of a restart is not a fit of the model
            params_prev = (
                None if restarted else np.asarray(wls_results.params, dtype=float)
            )
            history = self._update_history(wls_results, mu, history)
            self.scale = self.estimate_scale(mu)
            if endog.squeeze().ndim == 1 and np.allclose(mu - endog, 0):
                msg = (
                    "Perfect separation or prediction detected, "
                    "parameter may not be identified"
                )
                warnings.warn(
                    msg,
                    category=PerfectSeparationWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
            # a halved step is shorter than the step of IRLS, so the change of
            # the deviance does not show that the iteration converged
            converged = not halved and _check_convergence(
                criterion, iteration + 1, atol, rtol
            )
            if converged:
                break
        self.mu = mu

        if maxiter > 0:  # Only if iterative used
            wls_method2 = "pinv" if wls_method == "lstsq" else wls_method
            wls_model = lm.WLS(wlsendog, wlsexog, self.weights)
            wls_results = wls_model.fit(method=wls_method2)

        params = wls_results.params
        if maxiter > 0 and last_halved:
            # the last step was halved, so the refit of WLS gives other params
            params = params_prev
        glm_results = GLMResults(
            self,
            params,
            wls_results.normalized_cov_params,
            self.scale,
            cov_type=cov_type,
            cov_kwds=cov_kwds,
            use_t=use_t,
        )

        glm_results.method = "IRLS"
        glm_results.mle_settings = {}
        glm_results.mle_settings["wls_method"] = wls_method
        glm_results.mle_settings["optimizer"] = glm_results.method
        if (maxiter > 0) and (attach_wls is True):
            glm_results.results_wls = wls_results
        history["iteration"] = iteration + 1
        glm_results.fit_history = history
        glm_results.converged = converged
        return GLMResultsWrapper(glm_results)

    def fit_regularized(
        self,
        method="elastic_net",
        alpha=0.0,
        start_params=None,
        refit=False,
        opt_method="bfgs",
        **kwargs,
    ):
        r"""
        Return a regularized fit to a linear regression model.

        Parameters
        ----------
        method : {'elastic_net', 'l1_slsqp'}, optional
            'elastic_net' uses coordinate descent and supports the full
            elastic net penalty.  'l1_slsqp' solves a smooth constrained
            reformulation of the L1 problem with slsqp, an interior
            point style method, and only supports the lasso penalty
            (L1_wt must be 1).
        alpha : float or array_like, optional
            The penalty weight.  If a scalar, the same penalty weight
            applies to all variables in the model.  If a vector, it
            must have the same length as `params`, and contains a
            penalty weight for each coefficient.  The default is 0, which
            applies no penalty and gives the unpenalized maximum likelihood
            estimate.  The index of a Series is matched to the parameter
            names, see :ref:`labelled_inputs`.

            .. versionchanged:: 0.16.0

               With ``method="elastic_net"`` and ``L1_wt`` greater than 0, a
               Series whose labels are not integers is matched to the
               parameter names, and a Series or an array with one value is
               the weight of every parameter. Before, these raised an
               exception.
        start_params : array_like, optional
            Starting values for `params`.

            .. versionchanged:: 0.16.0

               With ``method="elastic_net"`` and ``L1_wt`` greater than 0, a
               list or tuple is accepted and integer values are converted to
               float. Before, a list or tuple raised, and integer starting
               values truncated the estimates to integers.
        refit : bool, optional
            If True, the model is refit using only the variables that
            have non-zero coefficients in the regularized fit.  The
            refitted model is not regularized.  The default is False.

            .. versionchanged:: 0.16.0

               The refit results use the names of pandas data, as those of
               ``fit`` do. Before, they were not wrapped.
        opt_method : str, optional
            The method used for numerical optimization.
        **kwargs
            Additional keyword arguments used when fitting the model.

        Returns
        -------
        RegularizedResultsWrapper or GLMResults
            The penalized estimates in a ``RegularizedResults`` instance. With
            ``refit=True``, the unpenalized fit of the model with only the
            variables that have non-zero coefficients, except for the ridge
            fit (``L1_wt=0``), which ignores `refit`.

        Notes
        -----
        The penalty is the ``elastic net`` penalty, which is a
        combination of L1 and L2 penalties.

        The function that is minimized is:

        .. math::

            -loglike/n + alpha*((1-L1\_wt)*|params|_2^2/2 + L1\_wt*|params|_1)

        where :math:`|*|_1` and :math:`|*|_2` are the L1 and L2 norms, and
        ``n`` is the sum of ``freq_weights``, which is the number of rows if
        the model has no ``freq_weights``. A fit with ``freq_weights`` has the
        same estimates as a fit to the data with each row repeated according
        to its weight. The ``var_weights`` are not part of ``n``. They enter
        ``loglike``, so that multiplying ``var_weights`` by a constant changes
        the estimates. The log-likelihood is computed with a scale of 1.

        .. versionchanged:: 0.16.0

           ``n`` is the sum of ``freq_weights``. Before, it was the number of
           rows, so that the estimates of fits with ``freq_weights`` differed
           from those of the data with repeated rows. The estimates of fits
           without ``freq_weights`` are unchanged.

        .. warning::

           The estimates of the ridge fit (``L1_wt=0``) of a family with an
           estimated scale (all families except ``Binomial``, ``Poisson`` and
           ``NegativeBinomial``) are different from those of versions before
           0.16.0, and the difference is large if the estimated scale is far
           from 1. The estimates of the other fits (``L1_wt`` greater than 0
           and ``method="l1_slsqp"``) and of the ridge fit of ``Binomial``,
           ``Poisson`` and ``NegativeBinomial`` are not affected.

        .. versionchanged:: 0.16.0

           The ridge fit uses a scale of 1 in the log-likelihood, as the other
           fits do, and so minimizes the function above. Before, it used the
           scale estimated at the current parameters. Where that fit
           converged, its estimates were those of the ridge problem with the
           penalty weight ``alpha`` multiplied by the scale estimated at the
           estimates: the shrinkage was too strong if the estimated scale is
           greater than 1 and too weak if it is smaller. To get the penalty of
           earlier versions, multiply ``alpha`` by that scale, see the
           example. The fit of earlier versions often stopped early with a
           ``ConvergenceWarning``, and its estimates are then not those of any
           penalty and cannot be reproduced.

        Every element of ``params`` is penalized, including the coefficient
        of the constant, and the columns of ``exog`` are used as they are.
        Elastic net fits often leave the intercept unpenalized and
        standardize the columns. A vector ``alpha`` gives the estimates of
        such a fit, with the same penalty weight ``alpha`` and share
        ``L1_wt`` of the L1 penalty:

        * To leave the constant unpenalized, give it the penalty weight 0.
          If the constant is the first of the ``k`` columns of ``exog``, use
          ``alpha * np.r_[0.0, np.ones(k - 1)]``.
        * To standardize the columns, let ``sd`` be the standard deviations
          of the columns other than the constant, with the divisor ``n``
          (and the ``freq_weights`` as weights, if the model has them). Use
          the weights ``alpha * np.r_[0.0, sd**2]`` for the ridge penalty
          (``L1_wt=0``) and ``alpha * np.r_[0.0, sd]`` for the lasso
          (``L1_wt=1``). For other values of ``L1_wt``, divide the columns
          of ``exog`` by ``sd``, fit with the weights
          ``alpha * np.r_[0.0, np.ones(k - 1)]`` and divide the estimated
          coefficients other than the constant by ``sd``.

        The estimates agree with those of such a fit up to the convergence
        tolerances of the two algorithms. Fits of the Gaussian family that
        also standardize the response, fitting ``endog / sd_y`` with the
        penalty weight ``alpha / sd_y`` and multiplying the coefficients by
        ``sd_y``, where ``sd_y`` is the standard deviation of ``endog``
        computed as ``sd`` above, divide the weight of the L2 penalty,
        ``(1 - L1_wt) * alpha``, by ``sd_y`` and leave that of the L1
        penalty unchanged.

        Post-estimation results are based on the same data used to
        select variables, hence may be subject to overfitting biases.

        The default start is zero, unless the mean there is outside of the
        domain of the family: infinite for the default inverse power link of
        ``Gamma``, 1 for the log link of ``Binomial`` or 0 for the identity
        link of ``Poisson``. The fit then starts at the least squares fit to
        ``exog`` of the link of ``family.starting_mu(endog)``, the mean at
        which ``fit`` starts, less the offset and the log of the exposure.
        If that start is also outside of the domain, it is moved towards the
        least squares fit of a constant mean until it is inside.

        For a link whose inverse can give a mean outside of the domain of the
        family, such as the inverse power link of ``Gamma``, the steps of the
        elastic net stay in the domain. If the estimates are on its boundary,
        coordinate descent can stop short of the minimum, and ``converged`` is
        False.

        .. versionchanged:: 0.16.0

           The steps of the elastic net stay in the domain. Before, they could
           leave it, which gave estimates with a mean outside of the domain,
           reported as converged, or raised an error. The ``DomainWarning`` of
           the link is given when the model is created and is no longer
           repeated for each step of the fit.

        .. versionchanged:: 0.16.0

           Before, every fit started at zero, where the optimizers fail for
           such a link. The ridge fit (with the default ``opt_method``) and
           ``method="l1_slsqp"`` returned zeros with a
           ``ConvergenceWarning``, and the elastic net returned nan, or zeros
           without a warning for the log link of ``Binomial``.

        The elastic_net method uses the following keyword arguments.  The
        defaults given below apply to the coordinate descent algorithm that
        is used when L1_wt is not 0.  If L1_wt is 0, the ridge problem is
        solved using `opt_method` instead, and `maxiter`, `cnvrg_tol`,
        `zero_tol` and `refit` are ignored.

        maxiter : int, optional
            Maximum number of iterations (default 50).
        L1_wt : float, optional
            Must be in [0, 1].  The L1 penalty has weight L1_wt and the
            L2 penalty has weight 1 - L1_wt (default 1).
        cnvrg_tol : float, optional
            Convergence threshold for maximum parameter change after
            one sweep through all coefficients (default 1e-10).
        zero_tol : float, optional
            Coefficients below this threshold are treated as zero
            (default 1e-10).

        The l1_slsqp method uses the following keyword arguments:

        maxiter : int, optional
            Maximum number of iterations (default 1000).
        trim_mode : {'auto', 'size', 'off'}, optional
            If not 'off', trim (set to zero) parameters that would have
            been zero if the solver reached the theoretical minimum.
            If 'auto', trim params using the theoretical optimality
            conditions.  If 'size', trim params if they have very small
            absolute value.
        size_trim_tol : float, optional
            Tolerance used when trim_mode is 'size'.
        auto_trim_tol : float, optional
            Tolerance used when trim_mode is 'auto'.
        qc_tol : float, optional
            Print warning and do not allow auto trim when the
            optimality conditions are violated by this much.
        qc_verbose : bool, optional
            If True, print out a full QC report upon failure.
        acc : float, optional
            Requested accuracy as used by slsqp (default 1e-10).

        Examples
        --------
        The ridge fit of a Gaussian model, whose scale is estimated:

        >>> import numpy as np
        >>> import statsmodels.api as sm
        >>> rng = np.random.default_rng(0)
        >>> exog = sm.add_constant(rng.standard_normal((200, 3)))
        >>> endog = exog @ [1.0, 1.0, -0.5, 0.3] + 2.0 * rng.standard_normal(200)
        >>> mod = sm.GLM(endog, exog, family=sm.families.Gaussian())
        >>> alpha = 1.0
        >>> res = mod.fit_regularized(alpha=alpha, L1_wt=0)

        The penalty of versions before 0.16.0 is ``alpha`` multiplied by the
        scale estimated at the estimates. Iterate until the scale does not
        change:

        >>> scale = 1.0
        >>> for _ in range(100):
        ...     res_old = mod.fit_regularized(alpha=alpha * scale, L1_wt=0)
        ...     new_scale = mod.estimate_scale(mod.predict(res_old.params))
        ...     if abs(new_scale - scale) < 1e-6 * new_scale:
        ...         break
        ...     scale = new_scale

        ``res_old.params`` are the estimates that versions before 0.16.0
        returned for this model, to better than 1e-5. The scale estimated at
        them is about 5.6, so that the penalty weight of the earlier fit was
        about 5.6 times ``alpha`` and its coefficients are shrunk more than
        those of ``res.params``.
        """

        method = string_like(
            method, "method", options=("elastic_net", "l1_slsqp"), lower=False
        )
        if start_params is None:
            start_params = self._regularized_start_params()

        if method == "elastic_net" and kwargs.get("L1_wt", 1) == 0:
            # fit_elasticnet matches the labels of alpha for the other fits
            alpha = _match_alpha(
                alpha, self.exog_names, f"{type(self).__name__}.fit_regularized"
            )
            return self._fit_ridge(alpha, start_params, opt_method)

        from statsmodels.base.elastic_net import fit_elasticnet

        if method == "elastic_net":
            defaults = {
                "maxiter": 50,
                "L1_wt": 1,
                "cnvrg_tol": 1e-10,
                "zero_tol": 1e-10,
            }
        else:
            # l1_slsqp uses an interior point style method, in contrast
            # to the coordinate descent used by elastic_net.
            defaults = {"maxiter": 1000}

        defaults.update(kwargs)

        llkw = kwargs.get("loglike_kwds", {})
        sckw = kwargs.get("score_kwds", {})
        hekw = kwargs.get("hess_kwds", {})
        llkw["scale"] = 1
        sckw["scale"] = 1
        hekw["scale"] = 1
        defaults["loglike_kwds"] = llkw
        defaults["score_kwds"] = sckw
        defaults["hess_kwds"] = hekw

        result = fit_elasticnet(
            self,
            method=method,
            alpha=alpha,
            start_params=start_params,
            refit=refit,
            **defaults,
        )

        self.mu = self.predict(result.params)
        try:
            self.scale = self.estimate_scale(self.mu)
        except ValueError:
            if self.df_resid > 0:
                raise
            # The full model has no residual degrees of freedom, which is
            # common in a regularized fit with at least as many variables as
            # observations, so a Pearson or deviance scale cannot be
            # estimated. The results do not use this scale.
            self.scale = np.nan

        if not result.converged:
            warnings.warn(
                "Regularized fitting did not converge",
                ConvergenceWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        return result

    def _regularized_start_params(self):
        # Zero, unless the mean there is outside of the domain of the family,
        # as for the inverse power link of Gamma (infinite) or the log link of
        # Binomial (1), where the optimizers fail. Then the least squares fit
        # of the link of the mean at which IRLS starts, less the offset.
        start_params = np.zeros(self.exog.shape[1])
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            mu = self.predict(start_params)
        inside = np.isfinite(mu)
        if not isinstance(self.family, families.Gaussian):
            inside &= mu > 0
        if isinstance(self.family, families.Binomial):
            inside &= mu < 1
        if not np.all(inside):
            mu = self.family.starting_mu(self.endog)
            lin_pred = self.family.link(mu) - self._offset_exposure
            start_params = np.linalg.lstsq(self.exog, lin_pred, rcond=None)[0]
            finite = np.all(np.isfinite(start_params))
            if finite and not self._in_domain(start_params):
                # Move towards the fit of a constant mean, which is in the
                # domain if the model has a constant
                lin_pred = self.family.link(np.mean(mu)) - self._offset_exposure
                lin_pred = np.broadcast_to(lin_pred, self.endog.shape)
                const = np.linalg.lstsq(self.exog, lin_pred, rcond=None)[0]
                if self._in_domain(const):
                    step = start_params - const
                    while not self._in_domain(const + step):
                        step = step / 2
                    start_params = const + step
        return start_params

    @property
    def _restricted_domain(self):
        # False if the mean is in the domain of the family at every linear
        # predictor
        link = self.family.link
        if isinstance(link, families.links.Log):
            return isinstance(self.family, families.Binomial)
        if isinstance(link, families.links.Logit):
            return False
        return not (
            isinstance(self.family, families.Gaussian)
            and isinstance(link, families.links.Identity)
        )

    def _in_domain(self, params):
        # True if the mean at params is in the domain of the family or on its
        # boundary. Elastic net does not leave this domain.
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            lin_pred = np.dot(self.exog, params) + self._offset_exposure
            mu = self.family.link.inverse(lin_pred)
        if not np.all(np.isfinite(mu)):
            return False
        if isinstance(self.family, families.Gaussian):
            return True
        if isinstance(self.family, families.Binomial):
            return bool(np.all((mu >= 0) & (mu <= 1)))
        return bool(np.all(mu >= 0))

    def _fit_ridge(self, alpha, start_params, method):

        if start_params is None:
            start_params = np.zeros(self.exog.shape[1])

        def fun(x):
            llf = self.loglike(x, scale=1)
            return -(llf / self.wnobs - np.sum(alpha * x**2) / 2)

        def grad(x):
            return -(self.score(x, scale=1) / self.wnobs - alpha * x)

        from scipy.optimize import minimize

        from statsmodels.base.elastic_net import (
            RegularizedResults,
            RegularizedResultsWrapper,
        )

        mr = minimize(fun, start_params, jac=grad, method=method)
        params = mr.x

        if not mr.success:
            # mr.jac is None or a list for some methods of minimize
            ngrad = np.sqrt(np.sum(grad(params) ** 2))
            msg = f"GLM ridge optimization may have failed, |grad|={ngrad:f}"
            warnings.warn(
                msg, ConvergenceWarning, stacklevel=_stacklevel_outside_statsmodels()
            )

        results = RegularizedResults(self, params)
        results = RegularizedResultsWrapper(results)

        return results

    def fit_constrained(self, constraints, start_params=None, **fit_kwds):
        """
        Fit the model subject to linear equality constraints

        The constraints are of the form   `R params = q`
        where R is the constraint_matrix and q is the vector of
        constraint_values.

        The estimation creates a new model with transformed design matrix,
        exog, and converts the results back to the original parameterization.
        ``converged``, ``method``, ``fit_history`` and ``mle_retvals`` of the
        results are those of the fit of this model, which is in
        ``results_constrained``.

        .. versionchanged:: 0.16.0

           These attributes describe the constrained fit. They described a fit
           with ``maxiter=0``, so that ``converged`` was False.


        Parameters
        ----------
        constraints : formula expression or tuple
            If it is a tuple, then the constraint needs to be given by two
            arrays (constraint_matrix, constraint_value), i.e., (R, q).
            Otherwise, the constraints can be given as strings or list of
            strings.
            see t_test for details
        start_params : array_like, optional
            starting values for the optimization. `start_params` needs to be
            given in the original parameter space and are internally
            transformed.
        **fit_kwds : keyword arguments
            fit_kwds are used in the optimization of the transformed model.

        Returns
        -------
        results : Results instance

        Notes
        -----
        .. versionchanged:: 0.16.0

           Redundant constraints, which are implied by the others, do not
           change the results. Before, the parameters could be wrong, for
           example zero, or a ValueError was raised.
        """

        from statsmodels.base._constraints import (
            LinearConstraints,
            fit_constrained,
        )
        from statsmodels.formula._manager import FormulaManager

        # same pattern as in base.LikelihoodModel.t_test
        lc = FormulaManager().get_linear_constraints(
            constraints,
            self.exog_names,
            func=f"{type(self).__name__}.fit_constrained",
            names="constraints",
        )
        R, q = lc.constraint_matrix, lc.constraint_values

        # TODO: add start_params option, need access to tranformation
        #       fit_constrained needs to do the transformation
        params, cov, res_constr = fit_constrained(
            self, R, q, start_params=start_params, fit_kwds=fit_kwds
        )
        # create dummy results Instance, TODO: wire up properly
        # Its scale is replaced by the scale of the constrained fit below, so
        # it is not estimated. The unconstrained model can have no residual
        # degrees of freedom when the constrained model has some.
        res = self.fit(start_params=params, maxiter=0, scale=1.0)
        # the default scale type, as the dummy fit left it before, and the
        # scale of the results, as _fit_zeros sets it
        self.scaletype = None
        self.scale = res_constr.scale
        res._results.params = params
        res._results.cov_params_default = cov
        cov_type = fit_kwds.get("cov_type", "nonrobust")
        if cov_type != "nonrobust":
            res._results.normalized_cov_params = cov / res_constr.scale
        else:
            res._results.normalized_cov_params = None
        res._results.scale = res_constr.scale
        res._results._scaletype = res_constr._scaletype
        # without redundant constraints
        k_constr = int(np.linalg.matrix_rank(R))
        # not those of the unconstrained model adjusted by k_constr, whose exog
        # can be collinear or have more columns than observations
        res._results.df_resid = res_constr.df_resid
        res._results.df_model = res_constr.df_model
        res._results.constraints = LinearConstraints.from_formula_parser(lc)
        res._results.k_constr = k_constr
        res._results.results_constrained = res_constr
        # report the constrained fit, not the dummy fit
        res._results.converged = res_constr.converged
        res._results.method = res_constr.method
        res._results.fit_history = res_constr.fit_history
        if hasattr(res_constr, "mle_retvals"):
            # fit with a scipy optimizer, which has no mle_settings of IRLS
            res._results.mle_retvals = res_constr.mle_retvals
            del res._results.mle_settings
        return res

    @property
    def offset_name(self):
        """
        Name of the offset variable if available. If offset is not a Series,
        defaults to 'offset'. None if the model has no offset.
        """
        return self._offset_name

    @property
    def exposure_name(self):
        """
        Name of the exposure variable if available. If exposure is not a Series,
        defaults to 'exposure'. None if the model has no exposure.
        """
        return self._exposure_name

    @property
    def freq_weights_name(self):
        """
        Name of the freq weights variable if available. If freq_weights is not a
        Series, defaults to 'freq_weights'. None if the model has no
        freq_weights.
        """
        return self._freq_weights_name

    @property
    def var_weights_name(self):
        """
        Name of var weights variable if available. If var_weights is not a Series,
        defaults to 'var_weights'. None if the model has no var_weights.
        """
        return self._var_weights_name


# GLMResults.score_test has no r_matrix and scale arguments. The docstring
# starts on the line of the quotes, so it must be dedented before parsing
# (it is None under python -OO).
_score_test_doc = Docstring(inspect.cleandoc(pinfer.score_test.__doc__ or ""))
_score_test_doc.remove_parameters(["r_matrix", "scale"])
if _score_test_doc._ds is not None:
    # GLMResults.score_test matches the rows of a pandas exog_extra
    for _param in _score_test_doc._ds["Parameters"]:
        if _param.name == "exog_extra":
            # at the end of the first paragraph
            _end = _param.desc.index("") if "" in _param.desc else len(_param.desc)
            _param.desc[_end:_end] = [
                "The index of a pandas exog_extra is matched to the row labels",
                "of the model, see :ref:`labelled_inputs`.",
            ]


# The get_prediction_doc of statsmodels 0.15, deprecated
_get_prediction_doc = Docstring(pred.get_prediction_glm.__doc__)
_get_prediction_doc.remove_parameters("pred_kwds")


class GLMResults(base.LikelihoodModelResults):
    """
    Class to contain GLM results.

    GLMResults inherits from statsmodels.LikelihoodModelResults

    Attributes
    ----------
    converged : bool
        Whether the fit converged. For ``method="IRLS"``, whether the
        convergence criterion was met; for the other methods, the
        ``converged`` flag of the optimizer in ``mle_retvals``.

        .. versionchanged:: 0.16.0

           Also set for methods other than "IRLS".
    df_model : float
        See GLM.df_model
    df_resid : float
        See GLM.df_resid
    fit_history : dict
        Contains information about the iterations. Its keys are `iteration`,
        `deviance` and `params`.
    model : GLM
        Pointer to GLM model instance that called fit.
    nobs : int
        The number of observations n.
    normalized_cov_params : ndarray
        The nonrobust covariance of the parameter estimates divided by
        `scale`.
    params : ndarray
        The coefficients of the fitted model.  Note that interpretation
        of the coefficients often depends on the distribution family and the
        data.
    pvalues : ndarray
        The two-tailed p-values for the parameters.
    scale : float
        The estimate of the scale / dispersion for the model fit.
        See GLM.fit and GLM.estimate_scale for more information.
    bse : ndarray
        The standard errors of the fitted GLM.

    See Also
    --------
    statsmodels.base.model.LikelihoodModelResults

    Notes
    -----
    .. versionchanged:: 0.16.0

       With pandas data, ``mu``, ``null``, ``resid_anscombe_scaled``,
       ``resid_anscombe_unscaled`` and ``cov_params_default`` are pandas
       objects, as ``fittedvalues``. They were arrays.
    """

    def __init__(
        self,
        model,
        params,
        normalized_cov_params,
        scale,
        cov_type="nonrobust",
        cov_kwds=None,
        use_t=None,
    ):
        super().__init__(
            model, params, normalized_cov_params=normalized_cov_params, scale=scale
        )
        self.family = model.family
        self._endog = model.endog
        self.nobs = model.endog.shape[0]
        self._freq_weights = model.freq_weights
        self._var_weights = model.var_weights
        self._iweights = model.iweights
        if isinstance(self.family, families.Binomial):
            self._n_trials = self.model.n_trials
        else:
            self._n_trials = 1
        self.df_resid = model.df_resid
        self.df_model = model.df_model
        # another fit of the model changes the scaletype of the model
        self._scaletype = getattr(model, "scaletype", None)
        self._cache = {}
        # are these intermediate results needed or can we just
        # call the model's attributes?

        # for remove data and pickle without large arrays
        self._data_attr.extend(
            ["results_constrained", "_freq_weights", "_var_weights", "_iweights"]
        )
        self._data_in_cache.extend(["null", "mu"])
        self._data_attr_model = getattr(self, "_data_attr_model", [])
        self._data_attr_model.append("mu")

        # robust covariance
        from statsmodels.base.covtype import get_robustcov_results

        if use_t is None:
            self.use_t = False  # TODO: class default
        else:
            self.use_t = use_t

        # temporary warning
        ct = (cov_type == "nonrobust") or (cov_type.upper().startswith("HC"))
        if self.model._has_var_weights and not ct:

            from statsmodels.tools.sm_exceptions import SpecificationWarning

            warnings.warn(
                "cov_type not fully supported with var_weights",
                SpecificationWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        if cov_type == "nonrobust":
            self.cov_type = "nonrobust"
            self.cov_kwds = {
                "description": "Standard Errors assume that the covariance matrix of "
                "the errors is correctly specified."
            }

        else:
            if cov_kwds is None:
                cov_kwds = {}
            # self.use_t is a bool, the flag is checked only once
            get_robustcov_results(
                self, cov_type=cov_type, use_self=True, use_t=self.use_t, **cov_kwds
            )

    @cached_data
    def resid_response(self):
        """
        Response residuals.  The response residuals are defined as
        `endog` - `fittedvalues`
        """
        return self._n_trials * (self._endog - self.mu)

    @cached_data
    def resid_pearson(self):
        """
        Pearson residuals.  The Pearson residuals are defined as
        sqrt(`n_trials` * `var_weights`) * (`endog` - `mu`)/sqrt(VAR(`mu`))
        where VAR is the distribution specific variance function, `n_trials`
        is the number of trials for the Binomial family and 1 for other
        families, and `var_weights` are the variance weights.  See
        sm.families.family and sm.families.varfuncs for more information.
        """
        return (
            np.sqrt(self._n_trials)
            * (self._endog - self.mu)
            * np.sqrt(self._var_weights)
            / np.sqrt(self.family.variance(self.mu))
        )

    @cached_data
    def resid_working(self):
        """
        Working residuals.  The working residuals are defined as
        (`endog` - `mu`) * link'(`mu`).  See sm.family.links for the
        derivatives of the link functions.  They are defined analytically.

        For the Binomial family `endog` is the proportion of successes, so
        the working residuals do not depend on the number of trials.

        .. versionchanged:: 0.16.0

           The working residuals of a Binomial model with more than one trial
           per observation were `n_trials` ** 2 times too large.
        """
        return (self._endog - self.mu) * self.family.link.deriv(self.mu)

    @cached_data
    def resid_anscombe(self):
        """
        Anscombe residuals.  See sm.families.family for distribution-
        specific Anscombe residuals. Currently, the unscaled residuals are
        provided. In a future version, the scaled residuals will be provided.
        """
        return self.resid_anscombe_scaled

    @cached_data
    def resid_anscombe_scaled(self):
        """
        Scaled Anscombe residuals.  See sm.families.family for
        distribution-specific Anscombe residuals.
        """
        return self.family.resid_anscombe(
            self._endog,
            self.fittedvalues,
            var_weights=self._var_weights,
            scale=self.scale,
        )

    @cached_data
    def resid_anscombe_unscaled(self):
        """
        Unscaled Anscombe residuals.  See sm.families.family for
        distribution-specific Anscombe residuals.
        """
        return self.family.resid_anscombe(
            self._endog, self.fittedvalues, var_weights=self._var_weights, scale=1.0
        )

    @cached_data
    def resid_deviance(self):
        """
        Deviance residuals.  See sm.families.family for distribution-
        specific deviance residuals.
        """
        dev = self.family.resid_dev(
            self._endog, self.fittedvalues, var_weights=self._var_weights, scale=1.0
        )
        return dev

    @cached_value
    def pearson_chi2(self):
        """
        Pearson's Chi-Squared statistic is defined as the sum of the squares
        of the Pearson residuals.
        """
        chisq = (self._endog - self.mu) ** 2 / self.family.variance(self.mu)
        chisq *= self._iweights * self._n_trials
        chisqsum = np.sum(chisq)
        return chisqsum

    @cached_data
    def fittedvalues(self):
        """
        The estimated mean response.

        This is the value of the inverse of the link function at
        lin_pred, where lin_pred is the linear predicted value
        obtained by multiplying the design matrix by the coefficient
        vector.
        """
        return self.mu

    @cached_data
    def mu(self):
        """
        See GLM docstring.
        """
        return self.model.predict(self.params)

    def _get_null_model_kwds(self):
        """
        Design and keyword arguments for the constant-only null model

        Returns the exog of the null model together with the
        initialization keywords of the full model, adjusted for the
        null model. Used everywhere a null model is constructed, so
        that the adjustment stays in one place.
        """
        model = self.model
        exog = np.ones((len(self._endog), 1))

        kwargs = model._get_init_kwds().copy()
        kwargs.pop("family")

        for key in getattr(model, "_null_drop_keys", []):
            del kwargs[key]

        return exog, kwargs

    @cache_readonly
    def null(self):
        """
        Fitted values of the null model
        """
        endog = self._endog
        exog, kwargs = self._get_null_model_kwds()
        oe = self.model._offset_exposure
        if not (np.size(oe) == 1 and oe == 0):
            # not without offset, the link of NominalGEE is not implemented
            start_params = np.atleast_1d(self.family.link(endog.mean()))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DomainWarning)
                mod = GLM(endog, exog, family=self.family, **kwargs)
                fitted = mod.fit(start_params=start_params).fittedvalues
        else:
            # correct if fitted is identical across observations
            wls_model = lm.WLS(endog, exog, weights=self._iweights * self._n_trials)
            fitted = wls_model.fit().fittedvalues

        return fitted

    @cache_readonly
    def deviance(self):
        """
        See sm.families.family for the distribution-specific deviance
        functions.
        """
        return self.family.deviance(
            self._endog, self.mu, self._var_weights, self._freq_weights
        )

    @cache_readonly
    def null_deviance(self):
        """
        The value of the deviance function for the model fit with a constant
        as the only regressor
        """
        return self.family.deviance(
            self._endog, self.null, self._var_weights, self._freq_weights
        )

    @cache_readonly
    def llnull(self):
        """
        Log-likelihood of the model fit with a constant as the only regressor

        This is ``llf`` of the null model. Its scale is estimated in the same
        way as the scale of the full model, using the fitted values and the
        residual degrees of freedom of the null model. The concentrated
        log-likelihood is used if the family is Gaussian and the link is
        linear, as in ``llf``.

        .. versionchanged:: 0.16.0

           The scale of the null model is used. Before, it was the scale of
           the full model.
        """
        scale = self._concentrated_scale(self.null)
        if scale is None:
            exog, kwargs = self._get_null_model_kwds()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DomainWarning)
                null_model = GLM(self._endog, exog, family=self.family, **kwargs)
            null_model.scaletype = self._scaletype
            scale = null_model.estimate_scale(self.null)

        return self.family.loglike(
            self._endog,
            self.null,
            var_weights=self._var_weights,
            freq_weights=self._freq_weights,
            scale=scale,
        )

    def _concentrated_scale(self, mu):
        """
        Scale of the concentrated Gaussian log-likelihood at the mean `mu`

        None if the family is not Gaussian or the link is not linear.
        """
        link = self.family.link
        if (
            isinstance(self.family, families.Gaussian)
            and isinstance(link, families.links.Power)
            and link.power == 1.0
        ):
            # the scale parameter is profiled out
            return (np.power(self._endog - mu, 2) * self._iweights).sum() / (
                self.model.wnobs
            )
        return None

    @_returns_python_scalars
    def llf_scaled(self, scale=None):
        """
        Return the log-likelihood at the given scale, using the
        estimated scale if the provided scale is None.  In the Gaussian
        case with linear link, the concentrated log-likelihood is
        returned.

        Parameters
        ----------
        scale : float, optional
            The scale parameter of the log-likelihood.

        Returns
        -------
        float
            The log-likelihood at the estimated parameters.
        """

        _modelfamily = self.family
        if scale is None:
            scale = self._concentrated_scale(self.mu)
            if scale is None:
                scale = self.scale
        val = _modelfamily.loglike(
            self._endog,
            self.mu,
            var_weights=self._var_weights,
            freq_weights=self._freq_weights,
            scale=scale,
        )
        return val

    @cached_value
    def llf(self):
        """
        Value of the log-likelihood function evaluated at params.
        See sm.families.family for distribution-specific
        log-likelihoods.  The result uses the concentrated
        log-likelihood if the family is Gaussian and the link is linear,
        otherwise it uses the non-concentrated log-likelihood evaluated
        at the estimated scale.
        """
        return self._summary_cache("llf", self.llf_scaled)

    @_returns_python_scalars
    def pseudo_rsquared(self, kind="cs"):
        """
        Pseudo R-squared

        Cox-Snell likelihood ratio pseudo R-squared is valid for both discrete
        and continuous data. McFadden's pseudo R-squared is only valid for
        discrete data.

        Cox & Snell's pseudo-R-squared:  1 - exp((llnull - llf)*(2/nobs))

        McFadden's pseudo-R-squared: 1 - (llf / llnull)

        Parameters
        ----------
        kind : {'cs', 'mcf'}, optional
            Type of pseudo R-square to return

        Returns
        -------
        float
            Pseudo R-squared

        Notes
        -----
        ``nobs`` in the Cox & Snell pseudo-R-squared is the number of
        observations. If the model has ``freq_weights``, it is their sum, so
        that the value is the same as for the data with each observation
        repeated according to its frequency weight. ``var_weights`` do not
        change ``nobs``.

        .. versionchanged:: 0.16.0

           ``nobs`` is the sum of the ``freq_weights`` instead of the number
           of rows.
        """
        kind = kind.lower()
        if kind.startswith("mcf"):
            prsq = 1 - np.divide(self.llf, self.llnull)
        elif kind.startswith("cox") or kind in ["cs", "lr"]:
            # llf and llnull are sums over the frequency weighted
            # observations, so the number of observations is wnobs
            nobs = self.model.wnobs
            prsq = 1 - np.exp((self.llnull - self.llf) * (2 / nobs))
        else:
            raise ValueError("only McFadden and Cox-Snell are available")
        return prsq

    @cached_value
    def aic(self):
        """
        Akaike Information Criterion
        -2 * `llf` + 2 * (`df_model` + 1)
        """
        return self.info_criteria("aic")

    @property
    def bic(self):
        """
        Bayes Information Criterion

        Based on the log-likelihood,
        -2 * `llf` + (`df_model` + 1)*log(n)

        See Also
        --------
        bic_llf
        bic_deviance
        """
        return self.bic_llf

    @cached_value
    def bic_deviance(self):
        """
        Bayes Information Criterion

        Based on the deviance,
        `deviance` - `df_resid` * log(`nobs`)
        """
        return self.deviance - (self.model.wnobs - self.df_model - 1) * np.log(
            self.model.wnobs
        )

    @cached_value
    def bic_llf(self):
        """
        Bayes Information Criterion

        Based on the log-likelihood,
        -2 * `llf` + log(n) * (`df_model` + 1)
        """
        return self.info_criteria("bic")

    @_returns_python_scalars
    def info_criteria(self, crit, scale=None, dk_params=0):
        """
        Return an information criterion for the model

        Parameters
        ----------
        crit : {"aic", "bic", "qaic"}
            The information criterion. Case-insensitive.

            .. versionchanged:: 0.16.0

               Any other value raises ``ValueError``. It returned None
               before.
        scale : float, optional
            The scale parameter estimated using the parent model,
            used only for qaic.
        dk_params : int or float, optional
            Correction to the number of parameters used in the information
            criterion. By default, only mean parameters are included, the
            scale parameter is not included in the parameter count.
            Use ``dk_params=1`` to include scale in the parameter count.

        Returns
        -------
        float
            Value of information criterion.

        Notes
        -----
        The quasi-Akaike Information criterion (qaic) is -2 *
        `llf`/`scale` + 2 * (`df_model` + 1).  It may not give
        meaningful results except for Poisson and related models.

        The QAIC (ic_type='qaic') must be evaluated with a provided
        scale parameter.  Two QAIC values are only comparable if they
        are calculated using the same scale parameter.  The scale
        parameter should be estimated using the largest model among
        all models being compared.

        References
        ----------
        .. [BurnhamAnderson2002] Burnham KP, Anderson KR (2002). Model Selection
           and Multimodel Inference; Springer New York.
        """
        crit = string_like(crit, "crit", options=("aic", "bic", "qaic"))
        k_params = self.df_model + 1 + dk_params

        if crit == "aic":
            return -2 * self.llf + 2 * k_params
        elif crit == "bic":
            nobs = self.df_model + self.df_resid + 1
            bic = -2 * self.llf + k_params * np.log(nobs)
            return bic
        else:  # crit == "qaic"
            f = self.model.family
            fl = (families.Poisson, families.NegativeBinomial, families.Binomial)
            if not isinstance(f, fl):
                msg = "QAIC is only valid for Binomial, Poisson and "
                msg += "Negative Binomial families."
                warnings.warn(msg, stacklevel=_stacklevel_outside_statsmodels())
            llf = self.llf_scaled(scale=1)
            return -2 * llf / scale + 2 * k_params

    # now explicit docs, old and new behavior, copied from generic classes
    def get_prediction(
        self,
        exog=None,
        exposure=None,
        offset=None,
        transform=True,
        which=None,
        average=False,
        agg_weights=None,
        row_labels=None,
    ):
        """
        Compute prediction results for GLM compatible models.

        Options and return class depend on whether "which" is None or not.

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

            .. versionchanged:: 0.16.0

               A Series that is one row of exog, with the names of the
               explanatory variables as its index, gives one prediction,
               labelled by the name of the Series or by position. Before, the
               prediction was labelled with the index of the Series, so that
               ``summary_frame`` had one row per explanatory variable.
        exposure : array_like, optional
            Exposure time values, only can be used with the log link
            function.
        offset : array_like, optional
            Offset values.
        transform : bool, optional
            If the model was fit via a formula, do you want to pass
            exog through the formula. Default is True. E.g., if you fit
            a model y ~ log(x1) + log(x2), and transform is True, then
            you can pass a data structure that contains x1 and x2 in
            their original form. Otherwise, you'd need to log the data
            first.
        which : None or {'mean', 'linear', 'var_unscaled'}, optional
            Statistic to predict. Default is 'mean'.
            If which is None, then the pre-0.14 backwards compatible
            prediction results class is returned.
            If which is not None, then a generic Prediction results class will
            be returned. Some options are only available if which is not None.
            See notes.

            - 'mean' returns the conditional expectation of endog E(y | x),
              i.e., inverse of the model's link function of linear predictor.
            - 'linear' returns the linear predictor of the mean function.
            - 'var_unscaled' variance of endog implied by the likelihood model.
              This does not include scale or var_weights.

        average : bool, optional
            Keyword is only used if ``which`` is not None.
            If average is True, then the mean prediction is computed, that is,
            predictions are computed for individual exog and then the average
            over observation is used.
            If average is False, then the results are the predictions for all
            observations, i.e., same length as ``exog``.

            .. versionchanged:: 0.16.0

               The average of a statistic with one value for each
               observation has shape (1,). It was a scalar.
        agg_weights : ndarray, optional
            Keyword is only used if ``which`` is not None.
            Aggregation weights, only used if average is True.
        row_labels : list of str, optional
            If row_labels are provided, then they will replace the generated
            labels.

        Returns
        -------
        prediction_results : instance of a PredictionResults class.
            The prediction results instance contains prediction and prediction
            variance and can calculate confidence intervals and summary tables
            for the prediction of the mean and of new observations on demand.
            The Results class of the return depends on the value of ``which``.

        See Also
        --------
        GLM.predict
        GLMResults.predict

        Notes
        -----
        Changes in statsmodels 0.14: The ``which`` keyword has been added.
        If ``which`` is None, then the behavior is the same as in previous
        versions, and returns the mean and linear prediction results.
        If the ``which`` keyword is not None, then a generic prediction results
        class is returned and is not backwards compatible with the old prediction
        results class, e.g., column names of summary_frame differ.
        There are more choices for the returned predicted statistic using
        ``which``. More choices will be added in the next release.
        Two additional keywords, average and agg_weights, are now also
        available if ``which`` is not None.
        In a future version ``which`` will become not None and the backwards
        compatible prediction results class will be removed.

        The confidence intervals use the t distribution if ``use_t`` is True,
        with ``df_resid_inference`` degrees of freedom if the results have it
        (``n_groups - 1`` with ``cov_type="cluster"``, for example) and
        ``df_resid`` otherwise. They use the normal distribution if ``use_t``
        is False and, if ``which`` is not None, if ``average`` is True or
        ``which`` is not "mean" or "linear".

        .. versionchanged:: 0.16.0

           The t distribution uses ``df_resid_inference`` instead of
           ``df_resid`` if the results have it.

        .. versionchanged:: 0.16.0

           ``average`` and ``agg_weights`` are used with ``which="linear"``.
           They were ignored.
        """

        import statsmodels.regression._prediction as linpred

        pred_kwds = {"exposure": exposure, "offset": offset, "which": "linear"}

        if which is None:
            # two calls to a get_prediction duplicates exog generation if patsy
            res_linpred = linpred.get_prediction(
                self,
                exog=exog,
                transform=transform,
                row_labels=row_labels,
                pred_kwds=pred_kwds,
            )

            pred_kwds["which"] = "mean"
            with warnings.catch_warnings():
                # the linear prediction warned about the labels of the inputs
                warnings.simplefilter("ignore", LabelMatchingWarning)
                res = pred.get_prediction_glm(
                    self,
                    exog=exog,
                    transform=transform,
                    row_labels=row_labels,
                    linpred=res_linpred,
                    link=self.model.family.link,
                    pred_kwds=pred_kwds,
                )
        else:
            # new generic version, if 'which' is specified

            pred_kwds = {"exposure": exposure, "offset": offset}
            # not yet, only applies to count families
            # y_values is explicit so we can add it to the docstring
            # if y_values is not None:
            #    pred_kwds["y_values"] = y_values

            res = pred.get_prediction(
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

    @Appender(str(_score_test_doc))
    def score_test(
        self,
        exog_extra=None,
        params_constrained=None,
        hypothesis="joint",
        cov_type=None,
        cov_kwds=None,
        k_constraints=None,
        observed=True,
        *,
        demean: bool | None = None,
        return_object: bool | None = None,
    ):

        if self.model._has_freq_weights is True:
            warnings.warn(
                "score test has not been verified with freq_weights",
                UserWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        if self.model._has_var_weights is True:
            warnings.warn(
                "score test has not been verified with var_weights",
                UserWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        if isinstance(exog_extra, (pd.Series, pd.DataFrame)):
            exog_extra = match_by_labels(
                exog_extra,
                names=["exog_extra"],
                func=f"{type(self).__name__}.score_test",
                reference=self.model.data.row_labels,
                reference_name="the rows of the model",
                stacklevel=None,
            ).arrays[0]

        # We need to temporarily change model.df_resid for scale computation
        # TODO: find a nicer way. gh #7840
        mod_df_resid = self.model.df_resid
        self.model.df_resid = self.df_resid
        if k_constraints is not None:
            self.model.df_resid += k_constraints
        try:
            res = pinfer.score_test(
                self,
                exog_extra=exog_extra,
                params_constrained=params_constrained,
                hypothesis=hypothesis,
                cov_type=cov_type,
                cov_kwds=cov_kwds,
                k_constraints=k_constraints,
                scale=None,
                observed=observed,
                demean=demean,
                return_object=return_object,
            )
        finally:
            self.model.df_resid = mod_df_resid
        return res

    def _hat_weights(self, observed, scale=None, warn=True):
        """
        Weights of the Hessian used in the hat matrix and influence measures

        The weights of the observed information are negative for observations
        far from the mean with some non-canonical links, for example the log
        link of the Gaussian family. The expected information is used then,
        with a warning if `warn` is true. Weights that are zero, for example
        those of the observations with endog equal to 1 of a Binomial model
        with log link, can be negative by rounding and are set to zero.

        `scale` is passed to ``hessian_factor``. Returns the weights and
        whether the expected information replaced the observed information.
        """
        weights = self.model.hessian_factor(
            self.params, scale=scale, observed=observed
        )
        eim = self.model.hessian_factor(self.params, scale=scale, observed=False)
        if np.any(weights < -np.sqrt(np.finfo(float).eps) * eim):
            if warn:
                warnings.warn(
                    "Some weights of the observed information are negative, "
                    "which the link function gives for observations far from "
                    "the mean. The expected information is used instead. Use "
                    "observed=False to avoid this warning.",
                    SpecificationWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
            return eim, True
        return np.maximum(weights, 0), False

    def _inverse_information(self, wexog):
        """
        Inverse of the information matrix for the influence measures

        `wexog` is the exog multiplied by the square root of `_hat_weights`.
        """
        wexog_pinv = np.linalg.pinv(wexog)
        return wexog_pinv @ wexog_pinv.T

    def get_hat_matrix_diag(self, observed=True):
        """
        Compute the diagonal of the hat matrix

        Parameters
        ----------
        observed : bool, optional
            If true, then observed hessian is used in the hat matrix
            computation. If false, then the expected hessian is used.
            In the case of a canonical link function both are the same.

            .. versionchanged:: 0.16.0

               Weights of the observed hessian that are zero up to rounding,
               for example those of the observations with endog equal to 1
               of a Binomial model with log link, are set to zero. If some
               weights are negative, which some non-canonical links, for
               example the log link of the Gaussian family, give for
               observations far from the mean, the expected hessian is used
               with a ``SpecificationWarning``. Before, the hat matrix could
               not be computed in both cases.

        Returns
        -------
        hat_matrix_diag : ndarray
            The diagonal of the hat matrix computed from the observed
            or expected hessian.
        """
        weights, _ = self._hat_weights(observed)
        wexog = np.sqrt(weights)[:, None] * self.model.exog

        hd = (wexog * np.linalg.pinv(wexog).T).sum(1)
        return hd

    def get_influence(self, observed=True):
        """
        Get an instance of GLMInfluence with influence and outlier measures

        Parameters
        ----------
        observed : bool, optional
            If true, then observed hessian is used in the hat matrix
            computation and in the one-step changes of the parameters. If
            false, then the expected hessian is used.
            In the case of a canonical link function both are the same.

            .. versionchanged:: 0.16.0

               Weights of the observed hessian that are zero up to rounding
               are set to zero, and if some weights are negative, the
               expected hessian is used with a ``SpecificationWarning``, see
               `get_hat_matrix_diag`.

        Returns
        -------
        infl : GLMInfluence instance
            The instance has methods to calculate the main influence and
            outlier measures as attributes.

        See Also
        --------
        statsmodels.stats.outliers_influence.GLMInfluence

        Notes
        -----
        .. versionchanged:: 0.16.0

           The changes of the parameters, of the linear predictor and of the
           fitted values, and Cook's distance are corrected for models with
           ``freq_weights``, with a decreasing link function or, if `observed`
           is true, with a non-canonical link, see ``GLMInfluence``.
        """
        from statsmodels.stats.outliers_influence import GLMInfluence

        weights, _ = self._hat_weights(observed)
        weights_sqrt = np.sqrt(weights)
        wexog = weights_sqrt[:, None] * self.model.exog
        wendog = weights_sqrt * self.model.endog

        # using get_hat_matrix_diag has duplicated computation, but it is
        # overridden by GLMGamResults; it repeats the warning of _hat_weights
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SpecificationWarning)
            hat_matrix_diag = self.get_hat_matrix_diag(observed=observed)
        infl = GLMInfluence(
            self,
            endog=wendog,
            exog=wexog,
            resid=self.resid_pearson / np.sqrt(self.scale),
            hat_matrix_diag=hat_matrix_diag,
        )
        return infl

    def get_distribution(
        self, exog=None, exposure=None, offset=None, var_weights=1.0, n_trials=1.0
    ):
        """
        Return an instance of the predictive distribution

        Parameters
        ----------
        exog : array_like, optional
            The predictor variable matrix.
        offset : array_like, optional
            Offset variable for predicted mean.
        exposure : array_like, optional
            Log(exposure) will be added to the linear prediction.

            .. versionchanged:: 0.16.0

               `exposure` and `offset` are used in the predicted mean. Before,
               an `offset` was used as the exposure, an array `exposure`
               raised a ValueError and a scalar `exposure` was ignored.
        var_weights : array_like, optional
            1d array of variance (analytic) weights. The default is 1.
        n_trials : int or array_like, optional
            Number of trials for the binomial distribution, the same for all
            observations or one for each. The default is 1 which corresponds
            to a Bernoulli random variable.

        Returns
        -------
        gen
            Instance of a scipy frozen distribution based on estimated
            parameters.
            Use the ``rvs`` method to generate random values.

        Notes
        -----
        Due to the behavior of ``scipy.stats.distributions objects``, the
        returned random number generator must be called with ``gen.rvs(n)``
        where ``n`` is the number of observations in the data set used
        to fit the model.  If any other value is used for ``n``, misleading
        results will be produced.
        """
        # Note this is mostly a copy of GLM.get_prediction
        # calling here results.predict avoids the exog check and trasnform

        if isinstance(
            self.model.family,
            (families.Binomial, families.Poisson, families.NegativeBinomial),
        ):
            # use scale=1, independent of QMLE scale for discrete
            scale = 1.0
            if self.scale != 1.0:
                msg = "using scale=1, no exess dispersion in distribution"
                warnings.warn(
                    msg, UserWarning, stacklevel=_stacklevel_outside_statsmodels()
                )
        else:
            scale = self.scale

        _check_distribution_exposure(exposure)
        mu = self.predict(
            exog, transform=False, exposure=exposure, offset=offset, which="mean"
        )

        kwds = {}
        if np.any(n_trials != 1) and isinstance(self.model.family, families.Binomial):

            kwds["n_trials"] = n_trials

        distr = self.model.family.get_distribution(
            mu, scale, var_weights=var_weights, **kwds
        )
        return distr

    def get_margeff(
        self, at="overall", method="dydx", atexog=None, dummy=False, count=False
    ):
        """
        Get marginal effects of the fitted model

        Warning: offset, exposure and var_weights are not supported by
        margeff. The freq_weights of the model are used, see Notes.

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
              only margeff will be available from the returned object.

            Note that if `exog` is specified, then marginal effects for all
            variables not specified by `exog` are calculated using the `at`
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
            for discrete variables. For interpretations of these methods
            see notes below.
        atexog : dict or ndarray, optional
            Optionally, you can provide the exogenous variables over which to
            get the marginal effects.  This should be a dictionary with the key
            as the zero-indexed column number and the value of the dictionary,
            or an array with the same number of columns as `exog`.
            Default is None for all independent variables less the constant.
        dummy : bool, optional
            If False, treats binary variables (if present) as continuous.  This
            is the default.  Else if True, treats binary variables as
            changing from 0 to 1.  Note that any variable that is either 0 or 1
            is treated as binary.  Each binary variable is treated separately
            for now.
        count : bool, optional
            If False, treats count variables (if present) as continuous.  This
            is the default.  Else if True, the marginal effect is the
            change in probabilities when each observation is increased by one.

        Returns
        -------
        DiscreteMargins : marginal effects instance
            Returns an object that holds the marginal effects, standard
            errors, confidence intervals, etc. See
            `statsmodels.discrete.discrete_margins.DiscreteMargins` for more
            information.

        Notes
        -----
        Interpretations of methods:

        - 'dydx' - change in `endog` for a change in `exog`.
        - 'eyex' - proportional change in `endog` for a proportional change
          in `exog`.
        - 'dyex' - change in `endog` for a proportional change in `exog`.
        - 'eydx' - proportional change in `endog` for a change in `exog`.

        When using after Poisson, returns the expected number of events per
        period, assuming that the model is loglinear.

        Status : unsupported features offset, exposure and var_weights.

        If the model has ``freq_weights``, then the marginal effects and their
        standard errors are the same as those of the data with each observation
        repeated by its frequency: the average of "overall" and the regressors
        of "mean" and "median" are weighted. The weights are not used, and a
        warning is issued, if `atexog` is an array, because it replaces the
        observations of the model. To use weights with other values of the
        regressors, specify `atexog` as a dictionary.

        .. versionchanged:: 0.16.0

           The ``freq_weights`` of the model are used. Before, they were
           ignored with a warning, so the marginal effects of models with
           ``freq_weights`` change for "overall", "mean" and "median".
        """
        if getattr(self.model, "offset", None) is not None:
            raise NotImplementedError("Margins with offset are not available.")
        if np.any(self.model.var_weights != 1):
            warnings.warn(
                "var_weights are not taken into account by margeff",
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        weights = None
        if np.any(self.model.freq_weights != 1):
            weights = self.model.freq_weights
            if atexog is not None and not isinstance(atexog, dict):
                warnings.warn(
                    "freq_weights are not taken into account by margeff if atexog "
                    "is an array, which replaces the observations of the model. "
                    "Specify atexog as a dictionary to use the freq_weights.",
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
        from statsmodels.discrete.discrete_margins import DiscreteMargins

        return DiscreteMargins(
            self, (at, method, atexog, dummy, count), weights=weights
        )

    @Appender(base.LikelihoodModelResults.remove_data.__doc__)
    def remove_data(self):
        # GLM has alias/reference in result instance
        self._data_attr.extend([i for i in self.model._data_attr if "_data." not in i])
        super().remove_data()

        # TODO: what are these in results?
        self._endog = None
        self._freq_weights = None
        self._var_weights = None
        self._iweights = None
        self._n_trials = None

    @Appender(_plot_added_variable_doc % {"extra_params_doc": ""})
    def plot_added_variable(
        self,
        focus_exog,
        resid_type=None,
        use_glm_weights=True,
        fit_kwargs=None,
        ax=None,
    ):

        from statsmodels.graphics.regressionplots import plot_added_variable

        fig = plot_added_variable(
            self,
            focus_exog,
            resid_type=resid_type,
            use_glm_weights=use_glm_weights,
            fit_kwargs=fit_kwargs,
            ax=ax,
        )

        return fig

    @Appender(_plot_partial_residuals_doc % {"extra_params_doc": ""})
    def plot_partial_residuals(self, focus_exog, ax=None):

        from statsmodels.graphics.regressionplots import plot_partial_residuals

        return plot_partial_residuals(self, focus_exog, ax=ax)

    @Appender(_plot_ceres_residuals_doc % {"extra_params_doc": ""})
    def plot_ceres_residuals(self, focus_exog, frac=0.66, cond_means=None, ax=None):

        from statsmodels.graphics.regressionplots import plot_ceres_residuals

        return plot_ceres_residuals(
            self, focus_exog, frac, cond_means=cond_means, ax=ax
        )

    def summary(self, yname=None, xname=None, title=None, alpha=0.05):
        """
        Summarize the Regression Results

        Parameters
        ----------
        yname : str, optional
            Default is `y`
        xname : list of str, optional
            Names for the exogenous variables, default is `var_#` for ## in
            the number of regressors. Must match the number of parameters in
            the model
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

        Notes
        -----
        .. versionchanged:: 0.16.0

           The names of the offset and of the exposure are shown if the model
           has them.
        """
        from statsmodels.iolib.summary2 import _offset_exposure_items

        top_left = [
            ("Dep. Variable:", None),
            ("Model:", None),
            ("Model Family:", [self.family.__class__.__name__]),
            ("Link Function:", [self.family.link.__class__.__name__]),
            ("Method:", [self.method]),
            ("Date:", None),
            ("Time:", None),
            ("No. Iterations:", ["{:d}".format(self.fit_history["iteration"])]),
            ("Covariance Type:", [self.cov_type]),
        ]
        top_left.extend(
            (label, [name]) for label, name in _offset_exposure_items(self.model)
        )

        def _prsquared():
            try:
                return self.pseudo_rsquared(kind="cs")
            except ValueError:
                return np.nan

        prsquared = self._summary_cache("prsquared", _prsquared)
        deviance = self._summary_cache("deviance", lambda: self.deviance)
        pearson_chi2 = self._summary_cache(
            "pearson_chi2", lambda: self.pearson_chi2
        )

        top_right = [
            ("No. Observations:", None),
            ("Df Residuals:", None),
            ("Df Model:", None),
            ("Scale:", [f"{self.scale:#8.5g}"]),
            ("Log-Likelihood:", None),
            ("Deviance:", [f"{deviance:#8.5g}"]),
            ("Pearson chi2:", [f"{pearson_chi2:#6.3g}"]),
            ("Pseudo R-squ. (CS):", [f"{prsquared:#6.4g}"]),
        ]

        if title is None:
            title = "Generalized Linear Model Regression Results"

        # create summary tables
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

        if hasattr(self, "constraints"):
            smry.add_extra_txt(
                ["Model has been estimated subject to linear equality constraints."]
            )
        return smry

    def summary2(
        self, yname=None, xname=None, title=None, alpha=0.05, float_format="%.4f"
    ):
        """
        Experimental summary for regression Results

        Parameters
        ----------
        yname : str, optional
            Name of the dependent variable
        xname : list of str, optional
            Names for the exogenous variables, default is `var_#` for ## in
            the number of regressors. Must match the number of parameters in
            the model
        title : str, optional
            Title for the top table. If not None, then this replaces the
            default title
        alpha : float, optional
            significance level for the confidence intervals
        float_format : str, optional
            print format for floats in parameters summary

        Returns
        -------
        smry : Summary instance
            this holds the summary tables and text, which can be printed or
            converted to various output formats.

        See Also
        --------
        statsmodels.iolib.summary2.Summary : class to hold summary results

        Notes
        -----
        .. versionchanged:: 0.16.0

           The names of the offset and of the exposure are shown if the model
           has them.
        """
        from statsmodels.iolib import summary2

        smry = summary2.Summary()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            smry.add_base(
                results=self,
                alpha=alpha,
                float_format=float_format,
                xname=xname,
                yname=yname,
                title=title,
            )
        if hasattr(self, "constraints"):
            smry.add_text(
                "Model has been estimated subject to linear equality constraints."
            )

        return smry

    def pred_table(self, threshold=0.5):
        """
        Prediction table for binary Binomial data.

        .. versionadded:: 0.16.0

        Parameters
        ----------
        threshold : float, optional
            Number between 0 and 1. Threshold above which a prediction is
            considered 1 and below which a prediction is considered 0.

        Returns
        -------
        ndarray
            The 2 by 2 array of counts. ``pred_table[i, j]`` refers to the
            number of times "i" was observed and the model predicted "j".
            Correct predictions are along the diagonal.

        Raises
        ------
        ValueError
            If `threshold` is not a number between 0 and 1.
        NotImplementedError
            If the family is not Binomial, or the Binomial data is not binary
            (proportions or counts with more than one trial).

        Notes
        -----
        ``freq_weights`` are not used, so the table counts the rows of the
        data.
        """
        # pred_table is new in 0.16, so that no old code passes a bool
        if isinstance(threshold, (bool, np.bool_)):
            raise TypeError("threshold must be float_like, not a bool")
        threshold = float_like(threshold, "threshold")
        if not 0 <= threshold <= 1:
            raise ValueError(f"threshold must be in [0, 1], got {threshold}")
        if not isinstance(self.family, families.Binomial):
            raise NotImplementedError(
                "pred_table is only available for the Binomial family."
            )
        if np.any(self._n_trials != 1):
            raise NotImplementedError(
                "pred_table is only available for binary data with one trial "
                "per observation."
            )
        actual = self.model.endog
        if not np.isin(actual, [0, 1]).all():
            raise NotImplementedError(
                "pred_table is only available for binary endog with values 0 and 1."
            )
        pred = np.asarray(self.predict() > threshold, dtype=float)
        bins = np.array([0, 0.5, 1])
        return np.histogram2d(actual, pred, bins=bins)[0]


class GLMResultsWrapper(lm.RegressionResultsWrapper):
    _attrs = {
        "cov_params_default": "cov",
        "mu": "rows",
        "null": "rows",
        "resid_anscombe": "rows",
        "resid_anscombe_scaled": "rows",
        "resid_anscombe_unscaled": "rows",
        "resid_deviance": "rows",
        "resid_pearson": "rows",
        "resid_response": "rows",
        "resid_working": "rows",
    }
    _wrap_attrs = wrap.union_dicts(lm.RegressionResultsWrapper._wrap_attrs, _attrs)


wrap.populate_wrapper(GLMResultsWrapper, GLMResults)


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "get_prediction_doc": (
            "statsmodels.genmod.generalized_linear_model:_get_prediction_doc",
            "Use the docstring of GLMResults.get_prediction instead.",
        ),
    },
)
