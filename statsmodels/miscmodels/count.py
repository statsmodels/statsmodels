"""
Generic maximum likelihood versions of the Poisson model

Created on Mon Jul 26 08:34:59 2010

Author: josef-pktd

Notes
-----
Changes: added offset and zero-inflated version of Poisson. Kind of ok,
need better test cases; a nan appears in the ZIP bse, need to check the
Hessian calculations; found an error in the ZIP loglike; all tests pass
with the current implementation.

Known issues:

* If the true model is not zero-inflated then the numerical Hessian for
  ZIP has zeros for the inflation probability and is not invertible.
  The Hessian inverts and bse look ok if the corresponding row and
  column are dropped; pinv also works.
* GenericMLE: still get somewhere (where?)
  "CacheWriteWarning: The attribute 'bse' cannot be overwritten"
* bfgs is too fragile, does not come back
* `nm` is slow but seems to work
* need good start_params and their use in genericmle needs to be checked
  for consistency, set as attribute or method (called as attribute)
* numerical hessian needs better scaling
* check taking parts out of the loop, e.g., factorial(endog) could be
  precalculated
"""
import warnings

import numpy as np
from scipy import stats
from scipy.special import factorial

from statsmodels.base.model import (
    GenericLikelihoodModel,
    GenericLikelihoodModelResults,
)
from statsmodels.tools._validation import array_like, bool_like
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


def maxabs(arr1, arr2):
    """
    Maximum absolute difference

    .. deprecated:: 0.16.0

       maxabs is deprecated and will be removed after statsmodels 0.18 is
       released. Use :func:`statsmodels.tools.eval_measures.maxabs`.

    Parameters
    ----------
    arr1, arr2 : ndarray
        The arrays to compare.

    Returns
    -------
    float
        The maximum of ``abs(arr1 - arr2)``.
    """
    warnings.warn(
        "maxabs is deprecated and will be removed after statsmodels 0.18 is "
        "released. Use statsmodels.tools.eval_measures.maxabs instead.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    return np.max(np.abs(arr1 - arr2))


def maxabsrel(arr1, arr2):
    """
    Maximum absolute relative difference

    .. deprecated:: 0.16.0

       maxabsrel is deprecated and will be removed after statsmodels 0.18
       is released. Use ``np.max(np.abs(arr2 / arr1 - 1))``.

    Parameters
    ----------
    arr1, arr2 : ndarray
        The arrays to compare, relative to `arr1`.

    Returns
    -------
    float
        The maximum of ``abs(arr2 / arr1 - 1)``.
    """
    warnings.warn(
        "maxabsrel is deprecated and will be removed after statsmodels 0.18 "
        "is released. Use np.max(np.abs(arr2 / arr1 - 1)) instead.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    return np.max(np.abs(arr2 / arr1 - 1))


class PoissonGMLEResults(GenericLikelihoodModelResults):
    """
    Results class for PoissonGMLE

    Parameters
    ----------
    model : PoissonGMLE
        The estimated model.
    mlefit : LikelihoodModelResults
        The results of the maximum likelihood estimation.
    """

    def predict_distribution(self, exog=None, transform=True):
        """
        Predictive distribution at the estimated parameters

        Parameters
        ----------
        exog : array_like, optional
            Explanatory variables used to construct the predicted mean. If
            None, the exog of the model is used.
        transform : bool, optional
            If the model was created with a formula, pass `exog` through the
            formula. Default is True. Then `exog` holds the variables of the
            formula in their original form, for example in a DataFrame.

        Returns
        -------
        rv_frozen
            A frozen `scipy.stats.poisson` distribution with `mu` set to the
            predicted mean ``exp(exog @ params)``.

        Notes
        -----
        .. versionadded:: 0.16.0
        """
        transform = bool_like(transform, "transform")
        exog, _ = self._transform_predict_exog(exog, transform=transform)
        return self.model.predict_distribution(exog, params=self.params)


class _GMLECountModel(GenericLikelihoodModel):
    """
    Base class of the generic maximum likelihood count models
    """

    def initialize(self):
        # complex endog is deprecated and only warns until 0.18
        if np.isrealobj(self.endog) and np.any(self.endog < 0):
            raise ValueError("endog must be counts, it has negative values")
        super().initialize()


class PoissonGMLE(_GMLECountModel):
    """
    Maximum Likelihood Estimation of Poisson Model

    This is an example for generic MLE which has the same
    statistical model as discretemod.Poisson.

    Except for defining the negative log-likelihood method, all
    methods and results are generic. Gradients and Hessian
    and all resulting statistics are based on numerical
    differentiation.

    Parameters
    ----------
    endog : array_like
        1-d endogenous response variable. The dependent variable.

        .. versionchanged:: 0.16.0

           Negative values raise a ValueError. The log-likelihood was
           infinite and ``fit`` returned the start parameters.
    exog : array_like, optional
        A nobs x k array where `nobs` is the number of observations and
        `k` is the number of regressors. An intercept is not included by
        default.
    loglike, score, hessian : callable, optional
        Inherited from `GenericLikelihoodModel`, not needed for this model.
    missing : str, optional
        Available options are 'none', 'drop', and 'raise'. If 'none', no
        nan checking is done. If 'drop', any observations with nans are
        dropped. If 'raise', an error is raised. Default is 'none'.
    extra_params_names : list of str, optional
        Inherited from `GenericLikelihoodModel`, not needed for this model.
    **kwds
        Extra keyword arguments passed to `GenericLikelihoodModel`.
    """

    results_class = PoissonGMLEResults

    # copied from discretemod.Poisson
    def nloglikeobs(self, params):
        """
        Negative loglikelihood of Poisson model for each observation

        Parameters
        ----------
        params : array_like
            The parameters of the model.

        Returns
        -------
        ndarray
            The negative log likelihood of the model evaluated at `params`
            for each observation.

        Notes
        -----
        .. math:: \\ln L=\\sum_{i=1}^{n}\\left[-\\lambda_{i}+y_{i}x_{i}^{\\prime}\\beta-\\ln y_{i}!\\right]
        """
        XB = np.dot(self.exog, params)
        endog = self.endog
        return np.exp(XB) - endog*XB + np.log(factorial(endog))

    def predict_distribution(self, exog=None, params=None):
        """
        Return frozen scipy.stats distribution with mu at the prediction

        Parameters
        ----------
        exog : array_like, optional
            Explanatory variables used to construct the predicted mean. If
            None, the exog of the model is used.
        params : array_like, optional
            The parameters of the model.

            .. deprecated:: 0.16.0

               Without `params`, the parameters of a results instance
               attached to the model as ``result`` are used, which ``fit``
               does not do. `params` will be required after statsmodels 0.18
               is released.

        Returns
        -------
        rv_frozen
            A frozen `scipy.stats.poisson` distribution with `mu` set to the
            predicted mean ``exp(exog @ params)``.

        See Also
        --------
        PoissonGMLEResults.predict_distribution
            The predictive distribution at the estimated parameters.

        Notes
        -----
        .. versionchanged:: 0.16.0

           `params` was added and `exog` is optional.

        .. deprecated:: 0.16.0

           An `exog` with more than 2 dimensions gives a ``FutureWarning``. It
           will raise a ``ValueError`` after statsmodels 0.18 is released.
        """
        if params is None:
            if not hasattr(self, "result"):
                raise ValueError(
                    "params is required. The predict_distribution method of "
                    "the results instance returned by fit uses the estimated "
                    "parameters."
                )
            warnings.warn(
                "Using the parameters of the results instance attached to the "
                "model as result is deprecated, and params will be required "
                "after statsmodels 0.18 is released. Pass params, or use the "
                "predict_distribution method of the results instance returned "
                "by fit.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            params = self.result.params
        params = array_like(params, "params", ndim=1)
        if exog is None:
            exog = self.exog
        else:
            maxdim = 2
            if np.ndim(exog) > 2:
                warnings.warn(
                    "Passing exog with more than 2 dimensions is deprecated and "
                    "will raise a ValueError in statsmodels 0.18. A mean is "
                    "returned for each row. Pass a 2d exog.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                maxdim = None
            exog = array_like(exog, "exog", maxdim=maxdim)
        mu = np.exp(np.dot(exog, params))
        return stats.poisson(mu, loc=0)


class PoissonOffsetGMLE(_GMLECountModel):
    """
    Maximum Likelihood Estimation of Poisson Model

    This is an example for generic MLE which has the same
    statistical model as discretemod.Poisson but adds offset

    Except for defining the negative log-likelihood method, all
    methods and results are generic. Gradients and Hessian
    and all resulting statistics are based on numerical
    differentiation.

    Parameters
    ----------
    endog : array_like
        1-d endogenous response variable. The dependent variable.

        .. versionchanged:: 0.16.0

           Negative values raise a ValueError. The log-likelihood was
           infinite and ``fit`` returned the start parameters.
    exog : array_like, optional
        A nobs x k array where `nobs` is the number of observations and
        `k` is the number of regressors.
    offset : array_like, optional
        Offset added to the linear predictor before computing the mean,
        1-d or a single column with one value for each observation.
    missing : str, optional
        Available options are 'none', 'drop', and 'raise'. If 'none', no
        nan checking is done. If 'drop', any observations with nans are
        dropped. If 'raise', an error is raised. Default is 'none'.
    **kwds
        Extra keyword arguments passed to the model.
    """

    def __init__(self, endog, exog=None, offset=None, missing="none", **kwds):
        # let them be none in case user wants to use inheritance
        offset = array_like(offset, "offset", optional=True)
        if offset is not None:
            # passed to the data handling so that rows with missing values
            # are also dropped from the offset
            kwds["offset"] = offset.ravel()
        super().__init__(endog, exog, missing=missing, **kwds)
        if offset is None:
            self.offset = 0.

# this was added temporarily for bug-hunting, but should not be needed
#    def loglike(self, params):
#        return -self.nloglikeobs(params).sum(0)

    # original copied from discretemod.Poisson
    def nloglikeobs(self, params):
        """
        Negative loglikelihood of Poisson model for each observation

        Parameters
        ----------
        params : array_like
            The parameters of the model.

        Returns
        -------
        ndarray
            The negative log likelihood of the model evaluated at `params`
            for each observation.

        Notes
        -----
        .. math:: \\ln L=\\sum_{i=1}^{n}\\left[-\\lambda_{i}+y_{i}\\ln\\lambda_{i}-\\ln y_{i}!\\right]

        where :math:`\\lambda_{i}=\\exp(offset_{i}+x_{i}^{\\prime}\\beta)`.
        """

        XB = self.offset + np.dot(self.exog, params)
        endog = self.endog
        nloglik = np.exp(XB) - endog*XB + np.log(factorial(endog))
        return nloglik


class PoissonZiGMLE(_GMLECountModel):
    """
    Maximum Likelihood Estimation of Poisson Model

    This is an example for generic MLE which has the same statistical model
    as discretemod.Poisson but adds offset and zero-inflation.

    Except for defining the negative log-likelihood method, all
    methods and results are generic. Gradients and Hessian
    and all resulting statistics are based on numerical
    differentiation.

    There are numerical problems if there is no zero-inflation.

    Parameters
    ----------
    endog : array_like
        1-d endogenous response variable. The dependent variable.

        .. versionchanged:: 0.16.0

           Negative values raise a ValueError. The log-likelihood was
           infinite and ``fit`` returned the start parameters.
    exog : array_like, optional
        A nobs x k array where `nobs` is the number of observations and
        `k` is the number of regressors. If None, a column of ones is
        used.
    offset : array_like, optional
        Offset added to the linear predictor before computing the mean.
    missing : str, optional
        Available options are 'none', 'drop', and 'raise'. If 'none', no
        nan checking is done. If 'drop', any observations with nans are
        dropped. If 'raise', an error is raised. Default is 'none'.
    **kwds
        Extra keyword arguments passed to the model.

    Notes
    -----
    The parameters are the coefficients of `exog` followed by the
    inflation parameter ``zi``. An observation is an excess zero with
    probability :math:`1 / (1 + \\exp(zi))`, and otherwise Poisson
    distributed with mean :math:`\\exp(offset + x^{\\prime}\\beta)`.
    """

    def __init__(self, endog, exog=None, offset=None, missing="none", **kwds):
        offset = array_like(offset, "offset", optional=True, ndim=1)
        if offset is not None:
            # passed to the data handling so that rows with missing values
            # are also dropped from the offset
            kwds["offset"] = offset
        # let them be none in case user wants to use inheritance
        self.k_extra = 1
        # TODO: it's not standard pattern to use default exog
        if exog is None:
            # constant only, created before the data handling so that names,
            # degrees of freedom and missing value handling include it
            exog = np.ones((len(endog), 1))
        super().__init__(
            endog, exog, missing=missing, extra_params_names=["zi"], **kwds
        )
        if offset is None:
            self.offset = 0.

        self.nparams = self.exog.shape[1]
        # what's the shape in regression for exog if only constant
        self.start_params = np.hstack((np.ones(self.nparams), 0))
        # need to add zi params to nparams
        self.nparams += 1
        self.cloneattr = ["start_params"]
        # needed for t_test and summary
        # Note: no added to super __init__ which also adjusts df_resid
        # self.exog_names.append('zi')

    # original copied from discretemod.Poisson
    def nloglikeobs(self, params):
        """
        Negative loglikelihood of zero-inflated Poisson model

        Parameters
        ----------
        params : array_like
            The parameters of the model, the coefficients of `exog` followed
            by the inflation parameter ``zi``.

        Returns
        -------
        ndarray
            The negative log likelihood of the model evaluated at `params`
            for each observation.

        Notes
        -----
        .. math:: \\ln L_{i}=\\ln\\left[w+(1-w)\\exp(-\\lambda_{i})\\right]

        if :math:`y_{i}=0`, and otherwise

        .. math:: \\ln L_{i}=\\ln(1-w)-\\lambda_{i}+y_{i}\\ln\\lambda_{i}-\\ln y_{i}!

        where :math:`w=1/(1+\\exp(zi))` and
        :math:`\\lambda_{i}=\\exp(offset_{i}+x_{i}^{\\prime}\\beta)`.
        """
        beta = params[:-1]
        gamm = 1 / (1 + np.exp(params[-1]))  # check this
        # replace with np.dot(self.exogZ, gamma)
        # print(np.shape(self.offset), self.exog.shape, beta.shape
        XB = self.offset + np.dot(self.exog, beta)
        endog = self.endog
        nloglik = -np.log(1-gamm) + np.exp(XB) - endog*XB + np.log(factorial(endog))
        nloglik[endog == 0] = - np.log(gamm + np.exp(-nloglik[endog == 0]))

        return nloglik
