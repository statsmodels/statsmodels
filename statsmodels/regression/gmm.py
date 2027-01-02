"""
Instrumental variables estimation with GMM

`IVGMM` is the linear model, `NonlinearIVGMM` a model with a nonlinear
function for the conditional mean, both with instruments. The generic GMM
classes are in `statsmodels.base.gmm`.

Author: josef-pktd
License: BSD (3-clause)
"""

import numpy as np

from statsmodels.base.gmm import GMM, GMMResults, _results_class_dict
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._validation.validation import _to_float
from statsmodels.tools.numdiff import approx_fprime

__all__ = ["IVGMM", "IVGMMResults", "NonlinearIVGMM"]


# classes for Generalized Method of Moments GMM

class IVGMM(GMM):
    """
    Basic class for instrumental variables estimation using GMM

    A linear function for the conditional mean is defined as default but the
    methods should be overwritten by subclasses, `NonlinearIVGMM` is
    implemented as a subclass.

    The moment conditions are ``E[z * (y - x b)] = 0``.

    Parameters
    ----------
    endog : array_like
        dependent endogenous variable, ``y``
    exog : array_like
        explanatory, right hand side variables, ``x``, including explanatory
        variables that are endogenous.
    instrument : array_like
        Instrumental variables, ``z``, both included and excluded exogenous
        variables
    k_moms : int, optional
        number of moment conditions, the number of columns of `instrument`
        by default.
    k_params : int, optional
        number of parameters, the number of columns of `exog` by default.
    missing : str, optional
        Missing value handling: "none" (the default), "drop" or "raise".
    **kwds
        additional variables that are attached to the model

    See Also
    --------
    NonlinearIVGMM

    """

    results_class = "IVGMMResults"

    def fitstart(self):
        """Create array of zeros"""
        return np.zeros(self.exog.shape[1])

    def start_weights(self, inv=True):
        """Starting weights"""
        zz = np.dot(self.instrument.T, self.instrument)
        nobs = self.instrument.shape[0]
        if inv:
            return zz / nobs
        else:
            return np.linalg.pinv(zz / nobs)

    def get_error(self, params):
        """Get error at params"""
        return self.endog - self.predict(params)

    def predict(self, params, exog=None):
        """Get prediction at params"""
        if exog is None:
            exog = self.exog

        return np.dot(_to_float(exog), params)

    def momcond(self, params):
        """Error times instrument"""
        instrument = self.instrument
        return instrument * self.get_error(params)[:, None]


class NonlinearIVGMM(IVGMM):
    """
    Class for non-linear instrumental variables estimation using GMM

    The model is assumed to have the following moment condition

        E[ z * (y - f(X, beta)] = 0

    Where `y` is the dependent endogenous variable, `x` are the explanatory
    variables and `z` are the instruments. Variables in `x` that are exogenous
    need also be included in z. `f` is a nonlinear function.

    Notation Warning: our name `exog` stands for the explanatory variables,
    and includes both exogenous and explanatory variables that are endogenous,
    i.e., included endogenous variables

    Parameters
    ----------
    endog : array_like
        dependent endogenous variable
    exog : array_like
        explanatory, right hand side variables, including explanatory variables
        that are endogenous.
    instrument : array_like
        Instrumental variables, variables that are exogenous to the error
        in the linear model containing both included and excluded exogenous
        variables
    func : callable
        function for the mean or conditional expectation of the endogenous
        variable. The function will be called with parameters and the array of
        explanatory, right hand side variables, `func(params, exog)`
    **kwds
        `k_moms`, `k_params`, `missing` and additional variables, see `GMM`.

    Notes
    -----
    This class uses numerical differences to obtain the derivative of the
    objective function. If the jacobian of the conditional mean function, `func`
    is available, then it can be used by subclassing this class and defining
    a method `jac_func`.

    TODO: check required signature of jac_error and jac_func
    """

    # This should be reversed:
    # NonlinearIVGMM is IVGMM and need LinearIVGMM as special case (fit, predict)

    def fitstart(self):
        # might not make sense for more general functions
        return np.zeros(self.exog.shape[1])

    def __init__(self, endog, exog, instrument, func, **kwds):
        self.func = func
        super().__init__(endog, exog, instrument, **kwds)

    def predict(self, params, exog=None):
        if exog is None:
            exog = self.exog

        return self.func(params, exog)

    # ----------  the following a semi-general versions,
    # TODO: move to higher class after testing

    def jac_func(self, params, weights, args=None, centered=True, epsilon=None):
        """
        Numerical derivative of `func` at the explanatory variables

        Parameters
        ----------
        params : ndarray
            The parameters at which the derivative is computed.
        weights : ndarray
            The weight matrix, it is not used.
        args : tuple, optional
            It is not used, `func` is called with the parameters and `exog`.
        centered : bool, optional
            If True (the default), central differences, otherwise forward
            differences.
        epsilon : float or ndarray, optional
            The step of the finite differences. The default depends on
            `params`.

        Returns
        -------
        ndarray
            The derivative of `func`, (nobs, k_params).
        """
        # TODO: Why are ther weights in the signature - copy-paste error?
        deriv = approx_fprime(
            params, self.func, args=(self.exog,), centered=centered, epsilon=epsilon
        )

        return deriv

    def jac_error(self, params, weights, args=None, centered=True, epsilon=None):

        jac_func = self.jac_func(
            params, weights, args=None, centered=True, epsilon=None
        )

        return -jac_func

    def score(self, params, weights, **kwds):
        """
        Derivative of the GMM objective function with respect to the parameters

        Parameters
        ----------
        params : ndarray
            The parameters at which the derivative is computed.
        weights : ndarray
            The weight matrix of the objective function.
        **kwds
            Accepted for compatibility with `GMM.score`, they are not used.

        Returns
        -------
        ndarray
            The derivative, using a numerical derivative of `func`.
        """
        # Note: I coud use general formula with gradient_momcond instead

        z = self.instrument
        nobs = z.shape[0]

        jac_u = self.jac_error(params, weights, args=None, epsilon=None, centered=True)
        x = -jac_u  # alias, plays the same role as X in linear model

        u = self.get_error(params)

        score = -2 * np.dot(np.dot(x.T, z), weights).dot(np.dot(z.T, u))
        score /= nobs * nobs

        return score


class IVGMMResults(GMMResults):
    """Results class of IVGMM"""

    # this assumes that we have an additive error model `(y - f(x, params))`

    @cache_readonly
    def fittedvalues(self):
        """Fitted values"""
        return self.model.predict(self.params)

    @cache_readonly
    def resid(self):
        """Residuals"""
        return self.model.endog - self.fittedvalues

    @cache_readonly
    def ssr(self):
        """Sum of square errors"""
        return (self.resid * self.resid).sum(0)


_results_class_dict["IVGMMResults"] = IVGMMResults
