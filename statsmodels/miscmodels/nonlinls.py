"""
Non-linear least squares

Author: Josef Perktold based on scipy.optimize.curve_fit
"""

import warnings

import numpy as np
from scipy import optimize

from statsmodels.base.data import handle_data
from statsmodels.base.model import Model
from statsmodels.regression.linear_model import RegressionResults
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._validation import int_like
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


class Results:
    """
    Just a dummy placeholder for now

    Most results from RegressionResults can be used here.
    """


# def getjaccov(retval, n):
#    '''calculate something and raw covariance matrix from return of optimize.leastsq
#
#    I cannot figure out how to recover the Jacobian, or whether it is even
#    possible
#
#    this is a partial copy of scipy.optimize.leastsq
#    '''
#    info = retval[-1]
#    # n = len(x0)  # nparams, where do I get this
#    cov_x = None
#    if info in [1,2,3,4]:
#        from numpy.dual import inv
#        from numpy.linalg import LinAlgError
#        perm = np.take(np.eye(n), retval[1]['ipvt']-1,0)
#        r = np.triu(np.transpose(retval[1]['fjac'])[:n,:])
#        R = np.dot(r, perm)
#        try:
#            cov_x = inv(np.dot(np.transpose(R),R))
#        except LinAlgError:
#            print 'cov_x not available'
#            pass
#        return r, R, cov_x
#
# def _general_function(params, xdata, ydata, function):
#    return function(xdata, *params) - ydata
#
# def _weighted_general_function(params, xdata, ydata, function, weights):
#    return weights * (function(xdata, *params) - ydata)
#


class _NonlinearLSResults(RegressionResults):
    """RegressionResults with the residuals of the non-linear function"""

    @cache_readonly
    def wresid(self):
        return self.model.geterrors(self.params)

    @cache_readonly
    def resid(self):
        return self.model.geterrors(self.params, weights=1)

    @cache_readonly
    def fittedvalues(self):
        return self.model.predict(self.params)


class NonlinearLS(Model):  # or subclass a model
    r"""
    Base class for estimation of a non-linear model with least squares

    This class is supposed to be subclassed, and the subclass has to provide a method
    `_predict` that defines the non-linear function `f(params)` that is predicting the endogenous
    variable. The model is assumed to be

    :math:`y = f(params) + error`

    and the estimator minimizes the sum of squares of the estimated error.

    :math:`min_parmas \sum (y - f(params))**2`

    f has to return the prediction for each observation. Exogenous or explanatory variables
    should be accessed as attributes of the class instance, and can be given as arguments
    when the instance is created.

    Similar to scipy.optimize.curve_fit. The main API difference is that
    `params` are array_like and not split up, so `n_params` information is
    needed. This also includes weights similar to curve_fit, but there is
    no general sigma yet (OLS and WLS, but no GLS).

    This is currently holding on to intermediate results that are not
    necessary but useful for testing.

    ``fit`` returns an instance of RegressionResults, in contrast to the
    linear model, results in this case are based on a local approximation,
    essentially y = f(X, params) is replaced by y = grad * params where grad
    is the Gradient or Jacobian with the shape (nobs, nparams). See for
    example Greene.

    Parameters
    ----------
    endog : array_like, optional
        The dependent (endogenous) variable.
    exog : array_like, optional
        The independent (exogenous) variable(s) used by `_predict`.
    weights : array_like, optional
        Weights used when computing the errors. Currently unused directly
        in `__init__`; see `sigma`.
    sigma : array_like, optional
        1-d array of standard deviations used to construct `weights` as
        ``1 / sigma``. Correlated errors (2-d `sigma`) are not supported.
    missing : str, optional
        Available options are 'none', 'drop', and 'raise'. Currently not
        used in `__init__`.

    Examples
    --------
    A subclass defines the non-linear function in ``_predict``:

    >>> import numpy as np
    >>> from statsmodels.miscmodels.nonlinls import NonlinearLS
    >>> class Myfunc(NonlinearLS):
    ...
    ...     def _predict(self, params):
    ...         x = self.exog
    ...         a, b, c = params
    ...         return a*np.exp(-b*x) + c
    ...

    If we have data (y, x), we can create an instance and fit it with:

    >>> rng = np.random.default_rng(12345)
    >>> x = np.linspace(0, 4, 50)
    >>> y = 2.5 * np.exp(-1.3 * x) + 0.5 + 0.2 * rng.standard_normal(50)
    >>> mymod = Myfunc(y, x)
    >>> myres = mymod.fit(nparams=3)

    and use the non-linear regression results, for example:

    >>> myres.params.round(2)
    array([2.36, 1.2 , 0.5 ])
    >>> myres.bse.round(3)
    array([0.122, 0.141, 0.06 ])
    >>> myres.tvalues.round(2)
    array([19.36,  8.51,  8.44])
    """

    # NOTE: This needs to call super for data checking
    def __init__(self, endog=None, exog=None, weights=None, sigma=None, missing="none"):
        warnings.warn(
            "NonlinearLS is deprecated and is not exported from any public "
            "statsmodels API; it has had no test coverage and its behavior "
            "is not guaranteed. It will be removed after statsmodels 0.17 "
            "is released. If you rely on this class, please open an issue "
            "at https://github.com/statsmodels/statsmodels/issues.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        self.endog = endog
        self.exog = exog
        if sigma is not None:
            sigma = np.asarray(sigma)
            if sigma.ndim < 2:
                self.sigma = sigma
                self.weights = 1.0 / sigma
            else:
                raise ValueError("correlated errors are not handled yet")
        else:
            self.weights = None
            self.sigma = None

    def predict(self, params, exog=None):
        """
        Return the predicted values for `params`

        .. versionchanged:: 0.16.0

           The order of the arguments is that of the other models. `exog` was
           the first one, so that the results of `fit` raised, for example for
           `bse`.

        Parameters
        ----------
        params : array_like
            The parameters at which to evaluate the prediction function.
        exog : array_like, optional
            Not used directly, present for signature compatibility with
            `Model.predict`. The exogenous data stored on the instance is
            used instead.

        Returns
        -------
        ndarray
            The predicted values from `_predict`.
        """
        return self._predict(params)

    def _predict(self, params):
        """
        Non-linear prediction function, to be defined by a subclass

        Parameters
        ----------
        params : array_like
            The parameters at which to evaluate the prediction function.
        """

    def start_value(self):
        """
        Return starting values for the parameters

        Returns
        -------
        None
            The base class does not provide starting values; subclasses
            can override this method to do so.
        """
        return

    def geterrors(self, params, weights=None):
        """
        Return the (optionally weighted) residuals at `params`

        Parameters
        ----------
        params : array_like
            The parameters at which to evaluate the prediction function.
        weights : array_like, optional
            Weights to apply to the residuals. If None, `self.weights` is
            used when available.

        Returns
        -------
        ndarray
            The residuals, ``endog - predict(params)``, optionally
            weighted.
        """
        if weights is None:
            if self.weights is None:
                return self.endog - self._predict(params)
            else:
                weights = self.weights
        return weights * (self.endog - self._predict(params))

    def errorsumsquares(self, params):
        """
        Return the sum of squared (weighted) residuals at `params`

        Parameters
        ----------
        params : array_like
            The parameters at which to evaluate the prediction function.

        Returns
        -------
        float
            The sum of squared residuals.
        """
        return (self.geterrors(params) ** 2).sum()

    def loglike(self, params):
        """
        Log-likelihood for normal errors, concentrated over the scale

        Parameters
        ----------
        params : array_like
            The parameters at which to evaluate the log-likelihood.

        Returns
        -------
        float
            The value of the log-likelihood.
        """
        nobs2 = len(self.endog) / 2
        llf = -nobs2 * (np.log(self.errorsumsquares(params) * np.pi / nobs2) + 1)
        if self.weights is not None:
            llf += np.log(self.weights).sum()
        return llf

    def fit(self, start_value=None, nparams=None, **kw):
        """
        Estimate the parameters of the model by non-linear least squares

        Parameters
        ----------
        start_value : array_like, optional
            Starting values for the optimization. If None, `start_value`
            (the method) is used, falling back to an array of 0.1s of
            length `nparams` if that also returns None.
        nparams : int, optional
            Number of parameters, only used to construct default starting
            values when `start_value` is not provided.
        **kw
            Additional keyword arguments passed through to
            `scipy.optimize.leastsq`.

        Returns
        -------
        RegressionResults
            The fitted regression results, based on a local linear
            approximation using the Jacobian of `_predict`.
        """
        # if hasattr(self, 'start_value'):
        # I added start_value even if it's empty, not sure about it
        # but it makes a visible placeholder

        if start_value is not None:
            p0 = start_value
        else:
            # nesting so that start_value is only calculated if it is needed
            p0 = self.start_value()
            if p0 is not None:
                pass
            elif nparams is not None:
                p0 = 0.1 * np.ones(nparams)
            else:
                raise ValueError("need information about start values for optimization")

        func = self.geterrors
        res = optimize.leastsq(func, p0, full_output=1, **kw)
        popt, pcov, infodict, errmsg, ier = res

        if ier not in [1, 2, 3, 4]:
            msg = "Optimal parameters not found: " + errmsg
            raise RuntimeError(msg)

        err = infodict["fvec"]

        ydata = self.endog
        if (len(ydata) > len(p0)) and pcov is not None:
            # this can use the returned errors instead of recalculating

            s_sq = (err**2).sum() / (len(ydata) - len(p0))
            pcov = pcov * s_sq
        else:
            pcov = None

        self.df_resid = len(ydata) - len(p0)
        self.df_model = len(p0)
        fitres = Results()
        fitres.params = popt
        fitres.pcov = pcov
        fitres.rawres = res
        self.wendog = np.asarray(self.endog)
        self.wexog = self.jac_predict(popt)
        if self.weights is not None:
            self.wendog = self.weights * self.wendog
            self.wexog = self.weights[:, None] * self.wexog
        # names for summary, the parameters are those of the linearized model
        self.data = handle_data(self.endog, self.wexog, "none", False)
        self.k_constant = 0
        pinv_wexog = np.linalg.pinv(self.wexog)
        self.normalized_cov_params = np.dot(pinv_wexog, np.transpose(pinv_wexog))

        beta = popt
        lfit = _NonlinearLSResults(
            self, beta, normalized_cov_params=self.normalized_cov_params
        )

        lfit.fitres = fitres  # mainly for testing
        self._results = lfit
        return lfit

    def fit_minimal(self, start_value, **kwargs):
        """
        Minimal fitting with no extra calculations

        Parameters
        ----------
        start_value : array_like
            Starting values for the optimization.
        **kwargs
            Additional keyword arguments passed through to
            `scipy.optimize.leastsq`.

        Returns
        -------
        tuple
            The raw return value of `scipy.optimize.leastsq`.
        """
        func = self.geterrors
        res = optimize.leastsq(func, start_value, full_output=0, **kwargs)
        return res

    def fit_random(self, ntries=10, rvs_generator=None, nparams=None):
        """
        Fit with random starting values

        This could be replaced with a global fitter.

        Parameters
        ----------
        ntries : int, optional
            Number of random starting values to try.
        rvs_generator : callable, optional
            Function to generate random starting values given a `size`
            keyword. If None, uniform draws between -10 and 10 from a new
            `numpy.random.Generator` are used.
        nparams : int, optional
            Number of parameters. If None, `self.nparams` is used.

        Returns
        -------
        ndarray
            Array with one row per try, containing the fitted parameters,
            the integer flag ``ier`` of `scipy.optimize.leastsq` (1, 2, 3
            or 4 if a solution was found) and the starting values, so with
            ``2 * nparams + 1`` columns.

        Notes
        -----
        .. versionchanged:: 0.16.0

           ``fit_random`` raised for every input before. The default
           starting values are drawn from a new `numpy.random.Generator`
           instead of the global NumPy random state.
        """
        ntries = int_like(ntries, "ntries")
        nparams = int_like(nparams, "nparams", optional=True)
        if nparams is None:
            nparams = self.nparams
        if rvs_generator is None:
            rng = np.random.default_rng()
            rvs = rng.uniform(low=-10, high=10, size=(ntries, nparams))
        else:
            rvs = rvs_generator(size=(ntries, nparams))

        results = []
        for rv in rvs:
            params, ier = self.fit_minimal(rv)
            results.append(np.r_[params, ier, rv])
        # selct best results and check how many solutions are within 1e-6 of best
        return np.array(results)

    def jac_predict(self, params):
        """
        Jacobian of prediction function using complex step derivative

        This assumes that the predict function does not use complex variable
        but is designed to do so.

        Parameters
        ----------
        params : array_like
            The parameters at which to evaluate the Jacobian.

        Returns
        -------
        ndarray
            The Jacobian of `_predict` with respect to `params`, with shape
            (nobs, nparams).
        """
        from statsmodels.tools.numdiff import approx_fprime_cs

        jaccs_err = approx_fprime_cs(params, self._predict)
        return jaccs_err


class Myfunc(NonlinearLS):

    # predict model.Model has a different signature
    #    def predict(self, params, exog=None):
    #        if not exog is None:
    #            x = exog
    #        else:
    #            x = self.exog
    #        a, b, c = params
    #        return a*np.exp(-b*x) + c

    def _predict(self, params):
        x = self.exog
        a, b, c = params
        return a * np.exp(-b * x) + c
