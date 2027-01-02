"""
Base Classes for Likelihood Models in time series analysis

Warning: imports numdifftools

Created on Sun Oct 10 15:00:47 2010

Author: josef-pktd
License: BSD
"""
import contextlib
import warnings

with contextlib.suppress(ImportError):
    import numdifftools as ndt

from statsmodels.base.model import LikelihoodModel
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


# copied from sandbox/regression/mle.py
# TODO: I take it this is only a stub and should be included in another
# model class?
class TSMLEModel(LikelihoodModel):
    """
    Univariate time series model for estimation with maximum likelihood

    .. deprecated:: 0.15.0

       ``TSMLEModel`` is deprecated and will be removed after statsmodels 0.17
       is released. It has been superseded by ``statsmodels.tsa.statespace``.

    Parameters
    ----------
    endog : array_like
        The observed time series.
    exog : array_like, optional
        Exogenous regressors.

    Notes
    -----
    This is not working yet. A subclass must implement `loglike`.
    """

    def __init__(self, endog, exog=None):
        warnings.warn(
            "TSMLEModel is deprecated and is not exported from any public "
            "statsmodels API; it has had no test coverage, its docstring "
            "says \"This is not working yet\", and it has been superseded "
            "by statsmodels.tsa.statespace. It will be removed after "
            "statsmodels 0.17 is released. If you rely on this class, "
            "please open an issue at "
            "https://github.com/statsmodels/statsmodels/issues.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        # need to override p,q (nar,nma) correctly
        super().__init__(endog, exog)
        # set default arma(1,1)
        self.nar = 1
        self.nma = 1
        # self.initialize()

    def geterrors(self, params):
        """
        Errors (residuals) of the model

        Parameters
        ----------
        params : array_like
            The model parameters.

        Returns
        -------
        ndarray
            The errors evaluated at `params`.

        Notes
        -----
        Must be overridden by a subclass.
        """
        raise NotImplementedError

    def loglike(self, params):
        """
        Loglikelihood for timeseries model

        Parameters
        ----------
        params : array_like
            The model parameters

        Returns
        -------
        float
            The log-likelihood evaluated at `params`.

        Notes
        -----
        needs to be overwritten by subclass
        """
        raise NotImplementedError

    def score(self, params):
        """Score vector for Arma model"""
        # return None
        # print params
        jac = ndt.Jacobian(self.loglike, stepMax=1e-4)
        return jac(params)[-1]

    def hessian(self, params):
        """Hessian of arma model, currently uses numdifftools"""
        # return None
        Hfun = ndt.Jacobian(self.score, stepMax=1e-4)
        return Hfun(params)[-1]

    def fit(self, start_params=None, maxiter=5000, method="fmin", tol=1e-08):
        """
        Estimate model by minimizing negative loglikelihood

        Does this need to be overwritten?

        Parameters
        ----------
        start_params : array_like, optional
            Initial guess of the solution for the loglikelihood maximization.
            If not provided, the model's ``_start_params`` attribute is used
            when it exists.
        maxiter : int, optional
            The maximum number of iterations to perform.
        method : str, optional
            The optimizer to use.  The default is "fmin".
        tol : float, optional
            The convergence tolerance of ``method="newton"``. The other
            methods do not take it.

        Returns
        -------
        LikelihoodModelResults
            The results of the maximum likelihood estimation.
        """
        if start_params is None and hasattr(self, "_start_params"):
            start_params = self._start_params
        # start_params = np.concatenate((0.05*np.ones(self.nar + self.nma), [1]))
        # Only method="newton" has a tol argument
        kwargs = {"tol": tol} if method == "newton" else {}
        mlefit = super().fit(
            start_params=start_params, maxiter=maxiter, method=method, **kwargs
        )
        return mlefit
