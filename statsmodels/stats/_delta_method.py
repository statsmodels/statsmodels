"""
Author: Josef Perktold
License: BSD-3

"""

import numpy as np
from scipy import stats

from statsmodels.tools._decorators import _returns_python_scalars


class NonlinearDeltaCov:
    """
    Asymptotic covariance by Deltamethod

    The function maps the parameters to the values of interest,
    fun: R^{k} -> R^{m}, where k is the number of parameters and m is the
    number of equations or constraints. It returns a scalar or a 1-D array
    with m elements, and its Jacobian is a 2-D array with m rows and k
    columns.

    equations follow Greene

    This class does not use any caching. The intended usage is as a helper
    function. Extra methods have been added for convenience but might move
    to calling functions.

    The naming in this class uses params for the original random variable,
    and cov_params for its covariance matrix. However, this class is
    independent of the use cases in support of the models.

    Parameters
    ----------
    func : callable, f(params)
        Nonlinear function of the estimation parameters. It returns a scalar
        or a 1-D array. `conf_int` and `summary` raise a ValueError if the
        return has more dimensions.
        `func` is called with `params` as given, also in the numerical
        derivatives, which add a step to `params`. A pandas Series stays a
        Series: select its elements by label or with ``iloc``, because
        ``params[1]`` selects by label, not by position, in pandas 3.
    params : ndarray or Series
        Parameters at which function `func` is evaluated.
    cov_params : ndarray
        Covariance matrix of the parameters `params`.
    deriv : callable or None, optional
        First derivative or Jacobian of func. If deriv is None, then a
        numerical derivative will be used. If func returns a 1-D array,
        then the `deriv` should have rows corresponding to the elements
        of the return of func.
    func_args : None, optional
        Not yet implemented.
    """
    def __init__(self, func, params, cov_params, deriv=None, func_args=None):
        self.fun = func
        self.params = params
        self.cov_params = cov_params
        self._grad = deriv
        self.func_args = func_args if func_args is not None else ()
        if func_args is not None:
            raise NotImplementedError("func_args not yet implemented")

    def grad(self, params=None, **kwds):
        """
        First derivative, jacobian of func evaluated at params

        If `deriv` was not provided, then the complex step derivative is used.
        If `func` does not support complex values, or if the result has nan,
        then finite differences are used.

        .. versionchanged:: 0.16.0

           Finite differences are used if the complex step derivative has nan,
           so that for example the standard errors of the average
           probabilities of an ordered probit are not nan. The steps of the
           finite differences are reduced for parameters with very small
           standard errors.

        Parameters
        ----------
        params : ndarray or None, optional
            Values at which gradient is evaluated. If params is None, then
            the attached params are used.
            TODO: should we drop this
        **kwds
            These keyword arguments are used without changes in the
            calculation of numerical derivatives. These are only used if a
            `deriv` function was not provided.

        Returns
        -------
        grad : ndarray
            Gradient or jacobian of the function.
        """
        if params is None:
            params = self.params
        if self._grad is not None:
            return self._grad(params)
        else:
            # copied from discrete_margins
            from statsmodels.tools.numdiff import (
                EPS,
                approx_fprime,
                approx_fprime_cs,
            )

            shape = None
            try:
                jac = approx_fprime_cs(params, self.fun, **kwds)
                # The cdf of scipy.stats distributions is nan for complex
                # values at infinity, an average over it has a nan derivative
                if not np.isnan(jac).any():
                    return jac
                shape = jac.shape
            except TypeError:  # logistic.cdf doesn't take complex values
                pass

            # The default step, EPS**0.5 * max(abs(params), 0.1), is too large
            # for a small parameter of a regressor with large values. The
            # standard error of such a parameter is very small. A parameter
            # that is fixed has a standard error of 0 or nan.
            bse = np.sqrt(np.abs(np.diag(np.atleast_2d(self.cov_params))))
            floor = np.where(bse > 0, np.minimum(1000 * bse, 0.1), 0.1)
            step = EPS**0.5 * np.maximum(np.abs(params), floor)
            kwds.setdefault("epsilon", step)
            jac = approx_fprime(params, self.fun, **kwds)
            # approx_fprime drops axes of length 1
            return jac if shape is None else jac.reshape(shape)

    def cov(self):
        """Covariance matrix of the transformed random variable"""
        g = self.grad()
        covar = np.dot(np.dot(g, self.cov_params), g.T)
        return covar

    def predicted(self):
        """
        Value of the function evaluated at the attached params

        Note: This is not equal to the expected value if the transformation
        is nonlinear. If params is the maximum likelihood estimate, then
        `predicted` is the maximum likelihood estimate of the value of the
        nonlinear function.
        """

        predicted = self.fun(self.params)

        # TODO: why do I need to squeeze in poisson example
        if predicted.ndim > 1:
            predicted = predicted.squeeze()
        return predicted

    @_returns_python_scalars
    def wald_test(self, value):
        """
        Joint hypothesis tests that H0: f(params) = value

        The alternative hypothesis is two-sided H1: f(params) != value.

        Warning: this might be replaced with more general version that
        returns ContrastResults.
        currently uses chisquare distribution, use_f option not yet
        implemented

        Parameters
        ----------
        value : float or ndarray
            Value of f(params) under the Null Hypothesis.

        Returns
        -------
        statistic : float
            Value of the test statistic.
        pvalue : float
            The p-value for the hypothesis test, based on chisquare
            distribution and implies a two-sided hypothesis test.
        """
        # TODO: add use_t option or not?
        m = self.predicted()
        # a scalar func has a scalar variance
        v = np.atleast_2d(self.cov())
        df_constraints = np.size(m)
        diff = np.atleast_1d(m - value)
        lmstat = np.dot(np.dot(diff.T, np.linalg.inv(v)), diff)
        return lmstat, stats.chi2.sf(lmstat, df_constraints)

    def var(self):
        """Standard error for each equation (row) treated separately"""
        g = self.grad()
        var = (np.dot(g, self.cov_params) * g).sum(-1)

        if var.ndim == 2:
            var = var.T
        return var

    def se_vectorized(self):
        """Standard error for each equation (row) treated separately"""
        var = self.var()
        return np.sqrt(var)

    def conf_int(self, alpha=0.05, use_t=False, df=None, var_extra=None,
                 predicted=None, se=None):
        """
        Confidence interval for predicted based on delta method

        Parameters
        ----------
        alpha : float, optional
            The significance level for the confidence interval.
            ie., The default `alpha` = .05 returns a 95% confidence interval.
        use_t : bool, optional
            If use_t is False (default), then the normal distribution is used
            for the confidence interval, otherwise the t distribution with
            `df` degrees of freedom is used.
        df : int or float, optional
            degrees of freedom for t distribution. Only used and required if
            use_t is True.
        var_extra : array_like, optional
            Additional variance that is added to the variance based on the
            delta method. This can be used to obtain confidence intervals for
            new observations (prediction interval).
        predicted : ndarray, optional
            Predicted value, can be used to avoid repeated calculations if it
            is already available.
        se : ndarray, optional
            Standard error, can be used to avoid repeated calculations if it
            is already available.

        Returns
        -------
        conf_int : ndarray
            Each row contains [lower, upper] limits of the confidence interval
            for the corresponding parameter. The first column contains all
            lower, the second column contains all upper limits.
        """

        if not use_t:
            dist = stats.norm
            dist_args = ()
        else:
            if df is None:
                raise ValueError("t distribution requires df")
            dist = stats.t
            dist_args = (df,)

        if predicted is None:
            predicted = self.predicted()
        if se is None:
            se = self.se_vectorized()
        if var_extra is not None:
            se = np.sqrt(se**2 + var_extra)

        q = dist.ppf(1 - alpha / 2., *dist_args)
        lower = predicted - q * se
        upper = predicted + q * se
        ci = np.column_stack((lower, upper))
        if ci.shape[1] != 2:
            raise ValueError(
                "conf_int requires that func returns a scalar or a 1-D array. "
                f"predicted has shape {np.shape(predicted)} and se has shape "
                f"{np.shape(se)}."
            )
        return ci

    def summary(self, xname=None, alpha=0.05, title=None, use_t=False,
                df=None):
        """
        Summarize the Results of the nonlinear transformation

        This provides a parameter table equivalent to `t_test` and reuses
        `ContrastResults`.

        Parameters
        ----------
        xname : list of str, optional
            Default is `c_##` for ## in p the number of regressors.
        alpha : float, optional
            Significance level for the confidence intervals. Default is
            alpha = 0.05 which implies a confidence level of 95%.
        title : str, optional
            Title for the params table. If not None, then this replaces the
            default title.
        use_t : bool, optional
            If use_t is False (default), then the normal distribution is used
            for the confidence interval, otherwise the t distribution with
            `df` degrees of freedom is used.
        df : int or float, optional
            Degrees of freedom for t distribution. Only used and required if
            use_t is True.

        Returns
        -------
        smry : str or Summary instance
            This contains a parameter results table in the case of t or z
            test in the same form as the parameter results table in the
            model results summary. For F or Wald test, the return is a
            string.
        """
        # this is an experimental reuse of ContrastResults
        from statsmodels.stats.contrast import ContrastResults
        predicted = self.predicted()
        se = self.se_vectorized()
        predicted = np.atleast_1d(predicted)
        se = np.atleast_1d(se)
        if predicted.ndim > 1 or (se.ndim > 1 and se.size > 1):
            raise ValueError(
                "summary requires that func returns a scalar or a 1-D array. "
                f"predicted has shape {predicted.shape} and se has shape "
                f"{se.shape}."
            )

        statistic = predicted / se
        if use_t:
            df_resid = df
            cr = ContrastResults(effect=predicted, t=statistic, sd=se,
                                 df_denom=df_resid)
        else:
            cr = ContrastResults(effect=predicted, statistic=statistic, sd=se,
                                 df_denom=None, distribution="norm")

        return cr.summary(xname=xname, alpha=alpha, title=title)
