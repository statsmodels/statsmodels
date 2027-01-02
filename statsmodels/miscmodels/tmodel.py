"""
Linear Model with Student-t distributed errors

Because the t distribution has fatter tails than the normal distribution, it
can be used to model observations with heavier tails and observations that have
some outliers. For the latter case, the t-distribution provides more robust
estimators for mean or mean parameters (what about var?).

Created on 2010-09-24
Author: josef-pktd
License: BSD

References
----------
Kenneth L. Lange, Roderick J. A. Little, Jeremy M. G. Taylor (1989)
Robust Statistical Modeling Using the t Distribution
Journal of the American Statistical Association
Vol. 84, No. 408 (Dec., 1989), pp. 881-896
Published by: American Statistical Association
Stable URL: http://www.jstor.org/stable/2290063

Notes
-----
Reference above not read yet.
"""
# mostly copied from the examples directory written for trying out generic mle.

import numpy as np
from scipy import special

from statsmodels.base.model import GenericLikelihoodModel
from statsmodels.genmod.families import links
from statsmodels.tools._validation import array_like, string_like

# redefine some shortcuts
np_log = np.log
np_pi = np.pi
sps_gamln = special.gammaln


class TLinearModel(GenericLikelihoodModel):
    """
    Maximum Likelihood Estimation of Linear Model with t-distributed errors

    This is an example for generic MLE.

    Except for defining the negative log-likelihood method, all
    methods and results are generic. Gradients and Hessian
    and all resulting statistics are based on numerical
    differentiation.

    Parameters
    ----------
    endog : array_like
        1-d endogenous response variable. The dependent variable.
    exog : array_like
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
    fix_df : float, optional
        Keyword only. If given, the degrees of freedom of the t distribution
        are fixed at this value. By default, they are estimated.
    **kwds
        Extra keyword arguments passed to `GenericLikelihoodModel`.

    Notes
    -----
    The parameters are the regression coefficients, followed by the degrees
    of freedom (unless `fix_df` is given) and the scale of the t
    distribution. The scale is not the standard deviation of the errors.

    .. versionchanged:: 0.16.0

       The standard errors are corrected for regressors with large values,
       for example income in dollars. The numerical derivatives used steps
       that did not depend on the units of exog.
    """

    def initialize(self):
        """Initialize the model, setting up parameter names and start values"""
        # TODO: here or in __init__
        self.k_vars = self.exog.shape[1]
        # get_prediction of the results uses the link of the model, and a log
        # link for a model without one
        self.link = links.Identity()
        if not hasattr(self, "fix_df"):
            self.fix_df = False

        if self.fix_df is False:
            # df will be estimated, no parameter restrictions
            self.fixed_params = None
            self.fixed_paramsmask = None
            self.k_params = self.exog.shape[1] + 2
            extra_params_names = ["df", "scale"]
        else:
            # df fixed
            self.k_params = self.exog.shape[1] + 1
            fixdf = np.nan * np.zeros(self.exog.shape[1] + 2)
            fixdf[-2] = self.fix_df
            self.fixed_params = fixdf
            self.fixed_paramsmask = np.isnan(fixdf)
            extra_params_names = ["scale"]

        super().initialize()

        # Note: this needs to be after super initialize
        # super initialize sets default df_resid,
        # _set_extra_params_names adjusts it
        self._set_extra_params_names(extra_params_names)
        self._set_start_params()

    def _set_start_params(self):
        """
        Set starting values for the parameters

        The starting values are constructed from an OLS fit of `endog` on
        `exog`. If `df` is not fixed, a starting value of 5 is used for the
        degrees of freedom.
        """
        from statsmodels.regression.linear_model import OLS
        res_ols = OLS(self.endog, self.exog).fit()
        start_params = 0.1*np.ones(self.k_params)
        start_params[:self.k_vars] = res_ols.params

        if self.fix_df is False:
            start_params[-2] = 5
            # TODO adjust scale for df
            start_params[-1] = np.sqrt(res_ols.scale)

        self.start_params = start_params

    def loglike(self, params):
        """
        Loglikelihood of the model evaluated at params

        Parameters
        ----------
        params : array_like
            The parameters of the model. The last 2 parameters are degrees
            of freedom and scale. If the degrees of freedom are fixed, the
            last parameter is the scale.

        Returns
        -------
        float
            The log likelihood of the model evaluated at `params`, summed
            over all observations.
        """
        return -self.nloglikeobs(params).sum(0)

    def nloglikeobs(self, params):
        """
        Negative loglikelihood of linear model with t distributed errors

        Parameters
        ----------
        params : array_like
            The parameters of the model. The last 2 parameters are degrees of
            freedom and scale. If the degrees of freedom are fixed, the last
            parameter is the scale.

        Returns
        -------
        ndarray
            The negative log likelihood of the model evaluated at `params`
            for each observation defined by self.endog and self.exog.

        Notes
        -----
        .. math:: \\ln f(x)=\\ln\\Gamma\\left(\\frac{df+1}{2}\\right)-\\ln\\Gamma\\left(\\frac{df}{2}\\right)-\\frac{1}{2}\\ln(df\\pi)-\\frac{df+1}{2}\\ln\\left(1+\\frac{x^{2}}{df}\\right)-\\ln(scale)

        where :math:`x=(y-X\\beta)/scale`.

        The t distribution is the standard t distribution and not a standardized
        t distribution, which means that the scale parameter is not equal to the
        standard deviation.

        self.fixed_params and self.expandparams can be used to fix some
        parameters. (I doubt this has been tested in this model.)
        """
        # print len(params),
        # store_params.append(params)
        if self.fixed_params is not None:
            # print 'using fixed'
            params = self.expandparams(params)

        beta = params[:-2]
        df = params[-2]
        scale = np.abs(params[-1])  # TODO check behavior around zero
        loc = np.dot(self.exog, beta)
        endog = self.endog
        x = (endog - loc)/scale
        # next part is stats.t._logpdf
        lPx = sps_gamln((df+1)/2) - sps_gamln(df/2.)
        lPx -= 0.5*np_log(df*np_pi) + (df+1)/2.*np_log(1+(x**2)/df)
        lPx -= np_log(scale)  # correction for scale
        return -lPx

    def predict(self, params, exog=None, which="mean"):
        """
        Return predicted mean values

        Parameters
        ----------
        params : array_like
            The parameters of the model. Only the first `exog.shape[1]`
            elements (the regression coefficients) are used.
        exog : array_like, optional
            Explanatory variables to use for prediction. If None,
            `self.exog` is used.
        which : {"mean", "linear"}, optional
            The statistic to predict. The mean and the linear prediction are
            the same in this model.

            .. versionadded:: 0.16.0

        Returns
        -------
        ndarray
            The predicted mean, ``exog @ beta``.

        Notes
        -----
        ``get_prediction`` of the results computes the standard error of the
        predicted mean from the covariance of the regression coefficients.

        .. versionchanged:: 0.16.0

           ``get_prediction`` of the results works. It raised a ``TypeError``.
        """
        string_like(which, "which", options=("mean", "linear"), lower=False)
        if exog is None:
            exog = self.exog
        else:
            exog = array_like(exog, "exog", dtype=np.floating, mindim=None)
        return np.dot(exog, params[:self.k_vars])
