"""
Instrumental variables estimation with GMM

`IVGMM` is the linear model, `NonlinearIVGMM` a model with a nonlinear
function for the conditional mean, both with instruments. The generic GMM
classes are in `statsmodels.base.gmm`.

The private classes and functions, `_IV2SLS`, `_IVRegressionResults`,
`_LinearIVGMM`, `_spec_hausman` and `_DistQuantilesGMM`, serve the deprecated
names of `statsmodels.sandbox.regression.gmm` until they are removed after
statsmodels 0.18.

Author: josef-pktd
License: BSD (3-clause)
"""

from statsmodels.compat.python import lrange

import warnings

import numpy as np
from scipy import stats

from statsmodels.base.gmm import GMM, GMMResults, _results_class_dict
from statsmodels.base.model import LikelihoodModel
from statsmodels.regression.linear_model import (
    OLS,
    RegressionResults,
    RegressionResultsWrapper,
)
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools.numdiff import approx_fprime
from statsmodels.tools.tools import _ensure_2d

__all__ = ["IVGMM", "IVGMMResults", "NonlinearIVGMM"]


def _warn_deprecated(name, replacement=None):
    prefix = f"statsmodels.sandbox.regression.gmm.{name}"
    if replacement is None:
        msg = (
            f"{prefix} is not used by statsmodels and is deprecated. It will "
            "be removed after statsmodels 0.18 is released."
        )
    else:
        msg = (
            f"{prefix} is deprecated and will be removed after statsmodels "
            f"0.18 is released. Use {replacement} instead."
        )
    # stacklevel 3: the caller of the deprecated function or class
    warnings.warn(msg, FutureWarning, stacklevel=3)


class _IV2SLS(LikelihoodModel):
    """
    Instrumental variables estimation using Two-Stage Least-Squares (2SLS)


    Parameters
    ----------
    endog : ndarray
       Endogenous variable, 1-dimensional or 2-dimensional array nobs by 1
    exog : ndarray
       Explanatory variables, 1-dimensional or 2-dimensional array nobs by k
    instrument : ndarray
       Instruments for explanatory variables. Must contain both exog
       variables that are not being instrumented and instruments

    Notes
    -----
    All variables in exog are instrumented in the calculations. If variables
    in exog are not supposed to be instrumented, then these variables
    must also to be included in the instrument array.

    Degrees of freedom in the calculation of the standard errors uses
    `df_resid = (nobs - k_vars)`.
    (This corresponds to the `small` option in Stata's ivreg2.)

    .. deprecated:: 0.16.0

       statsmodels.sandbox.regression.gmm.IV2SLS is deprecated and will be
       removed after statsmodels 0.18 is released. Use linearmodels.iv.IV2SLS
       instead. It is known to fail for the heteroscedasticity robust
       standard errors (``HC0_se``, ``get_robustcov_results``), and without
       an instrument.
    """

    def __init__(self, endog, exog, instrument=None):
        _warn_deprecated("IV2SLS", "linearmodels.iv.IV2SLS")
        self.instrument, self.instrument_names = _ensure_2d(instrument, True)
        super().__init__(endog, exog)
        # RegressionResults expects these on the model
        self.weights = None
        self.sigma = None
        self.wexog_singular_values = None
        # where is this supposed to be handled
        # Note: Greene p.77/78 dof correction is not necessary (because only
        #       asy results), but most packages do it anyway
        self.df_resid = self.exog.shape[0] - self.exog.shape[1]
        # self.df_model = float(self.rank - self.k_constant)
        self.df_model = float(self.exog.shape[1] - self.k_constant)

    def initialize(self):
        self.wendog = self.endog
        self.wexog = self.exog

    def whiten(self, X):
        """Not implemented"""

    def fit(self):
        """estimate model using 2SLS IV regression

        Returns
        -------
        results : instance of RegressionResults
           regression result

        Notes
        -----
        This returns a generic RegressionResults instance as defined for the
        linear models.

        Parameter estimates and covariance are correct, but other results
        have not been tested yet, to see whether they apply without changes.

        """
        # Greene 5th edt., p.78 section 5.4
        # move this maybe
        y, x, z = self.endog, self.exog, self.instrument
        # TODO: this uses "textbook" calculation, improve linalg
        ztz = np.dot(z.T, z)
        ztx = np.dot(z.T, x)
        self.xhatparams = xhatparams = np.linalg.solve(ztz, ztx)
        # print 'x.T.shape, xhatparams.shape', x.shape, xhatparams.shape
        F = xhat = np.dot(z, xhatparams)
        FtF = np.dot(F.T, F)
        self.xhatprod = FtF  # store for Housman specification test
        Ftx = np.dot(F.T, x)
        Fty = np.dot(F.T, y)
        params = np.linalg.solve(FtF, Fty)
        Ftxinv = np.linalg.inv(Ftx)
        self.normalized_cov_params = np.dot(Ftxinv.T, np.dot(FtF, Ftxinv))

        lfit = _IVRegressionResults(
            self, params, normalized_cov_params=self.normalized_cov_params
        )

        lfit.exog_hat_params = xhatparams
        lfit.exog_hat = xhat  # TODO: do we want to store this, might be large
        self._results_ols2nd = OLS(y, xhat).fit()

        return RegressionResultsWrapper(lfit)

    # copied from GLS, because I subclass currently LikelihoodModel and not GLS
    def predict(self, params, exog=None):
        """
        Return linear predicted values from a design matrix.

        Parameters
        ----------
        exog : array_like
            Design / exogenous data
        params : array_like, optional after fit has been called
            Parameters of a linear model

        Returns
        -------
        An array of fitted values

        Notes
        -----
        If the model has not yet been fit, params is not optional.
        """
        if exog is None:
            exog = self.exog

        return np.dot(exog, params)


class _IVRegressionResults(RegressionResults):
    """
    Results class for an OLS model.

    Most of the methods and attributes are inherited from RegressionResults.
    The special methods that are only available for OLS are:

    - get_influence
    - outlier_test
    - el_test
    - conf_int_el

    .. deprecated:: 0.16.0

       statsmodels.sandbox.regression.gmm.IVRegressionResults is deprecated
       with `IV2SLS` and will be removed after statsmodels 0.18 is released.
       Use linearmodels.iv.IV2SLS instead.

    See Also
    --------
    RegressionResults
    """

    @cache_readonly
    def fvalue(self):
        const_idx = self.model.data.const_idx
        # if constant is implicit or missing, return nan see #2444, #3544
        if const_idx is None:
            return np.nan
        else:
            k_vars = len(self.params)
            restriction = np.eye(k_vars)
            idx_noconstant = lrange(k_vars)
            del idx_noconstant[const_idx]
            fval = self.f_test(restriction[idx_noconstant]).fvalue  # without constant
            return fval

    def spec_hausman(self, dof=None):
        """Hausman's specification test

        See Also
        --------
        spec_hausman : generic function for Hausman's specification test

        """
        # use normalized cov_params for OLS

        endog, exog = self.model.endog, self.model.exog
        resols = OLS(endog, exog).fit()
        normalized_cov_params_ols = resols.model.normalized_cov_params
        # Stata `ivendog` does not use df correction for se
        # se2 = resols.mse_resid #* resols.df_resid * 1. / len(endog)
        se2 = resols.ssr / len(endog)

        params_diff = self.params - resols.params

        cov_diff = np.linalg.pinv(self.model.xhatprod) - normalized_cov_params_ols
        # TODO: the following is very inefficient, solves problem (svd) twice
        # use linalg.lstsq or svd directly
        # cov_diff will very often be in-definite (singular)
        if not dof:
            dof = np.linalg.matrix_rank(cov_diff)
        cov_diffpinv = np.linalg.pinv(cov_diff)
        H = np.dot(params_diff, np.dot(cov_diffpinv, params_diff)) / se2
        pval = stats.chi2.sf(H, dof)

        return H, pval, dof

    # copied from regression results with small changes, no llf
    def summary(self, yname=None, xname=None, title=None, alpha=0.05):
        """Summarize the Regression Results

        Parameters
        ----------
        yname : str, optional
            Default is `y`
        xname : list[str], optional
            Default is `var_##` for ## in p the number of regressors
        title : str, optional
            Title for the top table. If not None, then this replaces the
            default title
        alpha : float
            significance level for the confidence intervals

        Returns
        -------
        smry : Summary instance
            this holds the summary tables and text, which can be printed or
            converted to various output formats.

        See Also
        --------
        statsmodels.iolib.summary.Summary : class to hold summary
            results
        """

        # TODO: import where we need it (for now), add as cached attributes
        from statsmodels.stats.stattools import (
            durbin_watson,
            jarque_bera,
            omni_normtest,
        )

        jb, jbpv, skew, kurtosis = jarque_bera(self.wresid)
        omni, omnipv = omni_normtest(self.wresid)

        # TODO: reuse condno from somewhere else ?
        # condno = np.linalg.cond(np.dot(self.wexog.T, self.wexog))
        wexog = self.model.wexog
        eigvals = np.linalg.eigvalsh(np.dot(wexog.T, wexog))
        eigvals = np.sort(eigvals)  # in increasing order
        condno = np.sqrt(eigvals[-1] / eigvals[0])

        # TODO: check what is valid.
        # box-pierce, breusch-pagan, durbin's h are not with endogenous on rhs
        # use Cumby Huizinga 1992 instead
        self.diagn = dict(
            jb=jb,
            jbpv=jbpv,
            skew=skew,
            kurtosis=kurtosis,
            omni=omni,
            omnipv=omnipv,
            condno=condno,
            mineigval=eigvals[0],
        )

        # TODO not used yet
        # diagn_left_header = ['Models stats']
        # diagn_right_header = ['Residual stats']

        # TODO: requiring list/iterable is a bit annoying
        # need more control over formatting
        # TODO: default do not work if it's not identically spelled

        top_left = [
            ("Dep. Variable:", None),
            ("Model:", None),
            ("Method:", ["Two Stage"]),
            ("", ["Least Squares"]),
            ("Date:", None),
            ("Time:", None),
            ("No. Observations:", None),
            ("Df Residuals:", None),  # [self.df_resid]), # TODO: spelling
            ("Df Model:", None),  # [self.df_model])
        ]

        top_right = [
            ("R-squared:", [f"{self.rsquared:#8.3f}"]),
            ("Adj. R-squared:", [f"{self.rsquared_adj:#8.3f}"]),
            ("F-statistic:", [f"{self.fvalue:#8.4g}"]),
            ("Prob (F-statistic):", [f"{self.f_pvalue:#6.3g}"]),
            # ('Log-Likelihood:', None), #["%#6.4g" % self.llf]),
            # ('AIC:', ["%#8.4g" % self.aic]),
            # ('BIC:', ["%#8.4g" % self.bic])
        ]

        diagn_left = [
            ("Omnibus:", [f"{omni:#6.3f}"]),
            ("Prob(Omnibus):", [f"{omnipv:#6.3f}"]),
            ("Skew:", [f"{skew:#6.3f}"]),
            ("Kurtosis:", [f"{kurtosis:#6.3f}"]),
        ]

        diagn_right = [
            ("Durbin-Watson:", [f"{durbin_watson(self.wresid):#8.3f}"]),
            ("Jarque-Bera (JB):", [f"{jb:#8.3f}"]),
            ("Prob(JB):", [f"{jbpv:#8.3g}"]),
            ("Cond. No.", [f"{condno:#8.3g}"]),
        ]

        if title is None:
            title = self.model.__class__.__name__ + " " + "Regression Results"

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
        smry.add_table_params(self, yname=yname, xname=xname, alpha=alpha, use_t=True)

        smry.add_table_2cols(
            self,
            gleft=diagn_left,
            gright=diagn_right,
            yname=yname,
            title="",
        )

        return smry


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

        return np.dot(exog, params)

    def momcond(self, params):
        """Error times instrument"""
        instrument = self.instrument
        return instrument * self.get_error(params)[:, None]


class _LinearIVGMM(IVGMM):
    """class for linear instrumental variables models estimated with GMM

    Uses closed form expression instead of nonlinear optimizers for each step
    of the iterative GMM.

    The model is assumed to have the following moment condition

        E( z * (y - x beta)) = 0

    Where `y` is the dependent endogenous variable, `x` are the explanatory
    variables and `z` are the instruments. Variables in `x` that are exogenous
    need also be included in `z`.

    Notation Warning: our name `exog` stands for the explanatory variables,
    and includes both exogenous and explanatory variables that are endogenous,
    i.e., included endogenous variables

    Parameters
    ----------
    endog : array_like
        dependent endogenous variable
    exog : array_like
        explanatory, right hand side variables, including explanatory variables
        that are endogenous
    instrument : array_like
        Instrumental variables, variables that are exogenous to the error
        in the linear model containing both included and excluded exogenous
        variables

    Notes
    -----
    .. deprecated:: 0.16.0

       statsmodels.sandbox.regression.gmm.LinearIVGMM is deprecated and will
       be removed after statsmodels 0.18 is released. Use
       linearmodels.iv.IVGMM instead. Its `score` method is known to fail.
    """

    def __init__(self, *args, **kwds):
        _warn_deprecated("LinearIVGMM", "linearmodels.iv.IVGMM")
        super().__init__(*args, **kwds)

    def fitgmm(self, start, weights=None, optim_method=None, **kwds):
        """estimate parameters using GMM for linear model

        Uses closed form expression instead of nonlinear optimizers

        Parameters
        ----------
        start : not used
            starting values for minimization, not used, only for consistency
            of method signature
        weights : ndarray
            weighting matrix for moment conditions. If weights is None, then
            the identity matrix is used
        optim_method : not used,
            optimization method, not used, only for consistency of method
            signature
        **kwds : keyword arguments
            not used, will be silently ignored (for compatibility with generic)


        Returns
        -------
        paramest : ndarray
            estimated parameters

        """
        #        if not fixed is None:  # fixed not defined in this version
        #            raise NotImplementedError

        # TODO: should start_weights only be in `fit`
        if weights is None:
            weights = self.start_weights(inv=False)

        y, x, z = self.endog, self.exog, self.instrument

        zTx = np.dot(z.T, x)
        zTy = np.dot(z.T, y)
        # normal equation, solved with pinv
        part0 = zTx.T.dot(weights)
        part1 = part0.dot(zTx)
        part2 = part0.dot(zTy)
        params = np.linalg.pinv(part1).dot(part2)

        return params

    def predict(self, params, exog=None):
        if exog is None:
            exog = self.exog

        return np.dot(exog, params)

    def gradient_momcond(self, params, **kwds):
        # **kwds for compatibility not used

        x, z = self.exog, self.instrument
        gradmoms = -np.dot(z.T, x) / self.nobs

        return gradmoms

    def score(self, params, weights, **kwds):
        # **kwds for compatibility, not used
        # Note: I coud use general formula with gradient_momcond instead

        x, z = self.exog, self.instrument
        nobs = z.shape[0]

        u = self.get_errors(params)
        score = -2 * np.dot(x.T, z).dot(weights.dot(np.dot(z.T, u)))
        score /= nobs * nobs

        return score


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
        # **kwds for compatibility not used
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


def _spec_hausman(params_e, params_i, cov_params_e, cov_params_i, dof=None):
    """Hausman's specification test

    Parameters
    ----------
    params_e : ndarray
        efficient and consistent under Null hypothesis,
        inconsistent under alternative hypothesis
    params_i : ndarray
        consistent under Null hypothesis,
        consistent under alternative hypothesis
    cov_params_e : ndarray, 2d
        covariance matrix of parameter estimates for params_e
    cov_params_i : ndarray, 2d
        covariance matrix of parameter estimates for params_i
    dof : int, optional
        degrees of freedom of the chisquare distribution for the test
        statistic. If None, then it is set to the rank of ``cov_diff``,
        the difference of the two covariance matrices.

    Notes
    -----
    example instrumental variables OLS estimator is `e`, IV estimator is `i`

    Todos,Issues
    - check dof calculations and verify for linear case
    - check one-sided hypothesis


    References
    ----------
    Greene section 5.5 p.82/83

    .. deprecated:: 0.16.0

       statsmodels.sandbox.regression.gmm.spec_hausman is deprecated and will
       be removed after statsmodels 0.18 is released. Use the wu_hausman or
       durbin method of linearmodels.iv results instead.
    """
    _warn_deprecated(
        "spec_hausman", "the wu_hausman or durbin method of linearmodels.iv results"
    )
    params_diff = params_i - params_e
    cov_diff = cov_params_i - cov_params_e
    # TODO: the following is very inefficient, solves problem (svd) twice
    # use linalg.lstsq or svd directly
    # cov_diff will very often be in-definite (singular)
    if not dof:
        dof = np.linalg.matrix_rank(cov_diff)
    cov_diffpinv = np.linalg.pinv(cov_diff)
    H = np.dot(params_diff, np.dot(cov_diffpinv, params_diff))
    pval = stats.chi2.sf(H, dof)

    evals = np.linalg.eigvalsh(cov_diff)

    return H, pval, dof, evals


class _DistQuantilesGMM(GMM):
    """
    Estimate distribution parameters by GMM based on matching quantiles

    Currently mainly to try out different requirements for GMM when we cannot
    calculate the optimal weighting matrix.

    .. deprecated:: 0.16.0

       statsmodels.sandbox.regression.gmm.DistQuantilesGMM is not used by
       statsmodels and is deprecated. It will be removed after statsmodels
       0.18 is released. It is known to fail: it cannot be constructed.
    """

    def __init__(self, endog, exog, instrument, **kwds):
        _warn_deprecated("DistQuantilesGMM")
        # TODO: something wrong with super
        super().__init__(endog, exog, instrument)
        # self.func = func
        self.epsilon_iter = 1e-5

        self.distfn = kwds["distfn"]
        # done by super does not work yet
        # TypeError: super does not take keyword arguments
        self.endog = endog

        # make this optional for fit
        if "pquant" not in kwds:
            self.pquant = pquant = np.array(
                [0.01, 0.05, 0.1, 0.4, 0.6, 0.9, 0.95, 0.99]
            )
        else:
            self.pquant = pquant = kwds["pquant"]

        # TODO: vectorize this: use edf
        self.xquant = np.array(
            [stats.scoreatpercentile(endog, p) for p in pquant * 100]
        )
        self.nmoms = len(self.pquant)

        # TODOcopied from GMM, make super work
        self.endog = endog
        self.exog = exog
        self.instrument = instrument
        self.results = GMMResults(model=self)
        # self.__dict__.update(kwds)
        self.epsilon_iter = 1e-6

    def fitstart(self):
        # todo: replace with or add call to distfn._fitstart
        #      added but not used during testing
        distfn = self.distfn
        if hasattr(distfn, "_fitstart"):
            start = distfn._fitstart(self.endog)
        else:
            start = [1] * distfn.numargs + [0.0, 1.0]

        return np.asarray(start)

    def momcond(self, params):  # drop distfn as argument
        # , mom2, quantile=None, shape=None
        """moment conditions for estimating distribution parameters by matching
        quantiles, defines as many moment conditions as quantiles.

        Returns
        -------
        difference : ndarray
            difference between theoretical and empirical quantiles

        Notes
        -----
        This can be used for method of moments or for generalized method of
        moments.

        """
        # this check looks redundant/unused know
        if len(params) == 2:
            loc, scale = params
        elif len(params) == 3:
            shape, loc, scale = params
        else:
            # raise NotImplementedError
            pass  # see whether this might work, seems to work for beta with 2 shape args

        # mom2diff = np.array(distfn.stats(*params)) - mom2
        # if not quantile is None:
        pq, xq = self.pquant, self.xquant
        # ppfdiff = distfn.ppf(pq, alpha)
        cdfdiff = self.distfn.cdf(xq, *params) - pq
        # return np.concatenate([mom2diff, cdfdiff[:1]])
        return np.atleast_2d(cdfdiff)

    def fitonce(self, start=None, weights=None, has_optimal_weights=False):
        """fit without estimating an optimal weighting matrix and return results

        This is a convenience function that calls fitgmm and covparams with
        a given weight matrix or the identity weight matrix.
        This is useful if the optimal weight matrix is know (or is analytically
        given) or if an optimal weight matrix cannot be calculated.

        (Developer Notes: this function could go into GMM, but is needed in this
        class, at least at the moment.)

        Parameters
        ----------
        start : array_like, optional
            starting values for minimization. If None then fitstart method
            is called for the starting values.
        weights : ndarray, optional
            weighting matrix for moment conditions. If weights is None,
            then the identity matrix is used.
        has_optimal_weights : bool
            If true, then the calculation of the covariance matrix assumes
            that we have optimal GMM with :math:`W = S^{-1}`. Default is
            False.

        Returns
        -------
        results : GMMResult instance
            result instance with params and _cov_params attached

        See Also
        --------
        fitgmm
        cov_params

        """
        if weights is None:
            weights = np.eye(self.nmoms)
        params = self.fitgmm(start=start)
        # TODO: rewrite this old hack, should use fitgmm or fit maxiter=0
        self.results.params = params  # required before call to self.cov_params
        self.results.wargs = {}  # required before call to self.cov_params
        self.results.options_other = {"weights_method": "cov"}
        # TODO: which weights_method?  There should not be any needed ?
        # _cov_params = self.results.cov_params(weights=weights,
        #                              has_optimal_weights=has_optimal_weights)

        self.results.weights = weights
        self.results.jval = self.gmmobjective(params, weights)
        self.results.options_other.update({"has_optimal_weights": has_optimal_weights})

        return self.results


_results_class_dict["IVGMMResults"] = IVGMMResults
