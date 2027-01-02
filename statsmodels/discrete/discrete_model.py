"""
Limited dependent variable and qualitative variables.

Includes binary outcomes, count data, (ordered) ordinal data and limited
dependent variables.

General References
------------------

A.C. Cameron and P.K. Trivedi.  `Regression Analysis of Count Data`.
    Cambridge, 1998

G.S. Madalla. `Limited-Dependent and Qualitative Variables in Econometrics`.
    Cambridge, 1983.

W. Greene. `Econometric Analysis`. Prentice Hall, 5th. edition. 2003.
"""

__all__ = [
    "CountModel",
    "GeneralizedPoisson",
    "Logit",
    "MNLogit",
    "NegativeBinomial",
    "NegativeBinomialP",
    "Poisson",
    "Probit",
]


import functools
from math import comb
import warnings

import numpy as np
from pandas import Categorical, DataFrame, Index, MultiIndex, Series, get_dummies, isna
from scipy import special, stats
from scipy.special import digamma, gammaln, loggamma, polygamma
from scipy.stats import nbinom

from statsmodels._options import get_option
from statsmodels.base import _prediction_inference as pred
from statsmodels.base._constraints import fit_constrained_wrap
import statsmodels.base._parameter_inference as pinfer
from statsmodels.base.data import handle_data  # for mnlogit
from statsmodels.base.elastic_net import _match_alpha
from statsmodels.base.l1_slsqp import fit_l1_slsqp
import statsmodels.base.model as base
from statsmodels.base.model import LikelihoodModel
import statsmodels.base.wrapper as wrap
from statsmodels.distributions import genpoisson_p
from statsmodels.formula._manager import FormulaManager
from statsmodels.genmod.generalized_linear_model import _one_column_as_1d
import statsmodels.regression.linear_model as lm
from statsmodels.stats._delta_method import NonlinearDeltaCov
from statsmodels.tools import data as data_tools, tools
from statsmodels.tools._decorators import _returns_python_scalars, cache_readonly
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    is_int_like,
    string_like,
)
from statsmodels.tools._validation.validation import _to_float
from statsmodels.tools.docstring import Docstring, indent
from statsmodels.tools.docstring_helpers import Appender, Substitution
from statsmodels.tools.numdiff import approx_fprime_cs
from statsmodels.tools.sm_exceptions import (
    HessianInversionWarning,
    PerfectSeparationError,
    PerfectSeparationWarning,
    SpecificationWarning,
    _stacklevel_outside_statsmodels,
)

try:
    import cvxopt  # noqa:F401

    have_cvxopt = True
except ImportError:
    have_cvxopt = False


# TODO: When we eventually get user-settable precision, we need to change
#       this
FLOAT_EPS = np.finfo(float).eps

# Limit for exponentials to avoid overflow
EXP_UPPER_LIMIT = np.log(np.finfo(np.float64).max) - 1.0

# TODO: add options for the parameter covariance/variance
#       ie., OIM, EIM, and BHHH see Green 21.4

_discrete_models_docs = """
"""

_discrete_results_docs = """
    %(one_line_description)s

    Parameters
    ----------
    model : A DiscreteModel instance
        The fitted discrete model.
    mlefit : LikelihoodModelResults instance
        Results from fitting the model by maximum likelihood.
    cov_type : str, optional
        The covariance estimator used for standard errors. The default is
        ``"nonrobust"``.
    cov_kwds : dict, optional
        Keywords passed to the covariance estimator.
    use_t : bool, optional
        If True, use the Student's t distribution for inference. If False,
        use the normal distribution. If None, use the model default.

    Attributes
    ----------
    df_resid : float
        See model definition.
    df_model : float
        See model definition.
    llf : float
        Value of the log-likelihood.
    %(extra_attr)s"""

_l1_results_attr = """    nnz_params : int
        The number of nonzero parameters in the model.  Train with
        trim_params == True or else numerical error will distort this.
    trimmed : bool array
        trimmed[i] == True if the ith parameter was trimmed from the model."""

_get_start_params_null_docs = """
Compute one-step moment estimator for null (constant-only) model

This is a preliminary estimator used as start_params.

Returns
-------
params : ndarray
    parameter estimate based on one-step moment matching

"""

_check_rank_doc = """
    check_rank : bool, optional
        Check exog rank to determine model degrees of freedom. Default is
        True. Setting to False reduces model initialization time when
        exog.shape[1] is large.
    """


def _get_dummies(endog):
    dummies = get_dummies(endog, drop_first=False, dtype=float)
    # get_dummies codes a missing value as a row of zeros, nan in the row
    # lets the missing option of the model drop it or raise
    dummies.loc[np.asarray(isna(endog))] = np.nan
    return dummies


# helper for MNLogit (will be generally useful later)
def _numpy_to_dummies(endog):
    if endog.ndim == 2 and endog.dtype.kind not in ["S", "O"]:
        endog_dummies = endog
        ynames = range(endog.shape[1])
    else:
        dummies = _get_dummies(endog)
        ynames = {i: dummies.columns[i] for i in range(dummies.shape[1])}
        endog_dummies = np.asarray(dummies, dtype=float)

        return endog_dummies, ynames

    return endog_dummies, ynames


def _pandas_to_dummies(endog):
    if endog.ndim == 2:
        if endog.shape[1] == 1:
            yname = endog.columns[0]
            endog_dummies = _get_dummies(endog.iloc[:, 0])
        else:  # assume already dummies
            yname = "y"
            endog_dummies = endog
    else:
        yname = endog.name
        if yname is None:
            yname = "y"
        endog_dummies = _get_dummies(endog)
    ynames = endog_dummies.columns.tolist()

    return endog_dummies, ynames, yname


def _formula_endog_to_categorical(endog):
    """
    Convert the multi-column endog of a formula to a categorical Series

    A categorical response in a formula, e.g., a str, bool or ``C(y)``, is
    expanded by the formula engine to one indicator column per category.

    Parameters
    ----------
    endog : DataFrame
        The endog with more than one column that is created from a formula.

    Returns
    -------
    Series
        The categorical response, which is named using the term in the
        formula and has the categories of the response as categories.

    Raises
    ------
    ValueError
        If the response is not a single categorical variable.
    """
    mgr = FormulaManager()
    spec = mgr.get_model_spec(endog, optional=True)
    factors = [] if spec is None else mgr.get_factors(spec)
    if len(factors) != 1 or not mgr.is_categorical(spec):
        raise ValueError(
            "endog has evaluated to an array with multiple columns that has "
            f"shape {endog.shape}. A formula for MNLogit can have multiple "
            "columns in the response only if it is a single categorical "
            "variable (e.g., bool or str)."
        )
    factor = factors[0]
    categories = list(mgr.get_factor_categories(factor, spec))
    codes = np.asarray(endog).argmax(axis=1)
    values = Categorical.from_codes(codes, categories=categories)
    return Series(values, index=endog.index, name=mgr.get_term_name(factor))


def _validate_l1_method(method):
    """
    As of 0.10.0, the supported values for `method` in `fit_regularized`
    are "l1" and "l1_cvxopt_cp".  If an invalid value is passed, raise
    with a helpful error message

    Parameters
    ----------
    method : str

    Raises
    ------
    ValueError
    """
    string_like(method, "method", options=("l1", "l1_cvxopt_cp"), lower=False)


def _log_alpha_hessian(hessian):
    """
    Decorate the Hessian of a count model with dispersion parameter alpha

    While ``fit`` optimizes over log(alpha), ``_transparams`` is set, the
    last parameter is log(alpha) and the score is with respect to it. The
    decorated method returns the Hessian with respect to alpha, at
    ``alpha = exp(params[-1])``. The chain rule gives the Hessian with
    respect to log(alpha) that matches the score: the row and the column of
    alpha are multiplied by alpha, and the second derivative with respect to
    log(alpha) is ``alpha**2 * d2l/dalpha2 + alpha * dl/dalpha``, where the
    last term is the last element of the score.
    """

    @functools.wraps(hessian)
    def wrapper(self, params):
        hess = hessian(self, params)
        if self._transparams:
            alpha = np.exp(params[-1])
            hess[-1, :-1] *= alpha
            hess[:-1, -1] *= alpha
            hess[-1, -1] = alpha**2 * hess[-1, -1] + self.score(params)[-1]
        return hess

    return wrapper


def _log_alpha_start_params(start_params):
    """
    Copy start_params with the last element, alpha, replaced by log(alpha)

    For the fits of NegativeBinomialP and ZeroInflatedNegativeBinomialP that
    optimize over log(alpha). If alpha is 0, the Poisson limit, where
    log(alpha) is not finite, the optimizer starts at alpha = 0.05.
    """
    start_params = np.array(start_params, dtype=float, copy=True)
    if start_params[-1] < 0:
        raise ValueError(
            "alpha, the last element of start_params, must not be negative "
            "when the fit optimizes over log(alpha)"
        )
    start_params[-1] = np.log(start_params[-1] if start_params[-1] > 0 else 0.05)
    return start_params


def _start_at_poisson_limit(start_params, maxiter):
    """
    Whether a fit with maxiter=0 starts at alpha = 0, the Poisson limit

    The fits that optimize over log(alpha), which is not finite at alpha = 0,
    then work with alpha, so that they give the results at start_params.
    """
    return maxiter == 0 and np.asarray(start_params, dtype=float)[-1] == 0


# Private Model Classes


# A fit with one of these methods is polished (see DiscreteModel.fit) if the
# estimated increase of the log-likelihood that is left is above
# _GAIN_TOLERANCE. Along a direction in which the estimate is d standard errors
# from the maximum, the log-likelihood is lower by about d**2 / 2, so that 0.05
# is about 0.3 standard errors. The polish takes at most _POLISH_STEPS Newton
# steps, until the estimated increase is below _POLISH_TOLERANCE.
_POLISH_METHODS = ("bfgs", "lbfgs", "cg", "ncg")
_GAIN_TOLERANCE = 0.05
_POLISH_STEPS = 20
_POLISH_TOLERANCE = 1e-6
_DEFAULT_MAXITER = 35


class DiscreteModel(base.LikelihoodModel):
    """
    Abstract class for discrete choice models.

    This class does not do anything itself but lays out the methods and
    call signature expected of child classes in addition to those of
    statsmodels.model.LikelihoodModel.
    """

    # Set by the models that support offset or exposure. The defaults are for
    # the other models and for models pickled by earlier versions.
    _has_offset = False
    _has_exposure = False
    _offset_name = None
    _exposure_name = None
    # True if the last parameter is a dispersion parameter and the
    # log-likelihood is nan if it is negative. The value here is for models
    # pickled by statsmodels 0.15, which lack it.
    _nonnegative_alpha = False

    def __init__(self, endog, exog, check_rank=True, **kwargs):
        self._check_rank = check_rank
        super().__init__(endog, exog, **kwargs)
        self.raise_on_perfect_prediction = False  # keep for backwards compat
        self.k_extra = 0
        # True if the last parameter is a dispersion parameter and the
        # log-likelihood is nan if it is negative
        self._nonnegative_alpha = False

    @property
    def offset_name(self):
        """
        Name of the offset variable if available. If offset is not a Series,
        defaults to 'offset'. None if the model has no offset.

        .. versionadded:: 0.16.0
        """
        return self._offset_name

    @property
    def exposure_name(self):
        """
        Name of the exposure variable if available. If exposure is not a Series,
        defaults to 'exposure'. None if the model has no exposure.

        .. versionadded:: 0.16.0
        """
        return self._exposure_name

    def _set_offset_exposure_names(self, offset=None, exposure=None):
        """
        Keep whether offset and exposure were given, and their names

        Parameters
        ----------
        offset : array_like, optional
            The offset as given by the user.
        exposure : array_like, optional
            The exposure as given by the user.
        """
        self._has_offset = offset is not None
        self._has_exposure = exposure is not None
        if offset is not None:
            is_named = data_tools.is_series(offset)
            self._offset_name = offset.name if is_named else "offset"
        if exposure is not None:
            is_named = data_tools.is_series(exposure)
            self._exposure_name = exposure.name if is_named else "exposure"

    def _alpha_index(self):
        # positions in params of the alpha that must not be negative
        return [-1] if self._nonnegative_alpha else []

    def initialize(self):
        """
        Initialize is called by
        statsmodels.model.LikelihoodModel.__init__
        and should contain any preprocessing that needs to be done for a model.
        """
        if self._check_rank:
            # assumes constant
            rank = tools.matrix_rank(self.exog, method="qr")
        else:
            # If rank check is skipped, assume full
            rank = self.exog.shape[1]
        self.df_model = float(rank - 1)
        self.df_resid = float(self.exog.shape[0] - rank)

    def cdf(self, X):
        """
        The cumulative distribution function of the model.
        """
        raise NotImplementedError

    def pdf(self, X):
        """
        The probability density (mass) function of the model.
        """
        raise NotImplementedError

    def _check_perfect_pred(self, params, *args):
        endog = self.endog
        fittedvalues = self.predict(params)
        if np.allclose(fittedvalues - endog, 0):
            if self.raise_on_perfect_prediction:
                # backwards compatibility for attr raise_on_perfect_prediction
                msg = "Perfect separation detected, results not available"
                raise PerfectSeparationError(msg)
            else:
                msg = (
                    "Perfect separation or prediction detected, "
                    "parameter may not be identified"
                )
                warnings.warn(
                    msg,
                    PerfectSeparationWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )

    @Appender(base.LikelihoodModel.fit.__doc__)
    def fit(
        self,
        start_params=None,
        method="newton",
        maxiter=35,
        full_output=1,
        disp=1,
        callback=None,
        **kwargs,
    ):
        """
        Fit the model using maximum likelihood.

        ``cov_type`` "HC1", "HC2" and "HC3" are not implemented for discrete
        models. They fall back to "HC0" with a ``SpecificationWarning``, see
        ``get_robustcov_results``.

        A fit with the method "bfgs", "lbfgs", "cg" or "ncg" that did not
        converge, or whose log-likelihood can still increase by more than
        about 0.05, continues with up to 20 Newton steps. These methods can
        stop far below the maximum and report convergence if the values of a
        regressor are large. ``mle_retvals["converged"]`` is False, and a
        ``ConvergenceWarning`` is issued, if the estimate is still short of
        the maximum after these steps. ``mle_retvals["polish"]`` has the number
        of steps and the log-likelihood before and after them, the other
        entries are those of the optimizer. A fit that stops at a `maxiter`
        other than the default does not continue, and ``polish=False`` turns
        the steps and the check off.

        .. versionchanged:: 0.16.0

           Added the Newton steps after the optimizer and `polish`.

        The rest of the docstring is from
        statsmodels.base.model.LikelihoodModel.fit
        """
        if callback is None:
            callback = self._check_perfect_pred
        else:
            pass  # TODO: make a function factory to have multiple call-backs

        self._set_polish(kwargs, method, maxiter, disp)
        mlefit = super().fit(
            start_params=start_params,
            method=method,
            maxiter=maxiter,
            full_output=full_output,
            disp=disp,
            callback=callback,
            **kwargs,
        )

        return mlefit  # It is up to subclasses to wrap results

    def _set_polish(self, kwargs, method, maxiter, disp):
        """
        Replace "polish" in the keyword arguments of `fit` by the function that
        LikelihoodModel.fit calls after the optimizer
        """
        polish = bool_like(kwargs.pop("polish", True), "polish")
        if (
            polish
            and method in _POLISH_METHODS
            and maxiter != 0
            and kwargs.get("bounds") is None
        ):
            kwargs["_polish_func"] = functools.partial(
                self._polish, maxiter=maxiter, disp=disp
            )

    def _newton_step(self, params, fargs):
        """
        Newton step and the increase of the log-likelihood that it predicts

        The Hessian is scaled to a unit diagonal, so that the step does not
        depend on the units of the regressors. The absolute values of its
        eigenvalues are used, so that the step is uphill if the Hessian is not
        negative definite. They have a lower limit, so that the step exists
        for collinear regressors, where the score is zero in the direction
        without curvature. A score that is not zero in such a direction
        gives a large predicted increase.
        """
        score = np.ravel(self.score(params, *fargs), order="F")
        hess = np.asarray(self.hessian(params, *fargs))
        if not (np.all(np.isfinite(score)) and np.all(np.isfinite(hess))):
            return None, np.nan
        scale = np.sqrt(np.abs(np.diag(hess)))
        scale[scale == 0] = 1.0
        eigvals, eigvecs = np.linalg.eigh(hess / np.outer(scale, scale))
        eigvals = np.abs(eigvals)
        eigvals = np.maximum(eigvals, 1e-12 * eigvals.max())
        proj = eigvecs.T @ (score / scale)
        step = eigvecs @ (proj / eigvals) / scale
        return step, 0.5 * np.sum(proj**2 / eigvals)

    def _polish(self, params, retvals, fargs, start_params, *, maxiter, disp):
        """
        Continue a fit that is short of the maximum with Newton steps

        Parameters
        ----------
        params : ndarray
            The estimate of the optimizer.
        retvals : dict
            The output of the optimizer. "converged" is changed to whether the
            estimate returned is at the maximum, and "polish" is added.
        fargs : tuple
            Extra arguments of the log-likelihood, the score and the Hessian.
        start_params : array_like
            The start of the optimizer. The steps start there if its
            log-likelihood is higher than that of the estimate, which can be
            nan after a first step that is far too long.
        maxiter : int
            The `maxiter` of the fit.
        disp : bool
            Whether to print the number of steps.

        Returns
        -------
        ndarray
            The estimate with the highest log-likelihood.
        """
        converged = retvals["converged"]
        if not converged and retvals["warnflag"] == 1 and maxiter != _DEFAULT_MAXITER:
            # stopped at a limit that the user has chosen
            return params

        # the steps can reach points where exp overflows, which are not used
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            llf = llf_start = self.loglike(params, *fargs)
            step, gain = self._newton_step(params, fargs)
            steps = 0
            if not converged or not gain <= _GAIN_TOLERANCE:
                start_params = np.asarray(start_params, dtype=float)
                llf_trial = self.loglike(start_params, *fargs)
                if np.isfinite(llf_trial) and not llf >= llf_trial:
                    params, llf = start_params, llf_trial
                    step, gain = self._newton_step(params, fargs)
                while steps < _POLISH_STEPS and gain > _POLISH_TOLERANCE:
                    for halving in range(20):
                        trial = params + step / 2**halving
                        llf_trial = self.loglike(trial, *fargs)
                        if llf_trial > llf:
                            break
                    else:
                        break
                    params, llf = trial, llf_trial
                    steps += 1
                    step, gain = self._newton_step(params, fargs)
                retvals["converged"] = bool(gain <= _GAIN_TOLERANCE)
        retvals["polish"] = {
            "steps": steps,
            "llf_before": float(llf_start),
            "llf_after": float(llf),
        }
        if disp and steps:
            print(
                f"         Newton steps after the optimizer: {steps}\n"
                f"         Function value after these steps: {-llf / len(self.endog):f}"
            )
        return params

    def fit_regularized(
        self,
        start_params=None,
        method="l1",
        maxiter="defined_by_method",
        full_output=1,
        disp=True,
        callback=None,
        alpha=0,
        trim_mode="auto",
        auto_trim_tol=0.01,
        size_trim_tol=1e-4,
        qc_tol=0.03,
        qc_verbose=False,
        **kwargs,
    ):
        """
        Fit the model using a regularized maximum likelihood.

        The regularization method AND the solver used is determined by the
        argument method.

        Parameters
        ----------
        start_params : array_like, optional
            Initial guess of the solution for the log-likelihood maximization.
            The default is an array of zeros.
        method : {'l1', 'l1_cvxopt_cp'}, optional
            See notes for details.
        maxiter : int or 'defined_by_method', optional
            Maximum number of iterations to perform.
            If 'defined_by_method', then use method defaults (see notes).
        full_output : bool, optional
            Set to True to have all available output in the Results object's
            mle_retvals attribute. The output is dependent on the solver.
            See LikelihoodModelResults notes section for more information.
        disp : bool, optional
            Set to True to print convergence messages.
        callback : callable, optional
            With ``method='l1'``, called as ``callback(xk)`` after each
            iteration. ``xk`` contains the current model parameters before
            trimming, without the auxiliary optimization variables. The
            callback is not called for preliminary fits used to obtain
            starting values.

            .. versionchanged:: 0.16.0

               The ``'l1'`` solver previously ignored the callback.
        alpha : float or array_like, optional
            Non-negative. The weight multiplying the l1 penalty term. If an
            array, it must be the same size as the parameters. The index of
            a Series is matched to the parameter names, see
            :ref:`labelled_inputs`.
        trim_mode : {'auto', 'size', 'off'}, optional
            If not 'off', trim (set to zero) parameters that would have been
            zero if the solver reached the theoretical minimum.
            If 'auto', trim params using the optimality conditions in the
            Notes: a parameter is set to zero when condition (ii) holds.
            If 'size', trim params if they have very small absolute value.
        size_trim_tol : float, optional
            Tolerance used when trim_mode == 'size'.
        auto_trim_tol : float, optional
            Tolerance used when trim_mode == 'auto'.
        qc_tol : float, optional
            Issue a ConvergenceWarning and do not allow auto trim when the
            bound on the derivative in (ii) (see Notes) is violated by this
            much.
        qc_verbose : bool, optional
            If true, print out a full QC report upon failure.
        **kwargs
            Additional keyword arguments used when fitting the model.

        Returns
        -------
        Results
            A results instance.

        Notes
        -----
        Using 'l1_cvxopt_cp' requires the cvxopt module.

        Extra parameters are not penalized if alpha is given as a scalar.
        An example is the shape parameter in NegativeBinomial `nb1` and `nb2`.

        Optional arguments for the solvers (available in Results.mle_settings)::

            'l1'
                acc : float (default 1e-6)
                    Requested accuracy as used by slsqp
            'l1_cvxopt_cp'
                abstol : float
                    absolute accuracy (default: 1e-7).
                reltol : float
                    relative accuracy (default: 1e-6).
                feastol : float
                    tolerance for feasibility conditions (default: 1e-7).
                refinement : int
                    number of iterative refinement steps when solving KKT
                    equations (default: 1).

        Optimization methodology

        With :math:`L` the negative log likelihood, we solve the convex but
        non-smooth problem

        .. math:: \\min_\\beta L(\\beta) + \\sum_k\\alpha_k |\\beta_k|

        via the transformation to the smooth, convex, constrained problem
        in twice as many variables (adding the "added variables" :math:`u_k`)

        .. math:: \\min_{\\beta,u} L(\\beta) + \\sum_k\\alpha_k u_k,

        subject to

        .. math:: -u_k \\leq \\beta_k \\leq u_k.

        With :math:`\\partial_k L` the derivative of :math:`L` in the
        :math:`k^{th}` parameter direction, theory dictates that, at the
        minimum, exactly one of two conditions holds:

        (i) :math:`|\\partial_k L| = \\alpha_k`  and  :math:`\\beta_k \\neq 0`
        (ii) :math:`|\\partial_k L| \\leq \\alpha_k`  and  :math:`\\beta_k = 0`
        """
        _validate_l1_method(method)
        # Set attributes based on method
        cov_params_func = self.cov_params_func_l1

        # Bundle up extra kwargs for the dictionary kwargs.  These are
        # passed through super(...).fit() as kwargs and unpacked at
        # appropriate times
        if not isinstance(self, MultinomialModel):
            # the parameters of multinomial models have no 1-d names
            alpha = _match_alpha(
                alpha, self.exog_names, f"{type(self).__name__}.fit_regularized"
            )
        alpha = np.array(alpha)
        assert alpha.min() >= 0
        kwargs["alpha"] = alpha
        kwargs["alpha_rescaled"] = kwargs["alpha"] / float(self.endog.shape[0])
        kwargs["trim_mode"] = trim_mode
        kwargs["size_trim_tol"] = size_trim_tol
        kwargs["auto_trim_tol"] = auto_trim_tol
        kwargs["qc_tol"] = qc_tol
        kwargs["qc_verbose"] = qc_verbose
        if self._nonnegative_alpha:
            kwargs["lower"] = np.full(len(self.exog_names), -np.inf)
            kwargs["lower"][-1] = 0

        # Define default keyword arguments to be passed to super(...).fit()
        if maxiter == "defined_by_method":
            if method == "l1":
                maxiter = 1000
            else:  # "l1_cvxopt_cp", the method was validated
                maxiter = 70

        # Parameters to pass to super(...).fit()
        # For the 'extra' parameters, pass all that are available,
        # even if we know (at this point) we will only use one.
        extra_fit_funcs = {"l1": fit_l1_slsqp}
        if have_cvxopt and method == "l1_cvxopt_cp":
            from statsmodels.base.l1_cvxopt import fit_l1_cvxopt_cp

            extra_fit_funcs["l1_cvxopt_cp"] = fit_l1_cvxopt_cp
        elif method.lower() == "l1_cvxopt_cp":
            raise ValueError(
                "Cannot use l1_cvxopt_cp as cvxopt "
                "was not found (install it, or use method='l1' instead)"
            )

        mlefit = super().fit(
            start_params=start_params,
            method=method,
            maxiter=maxiter,
            full_output=full_output,
            disp=disp,
            callback=callback,
            extra_fit_funcs=extra_fit_funcs,
            cov_params_func=cov_params_func,
            **kwargs,
        )

        return mlefit  # up to subclasses to wrap results

    def cov_params_func_l1(self, likelihood_model, xopt, retvals):
        """
        Computes cov_params on a reduced parameter space
        corresponding to the nonzero parameters resulting from the
        l1 regularized fit. A parameter on its lower bound is also left out,
        since the likelihood may not be defined on the other side of it.

        Returns a full cov_params matrix, with entries corresponding
        to zero'd values set to np.nan.
        """
        at_bound = retvals.get("at_bound", False)
        # numerical derivatives across a bound can be nan and are not used
        with np.errstate(**({"invalid": "ignore"} if np.any(at_bound) else {})):
            H = likelihood_model.hessian(xopt)
        trimmed = retvals["trimmed"] | at_bound
        nz_idx = np.nonzero(~trimmed)[0]
        nnz_params = (~trimmed).sum()
        if nnz_params > 0:
            H_restricted = H[nz_idx[:, None], nz_idx]
            # Covariance estimate for the nonzero params
            if not np.isfinite(H_restricted).all():
                # np.linalg.inv does not raise on non-finite input -- it
                # silently returns an all-NaN matrix -- so this has to be
                # checked explicitly, or a NaN Hessian produces a results
                # object whose every standard error, z-value, p-value and
                # confidence interval is NaN with no error at all.
                raise np.linalg.LinAlgError(
                    "Hessian matrix contains non-finite values and cannot "
                    "be inverted. This can happen when the optimizer moves "
                    "far enough from the data's scale that the "
                    "log-likelihood's second derivative overflows, often "
                    "itself a symptom of perfect or quasi-perfect "
                    "separation in the data, or of multicollinearity among "
                    "predictors. Consider checking your data for "
                    "separation, removing redundant predictors, or "
                    "increasing the regularization penalty (alpha)."
                )
            try:
                H_restricted_inv = np.linalg.inv(-H_restricted)
            except np.linalg.LinAlgError as e:
                raise np.linalg.LinAlgError(
                    "Hessian matrix is singular and cannot be inverted. "
                    "This is often caused by perfect or quasi-perfect separation "
                    "in the data, where one or more predictors perfectly predict "
                    "the outcome, or by multicollinearity among predictors. "
                    "Consider checking your data for separation, removing "
                    "redundant predictors, or increasing the regularization "
                    "penalty (alpha)."
                ) from e
        else:
            H_restricted_inv = np.zeros(0)

        cov_params = np.nan * np.ones(H.shape)
        cov_params[nz_idx[:, None], nz_idx] = H_restricted_inv

        return cov_params

    def predict(self, params, exog=None, which="mean"):
        """
        Predict response variable of a model given exogenous variables.
        """
        raise NotImplementedError

    def _derivative_exog(self, params, exog=None, dummy_idx=None, count_idx=None):
        """
        This should implement the derivative of the non-linear function
        """
        raise NotImplementedError

    def _derivative_exog_helper(
        self, margeff, params, exog, dummy_idx, count_idx, transform
    ):
        """
        Helper for _derivative_exog to wrap results appropriately
        """
        from .discrete_margins import _get_count_effects, _get_dummy_effects

        if count_idx is not None:
            margeff = _get_count_effects(
                margeff, exog, count_idx, transform, self, params
            )
        if dummy_idx is not None:
            margeff = _get_dummy_effects(
                margeff, exog, dummy_idx, transform, self, params
            )

        return margeff


class BinaryModel(DiscreteModel):
    _continuous_ok = False
    # inputs with one row for each observation, see Model._row_inputs
    _row_inputs = ("offset",)

    def __init__(self, endog, exog, offset=None, check_rank=True, **kwargs):
        # unconditional check, requires no extra kwargs added by subclasses
        self._check_kwargs(kwargs)
        if self._row_inputs:
            from statsmodels.base.data import _match_extra_rows

            offset = _match_extra_rows(
                type(self).__name__, endog, {"offset": offset}, kwargs
            )["offset"]
        super().__init__(endog, exog, offset=offset, check_rank=check_rank, **kwargs)
        if not issubclass(self.__class__, MultinomialModel):
            # MNLogit ignores the offset, so it is not shown in the summary
            self._set_offset_exposure_names(offset=offset)
            if not np.all((self.endog >= 0) & (self.endog <= 1)):
                raise ValueError("endog must be in the unit interval.")

        if offset is not None:
            # Compare the offset stored by the model, not the argument: the
            # missing value handling has dropped the same rows from endog,
            # exog and offset. A scalar offset broadcasts and is valid.
            # A pandas offset is converted, so that the linear predictor,
            # and with it the probabilities, are not pandas objects.
            offset_ = array_like(
                _one_column_as_1d(self.offset, "offset"), "offset", mindim=0, maxdim=1
            )
            self.offset = offset_
            if offset_.ndim > 0 and offset_.shape[0] != self.endog.shape[0]:
                raise ValueError("offset is not the same length as endog")
        if offset is None:
            del self.offset

            if not self._continuous_ok and np.any(self.endog != np.round(self.endog)):
                raise ValueError("endog must be binary, either 0 or 1")

    def predict(self, params, exog=None, which="mean", offset=None):
        """
        Predict response variable of a model given exogenous variables.

        Parameters
        ----------
        params : array_like
            Fitted parameters of the model.
        exog : array_like, optional
            1d or 2d array of exogenous values.  If not supplied, the
            whole exog attribute of the model is used.
        which : {'mean', 'linear', 'var'}, optional
            Statistic to predict. Default is 'mean'.

            - 'mean' returns the conditional expectation of endog E(y | x),
              i.e., the probability that endog is one.
            - 'linear' returns the linear predictor of the mean function.
            - 'var' returns the estimated variance of endog implied by the
              model.
        offset : array_like, optional
            Offset is added to the linear predictor with coefficient equal
            to 1. If offset is not provided and exog is None, uses the
            model's offset if present. If not, uses 0 as the default value.

            .. versionchanged:: 0.16.0

               An offset with one column, such as a one-column DataFrame, is
               used as 1d. It raised a ValueError.

        Returns
        -------
        ndarray
            Fitted values at exog.
        """
        # Use fit offset if appropriate
        if offset is None and exog is None and hasattr(self, "offset"):
            offset = self.offset
        elif offset is None:
            offset = 0.0
        else:
            offset = array_like(
                _one_column_as_1d(offset, "offset"), "offset", mindim=0, maxdim=1
            )

        if exog is None:
            exog = self.exog
        exog = array_like(exog, "exog", dtype=np.floating)

        linpred = np.dot(exog, params) + offset

        if which == "mean":
            return self.cdf(linpred)
        elif which == "linear":
            return linpred
        if which == "var":
            mu = self.cdf(linpred)
            var_ = mu * (1 - mu)
            return var_
        else:
            raise ValueError('`which` must be one of "mean", "linear", or "var"')

    @Appender(DiscreteModel.fit_regularized.__doc__)
    def fit_regularized(
        self,
        start_params=None,
        method="l1",
        maxiter="defined_by_method",
        full_output=1,
        disp=1,
        callback=None,
        alpha=0,
        trim_mode="auto",
        auto_trim_tol=0.01,
        size_trim_tol=1e-4,
        qc_tol=0.03,
        **kwargs,
    ):

        _validate_l1_method(method)

        bnryfit = super().fit_regularized(
            start_params=start_params,
            method=method,
            maxiter=maxiter,
            full_output=full_output,
            disp=disp,
            callback=callback,
            alpha=alpha,
            trim_mode=trim_mode,
            auto_trim_tol=auto_trim_tol,
            size_trim_tol=size_trim_tol,
            qc_tol=qc_tol,
            **kwargs,
        )

        discretefit = L1BinaryResults(self, bnryfit)
        return L1BinaryResultsWrapper(discretefit)

    def fit_constrained(self, constraints, start_params=None, **fit_kwds):

        res = fit_constrained_wrap(
            self, constraints, start_params=start_params, **fit_kwds
        )
        # the dummy results of the wrap have the defaults of the covariance
        res._results.cov_type = res.results_constrained.cov_type
        res._results.cov_kwds = res.results_constrained.cov_kwds
        return res

    fit_constrained.__doc__ = fit_constrained_wrap.__doc__

    def _derivative_predict(self, params, exog=None, transform="dydx", offset=None):
        """
        For computing marginal effects standard errors.

        This is used only in the case of discrete and count regressors to
        get the variance-covariance of the marginal effects. It returns
        [d F / d params] where F is the predict.

        Transform can be 'dydx' or 'eydx'. Checking is done in margeff
        computations for appropriate transform.
        """
        if exog is None:
            exog = self.exog
        linpred = self.predict(params, exog, offset=offset, which="linear")
        dF = self.pdf(linpred)[:, None] * exog
        if "ey" in transform:
            dF /= self.predict(params, exog, offset=offset)[:, None]
        return dF

    def _derivative_exog(
        self,
        params,
        exog=None,
        transform="dydx",
        dummy_idx=None,
        count_idx=None,
        offset=None,
    ):
        """
        For computing marginal effects returns dF(XB) / dX where F(.) is
        the predicted probabilities

        transform can be 'dydx', 'dyex', 'eydx', or 'eyex'.

        Not all of these make sense in the presence of discrete regressors,
        but checks are done in the results in get_margeff.
        """
        # Note: this form should be appropriate for
        #   group 1 probit, logit, logistic, cloglog, heckprob, xtprobit
        if exog is None:
            exog = self.exog

        linpred = self.predict(params, exog, offset=offset, which="linear")
        margeff = np.dot(self.pdf(linpred)[:, None], params[None, :])

        if "ex" in transform:
            margeff *= exog
        if "ey" in transform:
            margeff /= self.predict(params, exog)[:, None]

        return self._derivative_exog_helper(
            margeff, params, exog, dummy_idx, count_idx, transform
        )

    def _deriv_mean_dparams(self, params):
        """
        Derivative of the expected endog with respect to the parameters.

        Parameters
        ----------
        params : array_like
            parameter at which score is evaluated

        Returns
        -------
        ndarray
            The value of the derivative of the expected endog with respect
            to the parameter vector.
        """
        link = self.link
        lin_pred = self.predict(params, which="linear")
        idl = link.inverse_deriv(lin_pred)
        dmat = self.exog * idl[:, None]
        return dmat

    def get_distribution(self, params, exog=None, offset=None):
        """
        Get frozen instance of distribution based on predicted parameters

        Parameters
        ----------
        params : array_like
            The parameters of the model.
        exog : array_like, optional
            Explanatory variables for the main count model.
            If ``exog`` is None, then the data from the model will be used.
        offset : array_like, optional
            Offset is added to the linear predictor of the mean function with
            coefficient equal to 1.
            Default is zero if exog is not None, and the model offset if exog
            is None.

        Returns
        -------
        scipy.stats.distributions.rv_frozen
            Frozen random variable instance representing the distribution
            implied by the model and the given parameters.
        """
        mu = self.predict(params, exog=exog, offset=offset)
        # distr = stats.bernoulli(mu[:, None])
        distr = stats.bernoulli(mu)
        return distr


class MultinomialModel(BinaryModel):
    # the offset is ignored
    _row_inputs = ()

    def _handle_data(self, endog, exog, missing, hasconst, **kwargs):
        if data_tools._is_using_ndarray_type(endog, None):
            endog_dummies, ynames = _numpy_to_dummies(endog)
            yname = "y"
        elif data_tools._is_using_pandas(endog, None):
            if (
                kwargs.get("formula") is not None
                and endog.ndim == 2
                and endog.shape[1] > 1
            ):
                endog = _formula_endog_to_categorical(endog)
            endog_dummies, ynames, yname = _pandas_to_dummies(endog)
        else:
            endog = np.asarray(endog)
            endog_dummies, ynames = _numpy_to_dummies(endog)
            yname = "y"

        if not isinstance(ynames, dict):
            ynames = dict(zip(range(endog_dummies.shape[1]), ynames, strict=True))

        self._ynames_map = ynames
        data = handle_data(endog_dummies, exog, missing, hasconst, **kwargs)
        data.ynames = yname  # overwrite this to single endog name
        data.orig_endog = endog
        self.wendog = data.endog

        # repeating from upstream...
        for key in kwargs:
            if key in ["model_spec", "formula"]:  # leave attached to data
                continue
            try:
                setattr(self, key, data.__dict__.pop(key))
            except KeyError:
                pass
        return data

    def initialize(self):
        """
        Preprocesses the data for MNLogit.
        """
        super().initialize()
        # This is also a "whiten" method in other models (eg regression)
        self.endog = self.endog.argmax(1)  # turn it into an array of col idx
        self.J = self.wendog.shape[1]
        self.K = self.exog.shape[1]
        self.df_model *= self.J - 1  # for each J - 1 equation.
        self.df_resid = self.exog.shape[0] - self.df_model - (self.J - 1)

    def predict(self, params, exog=None, which="mean"):
        """
        Predict response variable of a model given exogenous variables.

        Parameters
        ----------
        params : array_like
            2d array of fitted parameters of the model. Should be in the
            order returned from the model.
        exog : array_like, optional
            1d or 2d array of exogenous values.  If not supplied, the
            whole exog attribute of the model is used. If a 1d array is given
            it assumed to be 1 row of exogenous variables. If you only have
            one regressor and would like to do prediction, you must provide
            a 2d array with shape[1] == 1.
        which : {'mean', 'linear', 'var'}, optional
            Statistic to predict. Default is 'mean'.

            - 'mean' returns the probabilities of the categories of endog.
            - 'linear' returns the linear predictors of the categories, which
              are zero for the reference category.
            - 'var' returns the variance of the indicator of each category
              implied by the model.

        Returns
        -------
        ndarray
            Array with shape (nobs, J) with a column for each category.

        Notes
        -----
        Column 0 is the base case, the rest conform to the rows of params
        shifted up one for the base case.
        """
        if exog is None:  # do here to accommodate user-given exog
            exog = self.exog
        exog = array_like(exog, "exog", dtype=None, maxdim=2)
        if exog.ndim == 1:
            exog = exog[None]
        params = array_like(params, "params", dtype=None, maxdim=2)
        if params.ndim == 1:  # the flattened params of the model
            params = params.reshape(self.K, -1, order="F")

        pred = super().predict(params, exog, which=which)
        if which == "linear":
            pred = np.column_stack((np.zeros(len(exog)), pred))
        return pred

    @Appender(DiscreteModel.fit.__doc__)
    def fit(
        self,
        start_params=None,
        method="newton",
        maxiter=35,
        full_output=1,
        disp=1,
        callback=None,
        **kwargs,
    ):
        if start_params is None:
            start_params = np.zeros(self.K * (self.J - 1))
        else:
            start_params = array_like(start_params, "start_params", maxdim=2)
            start_params = start_params.reshape(-1, order="F")

        if callback is None:
            # placeholder until check_perfect_pred
            def callback(x, *args):
                return

        self._set_polish(kwargs, method, maxiter, disp)
        # skip calling super to handle results from LikelihoodModel
        mnfit = base.LikelihoodModel.fit(
            self,
            start_params=start_params,
            method=method,
            maxiter=maxiter,
            full_output=full_output,
            disp=disp,
            callback=callback,
            **kwargs,
        )
        mnfit.params = mnfit.params.reshape(self.K, -1, order="F")
        mnfit = MultinomialResults(self, mnfit)
        return MultinomialResultsWrapper(mnfit)

    @Appender(DiscreteModel.fit_regularized.__doc__)
    def fit_regularized(
        self,
        start_params=None,
        method="l1",
        maxiter="defined_by_method",
        full_output=1,
        disp=1,
        callback=None,
        alpha=0,
        trim_mode="auto",
        auto_trim_tol=0.01,
        size_trim_tol=1e-4,
        qc_tol=0.03,
        **kwargs,
    ):
        if start_params is None:
            start_params = np.zeros(self.K * (self.J - 1))
        else:
            start_params = np.asarray(start_params)
        mnfit = DiscreteModel.fit_regularized(
            self,
            start_params=start_params,
            method=method,
            maxiter=maxiter,
            full_output=full_output,
            disp=disp,
            callback=callback,
            alpha=alpha,
            trim_mode=trim_mode,
            auto_trim_tol=auto_trim_tol,
            size_trim_tol=size_trim_tol,
            qc_tol=qc_tol,
            **kwargs,
        )
        mnfit.params = mnfit.params.reshape(self.K, -1, order="F")
        mnfit = L1MultinomialResults(self, mnfit)
        return L1MultinomialResultsWrapper(mnfit)

    def _derivative_predict(self, params, exog=None, transform="dydx"):
        """
        For computing marginal effects standard errors.

        This is used only in the case of discrete and count regressors to
        get the variance-covariance of the marginal effects. It returns
        [d F / d params] where F is the predicted probabilities for each
        choice. dFdparams is of shape nobs x (J*K) x (J-1)*K.
        The zero derivatives for the base category are not included.

        Transform can be 'dydx' or 'eydx'. Checking is done in margeff
        computations for appropriate transform.
        """
        if exog is None:
            exog = self.exog
        if params.ndim == 1:  # will get flatted from approx_fprime
            params = params.reshape(self.K, self.J - 1, order="F")

        eXB = np.exp(np.dot(exog, params))
        sum_eXB = (1 + eXB.sum(1))[:, None]
        J = int(self.J)
        K = int(self.K)
        repeat_eXB = np.repeat(eXB, K, axis=1)
        X = np.tile(exog, J - 1)
        # this is the derivative wrt the base level
        F0 = -repeat_eXB * X / sum_eXB**2
        # this is the derivative wrt the other levels when
        # dF_j / dParams_j (ie., own equation)
        # NOTE: this computes too much, any easy way to cut down?
        F1 = eXB.T[:, :, None] * X * (sum_eXB - repeat_eXB) / (sum_eXB**2)
        F1 = F1.transpose((1, 0, 2))  # put the nobs index first

        # other equation index
        other_idx = ~np.kron(np.eye(J - 1), np.ones(K)).astype(bool)
        F1[:, other_idx] = (
            -eXB.T[:, :, None] * X * repeat_eXB / (sum_eXB**2)
        ).transpose((1, 0, 2))[:, other_idx]
        dFdX = np.concatenate((F0[:, None, :], F1), axis=1)

        if "ey" in transform:
            dFdX /= self.predict(params, exog)[:, :, None]
        return dFdX

    def _derivative_exog(
        self, params, exog=None, transform="dydx", dummy_idx=None, count_idx=None
    ):
        """
        For computing marginal effects returns dF(XB) / dX where F(.) is
        the predicted probabilities

        transform can be 'dydx', 'dyex', 'eydx', or 'eyex'.

        Not all of these make sense in the presence of discrete regressors,
        but checks are done in the results in get_margeff.

        For Multinomial models the marginal effects are

        P[j] * (params[j] - sum_k P[k]*params[k])

        It is returned unshaped, so that each row contains each of the J
        equations. This makes it easier to take derivatives of this for
        standard errors. If you want average marginal effects you can do
        margeff.reshape(nobs, K, J, order='F).mean(0) and the marginal effects
        for choice J are in column J
        """
        J = int(self.J)  # number of alternative choices
        K = int(self.K)  # number of variables
        # Note: this form should be appropriate for
        #   group 1 probit, logit, logistic, cloglog, heckprob, xtprobit
        if exog is None:
            exog = self.exog
        if params.ndim == 1:  # will get flatted from approx_fprime
            params = params.reshape(K, J - 1, order="F")

        zeroparams = np.c_[np.zeros(K), params]  # add base in

        cdf = self.cdf(np.dot(exog, params))

        # TODO: meaningful interpretation for `iterm`?
        iterm = np.array([cdf[:, [i]] * zeroparams[:, i] for i in range(int(J))]).sum(0)

        margeff = np.array([cdf[:, [j]] * (zeroparams[:, j] - iterm) for j in range(J)])

        # swap the axes to make sure margeff are in order nobs, K, J
        margeff = np.transpose(margeff, (1, 2, 0))

        if "ex" in transform:
            margeff *= exog[:, :, None]
        if "ey" in transform:
            margeff /= self.predict(params, exog)[:, None, :]

        margeff = self._derivative_exog_helper(
            margeff, params, exog, dummy_idx, count_idx, transform
        )
        return margeff.reshape(len(exog), -1, order="F")

    def get_distribution(self, params, exog=None, offset=None):
        """Get frozen instance of distribution based on predicted parameters"""
        raise NotImplementedError


class CountModel(DiscreteModel):
    # inputs with one row for each observation, see Model._row_inputs
    _row_inputs = ("offset", "exposure")

    def __init__(
        self,
        endog,
        exog,
        offset=None,
        exposure=None,
        missing="none",
        check_rank=True,
        **kwargs,
    ):
        self._check_kwargs(kwargs, self._row_inputs)
        from statsmodels.base.data import _match_extra_rows

        extras = _match_extra_rows(
            type(self).__name__,
            endog,
            {"offset": offset, "exposure": exposure},
            kwargs,
        )
        offset, exposure = extras["offset"], extras["exposure"]
        super().__init__(
            endog,
            exog,
            check_rank,
            missing=missing,
            offset=offset,
            exposure=exposure,
            **kwargs,
        )
        self._set_offset_exposure_names(offset=offset, exposure=exposure)
        # ndim=1 uses a single column, such as df[["off"]], as 1d
        if exposure is not None:
            self.exposure = array_like(
                self.exposure,
                "exposure",
                dtype=np.floating,
                ndim=1,
                allow_complex=False,
            )
            self.exposure = np.log(self.exposure)
        if offset is not None:
            self.offset = array_like(
                self.offset,
                "offset",
                dtype=np.floating,
                ndim=1,
                allow_complex=False,
            )
        self._check_inputs(self.offset, self.exposure, self.endog)
        if offset is None:
            del self.offset
        if exposure is None:
            del self.exposure

        # promote dtype to float64 if needed
        dt = np.promote_types(self.endog.dtype, np.float64)
        self.endog = np.asarray(self.endog, dt)
        dt = np.promote_types(self.exog.dtype, np.float64)
        self.exog = np.asarray(self.exog, dt)

    @cache_readonly
    def link(self):
        """The log link, which maps the linear predictor to the mean"""
        from statsmodels.genmod.families import links

        link = links.Log()
        return link

    def _check_inputs(self, offset, exposure, endog):
        if offset is not None and offset.shape[0] != endog.shape[0]:
            raise ValueError("offset is not the same length as endog")

        if exposure is not None and exposure.shape[0] != endog.shape[0]:
            raise ValueError("exposure is not the same length as endog")

    def _exposure_main(self):
        """
        Exposure in the original scale for creating the underlying model.

        ``CountModel.__init__`` stores the log of exposure, but the count
        models that truncated and zero-inflated models use for the main
        distribution take exposure on the original scale and log it again.
        """
        exposure = getattr(self, "exposure", None)
        if exposure is not None:
            exposure = np.exp(exposure)
        return exposure

    def _get_init_kwds(self):
        # this is a temporary fixup because exposure has been transformed
        # see #1609
        kwds = super()._get_init_kwds()
        if "exposure" in kwds and kwds["exposure"] is not None:
            kwds["exposure"] = np.exp(kwds["exposure"])
        return kwds

    def _get_predict_arrays(self, exog=None, offset=None, exposure=None):

        # convert extras if not None
        if exposure is not None:
            exposure = np.log(
                array_like(
                    _one_column_as_1d(exposure, "exposure"),
                    "exposure",
                    dtype=np.floating,
                    mindim=None,
                    allow_complex=False,
                )
            )
        if offset is not None:
            offset = np.asarray(_one_column_as_1d(offset, "offset"))

        # get defaults
        if exog is None:
            # prediction is in-sample
            exog = self.exog
            if exposure is None:
                exposure = getattr(self, "exposure", 0)
            if offset is None:
                offset = getattr(self, "offset", 0)
        else:
            # user specified, one row if exog is 1-dim
            exog = np.atleast_2d(array_like(exog, "exog", dtype=np.floating))
            if exposure is None:
                exposure = 0
            if offset is None:
                offset = 0

        return exog, offset, exposure

    def predict(
        self, params, exog=None, exposure=None, offset=None, which="mean"
    ):
        """
        Predict response variable of a count model given exogenous variables

        Parameters
        ----------
        params : array_like
            Model parameters
        exog : array_like, optional
            Design / exogenous data. If exog is None, model exog is used.
        exposure : array_like, optional
            Log(exposure) is added to the linear prediction with
            coefficient equal to 1. If exposure is not provided and exog
            is None, uses the model's exposure if present.  If not, uses
            0 as the default value.
        offset : array_like, optional
            Offset is added to the linear prediction with coefficient
            equal to 1. If offset is not provided and exog
            is None, uses the model's offset if present.  If not, uses
            0 as the default value.
        which : {'mean', 'linear'}, optional
            Statistic to predict. Default is 'mean'.

            - 'mean' returns the conditional expectation of endog E(y | x),
              i.e., exp of linear predictor.
            - 'linear' returns the linear predictor of the mean function.

            The subclasses that have a distribution support 'var' and
            'prob', any other value raises a ValueError.

        Notes
        -----
        If exposure is specified, then it will be logged by the method.
        The user does not need to log it first.

        .. versionchanged:: 0.16.0

           An ``offset`` or ``exposure`` with one column, such as a one-column
           DataFrame, is used as 1d. It gave an array with a column for each
           row of the offset or exposure.
        """
        exog, offset, exposure = self._get_predict_arrays(
            exog=exog, offset=offset, exposure=exposure
        )

        fitted = np.dot(exog, params[: exog.shape[1]])
        linpred = fitted + exposure + offset
        if which == "mean":
            return np.exp(linpred)
        elif which.startswith("lin"):
            return linpred
        else:
            raise ValueError('keyword which has to be "mean" and "linear"')

    def _derivative_predict(self, params, exog=None, transform="dydx"):
        """
        For computing marginal effects standard errors.

        This is used only in the case of discrete and count regressors to
        get the variance-covariance of the marginal effects. It returns
        [d F / d params] where F is the predict.

        Transform can be 'dydx' or 'eydx'. Checking is done in margeff
        computations for appropriate transform.
        """
        if exog is None:
            exog = self.exog
        # NOTE: this handles offset and exposure
        dF = self.predict(params, exog)[:, None] * exog
        if "ey" in transform:
            dF /= self.predict(params, exog)[:, None]
        return dF

    def _derivative_exog(
        self, params, exog=None, transform="dydx", dummy_idx=None, count_idx=None
    ):
        """
        For computing marginal effects. These are the marginal effects
        d F(XB) / dX
        For the Poisson model F(XB) is the predicted counts rather than
        the probabilities.

        transform can be 'dydx', 'dyex', 'eydx', or 'eyex'.

        Not all of these make sense in the presence of discrete regressors,
        but checks are done in the results in get_margeff.
        """
        # group 3 poisson, nbreg, zip, zinb
        if exog is None:
            exog = self.exog
        k_extra = getattr(self, "k_extra", 0)
        params_exog = params if k_extra == 0 else params[:-k_extra]
        margeff = self.predict(params, exog)[:, None] * params_exog[None, :]
        if "ex" in transform:
            margeff *= exog
        if "ey" in transform:
            margeff /= self.predict(params, exog)[:, None]

        return self._derivative_exog_helper(
            margeff, params, exog, dummy_idx, count_idx, transform
        )

    def _deriv_mean_dparams(self, params):
        """
        Derivative of the expected endog with respect to the parameters.

        Parameters
        ----------
        params : array_like
            parameter at which score is evaluated

        Returns
        -------
        ndarray
            The value of the derivative of the expected endog with respect
            to the parameter vector.
        """
        from statsmodels.genmod.families import links

        link = links.Log()
        lin_pred = self.predict(params, which="linear")
        idl = link.inverse_deriv(lin_pred)
        dmat = self.exog * idl[:, None]
        if self.k_extra > 0:
            dmat_extra = np.zeros((dmat.shape[0], self.k_extra))
            dmat = np.column_stack((dmat, dmat_extra))
        return dmat

    def _log_alpha_to_alpha(self, mlefit, skip_hessian):
        """
        Convert the results of a fit over log(alpha) to alpha

        The fit over log(alpha) skips the Hessian. Here, after
        ``_transparams`` is switched off, the last parameter is replaced by
        alpha, and unless ``skip_hessian`` is True, the covariance of the
        parameters is computed as ``LikelihoodModel.fit`` does in a fit over
        alpha: from the Hessian with respect to alpha at the estimate.
        """
        params = mlefit._results.params
        params[-1] = np.exp(params[-1])
        if not skip_hessian:
            self._cov_params_from_hessian(mlefit._results)

    def _cov_params_from_hessian(self, results):
        """
        Set normalized_cov_params of results from the Hessian at its params

        As ``LikelihoodModel.fit`` does, the covariance is the inverse of the
        negative Hessian if that is positive definite. Otherwise a
        HessianInversionWarning is issued and the covariance is not changed.
        An estimate of alpha = 0 is on the bound. It is held fixed, so that the
        covariance of the other parameters is that of the model at alpha = 0,
        and the entries of alpha are nan.
        """
        drop_last = self._nonnegative_alpha and results.params[-1] == 0
        hessian = -1 * self.hessian(results.params)
        if drop_last:
            hessian = hessian[:-1, :-1]
        if np.all(np.isfinite(hessian)):
            eigvals, eigvecs = np.linalg.eigh(hessian)
            if np.min(eigvals) > 0:
                hinv = eigvecs.dot(np.diag(1.0 / eigvals)).dot(eigvecs.T)
                hinv = np.asfortranarray((hinv + hinv.T) / 2.0)
                if drop_last:
                    hinv = np.pad(hinv, (0, 1), constant_values=np.nan)
                results.normalized_cov_params = hinv
                return
        warnings.warn(
            "Inverting hessian failed, no bse or cov_params available",
            HessianInversionWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    def _poisson_model(self):
        """
        The model at alpha = 0, Poisson with the offset and exposure of the model
        """
        offset = getattr(self, "offset", 0) + getattr(self, "exposure", 0)
        if np.size(offset) == 1 and offset == 0:
            offset = None
        return Poisson(self.endog, self.exog, offset=offset)

    def _fit_poisson(self, optim_kwds_prelim=None):
        """
        Fit the Poisson model with the offset and the exposure of the model

        The negative binomial models use the estimate for their start values.
        """
        kwds_prelim = {"disp": 0, "skip_hessian": True, "warn_convergence": False}
        if optim_kwds_prelim is not None:
            kwds_prelim.update(optim_kwds_prelim)
        mod_poi = self._poisson_model()
        with warnings.catch_warnings():
            # Preliminary fit used only to compute start_params; do not
            # force warnings to be shown here, so that the caller's warning
            # filters (e.g., filterwarnings("ignore")) are respected for
            # this internal fit. See GH#9179.
            warnings.simplefilter("ignore")
            return mod_poi.fit(**kwds_prelim)

    def _poisson_limit(self, start_params=None):
        """
        The limit at alpha = 0 if it is a candidate for the maximum

        The model at alpha = 0, ``_poisson_model``, is fit with Newton's
        method.

        Parameters
        ----------
        start_params : ndarray, optional
            Start values for the fit of the model at alpha = 0.

        Returns
        -------
        ndarray or None
            The estimate of the model at alpha = 0 with alpha = 0 appended if
            that fit converged and the score with respect to alpha, the last
            parameter, is not positive there, so that the log-likelihood does
            not increase into alpha > 0, and None otherwise.
        """
        with warnings.catch_warnings():
            # the fit is internal, its warnings are not of interest
            warnings.simplefilter("ignore")
            try:
                res = self._poisson_model().fit(
                    start_params=start_params,
                    method="newton",
                    maxiter=100,
                    disp=0,
                    warn_convergence=False,
                )
            except np.linalg.LinAlgError:
                # singular Hessian, as with a singular exog
                return None
        if not res.mle_retvals["converged"]:
            return None
        limit = np.append(res.params, 0.0)
        if self.score(limit)[-1] <= 0:
            return limit
        return None

    def _select_poisson_limit(self, mlefit, limit, skip_hessian, caught):
        """
        Keep the estimate of the optimizer, or change it to the limit

        If the log-likelihood at the estimate of the optimizer is nan or not
        higher than at ``limit``, the results of mlefit are changed in place
        to those of a fit that converged at ``limit``, and the warnings of the
        optimizer, ``caught``, are dropped. ``mle_retvals`` then holds only
        ``converged`` and ``warnflag``, the other entries describe the
        optimization. Otherwise the warnings are issued.
        """
        results = mlefit._results
        with np.errstate(all="ignore"):
            llf = self.loglike(results.params)
        if llf > self.loglike(limit):
            registry = {}
            for msg in caught:
                warnings.warn_explicit(
                    msg.message,
                    msg.category,
                    msg.filename,
                    msg.lineno,
                    registry=registry,
                    source=msg.source,
                )
            return
        results.params = limit
        results.mle_retvals = {"converged": True, "warnflag": 0}
        results.normalized_cov_params = None
        if not skip_hessian:
            self._cov_params_from_hessian(results)

    @Appender(DiscreteModel.fit.__doc__)
    def fit(
        self,
        start_params=None,
        method="newton",
        maxiter=35,
        full_output=1,
        disp=1,
        callback=None,
        **kwargs,
    ):
        cntfit = super().fit(
            start_params=start_params,
            method=method,
            maxiter=maxiter,
            full_output=full_output,
            disp=disp,
            callback=callback,
            **kwargs,
        )
        discretefit = CountResults(self, cntfit)
        return CountResultsWrapper(discretefit)

    @Appender(DiscreteModel.fit_regularized.__doc__)
    def fit_regularized(
        self,
        start_params=None,
        method="l1",
        maxiter="defined_by_method",
        full_output=1,
        disp=1,
        callback=None,
        alpha=0,
        trim_mode="auto",
        auto_trim_tol=0.01,
        size_trim_tol=1e-4,
        qc_tol=0.03,
        **kwargs,
    ):

        _validate_l1_method(method)

        cntfit = super().fit_regularized(
            start_params=start_params,
            method=method,
            maxiter=maxiter,
            full_output=full_output,
            disp=disp,
            callback=callback,
            alpha=alpha,
            trim_mode=trim_mode,
            auto_trim_tol=auto_trim_tol,
            size_trim_tol=size_trim_tol,
            qc_tol=qc_tol,
            **kwargs,
        )

        discretefit = L1CountResults(self, cntfit)
        return L1CountResultsWrapper(discretefit)


# Public Model Classes


class Poisson(CountModel):
    __doc__ = """
    Poisson Model

    {params}
    {extra_params}

    Attributes
    ----------
    endog : ndarray
        A reference to the endogenous response variable
    exog : ndarray
        A reference to the exogenous design.

    Notes
    -----
    .. versionchanged:: 0.16.0

       If the regressors are large, for example calendar years or incomes in
       dollars, the default ``start_params`` of ``fit`` are the first step of
       iteratively reweighted least squares. ``fit`` could fail from the
       previous values, which had slopes of 0.001. This applies to
       "newton", "bfgs", "lbfgs" and "ncg". Other count models that start at
       the Poisson estimates of these methods are also affected.
    """.format(
        params=base._model_params_doc,
        extra_params="""offset : array_like, optional
        Offset is added to the linear prediction with coefficient equal to 1.
    exposure : array_like, optional
        Log(exposure) is added to the linear prediction with coefficient
        equal to 1.

        .. versionchanged:: 0.16.0

           Integer and boolean ``offset`` and ``exposure``, also the
           ``exposure`` of ``predict``, are converted to double in all count
           models, including the negative binomial, generalized Poisson,
           zero-inflated and truncated models. The log of a small integer
           exposure, such as int8, was computed in half precision.

           Complex ``offset`` and ``exposure``, also the ``exposure`` of ``predict``,
           with a nonzero imaginary part are deprecated and give a ``FutureWarning``.
           They will raise a ``TypeError`` after statsmodels 0.18 is released.
    """ + base._missing_param_doc + _check_rank_doc,
    )

    @cache_readonly
    def family(self):
        from statsmodels.genmod import families

        return families.Poisson()

    def cdf(self, X):
        """
        Poisson model cumulative distribution function

        Parameters
        ----------
        X : array_like
            `X` is the linear predictor of the model.  See notes.

        Returns
        -------
        ndarray
            The value of the Poisson CDF at each point.

        Notes
        -----
        The CDF is defined as

        .. math:: \\exp\\left(-\\lambda\\right)\\sum_{i=0}^{y}\\frac{\\lambda^{i}}{i!}

        where :math:`\\lambda` assumes the loglinear model. I.e.,

        .. math:: \\ln\\lambda_{i}=X\\beta

        The parameter `X` is :math:`X\\beta` in the above formula.
        """
        y = self.endog
        return stats.poisson.cdf(y, np.exp(X))

    def pdf(self, X):
        """
        Poisson model probability mass function

        Parameters
        ----------
        X : array_like
            `X` is the linear predictor of the model.  See notes.

        Returns
        -------
        pdf : ndarray
            The value of the Poisson probability mass function, PMF, for each
            point of X.

        Notes
        -----
        The PMF is defined as

        .. math:: \\frac{e^{-\\lambda_{i}}\\lambda_{i}^{y_{i}}}{y_{i}!}

        where :math:`\\lambda` assumes the loglinear model. I.e.,

        .. math:: \\ln\\lambda_{i}=x_{i}\\beta

        The parameter `X` is :math:`x_{i}\\beta` in the above formula.
        """
        y = self.endog
        return np.exp(stats.poisson.logpmf(y, np.exp(X)))

    def loglike(self, params):
        """
        Log-likelihood of Poisson model.

        Parameters
        ----------
        params : array_like
            The parameters of the model.

        Returns
        -------
        loglike : float
            The log-likelihood function of the model evaluated at `params`.
            See notes.

        Notes
        -----
        .. math:: \\ln L=\\sum_{i=1}^{n}\\left[-\\lambda_{i}+y_{i}x_{i}^{\\prime}\\beta-\\ln y_{i}!\\right]
        """
        offset = getattr(self, "offset", 0)
        exposure = getattr(self, "exposure", 0)
        XB = np.dot(self.exog, params) + offset + exposure
        endog = self.endog
        return np.sum(
            -np.exp(np.clip(XB, None, EXP_UPPER_LIMIT))
            + endog * XB
            - gammaln(endog + 1)
        )

    def loglikeobs(self, params):
        """
        Log-likelihood for observations of Poisson model.

        Parameters
        ----------
        params : array_like
            The parameters of the model.

        Returns
        -------
        loglike : ndarray
            The log likelihood for each observation of the model evaluated
            at `params`. See Notes

        Notes
        -----
        .. math:: \\ln L_{i}=\\left[-\\lambda_{i}+y_{i}x_{i}^{\\prime}\\beta-\\ln y_{i}!\\right]

        for observations :math:`i=1,...,n`
        """
        offset = getattr(self, "offset", 0)
        exposure = getattr(self, "exposure", 0)
        XB = np.dot(self.exog, params) + offset + exposure
        endog = self.endog
        # np.sum(stats.poisson.logpmf(endog, np.exp(XB)))
        return -np.exp(XB) + endog * XB - gammaln(endog + 1)

    @Appender(_get_start_params_null_docs)
    def _get_start_params_null(self):
        offset = getattr(self, "offset", 0)
        exposure = getattr(self, "exposure", 0)
        const = (self.endog / np.exp(offset + exposure)).mean()
        params = [np.log(const)]
        return params

    def _get_start_params_wls(self):
        """
        The first step of iteratively reweighted least squares

        The step starts at the mean (endog + endog.mean()) / 2, so it does
        not depend on the units of the regressors.
        """
        offset = getattr(self, "offset", 0) + getattr(self, "exposure", 0)
        mu = (self.endog + self.endog.mean()) / 2
        sqrt_weights = np.sqrt(mu)
        design = self.exog * sqrt_weights[:, None]
        wendog = sqrt_weights * (np.log(mu) - offset + (self.endog - mu) / mu)
        # columns of unit length, so that lstsq does not drop small ones
        norms = np.linalg.norm(design, axis=0)
        norms[norms == 0] = 1
        return np.linalg.lstsq(design / norms, wendog, rcond=None)[0] / norms

    @Appender(DiscreteModel.fit.__doc__)
    def fit(
        self,
        start_params=None,
        method="newton",
        maxiter=35,
        full_output=1,
        disp=1,
        callback=None,
        **kwargs,
    ):

        if start_params is None and self.data.const_idx is not None:
            # k_params or k_exog not available?
            start_params = 0.001 * np.ones(self.exog.shape[1])
            start_params[self.data.const_idx] = 0
            large = np.max(np.abs(np.dot(self.exog, start_params))) > 1
            if large and method in ("newton", "bfgs", "lbfgs", "ncg"):
                # the regressors are too large for slopes of 0.001, for
                # example calendar years or incomes, and exp can overflow.
                # The other methods can step far away from a good start
                start_params = self._get_start_params_wls()
            else:
                const = self._get_start_params_null()[0]
                start_params[self.data.const_idx] = const

        kwds = {}
        if kwargs.get("cov_type") is not None:
            kwds["cov_type"] = kwargs.get("cov_type")
            kwds["cov_kwds"] = kwargs.get("cov_kwds", {})

        cntfit = super(CountModel, self).fit(
            start_params=start_params,
            method=method,
            maxiter=maxiter,
            full_output=full_output,
            disp=disp,
            callback=callback,
            **kwargs,
        )

        discretefit = PoissonResults(self, cntfit, **kwds)
        return PoissonResultsWrapper(discretefit)

    @Appender(DiscreteModel.fit_regularized.__doc__)
    def fit_regularized(
        self,
        start_params=None,
        method="l1",
        maxiter="defined_by_method",
        full_output=1,
        disp=1,
        callback=None,
        alpha=0,
        trim_mode="auto",
        auto_trim_tol=0.01,
        size_trim_tol=1e-4,
        qc_tol=0.03,
        **kwargs,
    ):

        _validate_l1_method(method)

        cntfit = super(CountModel, self).fit_regularized(
            start_params=start_params,
            method=method,
            maxiter=maxiter,
            full_output=full_output,
            disp=disp,
            callback=callback,
            alpha=alpha,
            trim_mode=trim_mode,
            auto_trim_tol=auto_trim_tol,
            size_trim_tol=size_trim_tol,
            qc_tol=qc_tol,
            **kwargs,
        )

        discretefit = L1PoissonResults(self, cntfit)
        return L1PoissonResultsWrapper(discretefit)

    def fit_constrained(self, constraints, start_params=None, **fit_kwds):
        """
        Fit the model subject to linear equality constraints

        The constraints are of the form   `R params = q`
        where R is the constraint_matrix and q is the vector of
        constraint_values.

        The estimation creates a new model with transformed design matrix,
        exog, and converts the results back to the original parameterization.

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

           ``mle_retvals["fcalls"]`` is the number of function calls of the
           optimization of the transformed model, NaN if its optimizer does
           not count them. Before, it was that of the fit that creates the
           results instance, and ``mle_retvals["fcall"]`` was always NaN.

           Redundant constraints, which are implied by the others, do not
           change the results. Before, the parameters could be wrong, for
           example zero, or a ValueError was raised.
        """

        # constraints = (R, q)
        from statsmodels.base._constraints import (
            LinearConstraints,
            fit_constrained,
        )

        # same pattern as in base.LikelihoodModel.t_test
        from statsmodels.formula._manager import FormulaManager

        mgr = FormulaManager()
        lc = mgr.get_linear_constraints(
            constraints,
            self.exog_names,
            func=f"{type(self).__name__}.fit_constrained",
            names="constraints",
        )

        R, q = lc.constraint_matrix, lc.constraint_values

        params, cov, res_constr = fit_constrained(
            self, R, q, start_params=start_params, fit_kwds=fit_kwds
        )
        # create dummy results Instance, TODO: wire up properly
        res = self.fit(
            maxiter=0, method="nm", disp=0, warn_convergence=False
        )  # we get a wrapper back
        res.mle_retvals["fcalls"] = res_constr.mle_retvals.get("fcalls", np.nan)
        res.mle_retvals["iterations"] = res_constr.mle_retvals.get("iterations", np.nan)
        res.mle_retvals["converged"] = res_constr.mle_retvals["converged"]
        res._results.params = params
        res._results.cov_params_default = cov
        res._results.cov_type = res_constr.cov_type
        res._results.cov_kwds = res_constr.cov_kwds
        cov_type = fit_kwds.get("cov_type", "nonrobust")
        if cov_type != "nonrobust":
            res._results.normalized_cov_params = cov  # assume scale=1
        else:
            res._results.normalized_cov_params = None
        # without redundant constraints
        k_constr = int(np.linalg.matrix_rank(R))
        # not those of the unconstrained model adjusted by k_constr, whose exog
        # can be collinear or have more columns than observations
        res._results.df_resid = res_constr.df_resid
        res._results.df_model = res_constr.df_model
        res._results.constraints = LinearConstraints.from_formula_parser(lc)
        res._results.k_constr = k_constr
        res._results.results_constrained = res_constr
        return res

    def score(self, params):
        """
        Poisson model score (gradient) vector of the log-likelihood.

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        score : ndarray, 1-D
            The score vector of the model, i.e., the first derivative of the
            log-likelihood function, evaluated at `params`

        Notes
        -----
        .. math:: \\frac{\\partial\\ln L}{\\partial\\beta}=\\sum_{i=1}^{n}\\left(y_{i}-\\lambda_{i}\\right)x_{i}

        where the loglinear model is assumed

        .. math:: \\ln\\lambda_{i}=x_{i}\\beta
        """
        offset = getattr(self, "offset", 0)
        exposure = getattr(self, "exposure", 0)
        X = self.exog
        L = np.exp(np.dot(X, params) + offset + exposure)
        return np.dot(self.endog - L, X)

    def score_obs(self, params):
        """
        Poisson model Jacobian of the log-likelihood for each observation

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        score : ndarray
            The score vector (nobs, k_vars) of the model evaluated at `params`

        Notes
        -----
        .. math:: \\frac{\\partial\\ln L_{i}}{\\partial\\beta}=\\left(y_{i}-\\lambda_{i}\\right)x_{i}

        for observations :math:`i=1,...,n`

        where the loglinear model is assumed

        .. math:: \\ln\\lambda_{i}=x_{i}\\beta
        """
        offset = getattr(self, "offset", 0)
        exposure = getattr(self, "exposure", 0)
        X = self.exog
        L = np.exp(np.dot(X, params) + offset + exposure)
        return (self.endog - L)[:, None] * X

    def score_factor(self, params):
        """
        Poisson model score_factor for each observation

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        score : ndarray
            The score factor (nobs, ) of the model evaluated at `params`

        Notes
        -----
        .. math:: \\frac{\\partial\\ln L_{i}}{\\partial\\beta}=\\left(y_{i}-\\lambda_{i}\\right)

        for observations :math:`i=1,...,n`

        where the loglinear model is assumed

        .. math:: \\ln\\lambda_{i}=x_{i}\\beta
        """
        offset = getattr(self, "offset", 0)
        exposure = getattr(self, "exposure", 0)
        X = self.exog
        L = np.exp(np.dot(X, params) + offset + exposure)
        return self.endog - L

    def hessian(self, params):
        """
        Poisson model Hessian matrix of the log-likelihood.

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        hess : ndarray, (k_vars, k_vars)
            The Hessian, second derivative of the log-likelihood function,
            evaluated at `params`

        Notes
        -----
        .. math:: \\frac{\\partial^{2}\\ln L}{\\partial\\beta\\partial\\beta^{\\prime}}=-\\sum_{i=1}^{n}\\lambda_{i}x_{i}x_{i}^{\\prime}

        where the loglinear model is assumed

        .. math:: \\ln\\lambda_{i}=x_{i}\\beta
        """
        offset = getattr(self, "offset", 0)
        exposure = getattr(self, "exposure", 0)
        X = self.exog
        L = np.exp(np.dot(X, params) + exposure + offset)
        return -np.dot(L * X.T, X)

    def hessian_factor(self, params):
        """
        Poisson model Hessian factor

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        hess : ndarray, (nobs,)
            The Hessian factor, second derivative of log-likelihood function
            with respect to the linear predictor evaluated at `params`

        Notes
        -----
        .. math:: \\frac{\\partial^{2}\\ln L}{\\partial\\beta\\partial\\beta^{\\prime}}=-\\sum_{i=1}^{n}\\lambda_{i}

        where the loglinear model is assumed

        .. math:: \\ln\\lambda_{i}=x_{i}\\beta
        """
        offset = getattr(self, "offset", 0)
        exposure = getattr(self, "exposure", 0)
        X = self.exog
        L = np.exp(np.dot(X, params) + exposure + offset)
        return -L

    def _deriv_score_obs_dendog(self, params, scale=None):
        """
        Derivative of score_obs w.r.t. endog

        Parameters
        ----------
        params : array_like
            parameter at which score is evaluated
        scale : None or float
            If scale is None, then the default scale will be calculated.
            Default scale is defined by `self.scaletype` and set in fit.
            If scale is not None, then it is used as a fixed scale.

        Returns
        -------
        derivative : ndarray
            The derivative of the score_obs with respect to endog. This
            can is given by `score_factor0[:, None] * exog` where
            `score_factor0` is the score_factor without the residual.
        """
        return self.exog

    def predict(
        self,
        params,
        exog=None,
        exposure=None,
        offset=None,
        which="mean",
        y_values=None,
    ):
        """
        Predict response variable of a model given exogenous variables.

        Parameters
        ----------
        params : array_like
            2d array of fitted parameters of the model. Should be in the
            order returned from the model.
        exog : array_like, optional
            1d or 2d array of exogenous values.  If not supplied, then the
            exog attribute of the model is used. If a 1d array is given
            it assumed to be 1 row of exogenous variables. If you only have
            one regressor and would like to do prediction, you must provide
            a 2d array with shape[1] == 1.
        offset : array_like, optional
            Offset is added to the linear predictor with coefficient equal
            to 1.
            Default is zero if exog is not None, and the model offset if exog
            is None.
        exposure : array_like, optional
            Log(exposure) is added to the linear prediction with coefficient
            equal to 1.
            Default is one if exog is not None, and is the model exposure
            if exog is None.
        which : {'mean', 'linear', 'var', 'prob'}, optional
            Statistic to predict. Default is 'mean'.

            - 'mean' returns the conditional expectation of endog E(y | x),
              i.e., exp of linear predictor.
            - 'linear' returns the linear predictor of the mean function.
            - 'var' returns the estimated variance of endog implied by the
              model.
            - 'prob' return probabilities for counts from 0 to max(endog) or
              for y_values if those are provided.

        y_values : array_like, optional
            Values of the random variable endog at which pmf is evaluated.
            Only used if ``which="prob"``

        Returns
        -------
        array
            Fitted values at exog.

        Notes
        -----
        .. versionchanged:: 0.16.0

           An ``offset`` or ``exposure`` with one column, such as a one-column
           DataFrame, is used as 1d. It gave an array with a column for each
           row of the offset or exposure.
        """
        # Note docstring is reused by other count models

        if which.startswith("lin"):
            which = "linear"
        if which in ["mean", "linear"]:
            return super().predict(
                params,
                exog=exog,
                exposure=exposure,
                offset=offset,
                which=which,
            )
        # TODO: add full set of which
        elif which == "var":
            mu = self.predict(
                params,
                exog=exog,
                exposure=exposure,
                offset=offset,
            )
            return mu
        elif which == "prob":
            if y_values is not None:
                y_values = np.atleast_2d(y_values)
            else:
                y_values = np.atleast_2d(np.arange(0, np.max(self.endog) + 1))
            mu = self.predict(
                params,
                exog=exog,
                exposure=exposure,
                offset=offset,
            )[:, None]
            # uses broadcasting
            return stats.poisson._pmf(y_values, mu)
        else:
            raise ValueError("Value of the `which` option is not recognized")

    def _prob_nonzero(self, mu, params=None):
        """
        Probability that count is not zero

        internal use in Censored model, will be refactored or removed
        """
        prob_nz = -np.expm1(-mu)
        return prob_nz

    def _var(self, mu, params=None):
        """
        Variance implied by the distribution

        internal use, will be refactored or removed
        """
        return mu

    def get_distribution(self, params, exog=None, exposure=None, offset=None):
        """
        Get frozen instance of distribution based on predicted parameters

        Parameters
        ----------
        params : array_like
            The parameters of the model.
        exog : array_like, optional
            Explanatory variables for the main count model.
            If ``exog`` is None, then the data from the model will be used.
        offset : array_like, optional
            Offset is added to the linear predictor of the mean function with
            coefficient equal to 1.
            Default is zero if exog is not None, and the model offset if exog
            is None.
        exposure : array_like, optional
            Log(exposure) is added to the linear predictor of the mean
            function with coefficient equal to 1. If exposure is specified,
            then it will be logged by the method. The user does not need to
            log it first.
            Default is one if exog is not None, and it is the model exposure
            if exog is None.

        Returns
        -------
        scipy.stats.distributions.rv_frozen
            Frozen random variable instance representing the distribution
            implied by the model and the given parameters.
        """
        mu = self.predict(params, exog=exog, exposure=exposure, offset=offset)
        distr = stats.poisson(mu)
        return distr


class GeneralizedPoisson(CountModel):
    __doc__ = r"""
    Generalized Poisson Model

    {params}
    {extra_params}

    Attributes
    ----------
    endog : ndarray
        A reference to the endogenous response variable
    exog : ndarray
        A reference to the exogenous design.

    Notes
    -----
    The final element of the parameter vector is the dispersion parameter
    :math:`\alpha`. For conditional mean :math:`\mu`, the conditional variance
    is :math:`\mu (1 + \alpha \mu^{{p-1}})^2`. Thus GP-1 (``p=1``) has variance
    :math:`\mu (1 + \alpha)^2`, while GP-2 (``p=2``) has variance
    :math:`\mu (1 + \alpha \mu)^2`.

    For GP-1, :math:`\alpha` is not the :math:`\lambda` used in the alternative
    variance expression :math:`\mu / (1 - \lambda)^2`. For nonnegative
    dispersion, the conversion is :math:`\lambda = \alpha / (1 + \alpha)`.
    For example, :math:`\alpha = 0.5` corresponds to :math:`\lambda = 1/3`;
    both give a variance-to-mean ratio of 2.25. In VGAM's ``dgenpois1``, this
    ratio is the ``dispind`` parameter, not :math:`\alpha` itself [1]_.

    The generalized Poisson distribution was introduced by Consul and Jain
    [2]_. Regression models based on it are discussed in [3]_ and [4]_.

    References
    ----------
    .. [1] VGAM, "Generalized Poisson Distribution (GP-1 and GP-2
       Parameterizations of the Mean)".
       https://search.r-project.org/CRAN/refmans/VGAM/html/genpois1UC.html
    .. [2] Consul, P. C., and G. C. Jain. 1973. "A Generalization of the
       Poisson Distribution." Technometrics 15 (4): 791-799.
    .. [3] Famoye, F. 1993. "Restricted Generalized Poisson Regression
       Model." Communications in Statistics - Theory and Methods 22 (5):
       1335-1354.
    .. [4] Zamani, H., and N. Ismail. 2012. "Functional Form for the
       Generalized Poisson Regression Model." Communications in Statistics -
       Theory and Methods 41 (20): 3666-3675.
    """.format(
        params=base._model_params_doc,
        extra_params="""
    p : int, optional
        P denotes parameterizations for GP regression. p=1 for GP-1 and
        p=2 for GP-2. Default is p=1.
    offset : array_like, optional
        Offset is added to the linear prediction with coefficient equal to 1.
    exposure : array_like, optional
        Log(exposure) is added to the linear prediction with coefficient
        equal to 1.
    """ + base._missing_param_doc + _check_rank_doc,
    )

    def __init__(
        self,
        endog,
        exog,
        p=1,
        offset=None,
        exposure=None,
        missing="none",
        check_rank=True,
        **kwargs,
    ):
        super().__init__(
            endog,
            exog,
            offset=offset,
            exposure=exposure,
            missing=missing,
            check_rank=check_rank,
            **kwargs,
        )
        # A NumPy integer such as uint8 keeps its dtype in the
        # parameterization arithmetic and wraps around there
        if is_int_like(p, strict=True):
            p = int(p)
        self.parameterization = p - 1
        self.exog_names.append("alpha")
        self.k_extra = 1
        self._transparams = False

    def _get_init_kwds(self):
        kwds = super()._get_init_kwds()
        kwds["p"] = self.parameterization + 1
        return kwds

    def _get_exogs(self):
        return (self.exog, None)

    def loglike(self, params):
        """
        Log-likelihood of Generalized Poisson model.

        Parameters
        ----------
        params : array_like
            The parameters of the model.

        Returns
        -------
        loglike : float
            The log-likelihood function of the model evaluated at `params`.
            See notes.

        Notes
        -----
        .. math:: \\ln L=\\sum_{i=1}^{n}\\left[\\mu_{i}+(y_{i}-1)*ln(\\mu_{i}+
            \\alpha*\\mu_{i}^{p-1}*y_{i})-y_{i}*ln(1+\\alpha*\\mu_{i}^{p-1})-
            ln(y_{i}!)-\\frac{\\mu_{i}+\\alpha*\\mu_{i}^{p-1}*y_{i}}{1+\\alpha*
            \\mu_{i}^{p-1}}\\right]
        """
        return np.sum(self.loglikeobs(params))

    def loglikeobs(self, params):
        """
        Log-likelihood for observations of Generalized Poisson model.

        Parameters
        ----------
        params : array_like
            The parameters of the model.

        Returns
        -------
        loglike : ndarray
            The log likelihood for each observation of the model evaluated
            at `params`. See Notes

        Notes
        -----
        .. math:: \\ln L=\\sum_{i=1}^{n}\\left[\\mu_{i}+(y_{i}-1)*ln(\\mu_{i}+
            \\alpha*\\mu_{i}^{p-1}*y_{i})-y_{i}*ln(1+\\alpha*\\mu_{i}^{p-1})-
            ln(y_{i}!)-\\frac{\\mu_{i}+\\alpha*\\mu_{i}^{p-1}*y_{i}}{1+\\alpha*
            \\mu_{i}^{p-1}}\\right]

        for observations :math:`i=1,...,n`
        """
        if self._transparams:
            alpha = np.exp(params[-1])
        else:
            alpha = params[-1]
        params = params[:-1]
        p = self.parameterization
        endog = self.endog
        mu = self.predict(params)
        mu_p = np.power(mu, p)
        a1 = 1 + alpha * mu_p
        a2 = mu + (a1 - 1) * endog
        a1 = np.maximum(1e-20, a1)
        a2 = np.maximum(1e-20, a2)
        return (
            np.log(mu)
            + (endog - 1) * np.log(a2)
            - endog * np.log(a1)
            - gammaln(endog + 1)
            - a2 / a1
        )

    @Appender(_get_start_params_null_docs)
    def _get_start_params_null(self):
        offset = getattr(self, "offset", 0)
        exposure = getattr(self, "exposure", 0)

        const = (self.endog / np.exp(offset + exposure)).mean()
        params = [np.log(const)]
        mu = const * np.exp(offset + exposure)
        resid = self.endog - mu
        a = self._estimate_dispersion(mu, resid, df_resid=resid.shape[0] - 1)
        params.append(a)

        return np.array(params)

    def _estimate_dispersion(self, mu, resid, df_resid):
        q = self.parameterization
        a = ((np.abs(resid) / np.sqrt(mu) - 1) * mu ** (-q)).sum() / df_resid
        return a

    @Appender("""
        cov_type : str, optional
            Covariance estimator of the parameters. "HC1", "HC2" and "HC3"
            are not implemented and fall back to "HC0" with a
            ``SpecificationWarning``.
        cov_kwds : dict, optional
            Keywords of the covariance estimator.
        use_t : bool, optional
            If True, use the Student's t distribution for inference.
        optim_kwds_prelim : dict, optional
            Keyword arguments of the preliminary Poisson fit that computes
            the starting values if ``start_params`` is None. The starting
            values are then not the zeros described above, and the defaults
            of ``method`` and ``maxiter`` are "bfgs" and 35.
        use_transparams : bool
            This parameter enables internal transformation to impose
            non-negativity. True to enable. Default is False.
            use_transparams=True imposes the no underdispersion (alpha > 0)
            constraint. In case use_transparams=True and method="newton" or
            "ncg" transformation is ignored.

            .. versionchanged:: 0.16.0

               With use_transparams=True, the optimizer uses the Hessian
               with respect to log(alpha), consistent with the score. It
               used the Hessian with respect to alpha, so that optimizers
               that use the Hessian, such as method="minimize" with
               min_method="trust-exact", could stop away from the maximum.
        """)
    @Appender(DiscreteModel.fit.__doc__)
    def fit(
        self,
        start_params=None,
        method="bfgs",
        maxiter=35,
        full_output=1,
        disp=1,
        callback=None,
        use_transparams=False,
        cov_type="nonrobust",
        cov_kwds=None,
        use_t=None,
        optim_kwds_prelim=None,
        **kwargs,
    ):
        if use_transparams and method not in ["newton", "ncg"]:
            self._transparams = True
        else:
            if use_transparams:
                warnings.warn(
                    'Parameter "use_transparams" is ignored',
                    RuntimeWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
            self._transparams = False

        if start_params is None:
            res_poi = self._fit_poisson(optim_kwds_prelim)
            start_params = res_poi.params
            a = self._estimate_dispersion(
                res_poi._results.predict(), res_poi.resid, df_resid=res_poi.df_resid
            )
            # alpha must be positive if the optimizer works with log(alpha)
            a_min = 0.05 if self._transparams else -0.1
            start_params = np.append(start_params, max(a_min, a))

        skip_hessian = kwargs.get("skip_hessian", False)
        if self._transparams:
            # the optimizer works with log(alpha), the covariance is computed
            # with respect to alpha after the fit
            start_params = np.array(start_params, dtype=float)
            start_params[-1] = np.log(start_params[-1])
            kwargs["skip_hessian"] = True

        if callback is None:
            # work around perfect separation callback #3895
            def callback(*x):
                return x

        mlefit = super().fit(
            start_params=start_params,
            maxiter=maxiter,
            method=method,
            disp=disp,
            full_output=full_output,
            callback=callback,
            **kwargs,
        )
        if optim_kwds_prelim is not None:
            mlefit.mle_settings["optim_kwds_prelim"] = optim_kwds_prelim
        if use_transparams and method not in ["newton", "ncg"]:
            self._transparams = False
            self._log_alpha_to_alpha(mlefit, skip_hessian)

        gpfit = GeneralizedPoissonResults(self, mlefit._results)
        result = GeneralizedPoissonResultsWrapper(gpfit)

        if cov_kwds is None:
            cov_kwds = {}

        result._get_robustcov_results(
            cov_type=cov_type, use_self=True, use_t=use_t, **cov_kwds
        )
        return result

    @Appender(DiscreteModel.fit_regularized.__doc__)
    def fit_regularized(
        self,
        start_params=None,
        method="l1",
        maxiter="defined_by_method",
        full_output=1,
        disp=1,
        callback=None,
        alpha=0,
        trim_mode="auto",
        auto_trim_tol=0.01,
        size_trim_tol=1e-4,
        qc_tol=0.03,
        **kwargs,
    ):

        _validate_l1_method(method)
        alpha = _match_alpha(
            alpha, self.exog_names, f"{type(self).__name__}.fit_regularized"
        )

        if np.size(alpha) == 1 and alpha != 0:
            k_params = self.exog.shape[1] + self.k_extra
            alpha = alpha * np.ones(k_params)
            alpha[-1] = 0

        alpha_p = alpha[:-1] if (self.k_extra and np.size(alpha) > 1) else alpha
        self._transparams = False
        if start_params is None:
            mod_poi = self._poisson_model()
            with warnings.catch_warnings():
                # Preliminary fit used only to compute start_params; do not
                # force warnings to be shown here, so that the caller's warning
                # filters (e.g., filterwarnings("ignore")) are respected for
                # this internal fit. See GH#9179.
                warnings.simplefilter("ignore")
                start_params = mod_poi.fit_regularized(
                    start_params=start_params,
                    method=method,
                    maxiter=maxiter,
                    full_output=full_output,
                    disp=0,
                    alpha=alpha_p,
                    trim_mode=trim_mode,
                    auto_trim_tol=auto_trim_tol,
                    size_trim_tol=size_trim_tol,
                    qc_tol=qc_tol,
                    **kwargs,
                ).params
            start_params = np.append(start_params, 0.1)

        cntfit = super(CountModel, self).fit_regularized(
            start_params=start_params,
            method=method,
            maxiter=maxiter,
            full_output=full_output,
            disp=disp,
            callback=callback,
            alpha=alpha,
            trim_mode=trim_mode,
            auto_trim_tol=auto_trim_tol,
            size_trim_tol=size_trim_tol,
            qc_tol=qc_tol,
            **kwargs,
        )

        discretefit = L1GeneralizedPoissonResults(self, cntfit)
        return L1GeneralizedPoissonResultsWrapper(discretefit)

    def score_obs(self, params):
        if self._transparams:
            alpha = np.exp(params[-1])
        else:
            alpha = params[-1]

        params = params[:-1]
        p = self.parameterization
        exog = self.exog
        y = self.endog[:, None]
        mu = self.predict(params)[:, None]
        mu_p = np.power(mu, p)
        a1 = 1 + alpha * mu_p
        a2 = mu + alpha * mu_p * y
        a3 = alpha * p * mu ** (p - 1)
        a4 = a3 * y
        dmudb = mu * exog

        dalpha = mu_p * (y * ((y - 1) / a2 - 2 / a1) + a2 / a1**2)
        dparams = dmudb * (
            -a4 / a1 + a3 * a2 / (a1**2) + (1 + a4) * ((y - 1) / a2 - 1 / a1) + 1 / mu
        )

        return np.concatenate((dparams, np.atleast_2d(dalpha)), axis=1)

    def score(self, params):
        score = np.sum(self.score_obs(params), axis=0)
        if self._transparams:
            score[-1] = score[-1] * np.exp(params[-1])
            return score
        else:
            return score

    def score_factor(self, params, endog=None):
        """
        Score factors of the mean and of alpha for each observation

        Parameters
        ----------
        params : array_like
            The parameters of the model, with alpha last.
        endog : ndarray, optional
            Endogenous variable to use in place of the model's `endog`.
            If None, the model's `endog` is used.

        Returns
        -------
        dparams : ndarray
            The derivative of the log-likelihood of each observation with
            respect to the linear predictor of the mean.
        dalpha : ndarray
            The derivative of the log-likelihood of each observation with
            respect to alpha.
        """
        params = np.asarray(params)
        if self._transparams:
            alpha = np.exp(params[-1])
        else:
            alpha = params[-1]

        params = params[:-1]
        p = self.parameterization
        y = self.endog if endog is None else endog

        mu = self.predict(params)
        mu_p = np.power(mu, p)
        a1 = 1 + alpha * mu_p
        a2 = mu + alpha * mu_p * y
        a3 = alpha * p * mu ** (p - 1)
        a4 = a3 * y
        dmudb = mu

        dalpha = mu_p * (y * ((y - 1) / a2 - 2 / a1) + a2 / a1**2)
        dparams = dmudb * (
            -a4 / a1 + a3 * a2 / (a1**2) + (1 + a4) * ((y - 1) / a2 - 1 / a1) + 1 / mu
        )

        return dparams, dalpha

    def _score_p(self, params):
        """
        Generalized Poisson model derivative of the log-likelihood by p-parameter

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        dldp : float
            dldp is the first derivative of the log-likelihood function,
            evaluated at `p-parameter`.
        """
        if self._transparams:
            alpha = np.exp(params[-1])
        else:
            alpha = params[-1]
        params = params[:-1]
        p = self.parameterization
        y = self.endog[:, None]
        mu = self.predict(params)[:, None]
        mu_p = np.power(mu, p)
        a1 = 1 + alpha * mu_p
        a2 = mu + alpha * mu_p * y

        dp = np.sum(
            np.log(mu) * ((a2 - mu) * ((y - 1) / a2 - 2 / a1) + (a1 - 1) * a2 / a1**2)
        )
        return dp

    @_log_alpha_hessian
    def hessian(self, params):
        """
        Generalized Poisson model Hessian matrix of the log-likelihood.

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        hess : ndarray, (k_vars, k_vars)
            The Hessian, second derivative of the log-likelihood function,
            evaluated at `params`
        """
        if self._transparams:
            alpha = np.exp(params[-1])
        else:
            alpha = params[-1]

        params = params[:-1]
        p = self.parameterization
        exog = self.exog
        y = self.endog[:, None]
        mu = self.predict(params)[:, None]
        mu_p = np.power(mu, p)
        a1 = 1 + alpha * mu_p
        a2 = mu + alpha * mu_p * y
        a3 = alpha * p * mu ** (p - 1)
        a4 = a3 * y
        a5 = p * mu ** (p - 1)
        dmudb = mu * exog

        # for dl/dparams dparams
        dim = exog.shape[1]
        hess_arr = np.empty((dim + 1, dim + 1))

        for i in range(dim):
            for j in range(i + 1):
                hess_val = np.sum(
                    mu
                    * exog[:, i, None]
                    * exog[:, j, None]
                    * (
                        mu
                        * (
                            a3 * a4 / a1**2
                            - 2 * a3**2 * a2 / a1**3
                            + 2 * a3 * (a4 + 1) / a1**2
                            - a4 * p / (mu * a1)
                            + a3 * p * a2 / (mu * a1**2)
                            + (y - 1) * a4 * (p - 1) / (a2 * mu)
                            - (y - 1) * (1 + a4) ** 2 / a2**2
                            - a4 * (p - 1) / (a1 * mu)
                        )
                        + ((y - 1) * (1 + a4) / a2 - (1 + a4) / a1)
                    ),
                    axis=0,
                )
                hess_arr[i, j] = np.squeeze(hess_val)
        tri_idx = np.triu_indices(dim, k=1)
        hess_arr[tri_idx] = hess_arr.T[tri_idx]

        # for dl/dparams dalpha
        dldpda = np.sum(
            (
                2 * a4 * mu_p / a1**2
                - 2 * a3 * mu_p * a2 / a1**3
                - mu_p * y * (y - 1) * (1 + a4) / a2**2
                + mu_p * (1 + a4) / a1**2
                + a5 * y * (y - 1) / a2
                - 2 * a5 * y / a1
                + a5 * a2 / a1**2
            )
            * dmudb,
            axis=0,
        )

        hess_arr[-1, :-1] = dldpda
        hess_arr[:-1, -1] = dldpda

        # for dl/dalpha dalpha
        dldada = mu_p**2 * (3 * y / a1**2 - (y / a2) ** 2.0 * (y - 1) - 2 * a2 / a1**3)

        hess_arr[-1, -1] = dldada.sum()

        return hess_arr

    def hessian_factor(self, params):
        """
        Generalized Poisson model Hessian matrix of the log-likelihood.

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        hfbb : ndarray, 1-D
            The second derivative of the log-likelihood of each observation
            with respect to the linear predictor of the mean.
        hfba : ndarray, 1-D
            The cross derivative with respect to the linear predictor and
            alpha.
        hfaa : ndarray, 1-D
            The second derivative with respect to alpha.
        """
        params = np.asarray(params)
        if self._transparams:
            alpha = np.exp(params[-1])
        else:
            alpha = params[-1]

        params = params[:-1]
        p = self.parameterization
        y = self.endog
        mu = self.predict(params)
        mu_p = np.power(mu, p)
        a1 = 1 + alpha * mu_p
        a2 = mu + alpha * mu_p * y
        a3 = alpha * p * mu ** (p - 1)
        a4 = a3 * y
        a5 = p * mu ** (p - 1)
        dmudb = mu

        dbb = mu * (
            mu
            * (
                a3 * a4 / a1**2
                - 2 * a3**2 * a2 / a1**3
                + 2 * a3 * (a4 + 1) / a1**2
                - a4 * p / (mu * a1)
                + a3 * p * a2 / (mu * a1**2)
                + a4 / (mu * a1)
                - a3 * a2 / (mu * a1**2)
                + (y - 1) * a4 * (p - 1) / (a2 * mu)
                - (y - 1) * (1 + a4) ** 2 / a2**2
                - a4 * (p - 1) / (a1 * mu)
                - 1 / mu**2
            )
            + (
                -a4 / a1
                + a3 * a2 / a1**2
                + (y - 1) * (1 + a4) / a2
                - (1 + a4) / a1
                + 1 / mu
            )
        )

        # for dl/dlinpred dalpha
        dba = (
            2 * a4 * mu_p / a1**2
            - 2 * a3 * mu_p * a2 / a1**3
            - mu_p * y * (y - 1) * (1 + a4) / a2**2
            + mu_p * (1 + a4) / a1**2
            + a5 * y * (y - 1) / a2
            - 2 * a5 * y / a1
            + a5 * a2 / a1**2
        ) * dmudb

        # for dl/dalpha dalpha
        daa = mu_p**2 * (3 * y / a1**2 - (y / a2) ** 2.0 * (y - 1) - 2 * a2 / a1**3)

        return dbb, dba, daa

    @Appender(Poisson.predict.__doc__)
    def predict(
        self, params, exog=None, exposure=None, offset=None, which="mean", y_values=None
    ):

        exog, offset, exposure = self._get_predict_arrays(
            exog=exog, offset=offset, exposure=exposure
        )

        fitted = np.dot(exog, params[: exog.shape[1]])
        linpred = fitted + exposure + offset

        if which == "mean":
            return np.exp(linpred)
        elif which == "linear":
            return linpred
        elif which == "var":
            mean = np.exp(linpred)
            alpha = params[-1]
            pm1 = self.parameterization  # `p - 1` in GPP
            var_ = mean * (1 + alpha * mean**pm1) ** 2
            return var_
        elif which == "prob":
            if y_values is None:
                y_values = np.atleast_2d(np.arange(0, np.max(self.endog) + 1))
            mu = np.exp(linpred)[:, None]
            return genpoisson_p.pmf(y_values, mu, params[-1], self.parameterization + 1)
        else:
            raise ValueError("keyword 'which' not recognized")

    def _deriv_score_obs_dendog(self, params):
        """
        Derivative of score_obs w.r.t. endog

        Parameters
        ----------
        params : array_like
            parameter at which score is evaluated

        Returns
        -------
        derivative : ndarray
            The derivative of the score_obs with respect to endog.
        """
        # code duplication with NegativeBinomialP
        from statsmodels.tools.numdiff import _approx_fprime_cs_scalar

        def f(y):
            y = y[:, 0]
            sf = self.score_factor(params, endog=y)
            return np.column_stack(sf)

        dsf = _approx_fprime_cs_scalar(self.endog[:, None], f)
        # deriv is 2d vector
        d1 = dsf[:, :1] * self.exog
        d2 = dsf[:, 1:2]

        return np.column_stack((d1, d2))

    def _var(self, mu, params=None):
        """
        Variance implied by the distribution

        internal use, will be refactored or removed
        """
        alpha = params[-1]
        pm1 = self.parameterization  # `p-1` in GPP
        var_ = mu * (1 + alpha * mu**pm1) ** 2
        return var_

    def _prob_nonzero(self, mu, params):
        """
        Probability that count is not zero

        internal use in Censored model, will be refactored or removed
        """
        alpha = params[-1]
        pm1 = self.parameterization  # p-1 in GPP
        prob_zero = np.exp(-mu / (1 + alpha * mu**pm1))
        prob_nz = 1 - prob_zero
        return prob_nz

    @Appender(Poisson.get_distribution.__doc__)
    def get_distribution(self, params, exog=None, exposure=None, offset=None):
        """Get frozen instance of distribution based on predicted parameters"""
        mu = self.predict(params, exog=exog, exposure=exposure, offset=offset)
        p = self.parameterization + 1
        # distr = genpoisson_p(mu[:, None], params[-1], p)
        distr = genpoisson_p(mu, params[-1], p)
        return distr


def _norm_logcdf(z):
    """Compute log(Phi(z)) without underflow.

    ``log(norm.cdf(z))`` underflows to ``log(0)`` for ``z`` below about
    -38 and loses precision well before that; ``log_ndtr`` is exact for
    arbitrarily large ``|z|`` and supports complex inputs, so complex-step
    differentiation keeps working.
    """
    return special.log_ndtr(z)


def _norm_mills(z):
    """Compute the inverse Mills ratio phi(z) / Phi(z) without underflow.

    Evaluated in log space so that the ratio stays finite and accurate
    where ``norm.cdf(z)`` underflows to zero (``z`` below about -38); the
    ratio behaves like ``-z`` there.
    """
    return np.exp(stats.norm._logpdf(z) - special.log_ndtr(z))


def _log_1pexp(w):
    """Compute log(1 + exp(w)) without overflow.

    The real-valued case uses logaddexp, the complex-valued case
    (complex-step differentiation) uses a piecewise log1p form; both
    are stable for arbitrarily large ``|Re(w)|``.
    """
    w = np.asarray(w)
    if not np.iscomplexobj(w):
        return np.logaddexp(0.0, w)
    out = np.empty(w.shape, dtype=np.complex128)
    pos = w.real > 0
    out[pos] = w[pos] + np.log1p(np.exp(-w[pos]))
    out[~pos] = np.log1p(np.exp(w[~pos]))
    return out


class Logit(BinaryModel):
    __doc__ = f"""
    Logit Model

    {base._model_params_doc}
    offset : array_like, optional
        Offset is added to the linear prediction with coefficient equal to 1.

        .. deprecated:: 0.16.0

           A Series or DataFrame is paired
           with endog by position, with a
           ``LabelMatchingWarning`` where matching by label would change the
           result. After statsmodels 0.18 is released, it is matched by label,
           as now with the option ``future.match_labels``, see
           :ref:`labelled_inputs`.
    {base._missing_param_doc + _check_rank_doc}

    Attributes
    ----------
    endog : ndarray
        A reference to the endogenous response variable
    exog : ndarray
        A reference to the exogenous design.
    """

    _continuous_ok = True

    @cache_readonly
    def link(self):
        from statsmodels.genmod.families import links

        link = links.Logit()
        return link

    def cdf(self, X):
        """
        The logistic cumulative distribution function

        Parameters
        ----------
        X : array_like
            `X` is the linear predictor of the logit model.  See notes.

        Returns
        -------
        ndarray
            1 / (1 + exp(-X))

        Notes
        -----
        In the logit model,

        .. math:: \\Lambda\\left(x^{\\prime}\\beta\\right)=
                  \\text{Prob}\\left(Y=1|x\\right)=
                  \\frac{e^{x^{\\prime}\\beta}}{1+e^{x^{\\prime}\\beta}}
        """
        X = array_like(X, "X", dtype=np.floating, mindim=0)
        return 1 / (1 + np.exp(-X))

    def pdf(self, X):
        """
        The logistic probability density function

        Parameters
        ----------
        X : array_like
            `X` is the linear predictor of the logit model.  See notes.

        Returns
        -------
        pdf : ndarray
            The value of the Logit probability mass function, PMF, for each
            point of X. ``np.exp(-x)/(1+np.exp(-X))**2``

        Notes
        -----
        In the logit model,

        .. math:: \\lambda\\left(x^{\\prime}\\beta\\right)=\\frac{e^{-x^{\\prime}\\beta}}{\\left(1+e^{-x^{\\prime}\\beta}\\right)^{2}}
        """
        X = array_like(X, "X", dtype=np.floating, mindim=0)
        return np.exp(-X) / (1 + np.exp(-X)) ** 2

    @cache_readonly
    def family(self):
        from statsmodels.genmod import families

        return families.Binomial()

    def loglike(self, params):
        """
        Log-likelihood of logit model.

        Parameters
        ----------
        params : array_like
            The parameters of the logit model.

        Returns
        -------
        loglike : float
            The log-likelihood function of the model evaluated at `params`.
            See notes.

        Notes
        -----
        .. math::

           \\ln L=\\sum_{i}\\ln\\Lambda
           \\left(q_{i}x_{i}^{\\prime}\\beta\\right)

        Where :math:`q=2y-1`. This simplification comes from the fact that the
        logistic distribution is symmetric.
        """
        q = 2 * self.endog - 1
        linpred = self.predict(params, which="linear")
        # log Λ(z) = -log(1 + exp(-z)), evaluated stably so that large
        # |z| does not overflow (gh-3923); complex inputs (used by
        # complex-step differentiation) are preserved
        z = -q * linpred
        return np.sum(-_log_1pexp(z))

    def loglikeobs(self, params):
        """
        Log-likelihood of logit model for each observation.

        Parameters
        ----------
        params : array_like
            The parameters of the logit model.

        Returns
        -------
        loglike : ndarray
            The log likelihood for each observation of the model evaluated
            at `params`. See Notes

        Notes
        -----
        .. math::

           \\ln L=\\sum_{i}\\ln\\Lambda
           \\left(q_{i}x_{i}^{\\prime}\\beta\\right)

        for observations :math:`i=1,...,n`

        where :math:`q=2y-1`. This simplification comes from the fact that the
        logistic distribution is symmetric.
        """
        q = 2 * self.endog - 1
        linpred = self.predict(params, which="linear")
        # see the note in loglike above
        z = -q * linpred
        return -_log_1pexp(z)

    def score(self, params):
        """
        Logit model score (gradient) vector of the log-likelihood.

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        score : ndarray, 1-D
            The score vector of the model, i.e., the first derivative of the
            log-likelihood function, evaluated at `params`

        Notes
        -----
        .. math:: \\frac{\\partial\\ln L}{\\partial\\beta}=\\sum_{i=1}^{n}\\left(y_{i}-\\Lambda_{i}\\right)x_{i}
        """

        y = self.endog
        X = self.exog
        fitted = self.predict(params)
        return np.dot(y - fitted, X)

    def score_obs(self, params):
        """
        Logit model Jacobian of the log-likelihood for each observation

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        jac : ndarray
            The derivative of the log-likelihood for each observation evaluated
            at `params`.

        Notes
        -----
        .. math:: \\frac{\\partial\\ln L_{i}}{\\partial\\beta}=\\left(y_{i}-\\Lambda_{i}\\right)x_{i}

        for observations :math:`i=1,...,n`
        """

        y = self.endog
        X = self.exog
        fitted = self.predict(params)
        return (y - fitted)[:, None] * X

    def score_factor(self, params):
        """
        Logit model derivative of the log-likelihood with respect to linpred.

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        score_factor : ndarray
            The derivative of the log-likelihood for each observation evaluated
            at `params`.

        Notes
        -----
        .. math:: \\frac{\\partial\\ln L_{i}}{\\partial\\beta}=\\left(y_{i}-\\lambda_{i}\\right)

        for observations :math:`i=1,...,n`

        where the loglinear model is assumed

        .. math:: \\ln\\lambda_{i}=x_{i}\\beta
        """
        y = self.endog
        fitted = self.predict(params)
        return y - fitted

    def hessian(self, params):
        """
        Logit model Hessian matrix of the log-likelihood.

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        hess : ndarray, (k_vars, k_vars)
            The Hessian, second derivative of the log-likelihood function,
            evaluated at `params`

        Notes
        -----
        .. math:: \\frac{\\partial^{2}\\ln L}{\\partial\\beta\\partial\\beta^{\\prime}}=-\\sum_{i}\\Lambda_{i}\\left(1-\\Lambda_{i}\\right)x_{i}x_{i}^{\\prime}
        """
        X = self.exog
        L = self.predict(params)
        return -np.dot(L * (1 - L) * X.T, X)

    def hessian_factor(self, params):
        """
        Logit model Hessian factor

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        hess : ndarray, (nobs,)
            The Hessian factor, second derivative of log-likelihood function
            with respect to the linear predictor evaluated at `params`
        """
        L = self.predict(params)
        return -L * (1 - L)

    @Appender(DiscreteModel.fit.__doc__)
    def fit(
        self,
        start_params=None,
        method="newton",
        maxiter=35,
        full_output=1,
        disp=1,
        callback=None,
        **kwargs,
    ):
        bnryfit = super().fit(
            start_params=start_params,
            method=method,
            maxiter=maxiter,
            full_output=full_output,
            disp=disp,
            callback=callback,
            **kwargs,
        )

        discretefit = LogitResults(self, bnryfit)
        return BinaryResultsWrapper(discretefit)

    def _deriv_score_obs_dendog(self, params):
        """
        Derivative of score_obs w.r.t. endog

        Parameters
        ----------
        params : array_like
            parameter at which score is evaluated

        Returns
        -------
        derivative : ndarray
            The derivative of the score_obs with respect to endog. This
            can is given by `score_factor0[:, None] * exog` where
            `score_factor0` is the score_factor without the residual.
        """
        return self.exog


class Probit(BinaryModel):
    __doc__ = f"""
    Probit Model

    {base._model_params_doc}
    offset : array_like, optional
        Offset is added to the linear prediction with coefficient equal to 1.

        .. deprecated:: 0.16.0

           A Series or DataFrame is paired
           with endog by position, with a
           ``LabelMatchingWarning`` where matching by label would change the
           result. After statsmodels 0.18 is released, it is matched by label,
           as now with the option ``future.match_labels``, see
           :ref:`labelled_inputs`.
    {base._missing_param_doc + _check_rank_doc}

    Attributes
    ----------
    endog : ndarray
        A reference to the endogenous response variable
    exog : ndarray
        A reference to the exogenous design.
    """

    @cache_readonly
    def link(self):
        from statsmodels.genmod.families import links

        link = links.Probit()
        return link

    def cdf(self, X):
        """
        Probit (Normal) cumulative distribution function

        Parameters
        ----------
        X : array_like
            The linear predictor of the model (XB).

        Returns
        -------
        cdf : ndarray
            The cdf evaluated at `X`.

        Notes
        -----
        This function is just an alias for scipy.stats.norm.cdf
        """
        return stats.norm._cdf(_to_float(X))

    def pdf(self, X):
        """
        Probit (Normal) probability density function

        Parameters
        ----------
        X : array_like
            The linear predictor of the model (XB).

        Returns
        -------
        pdf : ndarray
            The value of the normal density function for each point of X.

        Notes
        -----
        This function is just an alias for scipy.stats.norm.pdf
        """
        X = array_like(X, "X", dtype=np.floating, mindim=0)
        return stats.norm._pdf(X)

    def loglike(self, params):
        """
        Log-likelihood of probit model (i.e., the normal distribution).

        Parameters
        ----------
        params : array_like
            The parameters of the model.

        Returns
        -------
        loglike : float
            The log-likelihood function of the model evaluated at `params`.
            See notes.

        Notes
        -----
        .. math:: \\ln L=\\sum_{i}\\ln\\Phi\\left(q_{i}x_{i}^{\\prime}\\beta\\right)

        Where :math:`q=2y-1`. This simplification comes from the fact that the
        normal distribution is symmetric.
        """

        q = 2 * self.endog - 1
        linpred = self.predict(params, which="linear")
        # log Phi(z) evaluated in log space so that large |z| neither
        # underflows to log(0) nor gets clipped to a constant
        return np.sum(_norm_logcdf(q * linpred))

    def loglikeobs(self, params):
        """
        Log-likelihood of probit model for each observation

        Parameters
        ----------
        params : array_like
            The parameters of the model.

        Returns
        -------
        loglike : ndarray
            The log likelihood for each observation of the model evaluated
            at `params`. See Notes

        Notes
        -----
        .. math:: \\ln L_{i}=\\ln\\Phi\\left(q_{i}x_{i}^{\\prime}\\beta\\right)

        for observations :math:`i=1,...,n`

        where :math:`q=2y-1`. This simplification comes from the fact that the
        normal distribution is symmetric.
        """

        q = 2 * self.endog - 1
        linpred = self.predict(params, which="linear")
        return _norm_logcdf(q * linpred)

    def score(self, params):
        """
        Probit model score (gradient) vector

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        score : ndarray, 1-D
            The score vector of the model, i.e., the first derivative of the
            log-likelihood function, evaluated at `params`

        Notes
        -----
        .. math:: \\frac{\\partial\\ln L}{\\partial\\beta}=\\sum_{i=1}^{n}\\left[\\frac{q_{i}\\phi\\left(q_{i}x_{i}^{\\prime}\\beta\\right)}{\\Phi\\left(q_{i}x_{i}^{\\prime}\\beta\\right)}\\right]x_{i}

        Where :math:`q=2y-1`. This simplification comes from the fact that the
        normal distribution is symmetric.
        """
        y = self.endog
        X = self.exog
        XB = self.predict(params, which="linear")
        q = 2 * y - 1
        L = q * _norm_mills(q * XB)
        return np.dot(L, X)

    def score_obs(self, params):
        """
        Probit model Jacobian for each observation

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        jac : ndarray
            The derivative of the log-likelihood for each observation evaluated
            at `params`.

        Notes
        -----
        .. math:: \\frac{\\partial\\ln L_{i}}{\\partial\\beta}=\\left[\\frac{q_{i}\\phi\\left(q_{i}x_{i}^{\\prime}\\beta\\right)}{\\Phi\\left(q_{i}x_{i}^{\\prime}\\beta\\right)}\\right]x_{i}

        for observations :math:`i=1,...,n`

        Where :math:`q=2y-1`. This simplification comes from the fact that the
        normal distribution is symmetric.
        """
        y = self.endog
        X = self.exog
        XB = self.predict(params, which="linear")
        q = 2 * y - 1
        L = q * _norm_mills(q * XB)
        return L[:, None] * X

    def score_factor(self, params):
        """
        Probit model Jacobian for each observation

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        score_factor : ndarray, (nobs,)
            The derivative of the log-likelihood function for each observation
            with respect to linear predictor evaluated at `params`

        Notes
        -----
        .. math:: \\frac{\\partial\\ln L_{i}}{\\partial\\beta}=\\left[\\frac{q_{i}\\phi\\left(q_{i}x_{i}^{\\prime}\\beta\\right)}{\\Phi\\left(q_{i}x_{i}^{\\prime}\\beta\\right)}\\right]x_{i}

        for observations :math:`i=1,...,n`

        Where :math:`q=2y-1`. This simplification comes from the fact that the
        normal distribution is symmetric.
        """
        y = self.endog
        XB = self.predict(params, which="linear")
        q = 2 * y - 1
        L = q * _norm_mills(q * XB)
        return L

    def hessian(self, params):
        """
        Probit model Hessian matrix of the log-likelihood.

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        hess : ndarray, (k_vars, k_vars)
            The Hessian, second derivative of the log-likelihood function,
            evaluated at `params`

        Notes
        -----
        .. math:: \\frac{\\partial^{2}\\ln L}{\\partial\\beta\\partial\\beta^{\\prime}}=-\\lambda_{i}\\left(\\lambda_{i}+x_{i}^{\\prime}\\beta\\right)x_{i}x_{i}^{\\prime}

        where

        .. math:: \\lambda_{i}=\\frac{q_{i}\\phi\\left(q_{i}x_{i}^{\\prime}\\beta\\right)}{\\Phi\\left(q_{i}x_{i}^{\\prime}\\beta\\right)}

        and :math:`q=2y-1`
        """
        X = self.exog
        XB = self.predict(params, which="linear")
        q = 2 * self.endog - 1
        L = q * _norm_mills(q * XB)
        return np.dot(-L * (L + XB) * X.T, X)

    def hessian_factor(self, params):
        """
        Probit model Hessian factor of the log-likelihood.

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        hess : ndarray, (nobs,)
            The Hessian factor, second derivative of log-likelihood function
            with respect to linear predictor evaluated at `params`

        Notes
        -----
        .. math:: \\frac{\\partial^{2}\\ln L}{\\partial\\beta\\partial\\beta^{\\prime}}=-\\lambda_{i}\\left(\\lambda_{i}+x_{i}^{\\prime}\\beta\\right)x_{i}x_{i}^{\\prime}

        where

        .. math:: \\lambda_{i}=\\frac{q_{i}\\phi\\left(q_{i}x_{i}^{\\prime}\\beta\\right)}{\\Phi\\left(q_{i}x_{i}^{\\prime}\\beta\\right)}

        and :math:`q=2y-1`
        """
        XB = self.predict(params, which="linear")
        q = 2 * self.endog - 1
        L = q * _norm_mills(q * XB)
        return -L * (L + XB)

    @Appender(DiscreteModel.fit.__doc__)
    def fit(
        self,
        start_params=None,
        method="newton",
        maxiter=35,
        full_output=1,
        disp=1,
        callback=None,
        **kwargs,
    ):
        bnryfit = super().fit(
            start_params=start_params,
            method=method,
            maxiter=maxiter,
            full_output=full_output,
            disp=disp,
            callback=callback,
            **kwargs,
        )
        discretefit = ProbitResults(self, bnryfit)
        return BinaryResultsWrapper(discretefit)

    def _deriv_score_obs_dendog(self, params):
        """
        Derivative of score_obs w.r.t. endog

        Parameters
        ----------
        params : array_like
            parameter at which score is evaluated

        Returns
        -------
        derivative : ndarray
            The derivative of the score_obs with respect to endog. This
            can is given by `score_factor0[:, None] * exog` where
            `score_factor0` is the score_factor without the residual.
        """

        linpred = self.predict(params, which="linear")

        # phi / (Phi * (1 - Phi)) in log space, using 1 - Phi(z) = Phi(-z)
        deriv = np.exp(
            stats.norm._logpdf(linpred)
            - special.log_ndtr(linpred)
            - special.log_ndtr(-linpred)
        )
        return deriv[:, None] * self.exog


class MNLogit(MultinomialModel):
    __doc__ = f"""
    Multinomial Logit Model

    Parameters
    ----------
    endog : array_like
        `endog` is an 1-d vector of the endogenous response.  `endog` can
        contain strings, ints, or floats or may be a pandas Categorical Series.
        Note that if it contains strings, every distinct string will be a
        category.  No stripping of whitespace is done. It can also be a
        nobs x J array or DataFrame of indicator columns, one for each
        category, and the first column is the reference category.
    exog : array_like
        A nobs x k array where `nobs` is the number of observations and `k`
        is the number of regressors. An intercept is not included by default
        and should be added by the user. See `statsmodels.tools.add_constant`.
    {base._missing_param_doc + _check_rank_doc}

    Attributes
    ----------
    endog : ndarray
        A reference to the endogenous response variable
    exog : ndarray
        A reference to the exogenous design.
    J : int
        The number of categories of the endogenous variable, including the
        reference category.
    K : int
        The number of columns of the exogenous design, which is the number
        of parameters in each of the J - 1 equations.  Includes the constant
        if the design has one.
    names : dict of int to str
        A dictionary mapping the column number in `wendog` to the string
        label of the corresponding category in `endog`. The first entry
        (column 0) is the reference (base) category. The labels are always
        strings, even when `endog` is numeric.

        .. versionadded:: 0.16.0
    wendog : ndarray
        An n x j array where j is the number of unique categories in `endog`.
        Each column of j is a dummy variable indicating the category of
        each observation. See `names` for a dictionary mapping each column to
        its category.

    Notes
    -----
    See developer notes for further information on `MNLogit` internals.

    If the model is created using ``from_formula``, the response can be a
    single categorical variable, for example, a str, bool or ``C(y)``. It is
    treated like the corresponding `endog`, so that the categories label the
    equations. A response with more than one variable raises a ``ValueError``.

    .. versionchanged:: 0.16.0

       A missing value of the response (NaN, None or ``pd.NA``) is a
       missing value for ``missing``, so that "drop" drops the observation
       and "raise" raises a ``MissingDataError``. It was coded as an
       observation in none of the categories, which changed the estimates.
       With the default "none", the log-likelihood is now nan.

    .. deprecated:: 0.16.0

       MNLogit has no offset, and an ``offset`` keyword argument is ignored.
       Passing it warns, and it will raise a ``ValueError`` after
       statsmodels 0.18 is released.
    """

    # The formula engine dummy-codes a categorical response into one column
    # per category. This is converted back to the labels in
    # MultinomialModel._handle_data, which also rejects other multi-column
    # responses, so the generic check of Model.from_formula is skipped.
    _formula_max_endog = None

    def __init__(self, endog, exog, check_rank=True, **kwargs):
        if kwargs.get("offset") is not None:
            warnings.warn(
                "MNLogit does not use an offset and the offset is ignored. "
                "Passing an offset is deprecated and will raise a ValueError "
                "after statsmodels 0.18 is released.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        super().__init__(endog, exog, check_rank=check_rank, **kwargs)

        # Override cov_names since multivariate model
        yname = self.endog_names
        # the endog categories in the column order of wendog, kept before
        # they are converted to strings below
        categories = Index([self._ynames_map[key] for key in range(int(self.J))])
        if (
            categories.dtype.kind == "f"
            and np.all(categories % 1 == 0)
            and np.all(np.abs(categories) < 2**53)
        ):
            # integer valued, e.g., from a formula. Larger values cannot be
            # represented exactly as int64 and stay floats.
            categories = categories.astype(int)
        self._endog_categories = categories
        self.data.category_names = categories
        ynames = self._ynames_map
        ynames = MultinomialResults._maybe_convert_ynames_int(ynames)
        # use range below to ensure sortedness
        ynames = [ynames[key] for key in range(int(self.J))]
        # Documented ``names`` attribute: maps the column number in ``wendog``
        # to the corresponding endogenous variable name (see GH#8995).
        self.names = dict(enumerate(ynames))
        idx = MultiIndex.from_product(
            (ynames[1:], self.data.xnames), names=(yname, None)
        )
        self.data.cov_names = idx

    def pdf(self, eXB):
        """
        NotImplemented
        """
        raise NotImplementedError

    def cdf(self, X):
        """
        Multinomial logit cumulative distribution function.

        Parameters
        ----------
        X : array_like
            The linear predictor of the model XB.

        Returns
        -------
        cdf : ndarray
            The cdf evaluated at `X`.

        Notes
        -----
        In the multinomial logit model.
        .. math:: \\frac{\\exp\\left(\\beta_{j}^{\\prime}x_{i}\\right)}{\\sum_{k=0}^{J}\\exp\\left(\\beta_{k}^{\\prime}x_{i}\\right)}
        """
        eXB = np.column_stack((np.ones(len(X)), np.exp(X)))
        return eXB / eXB.sum(1)[:, None]

    def loglike(self, params):
        """
        Log-likelihood of the multinomial logit model.

        Parameters
        ----------
        params : array_like
            The parameters of the multinomial logit model.

        Returns
        -------
        loglike : float
            The log-likelihood function of the model evaluated at `params`.
            See notes.

        Notes
        -----
        .. math::

           \\ln L=\\sum_{i=1}^{n}\\sum_{j=0}^{J}d_{ij}\\ln
           \\left(\\frac{\\exp\\left(\\beta_{j}^{\\prime}x_{i}\\right)}
           {\\sum_{k=0}^{J}
           \\exp\\left(\\beta_{k}^{\\prime}x_{i}\\right)}\\right)

        where :math:`d_{ij}=1` if individual `i` chose alternative `j` and 0
        if not.
        """
        params = params.reshape(self.K, -1, order="F")
        d = self.wendog
        logprob = np.log(self.cdf(np.dot(self.exog, params)))
        return np.sum(d * logprob)

    def loglikeobs(self, params):
        """
        Log-likelihood of the multinomial logit model for each observation.

        Parameters
        ----------
        params : array_like
            The parameters of the multinomial logit model.

        Returns
        -------
        loglike : ndarray, (nobs, J)
            The log likelihood of each observation and category of the model
            evaluated at `params`. The element in row i and column j is
            :math:`d_{ij}\\ln p_{ij}`, and the sum of a row is the log
            likelihood of the observation. See Notes

        Notes
        -----
        .. math::

           \\ln L_{i}=\\sum_{j=0}^{J}d_{ij}\\ln
           \\left(\\frac{\\exp\\left(\\beta_{j}^{\\prime}x_{i}\\right)}
           {\\sum_{k=0}^{J}
           \\exp\\left(\\beta_{k}^{\\prime}x_{i}\\right)}\\right)

        for observations :math:`i=1,...,n`

        where :math:`d_{ij}=1` if individual `i` chose alternative `j` and 0
        if not.
        """
        params = params.reshape(self.K, -1, order="F")
        d = self.wendog
        logprob = np.log(self.cdf(np.dot(self.exog, params)))
        return d * logprob

    def _params_2d(self, params):
        """
        The params of a derivative as a 1-dim or 2-dim array
        """
        if np.shape(params) == (self.K, self.J - 1, 1):
            warnings.warn(
                "params with shape (K, J - 1, 1) is deprecated and will raise a "
                "ValueError in statsmodels 0.18. The last dimension is dropped. "
                "Pass params with shape (K, J - 1).",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            params = np.asarray(params)[:, :, 0]
        return array_like(params, "params", dtype=None, maxdim=2)

    def score(self, params):
        """
        Score matrix for multinomial logit model log-likelihood.

        Parameters
        ----------
        params : array_like
            The parameters of the multinomial logit model.

            .. deprecated:: 0.16.0

               An array with shape (K, J - 1, 1) is deprecated and will raise
               in 0.18.

        Returns
        -------
        score : ndarray, (K * (J-1),)
            The 2-d score vector, i.e., the first derivative of the
            log-likelihood function, of the multinomial logit model evaluated at
            `params`.

        Notes
        -----
        .. math:: \\frac{\\partial\\ln L}{\\partial\\beta_{j}}=\\sum_{i}\\left(d_{ij}-\\frac{\\exp\\left(\\beta_{j}^{\\prime}x_{i}\\right)}{\\sum_{k=0}^{J}\\exp\\left(\\beta_{k}^{\\prime}x_{i}\\right)}\\right)x_{i}

        for :math:`j=1,...,J`

        In the multinomial model the score matrix is K x J-1 but is returned
        as a flattened array to work with the solvers.
        """
        params = self._params_2d(params)
        params = params.reshape(self.K, -1, order="F")
        firstterm = self.wendog[:, 1:] - self.cdf(np.dot(self.exog, params))[:, 1:]
        # NOTE: might need to switch terms if params is reshaped
        return np.dot(firstterm.T, self.exog).flatten()

    def loglike_and_score(self, params):
        """
        Returns log likelihood and score, efficiently reusing calculations.

        Note that both of these returned quantities will need to be negated
        before being minimized by the maximum likelihood fitting machinery.
        """
        params = params.reshape(self.K, -1, order="F")
        cdf_dot_exog_params = self.cdf(np.dot(self.exog, params))
        loglike_value = np.sum(self.wendog * np.log(cdf_dot_exog_params))
        firstterm = self.wendog[:, 1:] - cdf_dot_exog_params[:, 1:]
        score_array = np.dot(firstterm.T, self.exog).flatten()
        return loglike_value, score_array

    def score_obs(self, params):
        """
        Jacobian matrix for multinomial logit model log-likelihood.

        Parameters
        ----------
        params : array_like
            The parameters of the multinomial logit model.

            .. deprecated:: 0.16.0

               An array with shape (K, J - 1, 1) is deprecated and will raise
               in 0.18.

        Returns
        -------
        jac : ndarray
            The derivative of the log-likelihood for each observation evaluated
            at `params` .

        Notes
        -----
        .. math:: \\frac{\\partial\\ln L_{i}}{\\partial\\beta_{j}}=\\left(d_{ij}-\\frac{\\exp\\left(\\beta_{j}^{\\prime}x_{i}\\right)}{\\sum_{k=0}^{J}\\exp\\left(\\beta_{k}^{\\prime}x_{i}\\right)}\\right)x_{i}

        for :math:`j=1,...,J`, for observations :math:`i=1,...,n`

        In the multinomial model the score vector is K x (J-1) but is returned
        as a flattened array. The Jacobian has the observations in rows and
        the flattened array of derivatives in columns.
        """
        params = self._params_2d(params)
        params = params.reshape(self.K, -1, order="F")
        firstterm = self.wendog[:, 1:] - self.cdf(np.dot(self.exog, params))[:, 1:]
        # NOTE: might need to switch terms if params is reshaped
        return (firstterm[:, :, None] * self.exog[:, None, :]).reshape(
            self.exog.shape[0], -1
        )

    def hessian(self, params):
        """
        Multinomial logit Hessian matrix of the log-likelihood.

        Parameters
        ----------
        params : array_like
            The parameters of the model

            .. deprecated:: 0.16.0

               An array with shape (K, J - 1, 1) is deprecated and will raise
               in 0.18.

        Returns
        -------
        hess : ndarray, (K*(J-1), K*(J-1))
            The Hessian, second derivative of log-likelihood function with
            respect to the flattened parameters, evaluated at `params`

        Notes
        -----
        .. math:: \\frac{\\partial^{2}\\ln L}{\\partial\\beta_{j}\\partial\\beta_{l}}=-\\sum_{i=1}^{n}\\frac{\\exp\\left(\\beta_{j}^{\\prime}x_{i}\\right)}{\\sum_{k=0}^{J}\\exp\\left(\\beta_{k}^{\\prime}x_{i}\\right)}\\left[\\boldsymbol{1}\\left(j=l\\right)-\\frac{\\exp\\left(\\beta_{l}^{\\prime}x_{i}\\right)}{\\sum_{k=0}^{J}\\exp\\left(\\beta_{k}^{\\prime}x_{i}\\right)}\\right]x_{i}x_{l}^{\\prime}

        where
        :math:`\\boldsymbol{1}\\left(j=l\\right)` equals 1 if `j` = `l` and 0
        otherwise.

        The actual Hessian matrix has (J-1)**2 * K x K elements. Our Hessian
        is reshaped to be square (K*(J-1), K*(J-1)) so that the solvers can
        use it.

        This implementation does not take advantage of the symmetry of
        the Hessian and could probably be refactored for speed.
        """
        params = self._params_2d(params)
        params = params.reshape(self.K, -1, order="F")
        X = self.exog
        pr = self.cdf(np.dot(X, params))
        partials = []
        J = self.J
        K = self.K
        for i in range(J - 1):
            for j in range(J - 1):  # this loop assumes we drop the first col.
                if i == j:
                    partials.append(
                        -np.dot(((pr[:, i + 1] * (1 - pr[:, j + 1]))[:, None] * X).T, X)
                    )
                else:
                    partials.append(
                        -np.dot(((pr[:, i + 1] * -pr[:, j + 1])[:, None] * X).T, X)
                    )
        H = np.array(partials)
        # the developer's notes on multinomial should clear this math up
        H = np.transpose(H.reshape(J - 1, J - 1, K, K), (0, 2, 1, 3)).reshape(
            (J - 1) * K, (J - 1) * K
        )
        return H

    def score_factor(self, params):
        """
        Multinomial logit score factor for each observation.

        The score factor is the residual (observed minus predicted probability)
        for each non-reference category. It has shape (nobs, J-1) where J is
        the number of outcome categories.

        The full per-observation score is computed from the score factor as::

            score_obs[i] = kron(score_factor[i], exog[i])

        which produces a vector of length K * (J-1) per observation.

        Parameters
        ----------
        params : array_like
            The parameters of the model, flattened in column-major order
            with shape (K * (J-1),).

        Returns
        -------
        score_factor : ndarray, shape (nobs, J-1)
            The residual for each observation and non-reference category.
        """
        params = np.asarray(params).reshape(self.K, -1, order="F")
        pr = self.cdf(np.dot(self.exog, params))
        return self.wendog[:, 1:] - pr[:, 1:]

    def hessian_factor(self, params):
        """
        Multinomial logit Hessian weights for each observation.

        For MNLogit the Hessian has a block structure that cannot be reduced
        to a single scalar weight per observation. Instead, each observation
        contributes a (J-1, J-1) weight matrix, so the full Hessian for
        design matrix X is::

            H[j,l] = sum_i w[i,j,l] * X[i] @ X[i].T

        The weight for observation i is::

            w[i,j,l] = -pr[i,j] * (1(j==l) - pr[i,l])

        Parameters
        ----------
        params : array_like
            The parameters of the model, flattened in column-major order
            with shape (K * (J-1),).

        Returns
        -------
        hessian_factor : ndarray, shape (nobs, J-1, J-1)
            The per-observation weight matrix for the Hessian.
        """
        params = np.asarray(params).reshape(self.K, -1, order="F")
        pr = self.cdf(np.dot(self.exog, params))
        pr_nr = pr[:, 1:]  # (nobs, J-1)
        # w[i,j,l] = -pr_j*(delta_jl - pr_l) = pr_j*pr_l - delta_jl*pr_j
        hf = np.einsum("ij,ik->ijk", pr_nr, pr_nr)
        hf -= np.einsum("ij,jk->ijk", pr_nr, np.eye(self.J - 1))
        return hf


# TODO: Weibull can replaced by a survival analsysis function
# like stat's streg (The cox model as well)
# class Weibull(DiscreteModel):
#    """
#    Binary choice Weibull model
#
#    Notes
#    ------
#    This is unfinished and untested.
#    """
#  TODO: add analytic hessian for Weibull
#    def initialize(self):
#        pass
#
#    def cdf(self, X):
#        """
#        Gumbell (Log Weibull) cumulative distribution function
#        """
#        return np.exp(-np.exp(-X))
#        return stats.gumbel_r.cdf(X)
#        # these two are equivalent.
#        # Greene table and discussion is incorrect.
#
#    def pdf(self, X):
#        """
#        Gumbell (LogWeibull) probability distribution function
#        """
#        return stats.gumbel_r.pdf(X)
#
#    def loglike(self, params):
#        """
#        Log-likelihood of Weibull distribution
#        """
#        X = self.exog
#        cdf = self.cdf(np.dot(X,params))
#        y = self.endog
#        return np.sum(y*np.log(cdf) + (1-y)*np.log(1-cdf))
#
#    def score(self, params):
#        y = self.endog
#        X = self.exog
#        F = self.cdf(np.dot(X,params))
#        f = self.pdf(np.dot(X,params))
#        term = (y*f/F + (1 - y)*-f/(1-F))
#        return np.dot(term,X)
#
#    def hessian(self, params):
#        hess = nd.Jacobian(self.score)
#        return hess(params)
#
#    def fit(self, start_params=None, method='newton', maxiter=35, tol=1e-08):
# The example had problems with all zero start values, Hessian = 0
#        if start_params is None:
#            start_params = OLS(self.endog, self.exog).fit().params
#        mlefit = super(Weibull, self).fit(start_params=start_params,
#                method=method, maxiter=maxiter, tol=tol)
#        return mlefit
#


def _nbinom_poisson_expansion(y, mu, alpha, Q, deriv=2):
    """Evaluate NB likelihood derivatives close to the Poisson boundary.

    Returns a mask and, for the selected observations, the log likelihood,
    derivatives with respect to eta=log(mu) and alpha, and their three second
    derivatives.  Q is zero for NB2, one for NB1, and 2-p for NB-P.
    With deriv=0, only
    the likelihood is evaluated and returned.

    Expanding log(Gamma(r+y)/Gamma(r)) - y*log(r), r=mu**Q/alpha,
    gives power sums S_k(y)=sum(j**k, j=0,...,y-1).  Combining that expansion
    with log1p(mu/r) before differentiation avoids the cancelling inverse
    powers of alpha in the usual digamma/trigamma formulas.  The Bernoulli
    polynomial expression also covers noninteger responses.

    The expansion parameter is bounded by 0.01 and ten terms are retained.
    Scaling the power sums and means first avoids large intermediate powers.
    The scale is purely algebraic; derivatives include the mu dependence of r.
    """
    scale = np.maximum(1, np.maximum(np.abs(y), np.abs(mu)))
    a_scale = scale / mu**Q
    a = alpha * a_scale
    mask = (np.real(alpha) >= 0) & (np.abs(a) <= 0.01)
    y, mu, scale, a_scale, a = (
        value[mask] for value in (y, mu, scale, a_scale, a)
    )
    dtype = np.result_type(y, mu, alpha, float)
    if not mask.any():
        return mask, np.empty((6, 0), dtype=dtype)

    # B_1=-1/2 is the convention for summing j=0,...,y-1.
    bernoulli = (1, -0.5, 1 / 6, 0, -1 / 30, 0, 1 / 42,
                 0, -1 / 30, 0, 5 / 66)
    ratio_y, ratio_mu, inv_scale = y / scale, mu / scale, 1 / scale
    powers_y = np.array([ratio_y**j for j in range(11)])
    powers_scale = np.array([inv_scale**j for j in range(11)])
    ll = np.zeros_like(mu, dtype=dtype)
    d_eta = ll.copy()
    d_alpha = ll.copy()
    d_eta_eta = ll.copy()
    d_eta_alpha = ll.copy()
    d_alpha_alpha = ll.copy()
    for k in range(10, 0, -1):
        # S_k(y)/scale**k, using Faulhaber's formula.
        coefficients = [comb(k + 1, j) * bernoulli[j] for j in range(k + 1)]
        power_sum = np.einsum(
            "j,ji,ji->i", coefficients, powers_y[k::-1], powers_scale[: k + 1]
        )
        power_sum *= y / (k + 1)
        power_sum = np.where((y == 0) | (y == 1), 0, power_sum)
        gamma_term = power_sum / k
        mean_term = mu * ratio_mu**k / (k + 1)
        count_term = -y * ratio_mu**k / k
        sign = (-1) ** (k + 1)
        c = sign * (gamma_term + mean_term + count_term)
        ll = ll * a + c
        if deriv == 0:
            continue
        e_gamma, e_mean, e_count = -Q * k, 1 + (1 - Q) * k, (1 - Q) * k
        c_eta = sign * (
            e_gamma * gamma_term + e_mean * mean_term + e_count * count_term
        )
        c_eta_eta = sign * (
            e_gamma**2 * gamma_term + e_mean**2 * mean_term
            + e_count**2 * count_term
        )
        # Simultaneous Horner evaluation of the polynomial and derivatives.
        d_eta = d_eta * a + c_eta
        d_eta_eta = d_eta_eta * a + c_eta_eta
        d_alpha = d_alpha * a + k * c
        d_eta_alpha = d_eta_alpha * a + k * c_eta
        if k >= 2:
            d_alpha_alpha = d_alpha_alpha * a + k * (k - 1) * c
    gamma_ln = loggamma if np.iscomplexobj(y) else gammaln
    ll = special.xlogy(y, mu) - mu - gamma_ln(y + 1) + a * ll
    if deriv == 0:
        return mask, np.array([ll])
    d_eta = y - mu + a * d_eta
    d_eta_eta = -mu + a * d_eta_eta
    return mask, np.array([
        ll, d_eta, a_scale * d_alpha, d_eta_eta,
        a_scale * d_eta_alpha, a_scale**2 * d_alpha_alpha,
    ])


def _nbinom_pmf(y_values, mu, alpha, Q):
    """Negative binomial pmf, accurate close to the Poisson boundary.

    ``y_values`` and ``mu`` must broadcast against each other, and the size
    parameter is ``mu**Q / alpha``. ``scipy.stats.nbinom`` takes the success
    probability ``size / (size + mu)``, which rounds to one when alpha is
    small, so its pmf puts all mass at zero. Where ``alpha`` is small enough
    for ``_nbinom_poisson_expansion``, the log pmf comes from that expansion.
    """
    y_values, mu = np.broadcast_arrays(
        np.asarray(y_values, dtype=float), np.asarray(mu, dtype=float)
    )
    shape = mu.shape
    y_flat, mu_flat = y_values.ravel(), mu.ravel()
    mask, expansion = _nbinom_poisson_expansion(
        y_flat, mu_flat, alpha, Q, deriv=0
    )
    logpmf = np.empty(mu_flat.shape, dtype=float)
    logpmf[mask] = expansion[0]
    if not mask.all():
        size = mu_flat[~mask] ** Q / alpha
        prob = size / (size + mu_flat[~mask])
        logpmf[~mask] = nbinom.logpmf(y_flat[~mask], size, prob)
    return np.exp(logpmf).reshape(shape)


class NegativeBinomial(CountModel):
    __doc__ = """
    Negative Binomial Model

    {params}
    {extra_params}

    Attributes
    ----------
    endog : ndarray
        A reference to the endogenous response variable
    exog : ndarray
        A reference to the exogenous design.

    Notes
    -----
    For nb1 and nb2, ``fit`` optimizes over log(alpha), unless ``method``
    is "newton" or "ncg". The optimizer then starts at alpha = 0.05 if the
    alpha of ``start_params`` is 0.

    With counts that are not overdispersed, the maximum of the
    log-likelihood over alpha >= 0 is at alpha = 0, the Poisson model. For
    nb1 and nb2, ``fit`` also fits the Poisson model with Newton's method.
    If that fit converges and the score with respect to alpha is not
    positive at its estimate with alpha = 0, ``fit`` returns that estimate,
    with every ``method``, whenever the log-likelihood at the estimate of
    the optimizer is nan or not higher. The covariance of the parameters is
    then that of the Poisson model, with alpha fixed at 0 and nan as its
    standard error, and ``mle_retvals`` holds
    only ``converged``, True, and ``warnflag``, 0. With ``maxiter=0`` no
    optimization runs, and ``fit`` returns the results at ``start_params``.
    At alpha = 0, ``get_distribution`` and ``predict(which="prob")`` give
    the Poisson distribution.

    .. versionchanged:: 0.16.0

       The optimizer uses the Hessian with respect to log(alpha),
       consistent with the score. It used the Hessian with respect to
       alpha, so that optimizers that use the Hessian, such as
       ``method="minimize"`` with ``min_method="dogleg"``, could stop far
       from the maximum.

    .. versionchanged:: 0.16.0

       ``fit`` returns the Poisson estimate with alpha = 0 when it is the
       maximum. The fit stopped at a small alpha, below the maximum of the
       log-likelihood, or with ``method="ncg"`` at a log-likelihood of nan.
       At alpha = 0, ``get_distribution`` and ``predict(which="prob")``
       returned nan.

    .. versionchanged:: 0.16.0

       At alpha = 0, the default and the robust covariances keep alpha fixed.
       They counted it as free, and the default covariance was nan if the
       Hessian was not negative definite, as with underdispersed counts.

    References
    ----------
    Greene, W. 2008. "Functional forms for the negative binomial model
        for count data". Economics Letters. Volume 99, Number 3, pp.585-590.
    Hilbe, J.M. 2011. "Negative binomial regression". Cambridge University
        Press.
    """.format(
        params=base._model_params_doc,
        extra_params="""loglike_method : {'nb2', 'nb1', 'geometric'}, optional
        Log-likelihood type.
        Fitted value :math:`\\mu`
        Heterogeneity parameter :math:`\\alpha`

        - nb2: Variance equal to :math:`\\mu + \\alpha\\mu^2` (most common)
        - nb1: Variance equal to :math:`\\mu + \\alpha\\mu`
        - geometric: Variance equal to :math:`\\mu + \\mu^2`
    offset : array_like, optional
        Offset is added to the linear prediction with coefficient equal to 1.
    exposure : array_like, optional
        Log(exposure) is added to the linear prediction with coefficient
        equal to 1.

        .. deprecated:: 0.16.0

           ``alpha=None`` is ignored, but deprecated, and will raise a
           TypeError in 0.18. ``alpha`` is estimated, it is not an argument.
    """ + base._missing_param_doc + _check_rank_doc,
    )

    def __init__(
        self,
        endog,
        exog,
        loglike_method="nb2",
        offset=None,
        exposure=None,
        missing="none",
        check_rank=True,
        **kwargs,
    ):
        if "alpha" in kwargs and kwargs["alpha"] is None:
            # None does not ask for a value of alpha
            del kwargs["alpha"]
            warnings.warn(
                "The alpha keyword is deprecated and will raise a TypeError in "
                "statsmodels 0.18. alpha=None is ignored, the dispersion "
                "parameter is estimated. Leave alpha out.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        if "alpha" in kwargs:
            raise TypeError(
                "NegativeBinomial does not accept an alpha keyword: the "
                "dispersion parameter is estimated jointly with the "
                "regression coefficients. Passing alpha was previously "
                "silently ignored."
            )
        super().__init__(
            endog,
            exog,
            offset=offset,
            exposure=exposure,
            missing=missing,
            check_rank=check_rank,
            **kwargs,
        )
        self.loglike_method = loglike_method
        # params hold alpha, not log(alpha); fit switches this on while it
        # optimizes over log(alpha) and off again before it returns
        self._transparams = False
        self._initialize()
        if loglike_method in ["nb2", "nb1"]:
            self.exog_names.append("alpha")
            self.k_extra = 1
            self._nonnegative_alpha = True
        else:
            self.k_extra = 0
        # store keys for extras if we need to recreate model instance
        # we need to append keys that do not go to super
        self._init_keys.append("loglike_method")

    def _initialize(self):
        if self.loglike_method == "nb2":
            self.hessian = self._hessian_nb2
            self.score = self._score_nbin
            self.loglikeobs = self._ll_nb2
        elif self.loglike_method == "nb1":
            self.hessian = self._hessian_nb1
            self.score = self._score_nb1
            self.loglikeobs = self._ll_nb1
        elif self.loglike_method == "geometric":
            self.hessian = self._hessian_geom
            self.score = self._score_geom
            self.loglikeobs = self._ll_geometric
        else:
            raise ValueError('Likelihood type must "nb1", "nb2" or "geometric"')

    # Workaround to pickle instance methods
    def __getstate__(self):
        odict = self.__dict__.copy()  # copy the dict since we change it
        del odict["hessian"]
        del odict["score"]
        del odict["loglikeobs"]
        return odict

    def __setstate__(self, indict):
        self.__dict__.update(indict)
        if "_nonnegative_alpha" not in indict:
            # pickled by statsmodels 0.15: nb1 and nb2 have the extra alpha
            self._nonnegative_alpha = self.k_extra == 1
        self._initialize()

    def _ll_nbin(self, params, alpha, Q=0):
        if np.any(np.iscomplex(params)) or np.iscomplex(alpha):
            gamma_ln = loggamma
        else:
            gamma_ln = gammaln
        endog = self.endog
        mu = self.predict(params)
        mask, expansion = _nbinom_poisson_expansion(endog, mu, alpha, Q, deriv=0)
        if mask.any():
            llf = np.empty_like(mu, dtype=np.result_type(mu, alpha, float))
            llf[mask] = expansion[0]
            if mask.all():
                return llf
            endog, mu = endog[~mask], mu[~mask]
        size = 1 / alpha * mu**Q
        prob = size / (size + mu)
        coeff = gamma_ln(size + endog) - gamma_ln(endog + 1) - gamma_ln(size)
        value = coeff + size * np.log(prob) + endog * np.log(1 - prob)
        if mask.any():
            llf[~mask] = value
            return llf
        return value

    def _ll_nb2(self, params):
        if self._transparams:  # got lnalpha during fit
            alpha = np.exp(params[-1])
        else:
            alpha = params[-1]
        return self._ll_nbin(params[:-1], alpha, Q=0)

    def _ll_nb1(self, params):
        if self._transparams:  # got lnalpha during fit
            alpha = np.exp(params[-1])
        else:
            alpha = params[-1]
        return self._ll_nbin(params[:-1], alpha, Q=1)

    def _ll_geometric(self, params):
        # we give alpha of 1 because it's actually log(alpha) where alpha=0
        return self._ll_nbin(params, 1, 0)

    def loglike(self, params):
        r"""
        Log-likelihood for negative binomial model.

        Parameters
        ----------
        params : array_like
            The parameters of the model. If `loglike_method` is nb1 or
            nb2, then the ancillary parameter is expected to be the
            last element.

        Returns
        -------
        llf : float
            The log-likelihood value at `params`

        Notes
        -----
        Following notation in Greene (2008), with negative binomial
        heterogeneity parameter :math:`\alpha`:

        .. math::

           \lambda_i &= exp(X\beta) \\
           \theta &= 1 / \alpha \\
           g_i &= \theta \lambda_i^Q \\
           w_i &= g_i/(g_i + \lambda_i) \\
           r_i &= \theta / (\theta+\lambda_i) \\
           ln \mathcal{L}_i &= ln \Gamma(y_i+g_i) - ln \Gamma(1+y_i) + g_iln (r_i) + y_i ln(1-r_i)

        where :math`Q=0` for NB2 and geometric and :math:`Q=1` for NB1.
        For the geometric, :math:`\alpha=0` as well.

        .. versionchanged:: 0.16.0

           Outside of `fit`, the last element of `params` is :math:`\alpha` for
           ``loglike_method`` nb1 and nb2. It was read as :math:`\ln\alpha` in
           a new model instance and in the model of unpickled results.
        """
        llf = np.sum(self.loglikeobs(params))
        return llf

    def _score_geom(self, params):
        exog = self.exog
        y = self.endog[:, None]
        mu = self.predict(params)[:, None]
        dparams = exog * (y - mu) / (mu + 1)
        return dparams.sum(0)

    def _score_nbin(self, params, Q=0):
        """
        Score vector for NB2 model
        """
        if self._transparams:  # lnalpha came in during fit
            alpha = np.exp(params[-1])
        else:
            alpha = params[-1]
        params = params[:-1]
        exog = self.exog
        y = self.endog
        mu = self.predict(params)
        mask, expansion = _nbinom_poisson_expansion(y, mu, alpha, Q)
        near_score = 0
        if mask.any():
            near_score = np.r_[exog[mask].T @ expansion[1], expansion[2].sum()]
            if mask.all():
                if self._transparams:
                    near_score[-1] *= alpha
                return near_score
            exog, y, mu = exog[~mask], y[~mask], mu[~mask]
        y, mu = y[:, None], mu[:, None]
        a1 = 1 / alpha * mu**Q
        prob = a1 / (a1 + mu)  # a1 aka "size" in _ll_nbin
        if Q == 1:  # nb1
            # Q == 1 --> a1 = mu / alpha --> prob = 1 / (alpha + 1)
            dgpart = digamma(y + a1) - digamma(a1)
            dparams = exog * a1 * (np.log(prob) + dgpart)
            dalpha = (
                (
                    alpha * (y - mu * np.log(prob) - mu * (dgpart + 1))
                    - mu * (np.log(prob) + dgpart)
                )
                / (alpha**2 * (alpha + 1))
            ).sum()

        else:  # Q == 0, nb2
            dgpart = digamma(y + a1) - digamma(a1)
            dparams = exog * a1 * (y - mu) / (mu + a1)
            da1 = -(alpha**-2)
            dalpha = (
                dgpart + np.log(a1) - np.log(a1 + mu) - (y - mu) / (a1 + mu)
            ).sum() * da1

        score = np.r_[dparams.sum(0), dalpha] + near_score
        if self._transparams:
            score[-1] *= alpha
        return score

    def _score_nb1(self, params):
        return self._score_nbin(params, Q=1)

    def _hessian_geom(self, params):
        exog = self.exog
        y = self.endog[:, None]
        mu = self.predict(params)[:, None]

        # for dl/dparams dparams
        dim = exog.shape[1]
        hess_arr = np.empty((dim, dim))
        const_arr = mu * (1 + y) / (mu + 1) ** 2
        for i in range(dim):
            for j in range(dim):
                if j > i:
                    continue
                hess_arr[i, j] = np.squeeze(
                    np.sum(-exog[:, i, None] * exog[:, j, None] * const_arr, axis=0)
                )
        tri_idx = np.triu_indices(dim, k=1)
        hess_arr[tri_idx] = hess_arr.T[tri_idx]
        return hess_arr

    @_log_alpha_hessian
    def _hessian_nb1(self, params):
        """
        Hessian of NB1 model.
        """
        if self._transparams:  # lnalpha came in during fit
            alpha = np.exp(params[-1])
        else:
            alpha = params[-1]

        params = params[:-1]
        exog = self.exog
        y = self.endog
        mu = self.predict(params)
        mask, expansion = _nbinom_poisson_expansion(y, mu, alpha, 1)
        near_hess = 0
        if mask.any():
            x_near = exog[mask]
            dim = exog.shape[1]
            near_hess = np.empty((dim + 1, dim + 1))
            near_hess[:-1, :-1] = (x_near.T * expansion[3]) @ x_near
            near_hess[-1, :-1] = near_hess[:-1, -1] = x_near.T @ expansion[4]
            near_hess[-1, -1] = expansion[5].sum()
            if mask.all():
                return near_hess
            exog, y, mu = exog[~mask], y[~mask], mu[~mask]
        y, mu = y[:, None], mu[:, None]

        a1 = mu / alpha
        dgpart = digamma(y + a1) - digamma(a1)
        prob = 1 / (1 + alpha)  # equiv: a1 / (a1 + mu)

        # for dl/dparams dparams
        dim = exog.shape[1]
        hess_arr = np.empty((dim + 1, dim + 1))
        # const_arr = a1*mu*(a1+y)/(mu+a1)**2
        # not all of dparams
        dparams = exog / alpha * (np.log(prob) + dgpart)

        dmudb = exog * mu
        xmu_alpha = exog * a1
        trigamma = special.polygamma(1, a1 + y) - special.polygamma(1, a1)
        for i in range(dim):
            for j in range(dim):
                if j > i:
                    continue
                hess_arr[i, j] = np.squeeze(
                    np.sum(
                        dparams[:, i, None] * dmudb[:, j, None]
                        + xmu_alpha[:, i, None] * xmu_alpha[:, j, None] * trigamma,
                        axis=0,
                    )
                )
        tri_idx = np.triu_indices(dim, k=1)
        hess_arr[tri_idx] = hess_arr.T[tri_idx]

        # for dl/dparams dalpha
        # da1 = -alpha**-2
        dldpda = np.sum(
            -a1 * dparams + exog * a1 * (-trigamma * mu / alpha**2 - prob), axis=0
        )

        hess_arr[-1, :-1] = dldpda
        hess_arr[:-1, -1] = dldpda

        log_alpha = np.log(prob)
        alpha3 = alpha**3
        alpha2 = alpha**2
        mu2 = mu**2
        dada = (
            alpha3 * mu * (2 * log_alpha + 2 * dgpart + 3)
            - 2 * alpha3 * y
            + 4 * alpha2 * mu * (log_alpha + dgpart)
            + alpha2 * (2 * mu - y)
            + 2 * alpha * mu2 * trigamma
            + mu2 * trigamma
            + alpha2 * mu2 * trigamma
            + 2 * alpha * mu * (log_alpha + dgpart)
        ) / (alpha**4 * (alpha2 + 2 * alpha + 1))
        hess_arr[-1, -1] = dada.sum()

        if mask.any():
            hess_arr += near_hess
        return hess_arr

    @_log_alpha_hessian
    def _hessian_nb2(self, params):
        """
        Hessian of NB2 model.
        """
        if self._transparams:  # lnalpha came in during fit
            alpha = np.exp(params[-1])
        else:
            alpha = params[-1]
        params = params[:-1]

        exog = self.exog
        y = self.endog
        mu = self.predict(params)
        mask, expansion = _nbinom_poisson_expansion(y, mu, alpha, 0)
        near_hess = 0
        if mask.any():
            x_near = exog[mask]
            dim = exog.shape[1]
            near_hess = np.empty((dim + 1, dim + 1))
            near_hess[:-1, :-1] = (x_near.T * expansion[3]) @ x_near
            near_hess[-1, :-1] = near_hess[:-1, -1] = x_near.T @ expansion[4]
            near_hess[-1, -1] = expansion[5].sum()
            if mask.all():
                return near_hess
            exog, y, mu = exog[~mask], y[~mask], mu[~mask]
        y, mu = y[:, None], mu[:, None]
        a1 = 1 / alpha
        prob = a1 / (a1 + mu)
        dgpart = digamma(a1 + y) - digamma(a1)

        # for dl/dparams dparams
        dim = exog.shape[1]
        hess_arr = np.empty((dim + 1, dim + 1))
        const_arr = a1 * mu * (a1 + y) / (mu + a1) ** 2
        for i in range(dim):
            for j in range(dim):
                if j > i:
                    continue
                hess_arr[i, j] = np.sum(
                    -exog[:, i, None] * exog[:, j, None] * const_arr, axis=0
                ).squeeze()
        tri_idx = np.triu_indices(dim, k=1)
        hess_arr[tri_idx] = hess_arr.T[tri_idx]

        # for dl/dparams dalpha
        da1 = -(alpha**-2)
        dldpda = -np.sum(mu * exog * (y - mu) * a1**2 / (mu + a1) ** 2, axis=0)
        hess_arr[-1, :-1] = dldpda
        hess_arr[:-1, -1] = dldpda

        # for dl/dalpha dalpha
        # NOTE: polygamma(1,x) is the trigamma function
        da2 = 2 * alpha**-3
        dalpha = da1 * (dgpart + np.log(prob) - (y - mu) / (a1 + mu))
        dada = (
            da2 * dalpha / da1
            + da1**2
            * (
                special.polygamma(1, a1 + y)
                - special.polygamma(1, a1)
                + 1 / a1
                - 1 / (a1 + mu)
                + (y - mu) / (mu + a1) ** 2
            )
        ).sum()
        hess_arr[-1, -1] = dada

        if mask.any():
            hess_arr += near_hess
        return hess_arr

    # TODO: replace this with analytic where is it used?
    def score_obs(self, params):
        sc = approx_fprime_cs(params, self.loglikeobs)
        return sc

    @property
    def parameterization(self):
        """
        The p of NegativeBinomialP, 2 for nb2, 1 for nb1 and None for geometric

        nb2 and nb1 are NegativeBinomialP with ``p=2`` and ``p=1``, whose
        variance is :math:`\\mu + \\alpha \\mu^p`. The variance of geometric
        is :math:`\\mu + \\mu^2`, that of nb2 with :math:`\\alpha = 1`. It has
        no :math:`\\alpha`, and its parameterization is None.

        .. versionadded:: 0.16.0
        """
        return {"nb2": 2, "nb1": 1}.get(self.loglike_method)

    def _get_exogs(self):
        return (self.exog, None)

    def score_factor(self, params, endog=None):
        """
        Score factors of the mean and of alpha for each observation

        nb2 and nb1 are NegativeBinomialP with ``p=2`` and ``p=1``, and the
        factors are those of ``NegativeBinomialP.score_factor``.

        .. versionadded:: 0.16.0

        Parameters
        ----------
        params : array_like
            The parameters of the model, with alpha last.
        endog : array_like, optional
            Endogenous variable to use in place of the model's `endog`.
            If None, the model's `endog` is used.

        Returns
        -------
        dparams : ndarray
            The derivative of the log-likelihood of each observation with
            respect to the linear predictor of the mean.
        dalpha : ndarray
            The derivative of the log-likelihood of each observation with
            respect to alpha.

        Raises
        ------
        NotImplementedError
            If ``loglike_method`` is "geometric".
        """
        if self.parameterization is None:
            raise NotImplementedError(
                'score_factor is not available for loglike_method="geometric", '
                "and neither is score_test with exog_extra"
            )
        return NegativeBinomialP.score_factor(self, params, endog=endog)

    def hessian_factor(self, params):
        """
        Hessian factors of the log-likelihood for each observation

        nb2 and nb1 are NegativeBinomialP with ``p=2`` and ``p=1``, and the
        factors are those of ``NegativeBinomialP.hessian_factor``.

        .. versionadded:: 0.16.0

        Parameters
        ----------
        params : array_like
            The parameters of the model, with alpha last.

        Returns
        -------
        hfbb : ndarray
            The factor for the block of the regression parameters, one value
            for each observation. The block of the Hessian is
            ``(exog.T * hfbb) @ exog``.
        hfba : ndarray
            The factor for the cross derivatives of the regression parameters
            and ``alpha``, one value for each observation. The cross block of
            the Hessian is ``hfba @ exog``.
        hfaa : ndarray
            The second derivative with respect to ``alpha`` of the
            log-likelihood of each observation.

        Raises
        ------
        NotImplementedError
            If ``loglike_method`` is "geometric".
        """
        if self.parameterization is None:
            raise NotImplementedError(
                'hessian_factor is not available for loglike_method="geometric", '
                "and neither is score_test with exog_extra"
            )
        return NegativeBinomialP.hessian_factor(self, params)

    @Appender(Poisson.predict.__doc__)
    def predict(
        self,
        params,
        exog=None,
        exposure=None,
        offset=None,
        which="mean",
        y_values=None,
    ):
        # avoid duplicate computation for get-distribution
        if which == "prob":
            if y_values is None:
                y_values = np.arange(0, np.max(self.endog) + 1)
            else:
                y_values = np.asarray(y_values)

            assert y_values.ndim == 1
            if self.loglike_method in ("nb1", "nb2") and params[-1] != 0:
                mu = self.predict(
                    params, exog=exog, exposure=exposure, offset=offset
                )
                Q = 0 if self.loglike_method == "nb2" else 1
                return _nbinom_pmf(y_values[None, :], mu[:, None], params[-1], Q)
            distr = self.get_distribution(
                params, exog=exog, exposure=exposure, offset=offset
            )
            y_values = y_values[..., None]
            return distr.pmf(y_values).T

        exog, offset, exposure = self._get_predict_arrays(
            exog=exog, offset=offset, exposure=exposure
        )

        fitted = np.dot(exog, params[: exog.shape[1]])
        linpred = fitted + exposure + offset
        if which == "mean":
            return np.exp(linpred)
        elif which.startswith("lin"):
            return linpred
        elif which == "var":
            mu = np.exp(linpred)
            if self.loglike_method == "geometric":
                var_ = mu * (1 + mu)
            else:
                if self.loglike_method == "nb2":
                    p = 2
                else:  # nb1
                    p = 1
                alpha = params[-1]
                var_ = mu * (1 + alpha * mu ** (p - 1))
            return var_
        else:
            raise ValueError('keyword which has to be "mean" and "linear"')

    @Appender(_get_start_params_null_docs)
    def _get_start_params_null(self):
        offset = getattr(self, "offset", 0)
        exposure = getattr(self, "exposure", 0)
        const = (self.endog / np.exp(offset + exposure)).mean()
        params = [np.log(const)]
        mu = const * np.exp(offset + exposure)
        resid = self.endog - mu
        a = self._estimate_dispersion(mu, resid, df_resid=resid.shape[0] - 1)
        # the estimate is not positive if the counts are not overdispersed,
        # and the fit over log(alpha) needs a positive start, as in fit
        params.append(a if a > 0 else 0.05)
        return np.array(params)

    def _estimate_dispersion(self, mu, resid, df_resid):
        if self.loglike_method == "nb2":
            # params.append(np.linalg.pinv(mu[:,None]).dot(resid**2 / mu - 1))
            a = ((resid**2 / mu - 1) / mu).sum() / df_resid
        else:  # self.loglike_method == 'nb1':
            a = (resid**2 / mu - 1).sum() / df_resid
        return a

    def fit(
        self,
        start_params=None,
        method="bfgs",
        maxiter=35,
        full_output=1,
        disp=1,
        callback=None,
        cov_type="nonrobust",
        cov_kwds=None,
        use_t=None,
        optim_kwds_prelim=None,
        **kwargs,
    ):
        """
        Fit the NegativeBinomial model.

        Parameters
        ----------
        start_params : array_like, optional
            Starting values of the parameters, with alpha last for "nb1" and
            "nb2". If None, they are computed from a Poisson fit.
        method : str, optional
            The optimizer, see ``LikelihoodModel.fit``. Default is "bfgs".
        maxiter : int, optional
            The maximum number of iterations. Default is 35.
        full_output : bool, optional
            If True, ``mle_retvals`` has all the output of the optimizer.
        disp : bool, optional
            If True, convergence messages are printed.
        callback : callable, optional
            Called as ``callback(xk)`` after each iteration.
        cov_type : str, optional
            Covariance estimator of the parameters. "HC1", "HC2" and "HC3"
            are not implemented and fall back to "HC0" with a
            ``SpecificationWarning``.
        cov_kwds : dict, optional
            Keywords of the covariance estimator.
        use_t : bool, optional
            If True, use the Student's t distribution for inference.
        optim_kwds_prelim : dict, optional
            Keyword arguments of the preliminary Poisson fit that computes
            the starting values if ``start_params`` is None.
        **kwargs
            Keyword arguments of the optimizer, see ``LikelihoodModel.fit``.

        Returns
        -------
        NegativeBinomialResults or CountResults
            The results, CountResults for ``loglike_method="geometric"``.
        """

        # Note: do not let super handle robust covariance because it has
        # transformed params
        # newton and ncg step in alpha space, the other methods in log(alpha)
        use_lnalpha = self.loglike_method.startswith("nb") and method not in [
            "newton",
            "ncg",
        ]
        self._transparams = False  # always define attribute

        params_poisson = None
        if start_params is None:
            # Use poisson fit as first guess.
            res_poi = self._fit_poisson(optim_kwds_prelim)
            start_params = params_poisson = res_poi.params
            if self.loglike_method.startswith("nb"):
                a = self._estimate_dispersion(
                    res_poi._results.predict(), res_poi.resid, df_resid=res_poi.df_resid
                )
                start_params = np.append(start_params, max(0.05, a))
        elif use_lnalpha and _start_at_poisson_limit(start_params, maxiter):
            use_lnalpha = False
        elif use_lnalpha:
            # transform user provided start_params dispersion, see #3918,
            # log(alpha) is not finite at alpha = 0, the Poisson limit, and
            # the optimizer starts at alpha = 0.05 instead
            start_params = np.array(start_params, dtype=float, copy=True)
            alpha = start_params[-1]
            start_params[-1] = np.log(alpha if alpha != 0 else 0.05)

        limit = None
        if self.loglike_method.startswith("nb") and maxiter != 0:
            # the Poisson model is the limit at alpha = 0, maxiter=0 gives the
            # results at start_params
            limit = self._poisson_limit(params_poisson)

        if callback is None:
            # work around perfect separation callback #3895
            def callback(*x):
                return x

        skip_hessian = kwargs.get("skip_hessian", False)
        if use_lnalpha:
            # the covariance is computed with respect to alpha after the fit
            kwargs["skip_hessian"] = True
        # if the limit can be the maximum, the warnings of the optimizer are
        # issued only if its estimate is kept
        with warnings.catch_warnings(record=limit is not None) as caught:
            if limit is not None:
                warnings.simplefilter("always")
            try:
                self._transparams = use_lnalpha
                mlefit = super().fit(
                    start_params=start_params,
                    maxiter=maxiter,
                    method=method,
                    disp=disp,
                    full_output=full_output,
                    callback=callback,
                    **kwargs,
                )
            finally:
                # params hold alpha outside of the optimization, also if it
                # raised
                self._transparams = False
            # mlefit is a wrapped counts results
            # change from lnalpha to alpha
            if use_lnalpha:
                self._log_alpha_to_alpha(mlefit, skip_hessian)
        if optim_kwds_prelim is not None:
            mlefit.mle_settings["optim_kwds_prelim"] = optim_kwds_prelim
        # TODO: Fix NBin _check_perfect_pred
        if self.loglike_method.startswith("nb"):
            if limit is not None:
                self._select_poisson_limit(mlefit, limit, skip_hessian, caught)

            nbinfit = NegativeBinomialResults(self, mlefit._results)
            result = NegativeBinomialResultsWrapper(nbinfit)
        else:
            result = mlefit

        if cov_kwds is None:
            cov_kwds = {}  # TODO: make this unnecessary ?
        result._get_robustcov_results(
            cov_type=cov_type, use_self=True, use_t=use_t, **cov_kwds
        )
        return result

    @Appender(DiscreteModel.fit_regularized.__doc__)
    def fit_regularized(
        self,
        start_params=None,
        method="l1",
        maxiter="defined_by_method",
        full_output=1,
        disp=1,
        callback=None,
        alpha=0,
        trim_mode="auto",
        auto_trim_tol=0.01,
        size_trim_tol=1e-4,
        qc_tol=0.03,
        **kwargs,
    ):

        _validate_l1_method(method)
        alpha = _match_alpha(
            alpha, self.exog_names, f"{type(self).__name__}.fit_regularized"
        )

        if self.loglike_method.startswith("nb") and (
            np.size(alpha) == 1 and alpha != 0
        ):
            # do not penalize alpha if alpha is scalar
            k_params = self.exog.shape[1] + self.k_extra
            alpha = alpha * np.ones(k_params)
            alpha[-1] = 0

        # alpha for regularized poisson to get starting values
        alpha_p = alpha[:-1] if (self.k_extra and np.size(alpha) > 1) else alpha

        self._transparams = False
        if start_params is None:
            # Use poisson fit as first guess.
            mod_poi = self._poisson_model()
            with warnings.catch_warnings():
                # Preliminary fit used only to compute start_params; do not
                # force warnings to be shown here, so that the caller's warning
                # filters (e.g., filterwarnings("ignore")) are respected for
                # this internal fit. See GH#9179.
                warnings.simplefilter("ignore")
                start_params = mod_poi.fit_regularized(
                    start_params=start_params,
                    method=method,
                    maxiter=maxiter,
                    full_output=full_output,
                    disp=0,
                    alpha=alpha_p,
                    trim_mode=trim_mode,
                    auto_trim_tol=auto_trim_tol,
                    size_trim_tol=size_trim_tol,
                    qc_tol=qc_tol,
                    **kwargs,
                ).params
            if self.loglike_method.startswith("nb"):
                start_params = np.append(start_params, 0.1)

        cntfit = super(CountModel, self).fit_regularized(
            start_params=start_params,
            method=method,
            maxiter=maxiter,
            full_output=full_output,
            disp=disp,
            callback=callback,
            alpha=alpha,
            trim_mode=trim_mode,
            auto_trim_tol=auto_trim_tol,
            size_trim_tol=size_trim_tol,
            qc_tol=qc_tol,
            **kwargs,
        )

        discretefit = L1NegativeBinomialResults(self, cntfit)
        return L1NegativeBinomialResultsWrapper(discretefit)

    @Appender(Poisson.get_distribution.__doc__)
    def get_distribution(self, params, exog=None, exposure=None, offset=None):
        """Get a frozen instance of distribution"""
        mu = self.predict(params, exog=exog, exposure=exposure, offset=offset)
        if self.loglike_method == "geometric":
            # distr = stats.geom(1 / (1 + mu[:, None]), loc=-1)
            distr = stats.geom(1 / (1 + mu), loc=-1)
        else:
            if self.loglike_method == "nb2":
                p = 2
            else:  # nb1
                p = 1

            if params[-1] == 0:
                # the Poisson limit
                return stats.poisson(mu)
            alpha = params[-1]
            q = 2 - p
            size = 1.0 / alpha * mu**q
            prob = size / (size + mu)
            # distr = nbinom(size[:, None], prob[:, None])
            distr = nbinom(size, prob)

        return distr


_lm_fit_docstring = Docstring(LikelihoodModel.fit.__doc__)

_nbo_fit_params = _lm_fit_docstring.extract_parameters(
    ["start_params", "method", "maxiter", "full_output", "disp", "callback"]
)


class NegativeBinomialP(CountModel):
    __doc__ = r"""
    Generalized Negative Binomial (NB-P) Model

    {params}
    {extra_params}

    Attributes
    ----------
    endog : ndarray
        A reference to the endogenous response variable
    exog : ndarray
        A reference to the exogenous design.

    Notes
    -----
    The final element of the parameter vector is the dispersion parameter
    :math:`\alpha`. For conditional mean :math:`\mu`, the conditional variance
    is :math:`\mu + \alpha \mu^p`. Thus NB-1 (``p=1``) has variance
    :math:`\mu (1 + \alpha)` and NB-2 (``p=2``) has variance
    :math:`\mu + \alpha \mu^2`. Values of ``p`` other than 1 and 2 are
    allowed, the model does not restrict ``p`` to a range.
    """.format(
        params=base._model_params_doc,
        extra_params="""p : float, optional
        P denotes parameterizations for NB regression. p=1 for NB-1 and
        p=2 for NB-2. Other values of p are allowed. Default is p=2.
    offset : array_like, optional
        Offset is added to the linear prediction with coefficient equal to 1.
    exposure : array_like, optional
        Log(exposure) is added to the linear prediction with coefficient
        equal to 1.
    """ + base._missing_param_doc + _check_rank_doc,
    )

    _nonnegative_alpha = True

    def __init__(
        self,
        endog,
        exog,
        p=2,
        offset=None,
        exposure=None,
        missing="none",
        check_rank=True,
        **kwargs,
    ):
        super().__init__(
            endog,
            exog,
            offset=offset,
            exposure=exposure,
            missing=missing,
            check_rank=check_rank,
            **kwargs,
        )
        # A NumPy integer such as uint8 keeps its dtype in the
        # parameterization arithmetic and wraps around there
        if is_int_like(p, strict=True):
            p = int(p)
        self.parameterization = p
        self.exog_names.append("alpha")
        self.k_extra = 1
        self._transparams = False
        self._nonnegative_alpha = True

    def _get_init_kwds(self):
        kwds = super()._get_init_kwds()
        kwds["p"] = self.parameterization
        return kwds

    def _get_exogs(self):
        return (self.exog, None)

    def loglike(self, params):
        """
        Log-likelihood of Generalized Negative Binomial (NB-P) model.

        Parameters
        ----------
        params : array_like
            The parameters of the model.

        Returns
        -------
        loglike : float
            The log-likelihood function of the model evaluated at `params`.
            See notes.
        """
        return np.sum(self.loglikeobs(params))

    def loglikeobs(self, params):
        """
        Log-likelihood for observations of Generalized Negative Binomial (NB-P) model.

        Parameters
        ----------
        params : array_like
            The parameters of the model.

        Returns
        -------
        loglike : ndarray
            The log likelihood for each observation of the model evaluated
            at `params`. See Notes
        """

        alpha = np.exp(params[-1]) if self._transparams else params[-1]
        y = self.endog
        mu = self.predict(params[:-1])
        q = 2 - self.parameterization
        mask, expansion = _nbinom_poisson_expansion(y, mu, alpha, q, deriv=0)
        if mask.any():
            llf = np.empty_like(mu, dtype=np.result_type(mu, alpha, float))
            llf[mask] = expansion[0]
            if mask.all():
                return llf
            y, mu = y[~mask], mu[~mask]
        a1 = mu**q / alpha
        a2 = mu + a1
        gamma_ln = loggamma if np.iscomplexobj(mu) or np.iscomplexobj(alpha) else gammaln
        value = (gamma_ln(y + a1) - gammaln(y + 1) - gamma_ln(a1)
                 + a1 * np.log(a1) + y * np.log(mu)
                 - (y + a1) * np.log(a2))
        if mask.any():
            llf[~mask] = value
            return llf
        return value

    def score_obs(self, params):
        """
        Generalized Negative Binomial (NB-P) model score (gradient) vector of the log-likelihood for each observations.

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        score : ndarray, 1-D
            The score vector of the model, i.e., the first derivative of the
            log-likelihood function, evaluated at `params`
        """

        dparams, dalpha = self.score_factor(params)
        if self._transparams:
            # d alpha / d log(alpha), not the square of the summed score.
            dalpha = dalpha * np.exp(params[-1])
        return np.column_stack((self.exog * dparams[:, None], dalpha))

    def score(self, params):
        """
        Generalized Negative Binomial (NB-P) model score (gradient) vector of the log-likelihood.

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        score : ndarray, 1-D
            The score vector of the model, i.e., the first derivative of the
            log-likelihood function, evaluated at `params`
        """

        return self.score_obs(params).sum(axis=0)

    def score_factor(self, params, endog=None):
        """
        Generalized Negative Binomial (NB-P) model score (gradient) vector of the log-likelihood for each observations.

        Parameters
        ----------
        params : array_like
            The parameters of the model
        endog : array_like, optional
            Endogenous variable to use in place of the model's `endog`.
            If None, the model's `endog` is used.

        Returns
        -------
        score : ndarray, 1-D
            The score vector of the model, i.e., the first derivative of the
            log-likelihood function, evaluated at `params`
        """

        params = np.asarray(params)
        alpha = np.exp(params[-1]) if self._transparams else params[-1]
        q = 2 - self.parameterization
        y = self.endog if endog is None else np.asarray(endog)
        mu = self.predict(params[:-1])
        y = np.broadcast_to(y, mu.shape)
        mask, expansion = _nbinom_poisson_expansion(y, mu, alpha, q)
        if mask.all():
            return tuple(expansion[1:3])
        if mask.any():
            factors = np.empty((2, len(y)), dtype=np.result_type(y, mu, alpha, float))
            factors[:, mask] = expansion[1:3]
            y, mu = y[~mask], mu[~mask]
        a1 = mu**q / alpha
        a2 = mu + a1
        a3 = y + a1
        a4 = q * a1 / mu
        dgpart = digamma(a3) - digamma(a1)
        dgterm = dgpart + np.log(a1 / a2) + 1 - a3 / a2
        dparams = mu * (a4 * dgterm - a3 / a2 + y / mu)
        dalpha = -a1 / alpha * dgterm
        if mask.any():
            factors[:, ~mask] = dparams, dalpha
            return tuple(factors)
        return dparams, dalpha

    @_log_alpha_hessian
    def hessian(self, params):
        """
        Generalized Negative Binomial (NB-P) model Hessian matrix of the log-likelihood.

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        hessian : ndarray, 2-D
            The hessian matrix of the model.

        Notes
        -----
        .. versionchanged:: 0.16.0

           The cross derivatives of the regression parameters and ``alpha``
           were incorrect if ``p`` is not 1 or 2, so that the Hessian, and
           the results that are based on it, changed for these values of
           ``p``.
        """

        hfbb, hfba, hfaa = self.hessian_factor(params)
        exog = self.exog
        dim = exog.shape[1]
        hess = np.empty((dim + 1, dim + 1))
        hess[:-1, :-1] = (exog.T * hfbb) @ exog
        hess[-1, :-1] = hess[:-1, -1] = hfba @ exog
        hess[-1, -1] = hfaa.sum()
        return hess

    def hessian_factor(self, params):
        """
        Generalized Negative Binomial (NB-P) model Hessian factors of the log-likelihood.

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        hfbb : ndarray, 1-D
            The factor for the block of the regression parameters, one value
            for each observation. The block of the Hessian is
            ``(exog.T * hfbb) @ exog``.
        hfba : ndarray, 1-D
            The factor for the cross derivatives of the regression parameters
            and ``alpha``, one value for each observation. The cross block of
            the Hessian is ``hfba @ exog``.
        hfaa : ndarray, 1-D
            The second derivative with respect to ``alpha`` of the
            log-likelihood of each observation. The corresponding element of
            the Hessian is ``hfaa.sum()``.

        Notes
        -----
        .. versionchanged:: 0.16.0

           The factor ``hfba`` was incorrect if ``p`` is not 1 or 2, so that
           the cross block of the Hessian changed for these values of ``p``.
        """
        params = np.asarray(params)
        if self._transparams:
            alpha = np.exp(params[-1])
        else:
            alpha = params[-1]
        params = params[:-1]

        p = 2 - self.parameterization
        y = self.endog
        mu = self.predict(params)

        mask, expansion = _nbinom_poisson_expansion(y, mu, alpha, p)
        if mask.all():
            return tuple(expansion[3:])
        if mask.any():
            factors = np.empty((3, len(y)), dtype=np.result_type(mu, alpha, float))
            factors[:, mask] = expansion[3:]
            y, mu = y[~mask], mu[~mask]
        mu_p = mu**p
        a1 = mu_p / alpha
        a2 = mu + a1
        a3 = y + a1
        a4 = p * a1 / mu
        a5 = a4 * p / mu

        dgpart = digamma(a3) - digamma(a1)

        coeff = mu**2 * (
            (
                (1 + a4) ** 2 * a3 / a2**2
                - a3 * (a5 - a4 / mu) / a2
                - y / mu**2
                - 2 * a4 * (1 + a4) / a2
                + a5 * (np.log(a1) - np.log(a2) + dgpart + 2)
                - a4 * (np.log(a1) - np.log(a2) + dgpart + 1) / mu
                - a4**2 * (polygamma(1, a1) - polygamma(1, a3))
            )
            + (
                -(1 + a4) * a3 / a2
                + y / mu
                + a4 * (np.log(a1) - np.log(a2) + dgpart + 1)
            )
            / mu
        )

        hfbb = coeff

        hfba = (
            mu
            * a1
            * (
                (1 + a4) * (1 - a3 / a2) / a2
                - p * (np.log(a1 / a2) + dgpart + 2) / mu
                + (p * a3 / mu + a4) / a2
                + a4 * (polygamma(1, a1) - polygamma(1, a3))
            )
            / alpha
        )

        hfaa = (
            a1
            * (
                2 * np.log(a1 / a2)
                + 2 * dgpart
                + 3
                - 2 * a3 / a2
                - a1 * polygamma(1, a1)
                + a1 * polygamma(1, a3)
                - 2 * a1 / a2
                + a1 * a3 / a2**2
            )
            / alpha**2
        )

        if mask.any():
            factors[:, ~mask] = hfbb, hfba, hfaa
            return tuple(factors)
        return hfbb, hfba, hfaa

    @Appender(_get_start_params_null_docs)
    def _get_start_params_null(self):
        offset = getattr(self, "offset", 0)
        exposure = getattr(self, "exposure", 0)

        const = (self.endog / np.exp(offset + exposure)).mean()
        params = [np.log(const)]
        mu = const * np.exp(offset + exposure)
        resid = self.endog - mu
        a = self._estimate_dispersion(mu, resid, df_resid=resid.shape[0] - 1)
        # the estimate is not positive if the counts are not overdispersed,
        # and the fit over log(alpha) needs a positive start, as in fit
        params.append(a if a > 0 else 0.05)

        return np.array(params)

    def _estimate_dispersion(self, mu, resid, df_resid):
        q = self.parameterization - 1
        a = ((resid**2 / mu - 1) * mu ** (-q)).sum() / df_resid
        return a

    @Substitution(fit_params=indent(_nbo_fit_params, ""))
    def fit(
        self,
        start_params=None,
        method="bfgs",
        maxiter=35,
        full_output=1,
        disp=1,
        callback=None,
        use_transparams=None,
        cov_type="nonrobust",
        cov_kwds=None,
        use_t=None,
        optim_kwds_prelim=None,
        **kwargs,
    ):
        """
        Fit the NegativeBinomialP model.

        Parameters
        ----------
        %(fit_params)s
        use_transparams : bool, optional
            If True, optimize over log(alpha), which imposes the
            no-underdispersion constraint, alpha > 0. If False, optimize over
            alpha. The default optimizes over log(alpha) unless ``method`` is
            "newton" or "ncg", which step in alpha, as ``NegativeBinomial``
            does. True is ignored, with a warning, if ``method`` is "newton"
            or "ncg". The alpha of ``start_params`` must not be negative when
            the fit optimizes over log(alpha), and the optimizer starts at
            alpha = 0.05 if it is 0.

            .. versionchanged:: 0.16.0

               With use_transparams=True, the optimizer uses the Hessian
               with respect to log(alpha), consistent with the score. It
               used the Hessian with respect to alpha, so that optimizers
               that use the Hessian, such as method="minimize" with
               min_method="trust-exact", could stop away from the maximum.

               The default optimizes over log(alpha) unless ``method`` is
               "newton" or "ncg". The default was False, and the fit over
               alpha could step to a negative alpha, with a log-likelihood
               of nan, when the data are not overdispersed.
        cov_type : str, optional
            Covariance estimator to use when computing parameter covariance.
            "HC1", "HC2" and "HC3" are not implemented and fall back to "HC0"
            with a ``SpecificationWarning``.
        cov_kwds : dict, optional
            Additional keywords for the selected covariance estimator.
        use_t : bool, optional
            If True, use the Student's t distribution for inference.
        optim_kwds_prelim : dict, optional
            Additional keyword arguments for the preliminary Poisson fit used
            to construct starting values when ``start_params`` is None. The
            starting values are then not the zeros described above, and the
            defaults of ``method`` and ``maxiter`` are "bfgs" and 35.

        Notes
        -----
        With counts that are not overdispersed, the maximum of the
        log-likelihood over alpha >= 0 is at alpha = 0, the Poisson model.
        The Poisson model is also fit with Newton's method. If that fit
        converges and the score with respect to alpha is not positive at its
        estimate with alpha = 0, the fit returns that estimate, with every
        ``method``, whenever the log-likelihood at the estimate of the
        optimizer is nan or not higher. The covariance of the parameters is
        then that of the Poisson model, with alpha fixed at 0 and nan as its
        standard error, and ``mle_retvals``
        holds only ``converged``, True, and ``warnflag``, 0. With
        ``maxiter=0`` no optimization runs, and the fit returns the results
        at ``start_params``. At alpha = 0, ``get_distribution`` and
        ``predict(which="prob")`` give the Poisson distribution.

        .. versionchanged:: 0.16.0

           The fit returns the Poisson estimate with alpha = 0 when it is the
           maximum. The fit stopped at a small alpha, below the maximum of
           the log-likelihood, or at a negative alpha with a log-likelihood
           of nan. At alpha = 0, ``get_distribution`` and
           ``predict(which="prob")`` returned nan.

        .. versionchanged:: 0.16.0

           At alpha = 0, the default and the robust covariances keep alpha fixed.
           They counted it as free, and the default covariance was nan if the
           Hessian was not negative definite, as with underdispersed counts.
        """
        use_transparams = bool_like(use_transparams, "use_transparams", optional=True)
        if use_transparams is None:
            use_transparams = method not in ["newton", "ncg"]
        elif use_transparams and method in ["newton", "ncg"]:
            warnings.warn(
                'Parameter "use_transparams" is ignored',
                RuntimeWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        use_lnalpha = use_transparams and method not in ["newton", "ncg"]
        self._transparams = False
        params_poisson = None
        if start_params is None:
            res_poi = self._fit_poisson(optim_kwds_prelim)
            start_params = params_poisson = res_poi.params
            a = self._estimate_dispersion(
                res_poi._results.predict(), res_poi.resid, df_resid=res_poi.df_resid
            )
            start_params = np.append(start_params, max(0.05, a))

        skip_hessian = kwargs.get("skip_hessian", False)
        if use_lnalpha and _start_at_poisson_limit(start_params, maxiter):
            use_lnalpha = False
        if use_lnalpha:
            # the optimizer works with log(alpha), the covariance is computed
            # with respect to alpha after the fit
            start_params = _log_alpha_start_params(start_params)
            kwargs["skip_hessian"] = True

        limit = None
        if maxiter != 0:
            # the Poisson model is the limit at alpha = 0, maxiter=0 gives the
            # results at start_params
            limit = self._poisson_limit(params_poisson)

        if callback is None:
            # work around perfect separation callback #3895
            def callback(*x):
                return x

        # if the limit can be the maximum, the warnings of the optimizer are
        # issued only if its estimate is kept
        with warnings.catch_warnings(record=limit is not None) as caught:
            if limit is not None:
                warnings.simplefilter("always")
            try:
                self._transparams = use_lnalpha
                mlefit = super().fit(
                    start_params=start_params,
                    maxiter=maxiter,
                    method=method,
                    disp=disp,
                    full_output=full_output,
                    callback=callback,
                    **kwargs,
                )
            finally:
                # params hold alpha outside of the optimization, also if it
                # raised
                self._transparams = False
            if use_lnalpha:
                self._log_alpha_to_alpha(mlefit, skip_hessian)
        if optim_kwds_prelim is not None:
            mlefit.mle_settings["optim_kwds_prelim"] = optim_kwds_prelim
        if limit is not None:
            self._select_poisson_limit(mlefit, limit, skip_hessian, caught)

        nbinfit = NegativeBinomialPResults(self, mlefit._results)
        result = NegativeBinomialPResultsWrapper(nbinfit)

        if cov_kwds is None:
            cov_kwds = {}
        result._get_robustcov_results(
            cov_type=cov_type, use_self=True, use_t=use_t, **cov_kwds
        )
        return result

    @Appender(DiscreteModel.fit_regularized.__doc__)
    def fit_regularized(
        self,
        start_params=None,
        method="l1",
        maxiter="defined_by_method",
        full_output=1,
        disp=1,
        callback=None,
        alpha=0,
        trim_mode="auto",
        auto_trim_tol=0.01,
        size_trim_tol=1e-4,
        qc_tol=0.03,
        **kwargs,
    ):

        _validate_l1_method(method)
        alpha = _match_alpha(
            alpha, self.exog_names, f"{type(self).__name__}.fit_regularized"
        )

        if np.size(alpha) == 1 and alpha != 0:
            k_params = self.exog.shape[1] + self.k_extra
            alpha = alpha * np.ones(k_params)
            alpha[-1] = 0

        alpha_p = alpha[:-1] if (self.k_extra and np.size(alpha) > 1) else alpha

        self._transparams = False
        if start_params is None:
            mod_poi = self._poisson_model()
            with warnings.catch_warnings():
                # Preliminary fit used only to compute start_params; do not
                # force warnings to be shown here, so that the caller's warning
                # filters (e.g., filterwarnings("ignore")) are respected for
                # this internal fit. See GH#9179.
                warnings.simplefilter("ignore")
                start_params = mod_poi.fit_regularized(
                    start_params=start_params,
                    method=method,
                    maxiter=maxiter,
                    full_output=full_output,
                    disp=0,
                    alpha=alpha_p,
                    trim_mode=trim_mode,
                    auto_trim_tol=auto_trim_tol,
                    size_trim_tol=size_trim_tol,
                    qc_tol=qc_tol,
                    **kwargs,
                ).params
            start_params = np.append(start_params, 0.1)

        cntfit = super(CountModel, self).fit_regularized(
            start_params=start_params,
            method=method,
            maxiter=maxiter,
            full_output=full_output,
            disp=disp,
            callback=callback,
            alpha=alpha,
            trim_mode=trim_mode,
            auto_trim_tol=auto_trim_tol,
            size_trim_tol=size_trim_tol,
            qc_tol=qc_tol,
            **kwargs,
        )

        discretefit = L1NegativeBinomialResults(self, cntfit)

        return L1NegativeBinomialResultsWrapper(discretefit)

    @Appender(Poisson.predict.__doc__)
    def predict(
        self, params, exog=None, exposure=None, offset=None, which="mean", y_values=None
    ):

        exog, offset, exposure = self._get_predict_arrays(
            exog=exog, offset=offset, exposure=exposure
        )

        fitted = np.dot(exog, params[: exog.shape[1]])
        linpred = fitted + exposure + offset

        if which == "mean":
            return np.exp(linpred)
        elif which == "linear":
            return linpred
        elif which == "var":
            mean = np.exp(linpred)
            alpha = params[-1]
            p = self.parameterization  # no `-1` as in GPP
            var_ = mean * (1 + alpha * mean ** (p - 1))
            return var_
        elif which == "prob":
            if y_values is None:
                y_values = np.atleast_2d(np.arange(0, np.max(self.endog) + 1))

            mu = np.exp(linpred)
            if params[-1] == 0:
                # the Poisson limit
                return stats.poisson.pmf(y_values, mu[:, None])
            Q = 2 - self.parameterization
            return _nbinom_pmf(y_values, mu[:, None], params[-1], Q)
        else:
            raise ValueError(f'keyword "which" = {which} not recognized')

    def convert_params(self, params, mu):
        alpha = params[-1]
        p = 2 - self.parameterization

        size = 1.0 / alpha * mu**p
        prob = size / (size + mu)

        return (size, prob)

    def _deriv_score_obs_dendog(self, params):
        """
        Derivative of score_obs w.r.t. endog

        Parameters
        ----------
        params : array_like
            parameter at which score is evaluated

        Returns
        -------
        derivative : ndarray
            The derivative of the score_obs with respect to endog.
        """
        from statsmodels.tools.numdiff import _approx_fprime_cs_scalar

        def f(y):
            y = y[:, 0]
            sf = self.score_factor(params, endog=y)
            return np.column_stack(sf)

        dsf = _approx_fprime_cs_scalar(self.endog[:, None], f)
        # deriv is 2d vector
        d1 = dsf[:, :1] * self.exog
        d2 = dsf[:, 1:2]

        return np.column_stack((d1, d2))

    def _var(self, mu, params=None):
        """
        Variance implied by the distribution

        internal use, will be refactored or removed
        """
        alpha = params[-1]
        p = self.parameterization  # no `-1` as in GPP
        var_ = mu * (1 + alpha * mu ** (p - 1))
        return var_

    def _prob_nonzero(self, mu, params):
        """
        Probability that count is not zero

        internal use in Censored model, will be refactored or removed
        """
        alpha = params[-1]
        if alpha == 0:
            # the Poisson limit
            return -np.expm1(-mu)
        p = self.parameterization
        # P(y = 0) = (1 + alpha * mu**(p - 1)) ** (-mu**(2 - p) / alpha)
        prob_nz = -np.expm1(-(mu ** (2 - p)) / alpha * np.log1p(alpha * mu ** (p - 1)))
        return prob_nz

    @Appender(Poisson.get_distribution.__doc__)
    def get_distribution(self, params, exog=None, exposure=None, offset=None):
        """Get a frozen instance of distribution"""
        mu = self.predict(params, exog=exog, exposure=exposure, offset=offset)
        if params[-1] == 0:
            # the Poisson limit
            return stats.poisson(mu)
        size, prob = self.convert_params(params, mu)
        # distr = nbinom(size[:, None], prob[:, None])
        distr = nbinom(size, prob)
        return distr


# Results Class


class DiscreteResults(base.LikelihoodModelResults):
    __doc__ = _discrete_results_docs % {
        "one_line_description": "A results class for the discrete dependent variable models.",
        "extra_attr": "",
    }

    def __init__(self, model, mlefit, cov_type="nonrobust", cov_kwds=None, use_t=None):
        # super(DiscreteResults, self).__init__(model, params,
        #        np.linalg.inv(-hessian), scale=1.)
        self.model = model
        self.method = "MLE"
        self.df_model = model.df_model
        self.df_resid = model.df_resid
        self._cache = {}
        self.nobs = model.exog.shape[0]
        self.__dict__.update(mlefit.__dict__)
        self.converged = mlefit.mle_retvals["converged"]

        if not hasattr(self, "cov_type"):
            # do this only if super, i.e., mlefit did not already add cov_type
            # robust covariance
            if use_t is not None:
                self.use_t = use_t
            if cov_type == "nonrobust":
                self.cov_type = "nonrobust"
                self.cov_kwds = {
                    "description": "Standard Errors assume that the covariance matrix "
                    "of the errors is correctly specified."
                }
            else:
                if cov_kwds is None:
                    cov_kwds = {}
                from statsmodels.base.covtype import get_robustcov_results

                get_robustcov_results(
                    self, cov_type=cov_type, use_self=True, **cov_kwds
                )

    def __getstate__(self):
        # remove unpicklable methods
        mle_settings = getattr(self, "mle_settings", None)
        if mle_settings is not None:
            if "callback" in mle_settings:
                mle_settings["callback"] = None
            if "cov_params_func" in mle_settings:
                mle_settings["cov_params_func"] = None
        return self.__dict__

    @cache_readonly
    def prsquared(self):
        """
        McFadden's pseudo-R-squared. `1 - (llf / llnull)`
        """
        return 1 - np.divide(self.llf, self.llnull)

    @cache_readonly
    def llr(self):
        """
        Likelihood ratio chi-squared statistic; `-2*(llnull - llf)`
        """
        return -2 * (self.llnull - self.llf)

    @cache_readonly
    def llr_pvalue(self):
        """
        The chi-squared probability of getting a log-likelihood ratio
        statistic greater than llr.  llr has a chi-squared distribution
        with degrees of freedom `df_model`.
        """
        return stats.distributions.chi2.sf(self.llr, self.df_model)

    def set_null_options(self, llnull=None, attach_results=True, **kwargs):
        """
        Set the fit options for the Null (constant-only) model.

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
            the null model results are not attached and only the log-likelihood
            value llnull is stored.
        **kwargs
            Additional keyword arguments used as fit keyword arguments for the
            null model. They override the default values of the model.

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
        """
        Value of the constant-only log-likelihood.
        """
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

        # Only the log-likelihood of the null model is used. Its Hessian can
        # be singular, for example when the inflation probability of a
        # zero-inflated null model tends to zero, which is not a problem of
        # the model that the user fit.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", HessianInversionWarning)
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

        return res_null.llf

    @cache_readonly
    def fittedvalues(self):
        """
        Linear predictor XB.
        """
        return np.dot(self.model.exog, self.params[: self.model.exog.shape[1]])

    @cache_readonly
    def resid_response(self):
        """
        Response residuals. The response residuals are defined as
        `endog - predict()`, where predict is the predicted mean.

        .. versionchanged:: 0.16.0

           A Series with pandas data. It was an array.
        """
        return self.model.endog - self.predict()

    @cache_readonly
    def resid_pearson(self):
        """
        Pearson residuals defined as response residuals divided by standard
        deviation implied by the model.

        .. versionchanged:: 0.16.0

           A Series with pandas data. It was an array.
        """
        # the predict of the model, which does not warn for pandas data
        var_ = np.asarray(self.model.predict(self.params, which="var"))
        return self.resid_response / np.sqrt(var_)

    @cache_readonly
    def _k_params_ic(self):
        # number of estimated parameters in the information criteria
        k_extra = getattr(self.model, "k_extra", 0)
        return self.df_model + 1 + k_extra

    @cache_readonly
    def aic(self):
        """
        Akaike information criterion.  `-2*(llf - p)` where `p` is the number
        of regressors including the intercept.
        """
        return -2 * (self.llf - self._k_params_ic)

    @cache_readonly
    def bic(self):
        """
        Bayesian information criterion. `-2*llf + ln(nobs)*p` where `p` is the
        number of regressors including the intercept.
        """
        return -2 * self.llf + np.log(self.nobs) * self._k_params_ic

    @cache_readonly
    def im_ratio(self):
        """
        Ratio of the information matrix and the outer product of the scores.

        The matrix has shape (k_params, k_params). With ``cov_type``
        "nonrobust" it is the inverse of the negative Hessian times the sum
        of the outer products of the scores of the observations, and it is
        the identity matrix in the limit if the model is correctly specified.
        With a robust ``cov_type`` it is the covariance of the parameter
        estimates times the negative Hessian. It is used by the Takeuchi and
        the generalized BIC information criteria in `info_criteria`.

        .. versionchanged:: 0.16.0

           A DataFrame with pandas data. It was an array.
        """
        return pinfer.im_ratio(self)

    @_returns_python_scalars
    def info_criteria(self, crit, dk_params=0):
        """
        Return an information criterion for the model

        Parameters
        ----------
        crit : {"aic", "bic", "tic", "gbic"}
            The information criterion to compute.
        dk_params : int or float, optional
            Correction to the number of parameters used in the information
            criterion. It is only used for "aic" and "bic".

        Returns
        -------
        float or tuple of float
            Value of information criterion. For "gbic" the return is a tuple
            with the generalized BIC and the generalized BIC with the
            additional penalty term of the trace of `im_ratio`.

        Raises
        ------
        ValueError
            If ``crit`` is not one of the available criteria.

        Notes
        -----
        "tic" is the Takeuchi information criterion and "gbic" is the
        generalized BIC for misspecified models. Both use `im_ratio`, and
        they are close to the AIC and the BIC if the model is correctly
        specified.

        References
        ----------
        .. [BurnhamAnderson2002] Burnham KP, Anderson KR (2002). Model Selection
           and Multimodel Inference; Springer New York.
        """
        crit = string_like(crit, "crit", options=("aic", "bic", "tic", "gbic"))
        k_params = self._k_params_ic + dk_params

        if crit == "aic":
            return -2 * self.llf + 2 * k_params
        elif crit == "bic":
            bic = -2 * self.llf + k_params * np.log(self.nobs)
            return bic
        elif crit == "tic":
            return pinfer.tic(self)
        else:  # crit == "gbic"
            return pinfer.gbic(self)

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

        res = pinfer.score_test(
            self,
            exog_extra=exog_extra,
            params_constrained=params_constrained,
            hypothesis=hypothesis,
            cov_type=cov_type,
            cov_kwds=cov_kwds,
            k_constraints=k_constraints,
            observed=observed,
            demean=demean,
            return_object=return_object,
        )
        return res

    score_test.__doc__ = pinfer.score_test.__doc__

    def get_prediction(
        self,
        exog=None,
        transform=True,
        which="mean",
        row_labels=None,
        average=False,
        agg_weights=None,
        y_values=None,
        **kwargs,
    ):
        """
        Compute prediction results when endpoint transformation is valid.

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
        transform : bool, optional
            If the model was fit via a formula, do you want to pass
            exog through the formula. Default is True. E.g., if you fit
            a model y ~ log(x1) + log(x2), and transform is True, then
            you can pass a data structure that contains x1 and x2 in
            their original form. Otherwise, you'd need to log the data
            first.
        which : str, optional
            Which statistic is to be predicted. Default is "mean".
            The available statistics and options depend on the model.
            see the model.predict docstring
        row_labels : list of str, optional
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
        y_values : array_like, optional
            Some predictive statistics like which="prob" are computed at
            values of the response variable. If y_values is not None, then
            it will be used instead of the default set of y_values.

            .. versionchanged:: 0.16.0

               The standard errors of ``Poisson`` have the shape of the
               predictions if ``y_values`` has one value. They were a column,
               so that ``tvalues`` and ``conf_int`` were wrong.

            **Warning:** ``which="prob"`` for count models currently computes
            the pmf for all y=k up to max(endog). This can be a large array if
            the observed endog values are large.
            This will likely change so that the set of y_values will be chosen
            to limit the array size.
        **kwargs
            Some models can take additional keyword arguments, such as offset,
            exposure or additional exog in multi-part models like zero-inflated
            models.
            See the predict method of the model for the details.

        Returns
        -------
        prediction_results : PredictionResults
            The prediction results instance contains prediction and prediction
            variance and can calculate confidence intervals and summary
            dataframes for the prediction on demand.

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

           The standard errors and confidence intervals of the mean of the
           truncated and hurdle models use the delta method. They were those
           of ``exp(x'b)``, which is not the mean of these models. Those of
           the linear predictor of the hurdle model use the covariance of the
           count model instead of the zero model.

        .. versionchanged:: 0.16.0

           The predictions and standard errors of the truncated and hurdle
           models with an estimate of ``alpha = 0`` are those of the Poisson
           limit. They were nan.

        .. versionchanged:: 0.16.0

           ``average`` and ``agg_weights`` are used with ``which="linear"``.
           They were ignored.
        """
        pred_kwds = kwargs
        # y_values is explicit so we can add it to the docstring
        if y_values is not None:
            pred_kwds["y_values"] = y_values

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

    def get_distribution(self, exog=None, transform=True, **kwargs):
        """
        Get frozen instance of the distribution of the endog.

        Parameters
        ----------
        exog : array_like, optional
            The values of the explanatory variables for which the distribution
            is computed. If None, then the model's exog is used.
        transform : bool, optional
            If the model was fit via a formula, do you want to pass
            exog through the formula. Default is True.
        **kwargs
            Additional keyword arguments, such as offset or exposure for
            models that have them, that are passed to the ``get_distribution``
            method of the model.

        Returns
        -------
        scipy.stats.rv_frozen
            Frozen distribution with the parameters of the distribution
            implied by the estimated model for each row of exog.
        """
        exog, _ = self._transform_predict_exog(exog, transform=transform)
        if exog is not None:
            exog = np.asarray(exog)
        distr = self.model.get_distribution(self.params, exog=exog, **kwargs)
        return distr

    def _get_endog_name(self, yname, yname_list):
        if yname is None:
            yname = self.model.endog_names
        if yname_list is None:
            yname_list = self.model.endog_names
        return yname, yname_list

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
              only margeff will be available from the returned object.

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
            for discrete variables. For interpretations of these methods
            see notes below.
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

        Returns
        -------
        DiscreteMargins : marginal effects instance
            Returns an object that holds the marginal effects, standard
            errors, confidence intervals, etc. See
            `statsmodels.discrete.discrete_margins.DiscreteMargins` for more
            information.

        Raises
        ------
        NotImplementedError
            If the model has an offset, and for models that do not implement
            marginal effects, for example the zero-inflated models.
        ValueError
            If `at` or `method` are not one of the options, and if `dummy` or
            `count` is True with `at` "median" or "zero", or with `method`
            "eyex" or "dyex".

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
        """
        if getattr(self.model, "offset", None) is not None:
            raise NotImplementedError("Margins with offset are not available.")
        from statsmodels.discrete.discrete_margins import DiscreteMargins

        return DiscreteMargins(self, (at, method, atexog, dummy, count))

    def get_influence(self):
        """
        Get an instance of MLEInfluence with influence and outlier measures

        Returns
        -------
        infl : MLEInfluence instance
            The instance has methods to calculate the main influence and
            outlier measures as attributes.

        See Also
        --------
        statsmodels.stats.outliers_influence.MLEInfluence
        """
        from statsmodels.stats.outliers_influence import MLEInfluence

        return MLEInfluence(self)

    def summary(self, yname=None, xname=None, title=None, alpha=0.05, yname_list=None):
        """
        Summarize the Regression Results.

        Parameters
        ----------
        yname : str, optional
            The name of the endog variable in the tables. The default is the
            endog name of the model.
        xname : list of str, optional
            The names of the parameters, the default is the exog names of the
            model. Must match the number of parameters in the model.
        title : str, optional
            Title for the top table. If not None, then this replaces the
            default title.
        alpha : float, optional
            The significance level for the confidence intervals.
        yname_list : list of str, optional
            Names for the equations in the parameter tables of models with
            several equations, MNLogit. It has no effect for the other
            models. If None, the names are taken from the model.

        Returns
        -------
        Summary
            Class that holds the summary tables and text, which can be printed
            or converted to various output formats.

        Notes
        -----
        .. versionchanged:: 0.16.0

           The names of the offset and of the exposure are shown if the model
           has them. The AIC and the BIC are shown.

        See Also
        --------
        statsmodels.iolib.summary.Summary : Class that hold summary results.
        """

        from statsmodels.iolib.summary2 import _offset_exposure_items

        top_left = [
            ("Dep. Variable:", None),
            ("Model:", [self.model.__class__.__name__]),
            ("Method:", [self.method]),
            ("Date:", None),
            ("Time:", None),
            ("converged:", ["{}".format(self.mle_retvals["converged"])]),
        ]

        top_right = [
            ("No. Observations:", None),
            ("Df Residuals:", None),
            ("Df Model:", None),
            ("Pseudo R-squ.:", [f"{self.prsquared:#6.4g}"]),
            ("Log-Likelihood:", None),
            ("LL-Null:", [f"{self.llnull:#8.5g}"]),
            ("LLR p-value:", [f"{self.llr_pvalue:#6.4g}"]),
            ("AIC:", [f"{self.aic:#8.4g}"]),
            ("BIC:", [f"{self.bic:#8.4g}"]),
        ]

        if hasattr(self, "cov_type"):
            top_left.append(("Covariance Type:", [self.cov_type]))
        top_left.extend(
            (label, [name]) for label, name in _offset_exposure_items(self.model)
        )

        if title is None:
            title = self.model.__class__.__name__ + " " + "Regression Results"

        # boiler plate
        from statsmodels.iolib.summary import Summary

        smry = Summary()
        yname, yname_list = self._get_endog_name(yname, yname_list)

        # for top of table
        smry.add_table_2cols(
            self,
            gleft=top_left,
            gright=top_right,
            yname=yname,
            title=title,
        )
        smry.as_latex()
        # for parameters, etc
        smry.add_table_params(
            self, yname=yname_list, xname=xname, alpha=alpha, use_t=self.use_t
        )
        smry.as_latex()
        if hasattr(self, "constraints"):
            smry.add_extra_txt(
                ["Model has been estimated subject to linear equality constraints."]
            )

        return smry

    def summary2(
        self, yname=None, xname=None, title=None, alpha=0.05, float_format="%.4f"
    ):
        """
        Experimental function to summarize regression results.

        Parameters
        ----------
        yname : str, optional
            Name of the dependent variable.
        xname : list of str, optional
            List of strings of length equal to the number of parameters
            Names of the independent variables.
        title : str, optional
            Title for the top table. If not None, then this replaces the
            default title.
        alpha : float, optional
            The significance level for the confidence intervals.
        float_format : str, optional
            The print format for floats in parameters summary.

        Returns
        -------
        Summary
            Instance that contains the summary tables and text, which can be
            printed or converted to various output formats.

        Notes
        -----
        .. versionchanged:: 0.16.0

           The names of the offset and of the exposure are shown if the model
           has them.

        See Also
        --------
        statsmodels.iolib.summary2.Summary : Class that holds summary results.
        """
        from statsmodels.iolib import summary2

        smry = summary2.Summary()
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


class CountResults(DiscreteResults):
    __doc__ = _discrete_results_docs % {
        "one_line_description": "A results class for count data",
        "extra_attr": "",
    }

    @cache_readonly
    def resid(self):
        """
        Residuals

        The residuals for Count models are defined as

        .. math:: y - p

        where :math:`p = \\exp(X\\beta)`. Any exposure and offset variables
        are also handled.
        """
        return self.model.endog - self.predict()

    def get_diagnostic(self, y_max=None):
        """
        Get instance of class with specification and diagnostic methods.

        experimental, API of Diagnostic classes will change

        Returns
        -------
        CountDiagnostic instance
            The instance has methods to perform specification and diagnostic
            test and plots

        See Also
        --------
        statsmodels.discrete.diagnostic.CountDiagnostic
        """
        from statsmodels.discrete.diagnostic import CountDiagnostic

        return CountDiagnostic(self, y_max=y_max)


class _AlphaBoundaryResultsMixin:
    """
    Delta method for results that can have a dispersion parameter of 0
    """

    def _get_wald_nonlinear(self, func, deriv=None):
        # At alpha = 0, the Poisson limit, the covariance of alpha is nan and a
        # numerical derivative with respect to alpha is not accurate. The
        # delta method keeps this alpha fixed.
        params = np.asarray(self.params)
        free = np.ones(len(params), dtype=bool)
        free[self.model._alpha_index()] = False
        free |= params != 0
        if free.all() or deriv is not None:
            return super()._get_wald_nonlinear(func, deriv=deriv)

        def func_free(params_free):
            params_all = np.zeros(len(params), dtype=params_free.dtype)
            params_all[free] = params_free
            return func(params_all)

        cov_params = np.asarray(self.cov_params())[np.ix_(free, free)]
        return NonlinearDeltaCov(func_free, params[free], cov_params)


class NegativeBinomialResults(_AlphaBoundaryResultsMixin, CountResults):
    __doc__ = _discrete_results_docs % {
        "one_line_description": "A results class for NegativeBinomial 1 and 2",
        "extra_attr": "",
    }

    @cache_readonly
    def lnalpha(self):
        """Natural log of alpha, -inf at alpha = 0"""
        with np.errstate(divide="ignore"):
            return np.log(self.params[-1])

    @cache_readonly
    def lnalpha_std_err(self):
        """
        Standard error of the natural log of alpha

        This is the delta method standard error, ``bse[-1] / params[-1]``,
        inf at alpha = 0.
        """
        if self.params[-1] == 0:
            # alpha on the bound has the standard error nan
            return np.inf
        with np.errstate(divide="ignore"):
            return self.bse[-1] / self.params[-1]


class NegativeBinomialPResults(NegativeBinomialResults):
    __doc__ = _discrete_results_docs % {
        "one_line_description": "A results class for NegativeBinomialP",
        "extra_attr": "",
    }


class GeneralizedPoissonResults(NegativeBinomialResults):
    __doc__ = _discrete_results_docs % {
        "one_line_description": "A results class for Generalized Poisson",
        "extra_attr": "",
    }

    @cache_readonly
    def _dispersion_factor(self):
        p = getattr(self.model, "parameterization", 0)
        mu = self.predict()
        return (1 + self.params[-1] * mu**p) ** 2


class L1CountResults(DiscreteResults):
    __doc__ = _discrete_results_docs % {
        "one_line_description": "A results class for count data fit by l1 regularization",
        "extra_attr": _l1_results_attr,
    }

    def __init__(self, model, cntfit):
        super().__init__(model, cntfit)
        # self.trimmed is a boolean array with T/F telling whether or not that
        # entry in params has been set zero'd out.
        self.trimmed = cntfit.mle_retvals["trimmed"]
        self.nnz_params = int((~self.trimmed).sum())

        # Set degrees of freedom. Only the coefficients of the mean count in
        # df_model and df_resid, not those of the zero inflation model, which
        # come first, nor the dispersion parameter, which comes last.
        k_extra = getattr(self.model, "k_extra", 0)
        k_inflate = getattr(self.model, "k_inflate", 0)
        k_mean = len(self.trimmed) - k_extra
        nnz_mean = int((~self.trimmed[k_inflate : k_inflate + k_mean]).sum())

        self.df_model = nnz_mean - 1
        self.df_resid = float(self.model.endog.shape[0] - nnz_mean)

    @cache_readonly
    def _k_params_ic(self):
        # all nonzero parameters count in aic and bic
        return self.nnz_params


class PoissonResults(CountResults):

    def predict_prob(
        self, n=None, exog=None, exposure=None, offset=None, transform=True
    ):
        """
        Return predicted probability of each count level for each observation

        Parameters
        ----------
        n : array_like or int
            The counts for which you want the probabilities. If n is None
            then the probabilities for each count from 0 to max(y) are
            given.
        exog : array_like, optional
            Design / exogenous data. If exog is None, model exog is used.
        exposure : array_like, optional
            Log(exposure) is added to the linear prediction with
            coefficient equal to 1. If exposure is not provided and exog
            is None, uses the model's exposure if present.
        offset : array_like, optional
            Offset is added to the linear prediction with coefficient
            equal to 1. If offset is not provided and exog is None, uses
            the model's offset if present.
        transform : bool, optional
            If the model was fit via a formula, do you want to pass
            exog through the formula. Default is True.

        Returns
        -------
        ndarray
            A nobs x n array where len(`n`) columns are indexed by the count
            n. If n is None, then column 0 is the probability that each
            observation is 0, column 1 is the probability that each
            observation is 1, etc.
        """
        if n is not None:
            counts = np.atleast_2d(n)
        else:
            counts = np.atleast_2d(np.arange(0, np.max(self.model.endog) + 1))
        mu = self.predict(
            exog=exog,
            exposure=exposure,
            offset=offset,
            transform=transform,
            which="mean",
        )
        # predict returns a Series if exog is a DataFrame
        mu = np.asarray(mu)[:, None]
        # uses broadcasting
        return stats.poisson.pmf(counts, mu)

    @property
    def resid_pearson(self):
        """
        Pearson residuals

        Pearson residuals are defined to be

        .. math:: r_i = \\frac{y_i - \\mu_i}{\\sqrt{\\mu_i}}

        where :math:`\\mu_i = \\exp(x_i^\\prime \\beta)` is the fitted mean,
        including the offset and exposure of the model, which is also the
        variance of the Poisson distribution.

        .. versionchanged:: 0.16.0

           A Series with pandas data. It was an array.
        """
        # Pearson residuals
        p = self.predict()  # fittedvalues is still linear
        return (self.model.endog - p) / np.sqrt(p)

    def get_influence(self):
        """
        Get an instance of MLEInfluence with influence and outlier measures

        Returns
        -------
        infl : MLEInfluence instance
            The instance has methods to calculate the main influence and
            outlier measures as attributes.

        See Also
        --------
        statsmodels.stats.outliers_influence.MLEInfluence
        """
        from statsmodels.stats.outliers_influence import MLEInfluence

        return MLEInfluence(self)

    def get_diagnostic(self, y_max=None):
        """
        Get instance of class with specification and diagnostic methods

        experimental, API of Diagnostic classes will change

        Returns
        -------
        PoissonDiagnostic instance
            The instance has methods to perform specification and diagnostic
            test and plots

        See Also
        --------
        statsmodels.discrete.diagnostic.PoissonDiagnostic
        """
        from statsmodels.discrete.diagnostic import PoissonDiagnostic

        return PoissonDiagnostic(self, y_max=y_max)


class L1PoissonResults(L1CountResults, PoissonResults):
    pass


class L1NegativeBinomialResults(L1CountResults, NegativeBinomialResults):
    pass


class L1GeneralizedPoissonResults(L1CountResults, GeneralizedPoissonResults):
    pass


class OrderedResults(DiscreteResults):
    __doc__ = (
        _discrete_results_docs
        % {
            "one_line_description": "A results class for ordered discrete data.",
            "extra_attr": "",
        }
        + """
    .. deprecated:: 0.16.0

       No model of statsmodels.discrete returns this class. Use
       statsmodels.miscmodels.ordinal_model.OrderedModel, which has its own
       results class. It will be removed after statsmodels 0.18 is released.
    """
    )

    def __init__(self, model, mlefit, cov_type="nonrobust", cov_kwds=None, use_t=None):
        warnings.warn(
            "OrderedResults of statsmodels.discrete.discrete_model is not used "
            "by any model. It is deprecated and will be removed after "
            "statsmodels 0.18 is released. Use "
            "statsmodels.miscmodels.ordinal_model.OrderedModel.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        super().__init__(
            model, mlefit, cov_type=cov_type, cov_kwds=cov_kwds, use_t=use_t
        )


class BinaryResults(DiscreteResults):
    __doc__ = _discrete_results_docs % {
        "one_line_description": "A results class for binary data",
        "extra_attr": "",
    }

    def __init__(self, model, mlefit, cov_type="nonrobust", cov_kwds=None, use_t=None):
        super().__init__(
            model, mlefit, cov_type=cov_type, cov_kwds=cov_kwds, use_t=use_t
        )
        # Compute and store the separation diagnostic now, since fittedvalues
        # and model.endog are cleared by remove_data() and summary() must
        # still be able to run afterwards.
        self._separation_etext = self._separation_text()

    def _separation_text(self):
        """Return the warnings about separation for the summary"""
        fittedvalues = self.model.cdf(self.fittedvalues)
        absprederror = np.abs(self.model.endog - fittedvalues)
        predclose_sum = (absprederror < 1e-4).sum()
        predclose_frac = predclose_sum / len(fittedvalues)

        etext = []
        if predclose_sum == len(fittedvalues):  # TODO: nobs?
            wstr = "Complete Separation: The results show that there is "
            wstr += "complete separation or perfect prediction.\n"
            wstr += "In this case the Maximum Likelihood Estimator does "
            wstr += "not exist and the parameters\n"
            wstr += "are not identified."
            etext.append(wstr)
        elif predclose_frac > 0.1:  # TODO: get better diagnosis
            wstr = "Possibly complete quasi-separation: A fraction "
            wstr += f"{predclose_frac:4.2f} of observations can be\n"
            wstr += "perfectly predicted. This might indicate that there "
            wstr += "is complete\nquasi-separation. In this case some "
            wstr += "parameters will not be identified."
            etext.append(wstr)
        return etext

    def pred_table(self, threshold=0.5):
        """
        Prediction table

        Parameters
        ----------
        threshold : float, optional
            Number between 0 and 1. Threshold above which a prediction is
            considered 1 and below which a prediction is considered 0.

        Returns
        -------
        ndarray
            The 2 by 2 array of counts.

        Notes
        -----
        pred_table[i,j] refers to the number of times "i" was observed and
        the model predicted "j". Correct predictions are along the diagonal.
        """
        model = self.model
        actual = model.endog
        pred = np.array(self.predict() > threshold, dtype=float)
        bins = np.array([0, 0.5, 1])
        return np.histogram2d(actual, pred, bins=bins)[0]

    @Appender(DiscreteResults.summary.__doc__)
    def summary(self, yname=None, xname=None, title=None, alpha=0.05, yname_list=None):
        smry = super().summary(yname, xname, title, alpha, yname_list)
        etext = getattr(self, "_separation_etext", None)
        if etext is None:
            # Results pickled by statsmodels 0.14 do not store the diagnostic,
            # which then needs the data, as it did in 0.14
            etext = self._separation_text()
        if etext:
            smry.add_extra_txt(etext)
        return smry

    @cache_readonly
    def resid_dev(self):
        """
        Deviance residuals

        Deviance residuals are defined

        .. math:: d_j = \\pm\\left(2\\left[Y_j\\ln\\left(\\frac{Y_j}{M_jp_j}\\right) + (M_j - Y_j\\ln\\left(\\frac{M_j-Y_j}{M_j(1-p_j)} \\right) \\right] \\right)^{1/2}

        where

        :math:`p_j = cdf(X\\beta)` and :math:`M_j` is the total number of
        observations sharing the covariate pattern :math:`j`.

        For now :math:`M_j` is always set to 1.
        """
        # These are the deviance residuals
        # model = self.model
        endog = self.model.endog
        # exog = model.exog
        # M = # of individuals that share a covariate pattern
        # so M[i] = 2 for i = two share a covariate pattern
        M = 1
        p = self.predict()
        # Y_0 = np.where(exog == 0)
        # Y_M = np.where(exog == M)
        # NOTE: Common covariate patterns are not yet handled
        res = -(1 - endog) * np.sqrt(2 * M * np.abs(np.log(1 - p))) + endog * np.sqrt(
            2 * M * np.abs(np.log(p))
        )
        return res

    @cache_readonly
    def resid_pearson(self):
        """
        Pearson residuals

        Pearson residuals are defined to be

        .. math:: r_j = \\frac{(y - M_jp_j)}{\\sqrt{M_jp_j(1-p_j)}}

        where :math:`p_j=cdf(X\\beta)` and :math:`M_j` is the total number of
        observations sharing the covariate pattern :math:`j`.

        For now :math:`M_j` is always set to 1.
        """
        # Pearson residuals
        # model = self.model
        endog = self.model.endog
        # exog = model.exog
        # M = # of individuals that share a covariate pattern
        # so M[i] = 2 for i = two share a covariate pattern
        # use unique row pattern?
        M = 1
        p = self.predict()
        return (endog - M * p) / np.sqrt(M * p * (1 - p))

    @cache_readonly
    def resid_response(self):
        """
        The response residuals

        Response residuals are defined to be

        .. math:: y - p

        where :math:`p=cdf(X\\beta)`.
        """
        return self.model.endog - self.predict()


class LogitResults(BinaryResults):
    __doc__ = _discrete_results_docs % {
        "one_line_description": "A results class for Logit Model",
        "extra_attr": "",
    }

    @cache_readonly
    def resid_generalized(self):
        """
        Generalized residuals

        The generalized residuals for the Logit model are defined

        .. math:: y - p

        where :math:`p=cdf(X\\beta)`. This is the same as the `resid_response`
        for the Logit model.
        """
        # Generalized residuals
        return self.model.endog - self.predict()

    def get_influence(self):
        """
        Get an instance of MLEInfluence with influence and outlier measures

        Returns
        -------
        infl : MLEInfluence instance
            The instance has methods to calculate the main influence and
            outlier measures as attributes.

        See Also
        --------
        statsmodels.stats.outliers_influence.MLEInfluence
        """
        from statsmodels.stats.outliers_influence import MLEInfluence

        return MLEInfluence(self)


class ProbitResults(BinaryResults):
    __doc__ = _discrete_results_docs % {
        "one_line_description": "A results class for Probit Model",
        "extra_attr": "",
    }

    @cache_readonly
    def resid_generalized(self):
        """
        Generalized residuals

        The generalized residuals for the Probit model are defined

        .. math:: y\\frac{\\phi(X\\beta)}{\\Phi(X\\beta)}-(1-y)\\frac{\\phi(X\\beta)}{1-\\Phi(X\\beta)}
        """
        # generalized residuals
        model = self.model
        endog = model.endog
        XB = self.predict(which="linear")
        pdf = model.pdf(XB)
        cdf = model.cdf(XB)
        return endog * pdf / cdf - (1 - endog) * pdf / (1 - cdf)


class L1BinaryResults(BinaryResults):
    __doc__ = _discrete_results_docs % {
        "one_line_description": "Results instance for binary data fit by l1 regularization",
        "extra_attr": _l1_results_attr,
    }

    def __init__(self, model, bnryfit):
        super().__init__(model, bnryfit)
        # self.trimmed is a boolean array with T/F telling whether or not that
        # entry in params has been set zero'd out.
        self.trimmed = bnryfit.mle_retvals["trimmed"]
        self.nnz_params = int((~self.trimmed).sum())
        self.df_model = self.nnz_params - 1
        self.df_resid = float(self.model.endog.shape[0] - self.nnz_params)


_predict_params = Docstring(base.Results.predict.__doc__).extract_parameters(
    ["exog", "transform", "*args", "**kwargs"], indent=8
)
# The Notes of the base class are not part of the docstring of predict below
if _predict_params is not None:
    # None if the docstrings are stripped, python -OO
    _predict_params = _predict_params.replace(" see Notes below.", "")


class MultinomialResults(DiscreteResults):
    __doc__ = _discrete_results_docs % {
        "one_line_description": "A results class for multinomial data",
        "extra_attr": "",
    }

    def __init__(self, model, mlefit):
        super().__init__(model, mlefit)
        self.J = model.J
        self.K = model.K

    @staticmethod
    def _maybe_convert_ynames_int(ynames):
        # see if they're integers
        issue_warning = False
        msg = (
            "endog contains values are that not int-like. Uses string "
            "representation of value. Use integer-valued endog to "
            "suppress this warning."
        )
        for i in ynames:
            try:
                if ynames[i] % 1 == 0:
                    ynames[i] = str(int(ynames[i]))
                else:
                    issue_warning = True
                    ynames[i] = str(ynames[i])
            except TypeError:
                ynames[i] = str(ynames[i])
        if issue_warning:
            warnings.warn(
                msg, SpecificationWarning, stacklevel=_stacklevel_outside_statsmodels()
            )

        return ynames

    def _get_endog_name(self, yname, yname_list, all=False):
        """
        If all is False, the first variable name is dropped
        """
        model = self.model
        if yname is None:
            yname = model.endog_names
        if yname_list is None:
            ynames = model._ynames_map
            ynames = self._maybe_convert_ynames_int(ynames)
            # use range below to ensure sortedness
            ynames = [ynames[key] for key in range(int(model.J))]
            ynames = [f"{yname}={name}" for name in ynames]
            if not all:
                yname_list = ynames[1:]  # assumes first variable is dropped
            else:
                yname_list = ynames
        return yname, yname_list

    def pred_table(self):
        """
        Returns the J x J prediction table.

        Returns
        -------
        ndarray
            The J by J array of counts.

        Notes
        -----
        pred_table[i,j] refers to the number of times "i" was observed and
        the model predicted "j". Correct predictions are along the diagonal.
        """
        ju = self.model.J - 1  # highest index
        # these are the actual, predicted indices
        # idx = lzip(self.model.endog, self.predict().argmax(1))
        bins = np.concatenate(([0], np.linspace(0.5, ju - 0.5, ju), [ju]))
        pred = self.model.predict(self.params).argmax(1)
        return np.histogram2d(self.model.endog, pred, bins=bins)[0]

    @cache_readonly
    def bse(self):
        bse = np.sqrt(np.diag(self.cov_params()))
        return bse.reshape(self.params.shape, order="F")

    @cache_readonly
    def _k_params_ic(self):
        # df_model excludes the constant of each of the J - 1 equations
        return self.df_model + self.model.J - 1

    def conf_int(self, alpha=0.05):
        """
        Compute the confidence interval of the fitted parameters.

        Parameters
        ----------
        alpha : float, optional
            The significance level for the confidence interval, i.e., the
            default alpha = .05 returns a 95% confidence interval.

        Returns
        -------
        ndarray
            Array with shape (J - 1, K, 2). The first axis are the equations,
            the second the explanatory variables, and the last has the lower
            and upper bound of the interval.
        """
        confint = super(DiscreteResults, self).conf_int(alpha=alpha)
        return confint.transpose(2, 0, 1)

    @Substitution(predict_params=_predict_params)
    def predict(self, exog=None, transform=True, *args, **kwargs):
        """
        Predict the outcome probabilities, or other quantities, for exog

        Calls ``self.model.predict`` with ``self.params`` as the first argument.

        Parameters
        ----------
%(predict_params)s

        Returns
        -------
        ndarray or DataFrame
            An ndarray of shape (nobs, J) is returned for explicitly supplied
            ``exog`` that is not a pandas object. If ``exog`` is a DataFrame, or
            if the model was fit using a formula and ``exog`` is a DataFrame
            or a dict, a DataFrame with the row index of ``exog`` is
            returned. If ``exog`` is omitted, the model was fit with pandas
            data (``endog`` or ``exog``) or with a formula and the option
            ``future.pandas_predict`` is True, a DataFrame with the training
            row index is returned (0, 1, ..., nobs - 1 if the formula was
            used with a dict or a recarray). If ``exog`` is omitted and the
            option is False, or the model was fit with NumPy data and no
            formula, an ndarray is returned.
            The columns of the DataFrame are the categories of the
            endogenous variable in the order of the columns of ``wendog`` and
            of ``names``, so that the first column is the reference category.

        Notes
        -----
        The columns of the returned DataFrame are the categories as they are
        in ``endog``, for example integers, floats, booleans or strings, and
        not their string representation. This differs from ``names``, which
        are always strings. Integer valued floats are converted to integers
        if they can be represented exactly. The levels of a factor in R, and
        so the labels of the columns of the predicted probabilities of
        ``nnet::multinom``, are always strings.

        .. versionchanged:: 0.16.0

           The columns of the returned DataFrame are the categories of
           ``endog``. In previous versions they were 0, 1, ..., J - 1.
           With the option ``future.pandas_predict``, and in statsmodels
           0.18, in-sample predictions from models fit with pandas data or a
           formula are a DataFrame instead of an ndarray.

        .. deprecated:: 0.16.0

           An ndarray for the data of a model with pandas data or a formula
           gives a ``FutureWarning``.
        """
        pred = super().predict(exog, transform, *args, **kwargs)
        if exog is None:
            index = self.model.data.row_labels
            if index is not None:
                # labels of rows that were dropped, which the wrapper of the
                # results cannot match to the predictions
                dropped = len(index) != len(pred)
                if get_option("future.pandas_predict"):
                    if dropped:
                        index = index.delete(self.model.data.missing_row_idx)
                    pred = DataFrame(pred, index=index)
                elif dropped:
                    # in the other cases the wrapper warns
                    wrap._warn_predict_array()
        categories = getattr(self.model, "_endog_categories", None)
        if isinstance(pred, DataFrame) and categories is not None:
            # label the columns with the endog categories, see GH 4804
            pred.columns = categories
        return pred

    def get_prediction(self):
        """Not implemented for Multinomial"""
        raise NotImplementedError

    def margeff(self):
        raise NotImplementedError("Use get_margeff instead")

    @cache_readonly
    def resid_response(self):
        """
        The response residuals

        Response residuals are defined to be

        .. math:: y - p

        where :math:`y` is the nobs x J indicator matrix of the observed
        categories and :math:`p` are the predicted probabilities. The
        residuals are a nobs x J array.

        .. versionchanged:: 0.16.0

           A DataFrame with pandas data, with the columns of ``predict``. It
           was an array.
        """
        # `endog` holds the 1-dim category codes for the multinomial models,
        # so the base class version does not conform with `predict`. `wendog`
        # is the indicator matrix of the observed categories, which does.
        return self.model.wendog - self.model.predict(self.params)

    @cache_readonly
    def resid_misclassified(self):
        """
        Residuals indicating which observations are misclassified.

        The residuals for the multinomial model are defined as

        .. math:: argmax(y_i) \\neq argmax(p_i)

        where :math:`argmax(y_i)` is the index of the category for the
        endogenous variable and :math:`argmax(p_i)` is the index of the
        predicted probabilities for each category. That is, the residual
        is a binary indicator that is 0 if the category with the highest
        predicted probability is the same as that of the observed variable
        and 1 otherwise.
        """
        # it's 0 or 1 - 0 for correct prediction and 1 for a missed one
        pred = self.model.predict(self.params).argmax(1)
        return (self.model.wendog.argmax(1) != pred).astype(float)

    def summary2(self, alpha=0.05, float_format="%.4f"):
        """
        Experimental function to summarize regression results

        Parameters
        ----------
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
        """

        from statsmodels.iolib import summary2

        smry = summary2.Summary()
        smry.add_dict(summary2.summary_model(self))
        # One data frame per value of endog
        eqn = self.params.shape[1]
        confint = self.conf_int(alpha)
        # the equations are those of the categories after the reference
        _, yname_list = self._get_endog_name(None, None)
        for i in range(eqn):
            coefs = summary2.summary_params(
                (
                    self,
                    self.params[:, i],
                    self.bse[:, i],
                    self.tvalues[:, i],
                    self.pvalues[:, i],
                    confint[i],
                ),
                alpha=alpha,
                use_t=self.use_t,
            )
            # Header must show value of endog
            level_str = yname_list[i]
            coefs[level_str] = coefs.index
            coefs = coefs.iloc[:, [-1, 0, 1, 2, 3, 4, 5]]
            smry.add_df(coefs, index=False, header=True, float_format=float_format)
            smry.add_title(results=self)
        return smry


class L1MultinomialResults(MultinomialResults):
    __doc__ = _discrete_results_docs % {
        "one_line_description": "A results class for multinomial data fit by l1 regularization",
        "extra_attr": _l1_results_attr,
    }

    def __init__(self, model, mlefit):
        super().__init__(model, mlefit)
        # self.trimmed is a boolean array with T/F telling whether or not that
        # entry in params has been set zero'd out.
        self.trimmed = mlefit.mle_retvals["trimmed"]
        self.nnz_params = int((~self.trimmed).sum())

        # Note: J-1 constants
        self.df_model = self.nnz_params - (self.model.J - 1)
        self.df_resid = float(self.model.endog.shape[0] - self.nnz_params)


# Results Wrappers


class _DiscreteResultsWrapper(lm.RegressionResultsWrapper):
    _attrs = {
        "im_ratio": "cov",
        "resid_pearson": "rows",
        "resid_response": "rows",
    }
    _wrap_attrs = wrap.union_dicts(lm.RegressionResultsWrapper._wrap_attrs, _attrs)


class OrderedResultsWrapper(_DiscreteResultsWrapper):
    pass


wrap.populate_wrapper(OrderedResultsWrapper, OrderedResults)


class CountResultsWrapper(_DiscreteResultsWrapper):
    pass


wrap.populate_wrapper(CountResultsWrapper, CountResults)


class NegativeBinomialResultsWrapper(_DiscreteResultsWrapper):
    pass


wrap.populate_wrapper(NegativeBinomialResultsWrapper, NegativeBinomialResults)


class NegativeBinomialPResultsWrapper(_DiscreteResultsWrapper):
    pass


wrap.populate_wrapper(NegativeBinomialPResultsWrapper, NegativeBinomialPResults)


class GeneralizedPoissonResultsWrapper(_DiscreteResultsWrapper):
    pass


wrap.populate_wrapper(GeneralizedPoissonResultsWrapper, GeneralizedPoissonResults)


class PoissonResultsWrapper(_DiscreteResultsWrapper):
    pass


wrap.populate_wrapper(PoissonResultsWrapper, PoissonResults)


class L1CountResultsWrapper(_DiscreteResultsWrapper):
    pass


class L1PoissonResultsWrapper(_DiscreteResultsWrapper):
    pass


wrap.populate_wrapper(L1PoissonResultsWrapper, L1PoissonResults)


class L1NegativeBinomialResultsWrapper(_DiscreteResultsWrapper):
    pass


wrap.populate_wrapper(L1NegativeBinomialResultsWrapper, L1NegativeBinomialResults)


class L1GeneralizedPoissonResultsWrapper(_DiscreteResultsWrapper):
    pass


wrap.populate_wrapper(L1GeneralizedPoissonResultsWrapper, L1GeneralizedPoissonResults)


class BinaryResultsWrapper(_DiscreteResultsWrapper):
    _attrs = {
        "resid_dev": "rows",
        "resid_generalized": "rows",
    }
    _wrap_attrs = wrap.union_dicts(_DiscreteResultsWrapper._wrap_attrs, _attrs)


wrap.populate_wrapper(BinaryResultsWrapper, BinaryResults)


class L1BinaryResultsWrapper(BinaryResultsWrapper):
    pass


wrap.populate_wrapper(L1BinaryResultsWrapper, L1BinaryResults)


class MultinomialResultsWrapper(_DiscreteResultsWrapper):
    _attrs = {
        "fittedvalues": "categories",
        "resid_misclassified": "rows",
        "resid_pearson": "categories",
        "resid_response": "categories",
    }
    _wrap_attrs = wrap.union_dicts(_DiscreteResultsWrapper._wrap_attrs, _attrs)
    _methods = {"conf_int": "multivariate_confint"}
    _wrap_methods = wrap.union_dicts(
        lm.RegressionResultsWrapper._wrap_methods, _methods
    )


wrap.populate_wrapper(MultinomialResultsWrapper, MultinomialResults)


class L1MultinomialResultsWrapper(MultinomialResultsWrapper):
    pass


wrap.populate_wrapper(L1MultinomialResultsWrapper, L1MultinomialResults)
