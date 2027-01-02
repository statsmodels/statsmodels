# TODO: Determine which tests are valid for GLSAR, and under what conditions
# TODO: GLS: add options Iterative GLS, for iterative fgls if sigma is None
# TODO: GLS: default if sigma is none should be two-step GLS
"""
This module implements standard regression models:

Generalized Least Squares (GLS)
Ordinary Least Squares (OLS)
Weighted Least Squares (WLS)
Generalized Least Squares with autoregressive error terms GLSAR(p)

Models are specified with an endogenous response variable and an
exogenous design matrix and are fit using their `fit` method.

Subclasses that have more complicated covariance matrices
should write over the 'whiten' method as the fit method
prewhitens the response by calling 'whiten'.

General reference for regression models:

D. C. Montgomery and E.A. Peck. "Introduction to Linear Regression
    Analysis." 2nd. Ed., Wiley, 1992.

Econometrics references for regression models:

R. Davidson and J.G. MacKinnon.  "Econometric Theory and Methods," Oxford,
    2004.

W. Green.  "Econometric Analysis," 5th ed., Pearson, 2003.
"""
from __future__ import annotations

from statsmodels.compat.numpy import inplace_reshape
from statsmodels.compat.python import lrange, lzip

from typing import TYPE_CHECKING, Literal, NamedTuple
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.linalg import cho_solve, cholesky, toeplitz
from scipy.linalg.lapack import get_lapack_funcs

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.base.elastic_net import _match_alpha
import statsmodels.base.model as base
import statsmodels.base.wrapper as wrap
from statsmodels.emplike.descriptive import _inside_hull
from statsmodels.emplike.elregress import (
    _ELRegOpts,
    _param_units,
    _subset_impossible,
    _subset_starts,
)

# need import in module instead of lazily to copy `__doc__`
from statsmodels.regression._prediction import PredictionResults
from statsmodels.tools._decorators import (
    _returns_python_scalars,
    cache_readonly,
    cache_writable,
)
from statsmodels.tools._lstsq import (
    ScaledLstsq,
    column_scaled_rank,
    default_rcond,
)
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    float_like,
    int_like,
    is_bool_like,
    is_int_like,
    string_like,
)
from statsmodels.tools._validation.validation import _to_float
from statsmodels.tools.docstring_helpers import Appender
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    InvalidTestWarning,
    MissingDataError,
    SingularMatrixWarning,
    _stacklevel_outside_statsmodels,
)

from . import _prediction as pred

if TYPE_CHECKING:
    from collections.abc import Sequence

    from statsmodels.tools.typing import Float64Array

__docformat__ = "restructuredtext en"

__all__ = [
    "GLS",
    "GLSAR",
    "OLS",
    "WLS",
    "BetaCoefficientsResults",
    "CompareLRTestResult",
    "ELTestResult",
    "PredictionResults",
    "RegressionResults",
    "RegressionResultsWrapper",
    "YuleWalkerResult",
]

dtrtri = get_lapack_funcs("trtri", dtype="float64", ilp64="preferred")

_fit_regularized_doc = r"""
        Return a regularized fit to a linear regression model

        Parameters
        ----------
        method : {'elastic_net', 'sqrt_lasso'}, optional
            Either 'elastic_net' or 'sqrt_lasso'.
        alpha : float or array_like, optional
            The penalty weight.  If a scalar, the same penalty weight
            applies to all variables in the model.  If a vector, it
            must have the same length as `params`, and contains a
            penalty weight for each coefficient.  The index of a Series
            is matched to the parameter names, see :ref:`labelled_inputs`.

            .. versionchanged:: 0.16.0

               For the elastic net of OLS with ``L1_wt`` greater than 0, a
               Series whose labels are not integers is matched to the
               parameter names, and a Series with one value is the weight
               of every parameter. Before, both raised an exception.
               For the elastic net with ``L1_wt`` greater than 0, an array
               with one value is the weight of every parameter, as a scalar
               is. Before, it raised an IndexError.
        L1_wt : float, optional
            The fraction of the penalty given to the L1 penalty term.
            Must be between 0 and 1 (inclusive).  If 0, the fit is a
            ridge fit, if 1 it is a lasso fit.
        start_params : array_like, optional
            Starting values for ``params``.
        profile_scale : bool, optional
            If True the penalized fit is computed using the profile
            (concentrated) log-likelihood for the Gaussian model.
            Otherwise the fit uses the residual sum of squares.
            With the profile log-likelihood, the elastic net replaces
            ``0.5*RSS/n`` in the objective function by ``log(RSS)/2``.

            .. versionchanged:: 0.16.0

               The elastic net with ``profile_scale=True`` minimizes this
               objective function. Before, the coefficients could be far from
               the minimum, and for WLS and GLS ``alpha`` was multiplied by
               the mean weight, so that the estimates depended on the scale
               of the weights.
        refit : bool, optional
            If True, the model is refit using only the variables that
            have non-zero coefficients in the regularized fit.  The
            refitted model is not regularized.
        **kwargs
            Additional keyword arguments of the estimation method, see Notes.

        Returns
        -------
        statsmodels.base.elastic_net.RegularizedResults
            The regularized results.

        Notes
        -----
        The elastic net uses a combination of L1 and L2 penalties.
        The implementation closely follows the coordinate descent algorithm
        of [FriedmanEtAl2008]_.

        The function that is minimized is:

        .. math::

            0.5*RSS/n + alpha*((1-L1\_wt)*|params|_2^2/2 + L1\_wt*|params|_1)

        where RSS is the usual regression sum of squares, n is the
        sample size, and :math:`|*|_1` and :math:`|*|_2` are the L1 and L2
        norms.

        For WLS and GLS, the RSS is calculated using the whitened endog and
        exog data, and n is replaced by the sum of the weights (WLS) or by
        the sum of the inverse diagonal elements of ``sigma`` (GLS), so that
        an observation with weight 2 counts as two observations with weight 1.

        Every element of ``params`` is penalized, including the coefficient
        of the constant, and the columns of ``exog`` are used as they are.
        Elastic net fits often leave the intercept unpenalized and
        standardize the columns. For OLS, a vector ``alpha`` gives the
        estimates of such a fit, with the same penalty weight ``alpha`` and
        share ``L1_wt`` of the L1 penalty:

        * To leave the constant unpenalized, give it the penalty weight 0.
          If the constant is the first of the ``k`` columns of ``exog``, use
          ``alpha * np.r_[0.0, np.ones(k - 1)]``.
        * To standardize the columns, let ``sd`` be the standard deviations
          of the columns other than the constant, with the divisor ``n``.
          Use the weights ``alpha * np.r_[0.0, sd**2]`` for the ridge
          penalty (``L1_wt=0``) and ``alpha * np.r_[0.0, sd]`` for the lasso
          (``L1_wt=1``). For other values of ``L1_wt``, divide the columns
          of ``exog`` by ``sd``, fit with the weights
          ``alpha * np.r_[0.0, np.ones(k - 1)]`` and divide the estimated
          coefficients other than the constant by ``sd``.

        The estimates agree with those of such a fit up to the convergence
        tolerances of the two algorithms. Fits that also standardize the
        response, fitting ``endog / sd_y`` with the penalty weight
        ``alpha / sd_y`` and multiplying the coefficients by ``sd_y``, where
        ``sd_y`` is the standard deviation of ``endog`` with the divisor
        ``n``, divide the weight of the L2 penalty, ``(1 - L1_wt) * alpha``,
        by ``sd_y`` and leave that of the L1 penalty unchanged.

        Post-estimation results are based on the same data used to
        select variables, hence may be subject to overfitting biases.

        The elastic_net method uses the following keyword arguments:

        maxiter : int
            Maximum number of iterations
        cnvrg_tol : float
            Convergence threshold for line searches
        zero_tol : float
            Coefficients below this threshold are treated as zero.

        The square root lasso approach is a variation of the Lasso
        that is largely self-tuning (the optimal tuning parameter
        does not depend on the standard deviation of the regression
        errors).  If the errors are Gaussian, the tuning parameter
        can be taken to be

        alpha = 1.1 * np.sqrt(n) * norm.ppf(1 - 0.05 / (2 * p))

        where n is the sample size and p is the number of predictors.

        The function that the square root lasso minimizes is:

        .. math::

            \sqrt{RSS/n} + \sum_j alpha_j |params_j| / n

        For WLS and GLS, the RSS is calculated using the whitened endog and
        exog data and the n under the square root is replaced by the sum of
        the weights (WLS) or of the inverse diagonal elements of ``sigma``
        (GLS), as for the elastic net. Multiplying all weights by a constant
        does not change the estimates, and WLS with unit weights is OLS.

        .. versionchanged:: 0.16.0

           For WLS and GLS, the square root lasso scales ``alpha`` by the
           square root of the mean weight. Before, it used the scaling of
           the elastic net, the mean weight itself, so the estimates changed
           when all weights were multiplied by a constant. A vector ``alpha``
           is the penalty weight of each coefficient. Before, it raised an
           error.

        The square root lasso uses the following keyword arguments:

        zero_tol : float
            Coefficients below this threshold are treated as zero.

        The cvxopt module is required to estimate a model using the square
        root lasso.

        The implementation is based on [FriedmanEtAl2008]_ and
        [BelloniEtAl2011]_.

        References
        ----------
        .. [FriedmanEtAl2008] Friedman, Hastie, Tibshirani (2008).
           Regularization paths for generalized linear models via coordinate
           descent.  Journal of Statistical Software 33(1), 1-22 Feb 2010.

        .. [BelloniEtAl2011] A Belloni, V Chernozhukov, L Wang (2011).
           Square-root Lasso: pivotal recovery of sparse signals via conic
           programming. Biometrika 98(4), 791-806.
           https://arxiv.org/pdf/1009.5689.pdf
        """


def _get_sigma(sigma, nobs):
    """
    Validate sigma and compute the inverse of its Cholesky decomposition

    Handles dimensions and checks integrity of `sigma` for use in GLS.
    If sigma is None, returns None, None. Otherwise returns sigma,
    cholsigmainv.

    Parameters
    ----------
    sigma : None, scalar, 1d array_like or 2d array_like
        The weighting matrix of the covariance. See GLS for a description.
    nobs : int
        The number of observations.

    Returns
    -------
    sigma : ndarray or None
        The array or matrix `sigma` used to define the covariance, or None
        if `sigma` is None.
    cholsigmainv : ndarray or None
        The inverse of the Cholesky decomposition of `sigma`, or None if
        `sigma` is None.
    """
    if sigma is None:
        return None, None
    sigma = array_like(
        sigma, "sigma", dtype=np.floating, mindim=None, allow_complex=False
    ).squeeze()
    if sigma.ndim == 0:
        sigma = np.repeat(sigma, nobs)
    if sigma.ndim == 1:
        if sigma.shape != (nobs,):
            raise ValueError(
                f"Sigma must be a scalar, 1d of length {nobs} or a 2d "
                f"array of shape {nobs} x {nobs}"
            )
        cholsigmainv = 1 / np.sqrt(sigma)
    else:
        if sigma.shape != (nobs, nobs):
            raise ValueError(
                f"Sigma must be a scalar, 1d of length {nobs} or a 2d "
                f"array of shape {nobs} x {nobs}"
            )
        # The Cholesky factorization would raise a ValueError first, before
        # the check of the data in RegressionModel
        if not np.isfinite(sigma).all():
            raise MissingDataError("sigma contains inf or nans")
        cholsigmainv, info = dtrtri(
            cholesky(sigma, lower=True), lower=True, overwrite_c=True
        )
        if info > 0:
            raise np.linalg.LinAlgError(
                "Cholesky decomposition of sigma yields a singular matrix"
            )
        elif info < 0:
            raise ValueError(f"Invalid input to dtrtri (info = {info:d})")
    return sigma, cholsigmainv


def _sigma_2d_drop_nan(sigma):
    """
    Prepare a 2-d sigma with nan for ``missing="drop"``

    Parameters
    ----------
    sigma : ndarray
        The nobs x nobs sigma, with nan on the diagonal for the
        observations that are missing.

    Returns
    -------
    sigma : ndarray
        `sigma` with nan in the whole row of each observation whose
        diagonal element is nan and 0 in the rest of its column, so that the
        data handling, which drops the rows of 2-d arrays that contain nan,
        drops these observations and their rows and columns of `sigma`.
    cholsigmainv : ndarray
        A placeholder of zeros with the shape of `sigma`. GLS replaces it
        with the inverse Cholesky factor of the block of `sigma` that
        remains.
    """
    missing = np.isnan(np.diag(sigma))
    keep = ~missing
    if np.isnan(sigma[np.ix_(keep, keep)]).any():
        raise MissingDataError(
            "sigma contains nan in the rows or columns of observations whose "
            "variance, the diagonal of sigma, is not nan"
        )
    sigma = sigma.copy()
    sigma[:, missing] = 0.0
    sigma[missing, :] = np.nan
    return sigma, np.zeros_like(sigma)


class RegressionModel(base.LikelihoodModel):
    """
    Base class for linear regression models. Should not be directly called.

    Intended for subclassing. A subclass implements ``whiten``.

    Parameters
    ----------
    endog : array_like
        A 1-d endogenous response variable. The dependent variable.
    exog : array_like
        A nobs x k array where `nobs` is the number of observations and `k`
        is the number of regressors.
    **kwargs
        Keyword arguments of :class:`statsmodels.base.model.Model`, for
        example ``missing`` and ``hasconst``, and extra data arrays such as
        ``weights`` or ``sigma`` that are stored as attributes of the model.
    """

    # Class-level defaults for the attributes read by the results classes.
    # Models unpickled from releases that did not set these in __init__ (and
    # subclasses that skip RegressionModel.__init__) fall back to these.
    weights: Float64Array | None = None
    sigma: Float64Array | None = None

    def __init__(self, endog, exog, **kwargs):
        # set via kwargs by WLS/GLS in _handle_data, None otherwise
        self.weights: Float64Array | None = None
        self.sigma: Float64Array | None = None
        super().__init__(endog, exog, **kwargs)
        self._data_attr.extend(["_pinv_wexog", "wendog", "wexog", "weights"])
        self._check_finite()
        if (
            isinstance(self, (GLS, WLS))
            and np.ndim(self.endog) == 2
            and self.endog.shape[1] > 1
        ):
            warnings.warn(
                "endog with more than one column is deprecated and will "
                "raise a ValueError after statsmodels 0.18 is released. Fit "
                "one model for each column instead.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

    def _check_finite(self):
        """
        Raise a MissingDataError if the data contain inf or nan

        The check is made on the data that the model uses, so that rows with
        nan that were removed by ``missing="drop"`` are not checked. inf is
        never removed. Without the check a non-finite value does not raise
        until the model is fit, where it raises a LinAlgError or returns
        parameters that are all nan.
        """
        for name in ("endog", "exog", "weights", "sigma"):
            value = getattr(self, name, None)
            if value is not None and not np.isfinite(value).all():
                raise MissingDataError(f"{name} contains inf or nans")

    def initialize(self):
        """Initialize model components"""
        self.wexog = self.whiten(self.exog)
        self.wendog = self.whiten(self.endog)
        # overwrite nobs from class Model:
        self.nobs = float(self.wexog.shape[0])

        self._df_model = None
        self._df_resid = None
        # set by fit, None until the model has been fit
        self.rank: int | None = None
        self.pinv_wexog: Float64Array | None = None
        # True after fit(method="chol"): pinv_wexog is computed on first access
        self._pinv_wexog_lazy = False
        self.normalized_cov_params: Float64Array | None = None
        self.wexog_singular_values: Float64Array | None = None
        self.effects: Float64Array | None = None  # only set by fit(method="qr")

    @property
    def pinv_wexog(self) -> Float64Array | None:
        """
        The p x n Moore-Penrose pseudoinverse of the whitened design matrix.

        It is computed in ``fit`` with ``method="pinv"`` or ``method="qr"``.
        With ``method="chol"`` it is not needed for the estimation and is
        only computed, as ``normalized_cov_params @ wexog.T``, when it is
        first used, for example by a heteroscedasticity robust covariance or
        by influence measures. It is None before the model has been fit.
        """
        state = self.__dict__
        pinv_wexog = state.get("_pinv_wexog", state.get("pinv_wexog"))
        if pinv_wexog is None and state.get("_pinv_wexog_lazy", False):
            wexog = state.get("wexog")
            normalized_cov_params = state.get("normalized_cov_params")
            if wexog is not None and normalized_cov_params is not None:
                pinv_wexog = normalized_cov_params @ wexog.T
                self._pinv_wexog = pinv_wexog
        return pinv_wexog

    @pinv_wexog.setter
    def pinv_wexog(self, value):
        self._pinv_wexog = value

    @pinv_wexog.deleter
    def pinv_wexog(self):
        self._pinv_wexog = None

    @property
    def df_model(self):
        """
        The model degree of freedom.

        The dof is defined as the rank of the regressor matrix minus 1 if a
        constant is included. Before the model is fit, the rank is computed
        from the whitened regressors by the rule used in ``fit``, and it does
        not fix the value used by ``fit``.

        .. versionchanged:: 0.16.0

           Before the model is fit, the rank is decided on the whitened
           regressors with columns scaled to unit norm, as in ``fit``, and
           reading this property no longer sets the value used by ``fit``.
        """
        if self._df_model is None:
            return float(self._rank_before_fit() - self.k_constant)
        return self._df_model

    @df_model.setter
    def df_model(self, value):
        self._df_model = value

    @property
    def df_resid(self):
        """
        The residual degree of freedom.

        The dof is defined as the number of observations minus the rank of
        the regressor matrix. Before the model is fit, the rank is computed
        from the whitened regressors by the rule used in ``fit``, and it does
        not fix the value used by ``fit``.

        .. versionchanged:: 0.16.0

           Before the model is fit, the rank is decided on the whitened
           regressors with columns scaled to unit norm, as in ``fit``, and
           reading this property no longer sets the value used by ``fit``.
        """
        if self._df_resid is None:
            return self.nobs - self._rank_before_fit()
        return self._df_resid

    @df_resid.setter
    def df_resid(self, value):
        self._df_resid = value

    def _rank_before_fit(self):
        # The rank by the rule of fit, set by fit and cached here until then
        if self.rank is None:
            self.rank = column_scaled_rank(self.wexog)
        return self.rank

    def whiten(self, x):
        """
        Whiten method that must be overwritten by individual models.

        Parameters
        ----------
        x : array_like
            Data to be whitened.

        """
        raise NotImplementedError("Subclasses must implement.")

    def _fit_normal_equations(self):
        """
        Estimate the parameters by solving the normal equations.

        Returns
        -------
        ndarray or None
            The parameter estimates, or None if the whitened regressors are
            collinear or too close to collinear for the normal equations.
            In that case nothing is changed and a ``SingularMatrixWarning``
            is raised. Otherwise ``normalized_cov_params``,
            ``wexog_singular_values`` and ``rank`` are set from the Cholesky
            factor of ``wexog.T @ wexog`` and ``pinv_wexog`` is computed from
            them when it is first accessed.

        Notes
        -----
        The regressors are checked column by column in the order of the
        Cholesky factorization: a column is treated as collinear with the
        preceding columns if its norm after projecting out the preceding
        columns is less than ``tol = 1e-7`` times its own norm. A column that
        is a linear combination of other columns always makes one of the
        pivots of the factorization that small, or the factorization fail.
        """
        tol = 1e-7
        wexog = self.wexog
        k_vars = wexog.shape[1]
        # For an array X, X.T @ X uses the symmetric rank-k update of BLAS,
        # so no n x k temporary array is created.
        xtx = wexog.T @ wexog
        xty = wexog.T @ self.wendog
        try:
            chol = cholesky(xtx, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            chol = None
        if chol is None or np.any(np.diag(chol) < tol * np.sqrt(np.diag(xtx))):
            warnings.warn(
                "The design matrix is collinear or nearly collinear, so the "
                "normal equations cannot be solved accurately. Using pinv.",
                SingularMatrixWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            return None

        # (X'X)^{-1} from the Cholesky factor
        normalized_cov_params = cho_solve(
            (chol, True), np.eye(k_vars), check_finite=False
        )
        self.normalized_cov_params = (
            normalized_cov_params + normalized_cov_params.T
        ) / 2
        # X'X = L L', so the singular values of wexog are those of the
        # Cholesky factor. Only used for the condition number in the summary.
        self.wexog_singular_values = np.linalg.svd(chol, compute_uv=False)
        self.rank = k_vars
        self.pinv_wexog = None
        self._pinv_wexog_lazy = True
        return cho_solve((chol, True), xty, check_finite=False)

    def fit(
            self,
            method: Literal["pinv", "qr", "chol"] = "pinv",
            cov_type: Literal[
                "nonrobust",
                "fixed scale",
                "HC0",
                "HC1",
                "HC2",
                "HC3",
                "HAC",
                "hac-panel",
                "hac-groupsum",
                "cluster",
                "cluster-jk",
                "cluster-crv3",
            ] = "nonrobust",
            cov_kwds=None,
            use_t: bool | None = None,
            **kwargs
    ):
        """
        Full fit of the model.

        The results include an estimate of covariance matrix, (whitened)
        residuals and an estimate of scale.

        Parameters
        ----------
        method : {'pinv', 'qr', 'chol'}, optional
            The method used to solve the least squares problem. "pinv" uses
            the Moore-Penrose pseudoinverse of the whitened design matrix.
            "qr" uses the QR factorization of the whitened design matrix
            followed by the SVD of the R factor. Both return the minimum-norm
            solution and use the same rank rule. "chol" uses the Cholesky
            factorization of the cross product matrix of the whitened design
            matrix to solve the normal equations. See Notes for the
            differences between the methods.

            .. versionadded:: 0.16.0

               The ``"chol"`` method.
        cov_type : str, optional
            See `regression.linear_model.RegressionResults` for a description
            of the available covariance estimators.
        cov_kwds : dict, optional
            See `linear_model.RegressionResults.get_robustcov_results` for a
            description required keywords for alternative covariance
            estimators.

            .. deprecated:: 0.16.0

               Keywords with ``cov_type="nonrobust"``, which have no effect,
               give a ``FutureWarning``. They will raise a ``TypeError`` in
               statsmodels 0.18.
        use_t : bool, optional
            Flag indicating to use the Student's t distribution when computing
            p-values.  Default behavior depends on cov_type. See
            `linear_model.RegressionResults.get_robustcov_results` for
            implementation details.
        **kwargs
            Not used by the estimation. OLS ignores them and WLS, GLS and
            GLSAR store them as attributes of the results. The keywords of
            ``LikelihoodModel.fit`` (``start_params``, ``maxiter``,
            ``full_output``, ``disp``, ``fargs``, ``callback``, ``retall`` and
            ``skip_hessian``), which generic code passes to the fit of any
            model, are accepted and not used.

            .. deprecated:: 0.16.0

               Other keyword arguments raise a ``FutureWarning``. They will
               raise a ``TypeError`` after statsmodels 0.18 is released.

        Returns
        -------
        RegressionResults
            The model estimation results.

        See Also
        --------
        RegressionResults
            The results container.
        RegressionResults.get_robustcov_results
            A method to change the covariance estimator used when fitting the
            model.

        Notes
        -----
        By default, the fit method uses the pseudoinverse of the
        design/exogenous variables to solve the least squares minimization.

        ``method="pinv"`` computes the pseudoinverse of the n x k whitened
        design matrix from the singular value decomposition of the design
        with its columns scaled to unit norm. It supports a rank-deficient
        design, with a ``SingularMatrixWarning`` that the parameters are not
        uniquely determined.

        ``method="qr"`` computes the QR factorization of the n x k whitened
        design matrix with its columns scaled to unit norm, followed by the
        SVD of the k x k R factor. It returns the same minimum-norm solution,
        covariance and pseudoinverse as "pinv", and also stores the
        ``effects`` used by ``anova_lm``.

        For "pinv" and "qr", a singular value of the design with its columns
        scaled to unit norm is treated as zero if it is at most
        ``max(nobs, k) * eps`` times the largest singular value, where ``eps``
        is the machine precision. This is the rule of
        ``numpy.linalg.matrix_rank`` applied to the scaled design, so the rank
        does not depend on the units of the regressors. The rank, ``rank``,
        is the number of singular values above the cutoff and a
        ``SingularMatrixWarning`` is issued if it is less than the number of
        columns of the design. The parameters, their covariance and
        ``pinv_wexog`` are those of the unscaled design: the minimum-norm
        solution if the design is rank-deficient.

        .. versionchanged:: 0.16.0

           The rank is decided on the design with its columns scaled to unit
           norm, and the parameters are computed from the scaled design, so a
           change of the units of a regressor does not change the rank.

        ``method="chol"`` forms the k x k cross product matrix of the whitened
        regressors and solves the normal equations ``X'X b = X'y`` with its
        Cholesky factor, so the only arrays with the size of the design
        matrix are the data. It is much faster and needs much less memory
        than the other two methods when the number of observations is large
        relative to the number of regressors. The pseudoinverse
        ``pinv_wexog`` is computed from the Cholesky factor when it is first
        used, for example by the heteroscedasticity robust covariance
        estimators or by influence measures. It is an array of the size of
        the design matrix, so the memory advantage is lost when it is needed.
        For example, with 1,000,000 observations and 10 regressors (a design
        matrix of 80 MB) the peak memory of ``fit`` followed by ``bse``,
        measured with ``tracemalloc``, was about 16 MB with the default
        covariance, about 180 MB with ``cov_type="HC0"`` and about 240 MB
        with ``method="pinv"``. The ``"cluster"`` and ``"HAC"`` covariances
        need other arrays of the size of the design matrix (about 90 MB in
        this example).

        **Limitations of "chol".** ``method="chol"`` is less accurate than
        the other two methods and should only be used when speed and memory
        usage are more important than numerical accuracy. Forming ``X'X``
        squares the condition number, so "chol" loses about twice as many
        digits as "pinv" and "qr". The loss depends on the condition number
        of the design after its columns are scaled to unit norm,
        ``np.linalg.cond(X / np.linalg.norm(X, axis=0))``, and not on the
        scales of the columns: the rounding error of the parameters grows
        roughly like the square of this condition number times ``eps``
        instead of the condition number times ``eps`` for "pinv" and "qr".
        In simulated designs with 10,000 observations and 50 regressors, the
        relative error of the parameter vector against the exact least
        squares solution was about:

        - 1e-9 for "chol" and 5e-13 for "pinv" and "qr" at a condition
          number of about 1e4,
        - 2e-6 to 9e-6 for "chol" and 5e-11 for "pinv" and "qr" at about 1e6,
        - 0.02 to 0.1 for "chol" and 5e-9 for "pinv" and "qr" at about 1e8.

        The error of a single coefficient can be much larger than the error
        of the whole vector: at 1e8 the largest relative error of a
        coefficient from "chol" was between 0.6 and 8.

        The typical silent failure of "chol" is a regressor with a large mean
        next to the constant, which is nearly collinear with the constant
        once the columns are scaled. For a regressor with mean 1e6 and
        standard deviation 1, the condition number of the scaled design is
        about 2e6, and with 1,000 observations the slope from "chol" had a
        relative error of up to 3e-3 and the parameters were off by up to
        0.2 standard errors, without a warning, against at most 1e-10 and
        4e-9 with "pinv" and "qr". Center such regressors before the fit, or use
        "pinv" or "qr". Other ill-conditioned designs are nearly collinear
        regressors, polynomial or interaction terms of uncentered variables
        and dummy variables with few observations in a category.

        **Collinearity check and fallback.** The regressors are checked
        column by column: if the norm of a column after projecting out the
        preceding columns is less than 1e-7 times its norm, or if the
        Cholesky factorization fails, the regressors are treated as
        collinear, a ``SingularMatrixWarning`` is raised and the model is
        estimated with "pinv" instead, including its rank rule. Otherwise the
        rank is the number of columns. Unlike a fit that drops an aliased
        column and reports no coefficient for it, the fallback keeps all
        columns and returns the minimum-norm solution of "pinv". This check
        only prevents the factorization from breaking down on (nearly)
        collinear regressors; in the simulation it did not trigger below a
        condition number of about 1e8. It does not trigger for designs that
        are merely ill-conditioned, such as the regressor with a large mean
        above, and it is not a guarantee of accuracy.
        """
        # NOTE: pinv_wexog, normalized_cov_params, wexog_singular_values and
        # rank are recomputed from self.wexog on every call (rather than
        # cached based on whether they already exist) so that the model's
        # state after fit() depends only on the current data, never on
        # which `method` a previous fit() call happened to use.
        method = string_like(
            method, "method", options=("pinv", "qr", "chol"), lower=False
        )
        # The keywords of LikelihoodModel.fit are passed to the fit of any
        # model by generic code such as LikelihoodModel._fit_zeros, MICE and
        # added_variable_resids. GLSAR.iterative_fit passes its history to
        # the results.
        known = {
            "start_params",
            "maxiter",
            "full_output",
            "disp",
            "fargs",
            "callback",
            "retall",
            "skip_hessian",
        }
        if isinstance(self, GLSAR):
            known.add("history")
        unknown = sorted(set(kwargs) - known)
        if unknown:
            names = ", ".join(repr(name) for name in unknown)
            warnings.warn(
                "Unknown keyword arguments passed to fit are deprecated and "
                "will raise a TypeError after statsmodels 0.18 is released: "
                f"{names}.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        # One rank rule for "pinv" and "qr": singular values of the design
        # with columns scaled to unit norm at or below
        # rcond * max(singular values) are zero, see tools._lstsq
        rcond = default_rcond(*self.wexog.shape)
        self._pinv_wexog_lazy = False
        if method == "chol":
            # Solve the normal equations from the Cholesky factor of X'X,
            # GH#9317. Falls back to "pinv" if the regressors are collinear.
            beta = self._fit_normal_equations()
            if beta is None:
                method = "pinv"

        if method == "pinv":
            # SVD of the design with its columns scaled to unit norm, so that
            # the rank does not depend on the units of the regressors
            fact = ScaledLstsq(self.wexog, method="svd")
            pinv_wexog = fact.pinv(rcond)
            self.pinv_wexog = pinv_wexog
            self.normalized_cov_params = np.dot(
                pinv_wexog, np.transpose(pinv_wexog)
            )
            self.wexog_singular_values = fact.singular_values
            self.rank = fact.rank(rcond)

            beta = np.dot(self.pinv_wexog, self.wendog)

        elif method == "qr":
            # QR of the scaled design, then the SVD of R. The covariance comes
            # from the SVD and not from inv(R'R), which squares the condition
            # number
            fact = ScaledLstsq(self.wexog, method="qr")
            self.normalized_cov_params = fact.cov_unscaled(rcond)
            self.wexog_singular_values = fact.singular_values
            self.rank = fact.rank(rcond)
            # Needed for some covariance estimators, see GH #8157
            self.pinv_wexog = fact.pinv(rcond)
            # used in ANOVA
            self.effects = fact.effects(self.wendog)
            beta = fact.solve(self.wendog, rcond)

        if self.rank < self.wexog.shape[1]:
            warnings.warn(
                "The design matrix is rank-deficient. "
                "The model parameters are not uniquely determined.",
                SingularMatrixWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        if self._df_model is None:
            self._df_model = float(self.rank - self.k_constant)
        if self._df_resid is None:
            self.df_resid = self.nobs - self.rank

        if isinstance(self, OLS):
            lfit = OLSResults(
                self,
                beta,
                normalized_cov_params=self.normalized_cov_params,
                cov_type=cov_type,
                cov_kwds=cov_kwds,
                use_t=use_t,
            )
        elif isinstance(self, WLS):
            lfit = WLSResults(
                self,
                beta,
                normalized_cov_params=self.normalized_cov_params,
                cov_type=cov_type,
                cov_kwds=cov_kwds,
                use_t=use_t,
                **kwargs,
            )
        else:
            lfit = RegressionResults(
                self,
                beta,
                normalized_cov_params=self.normalized_cov_params,
                cov_type=cov_type,
                cov_kwds=cov_kwds,
                use_t=use_t,
                **kwargs,
            )
        return RegressionResultsWrapper(lfit)

    def predict(self, params, exog=None):
        """
        Return linear predicted values from a design matrix.

        Parameters
        ----------
        params : array_like
            Parameters of a linear model.
        exog : array_like, optional
            Design / exogenous data. Model exog is used if None.

        Returns
        -------
        ndarray
            An array of fitted values.

        Notes
        -----
        If the model has not yet been fit, params is not optional.

        """
        # JP: this does not look correct for GLMAR
        # SS: it needs its own predict method

        if exog is None:
            exog = self.exog

        return np.dot(_to_float(exog), params)

    def _obs_var_weights(self):
        """
        Inverse relative variances of the observations used in the fit.

        Returns
        -------
        ndarray or None
            ``weights`` for WLS (ones for OLS), ``1 / sigma`` for a scalar or
            1-d GLS `sigma` and ``1 / diag(sigma)`` for a 2-d `sigma`, so that
            the variance of observation i is ``scale / w[i]``. None if the
            model has neither weights nor sigma (for example GLSAR).
        """
        if self.weights is not None:
            return self.weights
        if self.sigma is not None:
            sigma = self.sigma
            return 1.0 / (np.diag(sigma) if sigma.ndim == 2 else sigma)
        return None

    def get_distribution(
        self, params, scale, exog=None, dist_class=None, weights=None
    ):
        """
        Construct a random number generator for the predictive distribution.

        Parameters
        ----------
        params : array_like
            The model parameters (regression coefficients).
        scale : float
            The variance parameter.
        exog : array_like, optional
            The predictor variable matrix.
        dist_class : callable, optional
            A random number generator class.  Must take 'loc' and 'scale'
            as arguments and return a random number generator implementing
            an ``rvs`` method for simulating random values. Defaults to
            ``scipy.stats.norm``. Any distribution of ``scipy.stats`` with
            only a location and a scale parameter, such as
            ``scipy.stats.laplace``, can be used.
        weights : float or array_like, optional
            Weights interpreted as in WLS: the variance of row i is
            ``scale / weights[i]``. A scalar or one weight for each row of
            `exog`. If None (default), the weights of the model are used if
            `exog` is None (``weights`` for WLS, ``1 / sigma`` for GLS with a
            scalar or 1-d `sigma` and ``1 / diag(sigma)`` for a 2-d `sigma`),
            and 1 if `exog` is given.

            .. versionadded:: 0.16.0

        Returns
        -------
        scipy.stats distribution
            Frozen distribution with the predicted values ``exog @ params``
            as location and the square root of ``scale / weights`` as scale,
            with one element for each row of ``exog``. Use the ``rvs`` method
            to generate random values.

        Notes
        -----
        The distribution has the shape of the predicted values, so
        ``gen.rvs()`` draws one value for each row of ``exog``, and
        ``gen.rvs(size=(m, nobs))`` draws ``m`` such samples. Any other
        ``size`` whose last dimension is not the number of rows of ``exog``
        raises a ``ValueError``.

        For GLS with a 2-d `sigma` the distribution is the marginal
        distribution of each observation; the correlation between the
        observations is not represented.

        .. versionchanged:: 0.16.0

           For the data of the model (`exog` is None) the variance is
           ``scale / weights`` for WLS and ``scale * sigma`` (the diagonal of
           a 2-d `sigma`) for GLS. Before, it was ``scale`` for every
           observation, ignoring the weights and `sigma`.
        """
        fit = self.predict(params, exog)
        if weights is None and exog is None:
            weights = self._obs_var_weights()
        var = scale
        if weights is not None:
            weights = np.asarray(weights, dtype=float)
            if weights.ndim > 1 or (
                weights.ndim == 1 and weights.shape != np.shape(fit)[:1]
            ):
                raise ValueError(
                    "weights must be a scalar or have one element for each "
                    "row of exog"
                )
            if weights.ndim == 1:
                # one column of predicted values for each column of params
                weights = weights.reshape((-1,) + (1,) * (np.ndim(fit) - 1))
            var = scale / weights
        if dist_class is None:
            from scipy.stats.distributions import norm

            dist_class = norm
        gen = dist_class(loc=fit, scale=np.sqrt(var))
        return gen


class GLS(RegressionModel):
    __doc__ = rf"""
    Generalized Least Squares

    {base._model_params_doc}
    sigma : float or array_like, optional
        The array or scalar `sigma` is the weighting matrix of the covariance.
        The default is None for no scaling.  If `sigma` is a scalar, it is
        assumed that `sigma` is an n x n diagonal matrix with the given
        scalar, `sigma` as the value of each diagonal element.  If `sigma`
        is an n-length vector, then `sigma` is assumed to be a diagonal
        matrix with the given `sigma` on the diagonal.  This should be the
        same as WLS.  If `sigma` is an n x n array, it is the covariance
        matrix of the errors up to a scale factor, and must be positive
        definite.
    {base._missing_param_doc + base._extra_param_doc}

    Attributes
    ----------
    pinv_wexog : ndarray or None
        `pinv_wexog` is the p x n Moore-Penrose pseudoinverse of `wexog`.
        None before the model is fit.
    cholsigmainv : ndarray or None
        The inverse of the lower triangular Cholesky factor of `sigma`, which
        whitens the data, or ``1 / sqrt(sigma)`` if `sigma` is 1-d. None if
        `sigma` is None.
    df_model : float
        p - 1, where p is the number of regressors including the intercept.
    df_resid : float
        Number of observations n less the number of parameters p.
    nobs : float
        The number of observations n.
    normalized_cov_params : ndarray or None
        p x p array :math:`(X^{{T}}\Sigma^{{-1}}X)^{{-1}}`. None before the
        model is fit.
    sigma : ndarray or None
        `sigma` is the n x n covariance structure of the error terms, or its
        diagonal if a scalar or 1-d `sigma` was provided. None if `sigma`
        was not provided.
    wexog : ndarray
        Design matrix whitened by `cholsigmainv`
    wendog : ndarray
        Response variable whitened by `cholsigmainv`

    See Also
    --------
    WLS : Fit a linear model using Weighted Least Squares.
    OLS : Fit a linear model using Ordinary Least Squares.

    Notes
    -----
    If sigma is a function of the data making one of the regressors
    a constant, then the current postestimation statistics will not be correct.

    .. deprecated:: 0.16.0

       An `endog` with more than one column raises a ``FutureWarning``. It
       will raise a ``ValueError`` after statsmodels 0.18 is released. Only
       the parameters were computed for each column; most other results, such
       as ``bse``, ``rsquared`` and ``summary``, failed or pooled the
       columns. Fit one model for each column instead.

    .. versionchanged:: 0.16.0

       A ``MissingDataError`` is raised if ``endog``, ``exog`` or ``sigma`` contain inf or nan after
       missing values are handled. Before, ``-inf`` in exog, and inf or nan in
       the other arrays, were not detected until the model was fit.

    .. versionchanged:: 0.16.0

       If observations are dropped because of missing values, the data are
       whitened with the Cholesky factor of the rows and columns of a 2-d
       `sigma` that remain. Before, the rows and columns of the Cholesky
       factor of the full `sigma` were used, which is wrong unless `sigma`
       is diagonal. With the formula interface, a scalar or 1-d `sigma`
       refers to all rows of the data, including those with missing values;
       before, it raised a ``ValueError`` if a row was dropped.

    .. versionchanged:: 0.16.0

       With ``missing="drop"``, an observation whose variance, the diagonal
       element of a 2-d `sigma`, is nan is dropped together with its row and
       column of `sigma`, as an observation with nan in a 1-d `sigma` is.
       Other nan in `sigma` raise a ``MissingDataError``. Before, any nan in
       a 2-d `sigma` raised a ``MissingDataError``. With the formula
       interface, a 2-d `sigma` refers to all rows of the data; before, it
       raised a ``ValueError`` if a row was dropped.

    .. versionchanged:: 0.16.0

       An integer or boolean `sigma` is converted to double. The whitening
       matrix of a small integer `sigma`, such as int8, was computed in half
       or single precision.

       A complex `sigma` is deprecated and gives a ``FutureWarning``. It will
       raise a ``TypeError`` after statsmodels 0.18 is released.

    Examples
    --------
    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> data = sm.datasets.longley.load()
    >>> data.exog = sm.add_constant(data.exog)
    >>> ols_resid = sm.OLS(data.endog, data.exog).fit().resid
    >>> res_fit = sm.OLS(ols_resid[1:], ols_resid[:-1]).fit()
    >>> rho = res_fit.params["x1"]

    `rho` is a consistent estimator of the correlation of the residuals from
    an OLS fit of the longley data.  It is assumed that this is the true rho
    of the AR process data.

    >>> from scipy.linalg import toeplitz
    >>> order = toeplitz(np.arange(16))
    >>> sigma = rho**order

    `sigma` is an n x n matrix of the autocorrelation structure of the
    data.

    >>> gls_model = sm.GLS(data.endog, data.exog, sigma=sigma)
    >>> gls_results = gls_model.fit()
    >>> print(gls_results.summary().tables[1])
    ==============================================================================
                     coef    std err          t      P>|t|      [0.025      0.975]
    ------------------------------------------------------------------------------
    const        -3.8e+06   6.69e+05     -5.681      0.000   -5.31e+06   -2.29e+06
    GNPDEFL      -13.0126     69.271     -0.188      0.855    -169.715     143.690
    GNP           -0.0380      0.026     -1.451      0.181      -0.097       0.021
    UNEMP         -2.1881      0.381     -5.737      0.000      -3.051      -1.325
    ARMED         -1.1526      0.165     -6.993      0.000      -1.526      -0.780
    POP           -0.0682      0.176     -0.388      0.707      -0.466       0.330
    YEAR        1994.8490    341.652      5.839      0.000    1221.977    2767.721
    ==============================================================================
    """

    # inputs with one row for each observation, see Model._row_inputs
    _row_inputs = ("sigma",)

    def __init__(
        self, endog, exog, sigma=None, missing="none", hasconst=None, **kwargs
    ):
        if type(self) is GLS:
            self._check_kwargs(kwargs)
        # TODO: add options igls, for iterative fgls if sigma is None
        # TODO: default if sigma is none should be two-step GLS
        from statsmodels.base.data import _match_extra_rows

        sigma = _match_extra_rows(
            type(self).__name__, endog, {"sigma": sigma}, kwargs, square=("sigma",)
        )["sigma"]
        # The formula interface removes the rows with missing values from
        # endog and exog before the model is created, and missing_idx marks
        # them in the data that sigma refers to
        missing_idx = kwargs.get("missing_idx")
        nobs = len(endog) if missing_idx is None else len(missing_idx)
        sigma_2d_nan = False
        if missing == "drop" and sigma is not None:
            sigma_arr = array_like(sigma, "sigma", dtype=np.floating).squeeze()
            sigma_2d_nan = (
                sigma_arr.shape == (nobs, nobs) and np.isnan(sigma_arr).any()
            )
        if sigma_2d_nan:
            sigma, cholsigmainv = _sigma_2d_drop_nan(sigma_arr)
        else:
            sigma, cholsigmainv = _get_sigma(sigma, nobs)

        super().__init__(
            endog,
            exog,
            missing=missing,
            hasconst=hasconst,
            sigma=sigma,
            cholsigmainv=cholsigmainv,
            **kwargs,
        )

        # store attribute names for data arrays
        self._data_attr.extend(["sigma", "cholsigmainv"])
        if (
            self.sigma is not None
            and self.sigma.ndim == 2
            and self.sigma.shape[0] != nobs
        ):
            # Rows and columns with missing values were removed from sigma
            # and cholsigmainv. The inverse Cholesky factor of the remaining
            # block of sigma is not the remaining block of the inverse
            # Cholesky factor of sigma, unless sigma is diagonal.
            self.sigma, self.cholsigmainv = _get_sigma(
                self.sigma, self.sigma.shape[0]
            )
            self.initialize()

    def whiten(self, x):
        """
        GLS whiten method.

        Parameters
        ----------
        x : array_like
            Data to be whitened.

        Returns
        -------
        ndarray
            The value np.dot(cholsigmainv,X).

        See Also
        --------
        GLS : Fit a linear model using Generalized Least Squares.

        """
        x = np.asarray(x)
        if self.sigma is None or self.sigma.shape == ():
            return x
        elif self.sigma.ndim == 1:
            if x.ndim == 1:
                return x * self.cholsigmainv
            else:
                return x * self.cholsigmainv[:, None]
        else:
            return np.dot(self.cholsigmainv, x)

    def loglike(self, params):
        r"""
        Compute the value of the Gaussian log-likelihood function at params.

        Given the whitened design matrix, the log-likelihood is evaluated
        at the parameter vector `params` for the dependent variable `endog`.

        Parameters
        ----------
        params : array_like
            The model parameters.

        Returns
        -------
        float
            The value of the log-likelihood function for a GLS Model.

        Notes
        -----
        The log-likelihood function for the normal distribution is

        .. math:: -\frac{n}{2}\log\left(\left(Y-\hat{Y}\right)^{\prime}
                   \left(Y-\hat{Y}\right)\right)
                  -\frac{n}{2}\left(1+\log\left(\frac{2\pi}{n}\right)\right)
                  -\frac{1}{2}\log\left(\left|\Sigma\right|\right)

        Y and Y-hat are whitened.

        """
        # TODO: combine this with OLS/WLS loglike and add _det_sigma argument
        nobs2 = self.nobs / 2.0
        SSR = np.sum((self.wendog - np.dot(self.wexog, params)) ** 2, axis=0)
        llf = -np.log(SSR) * nobs2  # concentrated likelihood
        llf -= (1 + np.log(np.pi / nobs2)) * nobs2  # with likelihood constant
        if np.any(self.sigma):
            # FIXME: robust-enough check? unneeded if _det_sigma gets defined
            if self.sigma.ndim == 2:
                det = np.linalg.slogdet(self.sigma)
                llf -= 0.5 * det[1]
            else:
                llf -= 0.5 * np.sum(np.log(self.sigma))
            # with error covariance matrix
        return llf

    def hessian_factor(self, params, scale=None, observed=True):
        """
        Compute unscaled weights for the least-squares cross-product.

        Parameters
        ----------
        params : ndarray
            Not used.
        scale : float, optional
            Not used.
        observed : bool, optional
            Not used.

        Returns
        -------
        ndarray
            An array of ones if ``sigma`` is None, otherwise ``1 / sigma``
            for a scalar or one-dimensional ``sigma``. A scalar ``sigma`` is
            the value for every observation.

        Raises
        ------
        NotImplementedError
            If `sigma` is two-dimensional. Per-observation weights are
            only supported for scalar or one-dimensional variances;
            `fit`, `predict`, and other core results are unaffected.

        Notes
        -----
        The arguments are accepted for compatibility with other models.
        For the standard GLS whitening, if ``weights`` is the returned
        array, the weighted cross-product ``(exog.T * weights).dot(exog)``
        equals ``wexog.T.dot(wexog)``. For a fixed positive Gaussian
        error-variance scale ``s``, the Hessian of the log-likelihood with
        respect to the regression coefficients is the negative of this
        matrix divided by ``s``. This sign and scaling are not applied
        here, so the factor is not divided by the scale as the one of
        ``GLM.hessian_factor`` is. These identities do not in general apply
        to subclasses that override ``whiten``, such as ``GLSAR``.

        """
        if self.sigma is None or self.sigma.shape == ():
            return np.ones(self.exog.shape[0])
        elif self.sigma.ndim == 1:
            # cholsigmainv is 1 / sqrt(sigma), the per-observation whitening
            # factor; squaring it gives 1 / sigma, the weight needed so that
            # (exog.T * hessian_factor).dot(exog) == wexog.T @ wexog, matching
            # the documented reassembly formula (and WLS's analogous
            # implementation, which uses weights == 1 / sigma directly).
            return self.cholsigmainv**2
        else:
            raise NotImplementedError(
                "hessian_factor is not available for GLS with a full "
                "(non-diagonal) sigma: a 1d per-observation weight vector "
                "cannot represent sigma's off-diagonal correlation terms, "
                "so (exog.T * hessian_factor).dot(exog) can never equal "
                "the true GLS Hessian in this case. This affects only "
                "diagnostics built on hessian_factor (e.g. score_test, "
                "MLEInfluence.resid_score_factor); fit(), predict(), and "
                "other core results are unaffected."
            )

    @Appender(_fit_regularized_doc)
    def fit_regularized(
        self,
        method="elastic_net",
        alpha=0.0,
        L1_wt=1.0,
        start_params=None,
        profile_scale=False,
        refit=False,
        **kwargs,
    ):
        alpha = _match_alpha(
            alpha, self.exog_names, f"{type(self).__name__}.fit_regularized"
        )
        if not np.isscalar(alpha):
            alpha = np.asarray(alpha)
        # Need to adjust since RSS/n term in elastic net uses nominal
        # n in denominator. log(RSS) of the profile likelihood does not need it
        profile = profile_scale and method == "elastic_net" and L1_wt != 0
        if self.sigma is not None and not profile:
            if self.sigma.ndim == 2:
                var_obs = np.diag(self.sigma)
            elif self.sigma.ndim == 1:
                var_obs = self.sigma
            else:
                raise ValueError("sigma should be 1-dim or 2-dim")

            scale = np.sum(1 / var_obs) / len(self.endog)
            # the square root lasso objective scales with sqrt(RSS)
            alpha = alpha * (np.sqrt(scale) if method == "sqrt_lasso" else scale)

        rslt = OLS(self.wendog, self.wexog).fit_regularized(
            method=method,
            alpha=alpha,
            L1_wt=L1_wt,
            start_params=start_params,
            profile_scale=profile_scale,
            refit=refit,
            **kwargs,
        )

        from statsmodels.base.elastic_net import (
            RegularizedResults,
            RegularizedResultsWrapper,
        )

        rrslt = RegularizedResults(self, rslt.params)
        return RegularizedResultsWrapper(rrslt)


class WLS(RegressionModel):
    __doc__ = f"""
    Weighted Least Squares

    The weights are presumed to be (proportional to) the inverse of
    the variance of the observations.  That is, if the variables are
    to be transformed by 1/sqrt(W) you must supply weights = 1/W.

    {base._model_params_doc}
    weights : float or array_like, optional
        A 1d array of weights.  If you supply 1/W then the variables are
        pre- multiplied by 1/sqrt(W).  If no weights are supplied the
        default value is 1 and WLS results are the same as OLS.  A scalar
        is the weight of every observation.
    {base._missing_param_doc + base._extra_param_doc}

    Attributes
    ----------
    weights : ndarray
        The stored weights supplied as an argument.

    See Also
    --------
    GLS : Fit a linear model using Generalized Least Squares.
    OLS : Fit a linear model using Ordinary Least Squares.

    Notes
    -----
    If the weights are a function of the data, then the post estimation
    statistics such as fvalue and mse_model might not be correct, as the
    package does not yet support no-constant regression.

    .. deprecated:: 0.16.0

       An `endog` with more than one column raises a ``FutureWarning``. It
       will raise a ``ValueError`` after statsmodels 0.18 is released. Only
       the parameters were computed for each column; most other results, such
       as ``bse``, ``rsquared`` and ``summary``, failed or pooled the
       columns. Fit one model for each column instead.

    .. versionchanged:: 0.16.0

       A ``MissingDataError`` is raised if ``endog``, ``exog`` or ``weights`` contain inf or nan after
       missing values are handled. Before, ``-inf`` in exog, and inf or nan in
       the other arrays, were not detected until the model was fit.

    .. versionchanged:: 0.16.0

       Integer and boolean ``weights`` are converted to double. The square
       root and log of small integer weights, such as int8, were computed in
       half precision.

       Complex ``weights`` with a nonzero imaginary part are deprecated and give a
       ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> Y = [1,3,4,5,2,3,4]
    >>> X = range(1,8)
    >>> X = sm.add_constant(X)
    >>> wls_model = sm.WLS(Y,X, weights=list(range(1,8)))
    >>> results = wls_model.fit()
    >>> results.params
    array([2.91666667, 0.0952381 ])
    >>> results.tvalues
    array([2.0652652 , 0.35684428])
    >>> print(results.t_test([1, 0], future_shape=True))
                                 Test for Constraints
    ==============================================================================
                     coef    std err          t      P>|t|      [0.025      0.975]
    ------------------------------------------------------------------------------
    c0             2.9167      1.412      2.065      0.094      -0.714       6.547
    ==============================================================================

    >>> print(results.f_test([0, 1]))
    <F test: F=0.12733784, p=0.73577409, df_denom=5, df_num=1>
    """

    # inputs with one row for each observation, see Model._row_inputs
    _row_inputs = ("weights",)

    def __init__(
        self, endog, exog, weights=1.0, missing="none", hasconst=None, **kwargs
    ):
        if type(self) is WLS:
            self._check_kwargs(kwargs)
        from statsmodels.base.data import _match_extra_rows

        weights = _match_extra_rows(
            type(self).__name__, endog, {"weights": weights}, kwargs
        )["weights"]
        weights = array_like(
            weights, "weights", dtype=np.floating, mindim=None, allow_complex=False
        )
        if weights.shape == ():
            if (
                missing == "drop"
                and "missing_idx" in kwargs
                and kwargs["missing_idx"] is not None
            ):
                # patsy may have truncated endog
                weights = np.repeat(weights, len(kwargs["missing_idx"]))
            else:
                weights = np.repeat(weights, len(endog))
        # handle case that endog might be of len == 1
        if len(weights) == 1:
            weights = np.array([weights.squeeze()])
        else:
            weights = weights.squeeze()
        super().__init__(
            endog, exog, missing=missing, weights=weights, hasconst=hasconst, **kwargs
        )
        nobs = self.exog.shape[0]
        weights = self.weights
        if weights.size != nobs and weights.shape[0] != nobs:
            raise ValueError("Weights must be scalar or same length as design")

    def whiten(self, x):
        """
        Whitener for WLS model, multiplies each column by sqrt(self.weights).

        Parameters
        ----------
        x : array_like
            Data to be whitened.

        Returns
        -------
        ndarray
            The whitened values sqrt(weights)*X.

        """
        x = np.asarray(x)
        if x.ndim == 1:
            return x * np.sqrt(self.weights)
        elif x.ndim == 2:
            return np.sqrt(self.weights)[:, None] * x
        else:
            raise ValueError("x must be 1 or 2 dimensional")

    def loglike(self, params):
        r"""
        Compute the value of the gaussian log-likelihood function at params.

        Given the whitened design matrix, the log-likelihood is evaluated
        at the parameter vector `params` for the dependent variable `Y`.

        Parameters
        ----------
        params : array_like
            The parameter estimates.

        Returns
        -------
        float
            The value of the log-likelihood function for a WLS Model.

        Notes
        -----
        .. math:: -\frac{n}{2}\log SSR
                  -\frac{n}{2}\left(1+\log\left(\frac{2\pi}{n}\right)\right)
                  +\frac{1}{2}\log\left(\left|W\right|\right)

        where :math:`W` is a diagonal weight matrix,
        :math:`\left|W\right|` is its determinant, and
        :math:`SSR=\left(Y-\hat{Y}\right)^\prime W \left(Y-\hat{Y}\right)` is
        the sum of the squared weighted residuals.

        """
        nobs2 = self.nobs / 2.0
        SSR = np.sum((self.wendog - np.dot(self.wexog, params)) ** 2, axis=0)
        llf = -np.log(SSR) * nobs2  # concentrated likelihood
        llf -= (1 + np.log(np.pi / nobs2)) * nobs2  # with constant
        llf += 0.5 * np.sum(np.log(self.weights))
        return llf

    def hessian_factor(self, params, scale=None, observed=True):
        """
        Compute unscaled weights for the least-squares cross-product.

        Parameters
        ----------
        params : ndarray
            Not used.
        scale : float, optional
            Not used.
        observed : bool, optional
            Not used.

        Returns
        -------
        ndarray
            The observation weights supplied to the model. This is the
            ``weights`` array of the model itself, not a copy.

        Notes
        -----
        The arguments are accepted for compatibility with other models.
        If ``weights`` is the returned array, the weighted cross-product
        ``(exog.T * weights).dot(exog)`` equals ``wexog.T.dot(wexog)``.
        For a fixed positive Gaussian error-variance scale ``s``, the
        Hessian of the log-likelihood with respect to the regression
        coefficients is the negative of this matrix divided by ``s``. This
        sign and scaling are not applied here, so the factor is not divided
        by the scale as the one of ``GLM.hessian_factor`` is.

        """
        return self.weights

    @Appender(_fit_regularized_doc)
    def fit_regularized(
        self,
        method="elastic_net",
        alpha=0.0,
        L1_wt=1.0,
        start_params=None,
        profile_scale=False,
        refit=False,
        **kwargs,
    ):
        # Docstring attached below
        alpha = _match_alpha(
            alpha, self.exog_names, f"{type(self).__name__}.fit_regularized"
        )
        if not np.isscalar(alpha):
            alpha = np.asarray(alpha)
        # Need to adjust since RSS/n in elastic net uses nominal n in
        # denominator. log(RSS) of the profile likelihood does not need it
        profile = profile_scale and method == "elastic_net" and L1_wt != 0
        if not profile:
            scale = np.sum(self.weights) / len(self.weights)
            # the square root lasso objective scales with sqrt(RSS)
            alpha = alpha * (np.sqrt(scale) if method == "sqrt_lasso" else scale)

        rslt = OLS(self.wendog, self.wexog).fit_regularized(
            method=method,
            alpha=alpha,
            L1_wt=L1_wt,
            start_params=start_params,
            profile_scale=profile_scale,
            refit=refit,
            **kwargs,
        )

        from statsmodels.base.elastic_net import (
            RegularizedResults,
            RegularizedResultsWrapper,
        )

        rrslt = RegularizedResults(self, rslt.params)
        return RegularizedResultsWrapper(rrslt)


class OLS(WLS):
    __doc__ = f"""
    Ordinary Least Squares

    {base._model_params_doc}
    offset : float or array_like, optional
        A scalar or a 1-d array with one value for each observation that is
        added to the linear prediction, as in GLM: the model is
        ``endog = offset + exog @ params + error``. The parameters are
        estimated by regressing ``endog - offset`` on `exog`, and the fitted
        values and the predictions without `exog` include the offset.

        .. versionchanged:: 0.16.0

           The offset is used by ``fit``, ``predict``, the fitted values and
           residuals, and the ridge (``L1_wt=0``) and square-root lasso fits
           of ``fit_regularized``. Before, only ``loglike``, ``score``,
           ``hessian`` and the elastic net used it.
    {base._missing_param_doc + base._extra_param_doc}

    Attributes
    ----------
    weights : ndarray
        An array of 1s due to inheritance from WLS.

    See Also
    --------
    WLS : Fit a linear model using Weighted Least Squares.
    GLS : Fit a linear model using Generalized Least Squares.

    Notes
    -----
    No constant is added by the model unless you are using formulas.

    .. deprecated:: 0.16.0

       An `endog` with more than one column raises a ``FutureWarning``. It
       will raise a ``ValueError`` after statsmodels 0.18 is released. Only
       the parameters were computed for each column; most other results, such
       as ``bse``, ``rsquared`` and ``summary``, failed or pooled the
       columns. Fit one model for each column instead.

    .. versionchanged:: 0.16.0

       A ``MissingDataError`` is raised if ``endog`` or ``exog`` contain inf or nan after
       missing values are handled. Before, ``-inf`` in exog, and inf or nan in
       the other arrays, were not detected until the model was fit.

    .. versionchanged:: 0.16.0

       ``weights`` passed as a keyword argument raise a ``ValueError``; use
       ``WLS`` for weighted least squares. Before, they raised a
       ``ValueWarning`` (since 0.13.0), were stored as the ``weights`` of the
       model and used by the results in ``centered_tss``, ``ess``,
       ``rsquared``, ``rsquared_adj`` and the F statistic, and observations
       with a missing weight were dropped with ``missing="drop"``.

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> import numpy as np
    >>> duncan_prestige = sm.datasets.get_rdataset("Duncan", "carData")
    >>> Y = duncan_prestige.data['income']
    >>> X = duncan_prestige.data['education']
    >>> X = sm.add_constant(X)
    >>> model = sm.OLS(Y,X)
    >>> results = model.fit()
    >>> results.params
    const        10.603498
    education     0.594859
    dtype: float64

    >>> results.tvalues
    const        2.039813
    education    6.892802
    dtype: float64

    >>> print(results.t_test([1, 0], future_shape=True))
                                 Test for Constraints
    ==============================================================================
                     coef    std err          t      P>|t|      [0.025      0.975]
    ------------------------------------------------------------------------------
    c0            10.6035      5.198      2.040      0.048       0.120      21.087
    ==============================================================================

    >>> print(results.f_test(np.identity(2)))
    <F test: F=159.63031, p=1.260717e-20, df_denom=43, df_num=2>
    """

    # Class-level defaults, see RegressionModel. These keep models unpickled from
    # earlier releases, which never had these instance attributes, working.
    offset: Float64Array | None = None
    _wendog_xprod: float | None = None
    _wexog_xprod: Float64Array | None = None
    _wexog_x_wendog: Float64Array | None = None

    def __init__(self, endog, exog=None, missing="none", hasconst=None, **kwargs):
        if "weights" in kwargs:
            raise ValueError(
                "Weights are not supported in OLS. Use WLS for weighted least "
                "squares."
            )
        self.offset: Float64Array | None = None  # set by _handle_data if passed
        super().__init__(endog, exog, missing=missing, hasconst=hasconst, **kwargs)
        # OLS has no weights argument; WLS.__init__ adds unit weights
        if "weights" in self._init_keys:
            self._init_keys.remove("weights")

        if type(self) is OLS:
            self._check_kwargs(kwargs, ["offset"])

    def initialize(self):
        """
        Initialize model components.

        Whitens the data and resets the attributes set by ``fit``, and
        additionally resets the cross products cached by ``score`` and
        ``hessian``.
        """
        super().initialize()
        if self.offset is not None:
            offset = np.asarray(self.offset, dtype=float)
            if offset.ndim == 0:
                offset = np.full(np.shape(self.endog), offset)
            if offset.shape != np.shape(self.endog):
                raise ValueError(
                    "offset must be a scalar or 1-d with one value for each "
                    "observation"
                )
            self.offset = offset
            # the regression is estimated on endog - offset, as in GLM
            self.wendog = self.endog - offset
        # cached by _setup_score_hess
        self._wendog_xprod: float | None = None
        self._wexog_xprod: Float64Array | None = None
        self._wexog_x_wendog: Float64Array | None = None

    def loglike(self, params, scale=None):
        """
        The likelihood function for the OLS model.

        Parameters
        ----------
        params : array_like
            The coefficients with which to estimate the log-likelihood.
        scale : float, optional
            If None, return the profile (concentrated) log likelihood
            (profiled over the scale parameter), else return the
            log-likelihood using the given scale value.

        Returns
        -------
        float
            The likelihood function evaluated at params.

        """
        nobs2 = self.nobs / 2.0
        nobs = float(self.nobs)
        resid = self.endog - np.dot(self.exog, params)
        if self.offset is not None:
            resid -= self.offset
        ssr = np.sum(resid**2)
        if scale is None:
            # profile log likelihood
            llf = -nobs2 * np.log(2 * np.pi) - nobs2 * np.log(ssr / nobs) - nobs2
        else:
            # log-likelihood
            llf = -nobs2 * np.log(2 * np.pi * scale) - ssr / (2 * scale)
        return llf

    def whiten(self, x):
        """
        OLS model whitener does nothing.

        Parameters
        ----------
        x : array_like
            Data to be whitened.

        Returns
        -------
        array_like
            The input array unmodified.

        See Also
        --------
        OLS : Fit a linear model using Ordinary Least Squares.

        """
        return x

    def predict(self, params, exog=None, offset=None):
        """
        Return linear predicted values from a design matrix.

        Parameters
        ----------
        params : array_like
            Parameters of a linear model.
        exog : array_like, optional
            Design / exogenous data. Model exog is used if None.
        offset : array_like, optional
            Offset added to the linear prediction, a scalar or one value for
            each row of `exog`. If None, the offset of the model is used if
            `exog` is None and no offset is used if `exog` is given, as in
            GLM.

            .. versionadded:: 0.16.0

        Returns
        -------
        ndarray
            An array of fitted values, ``exog @ params + offset``.
        """
        if exog is None:
            exog = self.exog
            if offset is None:
                offset = self.offset
        fitted = np.dot(_to_float(exog), params)
        if offset is not None:
            fitted = fitted + np.asarray(offset, dtype=float)
        return fitted

    def score(self, params, scale=None):
        """
        Evaluate the score function at a given point.

        The score corresponds to the profile (concentrated)
        log-likelihood in which the scale parameter has been profiled
        out.

        Parameters
        ----------
        params : array_like
            The parameter vector at which the score function is
            computed.
        scale : float, optional
            If None, return the score of the profile (concentrated) log
            likelihood (profiled over the scale parameter), else return the
            score of the log-likelihood using the given scale value.

        Returns
        -------
        ndarray
            The score vector.

        """
        if self._wexog_xprod is None:
            self._setup_score_hess()

        xtxb = np.dot(self._wexog_xprod, params)
        sdr = -self._wexog_x_wendog + xtxb

        if scale is None:
            ssr = self._wendog_xprod - 2 * np.dot(self._wexog_x_wendog.T, params)
            ssr += np.dot(params, xtxb)
            return -self.nobs * sdr / ssr
        else:
            return -sdr / scale

    def _setup_score_hess(self):
        # wendog is endog - offset if the model has an offset
        y = self.wendog
        self._wendog_xprod = np.sum(y * y)
        self._wexog_xprod = np.dot(self.wexog.T, self.wexog)
        self._wexog_x_wendog = np.dot(self.wexog.T, y)

    def hessian(self, params, scale=None):
        """
        Evaluate the Hessian function at a given point.

        Parameters
        ----------
        params : array_like
            The parameter vector at which the Hessian is computed.
        scale : float, optional
            If None, return the Hessian of the profile (concentrated)
            log-likelihood (profiled over the scale parameter), else
            return the Hessian of the log-likelihood using the given
            scale value.

        Returns
        -------
        ndarray
            The Hessian matrix.

        Notes
        -----
        With ``scale=None`` the Hessian of the profile log-likelihood
        is ``-n / 2 * (2 X'X / SSR - g g' / SSR**2)``, where ``SSR`` is the
        sum of squared residuals and ``g`` is its gradient with respect to
        ``params``.

        .. versionchanged:: 0.16.0

           The Hessian with ``scale=None`` was corrected. The first term
           was previously too small by a factor of 2.

        """
        if self._wexog_xprod is None:
            self._setup_score_hess()

        xtxb = np.dot(self._wexog_xprod, params)

        if scale is None:
            ssr = self._wendog_xprod - 2 * np.dot(self._wexog_x_wendog.T, params)
            ssr += np.dot(params, xtxb)
            ssrp = -2 * self._wexog_x_wendog + 2 * xtxb
            hm = 2 * self._wexog_xprod / ssr - np.outer(ssrp, ssrp) / ssr**2
            return -self.nobs * hm / 2
        else:
            return -self._wexog_xprod / scale

    def hessian_factor(self, params, scale=None, observed=True):
        """
        Compute unscaled weights for the least-squares cross-product.

        Parameters
        ----------
        params : ndarray
            Not used.
        scale : float, optional
            Not used.
        observed : bool, optional
            Not used.

        Returns
        -------
        ndarray
            An array of ones, with one entry per observation.

        Notes
        -----
        The arguments are accepted for compatibility with other models.
        If ``weights`` is the returned array, the weighted cross-product
        ``(exog.T * weights).dot(exog)`` equals ``wexog.T.dot(wexog)``.
        For a fixed positive Gaussian error-variance scale ``s``, the
        Hessian of the log-likelihood with respect to the regression
        coefficients is the negative of this matrix divided by ``s``. This
        sign and scaling are not applied here, so the factor is not divided
        by the scale as the one of ``GLM.hessian_factor`` is.

        """
        return np.ones(self.exog.shape[0])

    @Appender(_fit_regularized_doc)
    def fit_regularized(
        self,
        method="elastic_net",
        alpha=0.0,
        L1_wt=1.0,
        start_params=None,
        profile_scale=False,
        refit=False,
        **kwargs,
    ):

        # In the future we could add support for other penalties, e.g., SCAD.
        method = string_like(
            method, "method", options=("elastic_net", "sqrt_lasso"), lower=False
        )

        # Set default parameters.
        defaults = {"maxiter": 50, "cnvrg_tol": 1e-10, "zero_tol": 1e-8}
        defaults.update(kwargs)

        if method == "sqrt_lasso" or L1_wt == 0 or profile_scale:
            # fit_elasticnet matches the labels of alpha for the elastic net,
            # but the objective function below needs them matched already
            alpha = _match_alpha(
                alpha,
                self.exog_names,
                f"{type(self).__name__}.fit_regularized",
                lookup=method == "elastic_net" and L1_wt != 0,
            )

        if method == "sqrt_lasso":
            from statsmodels.base.elastic_net import (
                RegularizedResults,
                RegularizedResultsWrapper,
            )

            params = self._sqrt_lasso(alpha, refit, defaults["zero_tol"])
            results = RegularizedResults(self, params)
            return RegularizedResultsWrapper(results)

        from statsmodels.base.elastic_net import fit_elasticnet

        if L1_wt == 0:
            return self._fit_ridge(alpha)

        # If a scale parameter is passed in, the non-profile
        # likelihood (residual sum of squares divided by -2) is used,
        # otherwise the profile likelihood is used.
        if profile_scale:
            loglike_kwds = {}
            score_kwds = {}
            hess_kwds = {}
        else:
            loglike_kwds = {"scale": 1}
            score_kwds = {"scale": 1}
            hess_kwds = {"scale": 1}

        kwds = dict(
            method=method,
            alpha=alpha,
            L1_wt=L1_wt,
            loglike_kwds=loglike_kwds,
            score_kwds=score_kwds,
            hess_kwds=hess_kwds,
            # log(RSS) is not quadratic, so a Newton step can increase it
            check_step=profile_scale,
            **defaults,
        )

        if profile_scale and start_params is None and self.nobs > self.exog.shape[1]:
            # log(RSS) is not convex, and zero can be a local minimum that is
            # not the minimum. Start from the better of the fits that start at
            # zero and at least squares
            ls_params = np.linalg.lstsq(self.exog, self.wendog, rcond=None)[0]
            fits = [
                fit_elasticnet(self, start_params=start, **kwds).params
                for start in (None, ls_params)
            ]

            def objective(params):
                penalty = (1 - L1_wt) * params**2 / 2 + L1_wt * np.abs(params)
                return -self.loglike(params) / self.nobs + np.sum(alpha * penalty)

            start_params = min(fits, key=objective)

        return fit_elasticnet(self, start_params=start_params, refit=refit, **kwds)

    def _sqrt_lasso(self, alpha, refit, zero_tol):

        try:
            import cvxopt
        except ImportError as exc:
            msg = "sqrt_lasso fitting requires the cvxopt module"
            raise ValueError(msg) from exc

        n = len(self.endog)
        p = self.exog.shape[1]

        h0 = cvxopt.matrix(0.0, (2 * p + 1, 1))
        h1 = cvxopt.matrix(0.0, (n + 1, 1))
        h1[1:, 0] = cvxopt.matrix(self.wendog, (n, 1))

        G0 = cvxopt.spmatrix([], [], [], (2 * p + 1, 2 * p + 1))
        for i in range(1, 2 * p + 1):
            G0[i, i] = -1
        G1 = cvxopt.matrix(0.0, (n + 1, 2 * p + 1))
        G1[0, 0] = -1
        G1[1:, 1 : p + 1] = self.exog
        G1[1:, p + 1 :] = -self.exog

        # cost vector (t, b+, b-) of the objective t / sqrt(n) + alpha'|b| / n
        alpha = np.broadcast_to(np.asarray(alpha, dtype=float), (p,))
        c = cvxopt.matrix(np.r_[1 / np.sqrt(n), alpha / n, alpha / n])

        from cvxopt import solvers

        solvers.options["show_progress"] = False

        rslt = solvers.socp(c, Gl=G0, hl=h0, Gq=[G1], hq=[h1])
        x = np.asarray(rslt["x"]).flat
        bp = x[1 : p + 1]
        bn = x[p + 1 :]
        params = bp - bn

        if not refit:
            return params

        ii = np.flatnonzero(np.abs(params) > zero_tol)
        rfr = OLS(self.wendog, self.exog[:, ii]).fit()
        params *= 0
        params[ii] = rfr.params

        return params

    def _fit_ridge(self, alpha):
        """
        Fit a linear model using ridge regression.

        Parameters
        ----------
        alpha : scalar or array_like
            The penalty weight.  If a scalar, the same penalty weight
            applies to all variables in the model.  If a vector, it
            must have the same length as `params`, and contains a
            penalty weight for each coefficient.

        Notes
        -----
        Equivalent to fit_regularized with L1_wt = 0 (but implemented
        more efficiently).

        """
        u, s, vt = np.linalg.svd(self.exog, 0)
        v = vt.T
        # wendog is endog - offset if the model has an offset
        q = np.dot(u.T, self.wendog) * s
        s2 = s * s
        if np.isscalar(alpha):
            sd = s2 + alpha * self.nobs
            params = q / sd
            params = np.dot(v, params)
        else:
            alpha = np.asarray(alpha)
            vtav = self.nobs * np.dot(vt, alpha[:, None] * v)
            d = np.diag(vtav) + s2
            np.fill_diagonal(vtav, d)
            r = np.linalg.solve(vtav, q)
            params = np.dot(v, r)

        from statsmodels.base.elastic_net import (
            RegularizedResults,
            RegularizedResultsWrapper,
        )

        results = RegularizedResults(self, params)
        return RegularizedResultsWrapper(results)


class GLSAR(GLS):
    __doc__ = f"""
    Generalized Least Squares with AR covariance structure

    {base._model_params_doc}
    rho : int or array_like, optional
        If an integer is provided, it specifies the order of the
        autoregressive process. The AR coefficients are initialized
        to zero and estimated during iterative fitting.

        If an array is provided, it specifies initial values for the
        autoregressive coefficients. The length of the array determines
        the AR order. A float, such as ``1.0``, is a single coefficient.

        .. versionchanged:: 0.16.0

           A 0-d integer array, such as ``np.array(2)``, is an order, as the
           integer it holds is. Before, it was a coefficient. A bool (or an
           array of bools) raises a ``TypeError``: ``True`` was an order of 1.
           A negative order raises a ``ValueError``; before, NumPy's
           "negative dimensions" error was raised.

        .. deprecated:: 0.16.0

           ``True`` and ``False`` give a ``FutureWarning`` and are the orders
           1 and 0, and a negative 0-d integer array gives a ``FutureWarning``
           and is a coefficient. They will raise a ``TypeError`` and a
           ``ValueError`` in statsmodels 0.18. A NumPy bool raises.
    {base._missing_param_doc + base._extra_param_doc}

    Notes
    -----
    GLSAR is considered to be experimental.
    The errors follow a linear autoregressive process of order p, AR(p),
    :math:`u_t = \\rho_1 u_{{t-1}} + \\cdots + \\rho_p u_{{t-p}} + \\epsilon_t`,
    see ``whiten``. The first p observations are dropped by the whitening.

    If `exog` is None, the model is a regression on a constant.

    .. deprecated:: 0.16.0

       An `endog` with more than one column raises a ``FutureWarning``. It
       will raise a ``ValueError`` after statsmodels 0.18 is released. Only
       the parameters were computed for each column; most other results, such
       as ``bse``, ``rsquared`` and ``summary``, failed or pooled the
       columns. Fit one model for each column instead.

    .. versionchanged:: 0.16.0

       A ``MissingDataError`` is raised if ``endog`` or ``exog`` contain inf or nan after
       missing values are handled. Before, ``-inf`` in exog, and inf or nan in
       the other arrays, were not detected until the model was fit.

    .. versionchanged:: 0.16.0

       `hasconst` is used. Before, it was ignored and the constant was
       always detected from the data.

    Examples
    --------
    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> X = range(1,8)
    >>> X = sm.add_constant(X)
    >>> Y = [1,3,4,5,8,10,9]
    >>> model = sm.GLSAR(Y, X, rho=2)
    >>> for i in range(6):
    ...     results = model.fit()
    ...     print("AR coefficients: {{0}}".format(model.rho))
    ...     rho = sm.regression.yule_walker(results.resid, order=model.order,
    ...                                     result_object=True).rho
    ...     model = sm.GLSAR(Y, X, rho)
    ...
    AR coefficients: [0. 0.]
    AR coefficients: [-0.52571491 -0.84496178]
    AR coefficients: [-0.6104153  -0.86656458]
    AR coefficients: [-0.60439494 -0.857867  ]
    AR coefficients: [-0.6048218  -0.85846157]
    AR coefficients: [-0.60479146 -0.85841922]
    >>> results.params
    array([-0.66661205,  1.60850853])
    >>> results.tvalues
    array([-2.10304127, 21.8047269 ])
    >>> print(results.t_test([1, 0], future_shape=True))
                                 Test for Constraints
    ==============================================================================
                     coef    std err          t      P>|t|      [0.025      0.975]
    ------------------------------------------------------------------------------
    c0            -0.6666      0.317     -2.103      0.126      -1.675       0.342
    ==============================================================================

    >>> print(results.f_test(np.identity(2)))
    <F test: F=1815.2306, p=2.372472e-05, df_denom=3, df_num=2>

    Or, equivalently

    >>> model2 = sm.GLSAR(Y, X, rho=2)
    >>> res = model2.iterative_fit(maxiter=6)
    >>> model2.rho
    array([-0.60479146, -0.85841922])
    """
    def __init__(
        self, endog, exog=None, rho=1, missing="none", hasconst=None, **kwargs
    ):
        # this looks strange, interpreting rho as order if it is int
        if isinstance(rho, bool):
            warnings.warn(
                "A bool rho is deprecated and will raise a TypeError in "
                f"statsmodels 0.18. It is the AR order {int(rho)}. Pass the order "
                "as an int instead.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            rho = int(rho)
        elif (
            isinstance(rho, np.ndarray)
            and rho.ndim == 0
            and rho.dtype.kind == "i"
            and rho < 0
        ):
            warnings.warn(
                "A negative 0-d integer array as rho is deprecated and will raise "
                "a ValueError in statsmodels 0.18. It is used as the AR "
                "coefficient. Pass a float instead.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            rho = float(rho)
        if np.asarray(rho).dtype.kind == "b":
            raise TypeError(
                "rho must be an int (the AR order) or the AR coefficients, not a bool"
            )
        # strict: a float such as 1.0 is an AR coefficient, not an order
        if is_int_like(rho, strict=True):
            self.order = int(rho)
            if self.order < 0:
                raise ValueError(
                    f"rho must be a non-negative AR order, got {self.order}"
                )
            self.rho = np.zeros(self.order, np.float64)
        else:
            self.rho = np.squeeze(np.asarray(rho))
            if len(self.rho.shape) not in [0, 1]:
                raise ValueError("AR parameters must be a scalar or a vector")
            if self.rho.shape == ():
                self.rho = inplace_reshape(self.rho, (1,))
            self.order = self.rho.shape[0]
        if exog is None:
            # JP this looks wrong, should be a regression on constant
            # results for rho estimate now identical to yule-walker on y
            # super(AR, self).__init__(endog, add_constant(endog))
            super().__init__(
                endog,
                np.ones((len(endog), 1)),
                missing=missing,
                hasconst=hasconst,
                **kwargs,
            )
        else:
            super().__init__(
                endog, exog, missing=missing, hasconst=hasconst, **kwargs
            )

    def iterative_fit(self, maxiter=3, rtol=1e-4, **kwargs):
        """
        Perform an iterative two-stage procedure to estimate a GLS model.

        The model is assumed to have AR(p) errors, AR(p) parameters and
        regression coefficients are estimated iteratively.

        Parameters
        ----------
        maxiter : int, optional
            The number of iterations.
        rtol : float, optional
            Relative tolerance between estimated coefficients to stop the
            estimation.  Stops if max(abs(last - current) / abs(last)) < rtol.
        **kwargs
            Additional keyword arguments passed to `fit`.

        Returns
        -------
        RegressionResults
            The results computed using an iterative fit. The results have
            the attributes ``iter``, the number of iterations,
            ``converged``, True if the iterations stopped because of `rtol`,
            and ``history``, a dict with the lists of estimated ``params``
            and ``rho``.

        """
        # TODO: update this after going through example.
        converged = False
        i = -1  # need to initialize for maxiter < 1 (skip loop)
        history = {"params": [], "rho": [self.rho]}
        for i in range(maxiter - 1):
            self.initialize()
            results = self.fit()
            history["params"].append(results.params)
            if i == 0:
                last = results.params
            else:
                diff = np.max(np.abs(last - results.params) / np.abs(last))
                if diff < rtol:
                    converged = True
                    break
                last = results.params
            self.rho, _ = yule_walker(
                results.resid, order=self.order, df=None, result_object=False
            )
            history["rho"].append(self.rho)

        # why not another call to self.initialize
        # Use kwarg to insert history
        if not converged and maxiter > 0:
            # maxiter <= 0 just does OLS
            self.initialize()

        # if converged then this is a duplicate fit, because we did not
        # update rho
        results = self.fit(history=history, **kwargs)
        results.iter = i + 1
        # add last fit to history, not if duplicate fit
        if not converged:
            results.history["params"].append(results.params)
            results.iter += 1

        results.converged = converged

        return results

    def whiten(self, x):
        r"""
        For an AR(p) process, the errors are modeled as

        .. math::

            u_t = \rho_1 u_{t-1} + \cdots + \rho_p u_{t-p} + \epsilon_t,

        where :math:`\epsilon_t` is white noise. The corresponding whitening
        transformation is

        .. math::

            \epsilon_t = u_t - \sum_{i=1}^{p} \rho_i u_{t-i}.

        Whitening using this method drops the initial p observations.

        Parameters
        ----------
        x : array_like
            The data to be whitened.

        Returns
        -------
        ndarray
            The whitened data.
        """
        x = np.asarray(x, np.float64)
        _x = x.copy()

        # the following loops over the first axis,  works for 1d and nd
        for i in range(self.order):
            _x[(i + 1) :] = _x[(i + 1) :] - self.rho[i] * x[0 : -(i + 1)]
        return _x[self.order :]

    def hessian_factor(self, params, scale=None, observed=True):
        """
        Not available, the whitening of GLSAR cannot be written as weights.

        Parameters
        ----------
        params : ndarray
            Not used.
        scale : float, optional
            Not used.
        observed : bool, optional
            Not used.

        Raises
        ------
        NotImplementedError
            Always. The whitened design matrix has ``nobs - order`` rows and
            each row mixes neighboring observations, so there is no
            per-observation weight vector for which
            ``(exog.T * weights).dot(exog)`` equals ``wexog.T.dot(wexog)``.
            `fit`, `predict`, and other core results are unaffected.

        Notes
        -----
        ``GLSAR`` inherited ``GLS.hessian_factor``, which returned a vector
        with one entry for each of the ``nobs`` observations and did not
        reproduce the cross-product of the whitened design.
        """
        raise NotImplementedError(
            "hessian_factor is not available for GLSAR: the whitened design "
            "has nobs - order rows and each row mixes neighboring "
            "observations, so a 1d per-observation weight vector cannot "
            "represent its cross-product. This affects only diagnostics "
            "built on hessian_factor; fit(), predict(), and other core "
            "results are unaffected."
        )


class YuleWalkerResult(NamedTuple):
    """
    Result of :func:`yule_walker`.

    Parameters
    ----------
    rho : ndarray
        The AR(p) coefficients.
    sigma : float
        The estimate of the standard deviation of the innovations, nan if
        the estimated innovation variance is not positive.
    Rinv : ndarray or None
        The inverse of the autocovariance matrix ``R``, or None if
        ``yule_walker`` was called with ``inv=False``.
    """

    rho: np.ndarray
    sigma: float
    Rinv: np.ndarray | None


@_returns_python_scalars
def yule_walker(x, order=1, method="adjusted", df=None, inv=False, demean=True, *,
                result_object: bool | None = None):
    r"""
    Estimate AR(p) parameters from a sequence using the Yule-Walker equations.
    The method provides either adjusted or maximum-likelihood estimates,
    depending on the value of ``method``.


    Parameters
    ----------
    x : array_like
        A 1d array, or a 2d array with a single column.
    order : int, optional
        The order of the autoregressive process.  Default is 1.
    method : {'adjusted', 'mle'}, optional
       Method determines the denominator used to estimate the
       autocovariance at lag k.
       If 'mle', the denominator is n=X.shape[0], if 'adjusted'
       the denominator is n-k.  The default is adjusted.
    df : int, optional
       Specifies the degrees of freedom. If `df` is supplied, then it
       is assumed the X has `df` degrees of freedom rather than `n`.
       Default is None.

       .. versionchanged:: 0.16.0

          `df` must be positive; 0 or a negative value raises a
          ``ValueError``. Before, ``df=0`` was treated as None.
    inv : bool, optional
        If inv is True the inverse of R is also returned.  Default is
        False.
    demean : bool, optional
        True, the mean is subtracted from `X` before estimation.
    result_object : bool, optional
        Flag indicating whether to return the results as a
        ``YuleWalkerResult`` NamedTuple instead of a plain tuple. If
        ``None`` (the default), the current tuple-returning behavior is
        used and a ``FutureWarning`` is issued. If ``inv`` is True,
        a ``YuleWalkerResult`` is always returned.

        .. deprecated:: 0.15.0

            In release 0.17.0 or after July 2028, whichever is later, the
            default will change to returning a ``YuleWalkerResult``.
            Set ``result_object=True`` to opt in now, or
            ``result_object=False`` to silence the warning and keep the
            current return type. ``YuleWalkerResult`` will become mandatory
            in release 0.18.0 or after July 2028, whichever is later.

    Returns
    -------
    YuleWalkerResult
        If ``result_object=True``, a NamedTuple with fields ``rho``,
        ``sigma``, and ``Rinv`` (``Rinv`` is ``None`` unless ``inv=True``).
        See :class:`~statsmodels.regression.linear_model.YuleWalkerResult`.

    Otherwise (the deprecated default), a plain tuple made up of:

    rho : ndarray
        AR(p) coefficients computed using the Yule-Walker method.
    sigma : float
        The estimate of the residual standard deviation, nan if the
        estimated residual variance is not positive.
    Rinv : ndarray, optional
        The inverse of R. Only returned if ``inv`` is True, otherwise ``None``.

    See Also
    --------
    burg : Burg's AR estimator.

    Notes
    -----
    The Yule-Walker estimator is based on the autocorrelation structure of
    a weakly stationary process. Under stationarity, the covariance between
    two observations depends only on their lag:

    .. math::

        \operatorname{Cov}(X_t, X_{t-k}) = \gamma_k.

    For an AR(p) process, the Yule-Walker equations can be written as

    .. math::

        R \phi = r,

    where ``R`` is the Toeplitz autocovariance matrix constructed from the
    estimated autocovariances at lags 0 through ``p - 1``, ``\phi`` is the
    vector of AR(p) parameters, and ``r`` is the vector of estimated
    autocovariances at lags 1 through ``p``.

    In practice, the theoretical autocovariances are replaced by their
    sample estimates.

    The reference below formulates the Yule-Walker equations in terms of
    autocorrelations, whereas this implementation uses autocovariances.
    The two formulations are equivalent up to normalization by the variance.

    .. versionchanged:: 0.16.0

       Complex ``x`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> from statsmodels.datasets.sunspots import load
    >>> data = load()
    >>> res = sm.regression.yule_walker(data.endog, order=4, method="mle",
    ...                                 result_object=True)

    >>> res.rho
    array([ 1.28310031, -0.45240924, -0.20770299,  0.04794365])
    >>> res.sigma
    16.80802273

    References
    ----------
    http://www-stat.wharton.upenn.edu/~steele/Courses/956/ResourceDetails/YWSourceFiles/YW-Eshel.pdf
    """
    result_object = bool_like(result_object, "result_object", optional=True)
    method = string_like(method, "method", options=("adjusted", "mle"))

    # TODO: Require??
    x = array_like(x, "x").copy()  # demeaned in place below
    order = int_like(order, "order", optional=False, bool_deprecated=True)
    if order < 0:
        # a negative order used to leak a bare IndexError from the
        # autocovariance loop; order 0 stays valid — it yields empty AR
        # parameters (AR(0) is white noise) as the empty loop below produces.
        # Orders >= nobs keep main's behavior (degenerate but long-standing),
        # pinned by test_pacf_1_obs and test_invalid_xfail.
        raise ValueError(f"order must be a non-negative integer, got {order}")
    if demean:
        if not x.flags.writeable:
            x = np.require(x, requirements="W")
        x -= x.mean()
    if df is None:
        n = x.shape[0]
    elif df > 0:
        n = df
    else:
        raise ValueError(f"df must be positive, got {df}")

    # this handles df_resid ie., n - p
    adj_needed = method == "adjusted"

    if x.ndim > 1 and x.shape[1] != 1:
        raise ValueError("expecting a vector to estimate AR parameters")
    r = np.zeros(order + 1, np.float64)
    r[0] = (x**2).sum() / n
    for k in range(1, order + 1):
        r[k] = (x[0:-k] * x[k:]).sum() / (n - k * adj_needed)
    R = toeplitz(r[:-1])

    try:
        rho = np.linalg.solve(R, r[1:])
    except np.linalg.LinAlgError as err:
        if "Singular matrix" in str(err):
            warnings.warn(
                "Matrix is singular. Using pinv.",
                SingularMatrixWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            rho = np.linalg.pinv(R) @ r[1:]
        else:
            raise

    sigmasq = r[0] - (r[1:] * rho).sum()
    if not np.isnan(sigmasq) and sigmasq > 0:
        sigma = np.sqrt(sigmasq)
    else:
        sigma = np.nan
    Rinv = np.linalg.inv(R) if inv else None

    if result_object is None and not inv:
        warnings.warn(
            "yule_walker currently returns a plain tuple whose length "
            "depends on the inv argument. In release 0.17 or after July "
            "2028, whichever is later, the default behavior will switch "
            "to returning a YuleWalkerResult NamedTuple. Set "
            "result_object=True to switch now, or result_object=False "
            "to keep the current behavior and silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    if result_object or inv:
        return YuleWalkerResult(rho, sigma, Rinv)
    return rho, sigma


@_returns_python_scalars
def burg(endog, order=1, demean=True):
    """
    Compute Burg's AP(p) parameter estimator.

    Parameters
    ----------
    endog : array_like
        The endogenous variable.
    order : int, optional
        Order of the AR.  Default is 1.

        .. deprecated:: 0.16.0

           A non-integral float (such as ``2.5``), a str or bytes (such as
           ``"2"``) or a bool order emits a ``FutureWarning`` and is truncated
           by ``int`` as before. It will raise a ``TypeError`` after
           statsmodels 0.18 is released. An integral float such as ``2.0`` is
           still accepted.
    demean : bool, optional
        Flag indicating to subtract the mean from endog before estimation.

    Returns
    -------
    rho : ndarray
        The AR(p) coefficients computed using Burg's algorithm.
    sigma2 : float
        The estimate of the residual variance.

    See Also
    --------
    yule_walker : Estimate AR parameters using the Yule-Walker method.

    Notes
    -----
    AR model estimated includes a constant that is estimated using the sample
    mean (see [1]_). This value is not reported.

    References
    ----------
    .. [1] Brockwell, P.J. and Davis, R.A., 2016. Introduction to time series
        and forecasting. Springer.

    Examples
    --------
    >>> import statsmodels.api as sm
    >>> from statsmodels.datasets.sunspots import load
    >>> data = load()
    >>> rho, sigma2 = sm.regression.linear_model.burg(data.endog, order=4)

    >>> rho
    array([ 1.30934186, -0.48086633, -0.20185982,  0.05501941])
    >>> sigma2
    271.2467307

    """
    # Avoid circular imports
    from statsmodels.tsa.stattools import levinson_durbin_pacf, pacf_burg

    endog = np.squeeze(np.asarray(endog))
    if endog.ndim != 1:
        raise ValueError("endog must be 1-d or squeezable to 1-d.")
    if isinstance(order, (str, bytes)):
        try:
            int_order = int(order)
        except ValueError:
            raise ValueError(f"order must be an integer, got {order!r}") from None
    elif isinstance(order, (bool, np.bool_)) or (
        isinstance(order, (float, np.floating)) and not is_int_like(order)
    ):
        # int() raises for nan and inf, before any warning
        int_order = int(order)
    else:
        int_order = None
        order = int_like(order, "order")
    if int_order is not None:
        warnings.warn(
            f"order must be an integer, got {order!r}, which is converted to "
            f"{int_order} for now. A non-integral float, str, bytes or bool order "
            "will raise a TypeError after statsmodels 0.18 is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        order = int_order
    if order < 1:
        raise ValueError("order must be an integer larger than 1")
    if demean:
        endog = endog - endog.mean()
    _pacf_burg_result = pacf_burg(endog, order, demean=demean)
    pacf, sigma = _pacf_burg_result.pacf, _pacf_burg_result.sigma2
    ar = levinson_durbin_pacf(pacf).arcoefs
    return ar, sigma[-1]


class CompareLRTestResult(NamedTuple):
    """
    Result of :meth:`RegressionResults.compare_lr_test`.

    Attributes
    ----------
    statistic : float
        The likelihood ratio statistic, or its large sample (LM) version if
        ``large_sample`` is True.
    pvalue : float
        The p-value of the statistic from the chi-square distribution with
        ``df_diff`` degrees of freedom.
    df_diff : float
        The degrees of freedom of the restriction, the difference between
        the residual degrees of freedom of the two models.
    """

    statistic: float
    pvalue: float
    df_diff: int


class ELTestResult(NamedTuple):
    """
    Result of :meth:`OLSResults.el_test`.

    Attributes
    ----------
    statistic : float
        -2 times the empirical log-likelihood ratio at the hypothesized
        values.
    pvalue : float
        The p-value of the statistic from the chi-square distribution with
        ``len(param_nums)`` degrees of freedom.
    weights : ndarray or None
        The empirical likelihood weights at the hypothesized values if
        ``return_weights`` or ``ret_params`` is True, otherwise None.
    nuisance_params : ndarray or None
        The parameter vector that maximizes the empirical likelihood at the
        hypothesized values if ``ret_params`` is True and there are nuisance
        parameters, otherwise None.
    """

    statistic: float
    pvalue: float
    weights: np.ndarray | None
    nuisance_params: np.ndarray | None


class BetaCoefficientsResults:
    """
    Results class for standardized regression coefficients (beta weights).

    Parameters
    ----------
    contrast_res : ContrastResults
        Underlying ContrastResults from t_test.
    names : list of str
        Names of the regressors.
    is_pandas : bool, default True
        Whether to return pandas Series/DataFrame or numpy ndarrays.
    """

    def __init__(self, contrast_res, names, is_pandas=True):
        self._contrast = contrast_res
        self.names = list(names)
        self._is_pandas = is_pandas

    @property
    def params(self):
        """Standardized regression coefficients (beta)."""
        vals = self._contrast.effect
        if self._is_pandas:
            return pd.Series(vals, index=self.names, name="beta")
        return vals

    @property
    def bse(self):
        """Standard errors of standardized coefficients."""
        vals = self._contrast.sd
        if self._is_pandas:
            return pd.Series(vals, index=self.names, name="std_err")
        return vals

    @property
    def tvalues(self):
        """t-statistics for standardized coefficients."""
        vals = self._contrast.tvalue
        if self._is_pandas:
            return pd.Series(vals, index=self.names, name="t")
        return vals

    @property
    def pvalues(self):
        """p-values for standardized coefficients."""
        vals = self._contrast.pvalue
        if self._is_pandas:
            return pd.Series(vals, index=self.names, name="pvalue")
        return vals

    def conf_int(self, alpha=0.05):
        """Confidence intervals for standardized coefficients."""
        ci = self._contrast.conf_int(alpha=alpha)
        if self._is_pandas:
            return pd.DataFrame(ci, index=self.names, columns=["lower", "upper"])
        return ci

    def summary_frame(self, alpha=0.05):
        """
        Return standardized coefficient results as a pandas DataFrame.
        """
        df = self._contrast.summary_frame(alpha=alpha)
        df.index = self.names
        df.rename(columns={"coef": "beta"}, inplace=True)
        return df

    def summary(self, alpha=0.05):
        """
        Return a formatted summary table of standardized coefficients.
        """
        table = self._contrast.summary(xname=self.names, alpha=alpha)
        table.title = "Standardized Coefficients (Beta Weights)"
        return table

    def __str__(self):
        return str(self.summary())

    def __repr__(self):
        return self.__str__()


def _constant_endog(model):
    """
    Whether the dependent variable is constant over the observations used.

    The centered sums of squares of a constant are only rounding noise if its
    mean is not exactly representable, so they cannot be tested against 0.
    Observations with a weight of 0 do not enter the fit and are left out.
    """
    endog = model.endog
    if endog is None:
        # Removed by remove_data, which keeps the sums of squares that are
        # stored, such as those of rolling regressions
        return False
    weights = getattr(model, "weights", None)
    if weights is not None:
        endog = endog[weights != 0]
    return bool(endog.size and np.max(endog) == np.min(endog))


def _implicit_constant_restrictions(exog, df_model):
    """
    Restrictions under which the fitted values are constant

    For a design with an implicit constant, for example a full set of dummy
    variables.

    Parameters
    ----------
    exog : ndarray
        Design matrix that spans the constant without having a constant column.
    df_model : int
        The rank of exog minus 1, the number of restrictions.

    Returns
    -------
    ndarray
        Matrix with df_model rows that span the rows of the demeaned exog, so
        that ``r_matrix @ params`` is zero if and only if the fitted values are
        constant. It has no rows if exog does not span the constant, which
        ``hasconst=True`` does not check.
    """
    # the columns are scaled so that the rank does not depend on their units
    scale = np.linalg.norm(exog, axis=0)
    scale[scale == 0] = 1
    _, s, vt = np.linalg.svd((exog - exog.mean(0)) / scale, full_matrices=False)
    # demeaning lowers the rank by one only if exog spans the constant
    if np.any(s[df_model:] > max(exog.shape) * np.finfo(float).eps):
        df_model = 0
    return vt[:df_model] * scale


def _validate_use_t(use_t):
    """None or a bool, with a FutureWarning for other values"""
    if use_t is None or is_bool_like(use_t, strict=True):
        return bool_like(use_t, "use_t", optional=True, strict=True)
    warnings.warn(
        f"use_t must be a bool or None, got {use_t!r}. It is converted with "
        "bool() for now. A TypeError will be raised after statsmodels 0.18 "
        "is released.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    return bool(use_t)


class RegressionResults(base.LikelihoodModelResults):
    r"""
    This class summarizes the fit of a linear regression model.

    It handles the output of contrasts, estimates of covariance, etc.

    Parameters
    ----------
    model : RegressionModel
        The regression model instance.
    params : ndarray
        The estimated parameters.
    normalized_cov_params : ndarray
        The normalized covariance parameters.
    scale : float
        The estimated scale of the residuals.
    cov_type : str
        The covariance estimator used in the results.
    cov_kwds : dict
        Additional keywords used in the covariance specification.
    use_t : bool, optional
        Flag indicating to use the Student's t in inference. If None, the
        default, True for ``cov_type="nonrobust"`` and False otherwise.

        .. deprecated:: 0.16.0

           A value that is not a bool or None, such as ``1`` or ``"yes"``,
           emits a ``FutureWarning`` and is converted with ``bool``. It will
           raise a ``TypeError`` after statsmodels 0.18 is released.
    **kwargs
        Additional keyword arguments used to initialize the results.

    Attributes
    ----------
    pinv_wexog
        See model class docstring for implementation details.
    cov_type
        Parameter covariance estimator used for standard errors and t-stats.
    df_model
        Model degrees of freedom. The number of regressors `p`. Does not
        include the constant if one is present.
    df_resid
        Residual degrees of freedom. `n - p - 1`, if a constant is present.
        `n - p` if a constant is not included.
    het_scale
        adjusted squared residuals for heteroscedasticity robust standard
        errors. Is only available after `HC#_se` or `cov_HC#` is called.
        See HC#_se for more information.

        .. versionchanged:: 0.16.0

           A Series with pandas data. It was an array.
    history
        Estimation history for iterative estimators.
    model
        A pointer to the model instance that called fit() or results.
    params
        The linear coefficients that minimize the least squares
        criterion.  This is usually called Beta for the classical
        linear model.

    """

    _cache = {}  # needs to be a class attribute for scale setter?

    def __init__(
        self,
        model,
        params,
        normalized_cov_params=None,
        scale=1.0,
        cov_type="nonrobust",
        cov_kwds=None,
        use_t=None,
        **kwargs,
    ):
        super().__init__(model, params, normalized_cov_params, scale)

        use_t = _validate_use_t(use_t)
        self._cache = {}
        # model need not be a RegressionModel: GLM._fit_irls and GLMGam._fit_pirls
        # wrap start_params in a RegressionResults when maxiter == 0, and
        # NonlinearLS does the same. Those models never compute singular values.
        self._wexog_singular_values = getattr(model, "wexog_singular_values", None)

        self.df_model = model.df_model
        self.df_resid = model.df_resid

        if cov_type == "nonrobust":
            from statsmodels.base.covtype import _warn_unused_cov_kwds

            _warn_unused_cov_kwds(cov_kwds)
            self.cov_type = "nonrobust"
            self.cov_kwds = {
                "description": "Standard Errors assume that the covariance matrix of "
                               "the errors is correctly specified."
            }
            if use_t is None:
                use_t = True  # TODO: class default
            self.use_t = use_t
        else:
            if cov_kwds is None:
                cov_kwds = {}
            if "use_t" in cov_kwds:
                # TODO: we want to get rid of 'use_t' in cov_kwds
                use_t_2 = cov_kwds.pop("use_t")
                if use_t is None:
                    use_t = _validate_use_t(use_t_2)
                # TODO: warn or not?
            self.get_robustcov_results(
                cov_type=cov_type, use_self=True, use_t=use_t, **cov_kwds
            )
        for key, value in kwargs.items():
            setattr(self, key, value)

    def conf_int(self, alpha=0.05):
        """
        Compute the confidence interval of the fitted parameters.

        Parameters
        ----------
        alpha : float, optional
            The `alpha` level for the confidence interval. The default
            `alpha` = .05 returns a 95% confidence interval.

        Returns
        -------
        ndarray or DataFrame
            The lower (column 0) and upper (column 1) bounds of the
            confidence intervals, one row per parameter. A DataFrame indexed
            by the parameter names if the model was fit with pandas data.

        Notes
        -----
        The confidence interval is based on Student's t-distribution if
        ``use_t`` is True and on the normal distribution otherwise.

        """
        # keep method for docstring for now
        ci = super().conf_int(alpha=alpha)
        return ci

    @cache_readonly
    def nobs(self):
        """Number of observations n"""
        # Plain (non-cached_data) fallback so a value already computed here
        # survives remove_data(), which clears model.wexog.
        nobs_int = self.__dict__.get("_nobs_int")
        if nobs_int is None:
            nobs_int = float(self.model.wexog.shape[0])
            self.__dict__["_nobs_int"] = nobs_int
        return nobs_int

    @cache_readonly
    def fittedvalues(self):
        """The predicted values for the original (unwhitened) design"""
        fittedvalues = self.model.predict(self.params, self.model.exog)
        if isinstance(self.model, OLS) and self.model.offset is not None:
            # the fitted values include the offset, as OLS.predict does
            fittedvalues = fittedvalues + self.model.offset
        return fittedvalues

    @cache_readonly
    def wresid(self):
        """
        The residuals of the transformed/whitened regressand and regressor(s).
        """
        return self.model.wendog - self.model.predict(self.params, self.model.wexog)

    @cache_readonly
    def resid(self):
        """The residuals of the model"""
        resid = self.model.endog - self.model.predict(self.params, self.model.exog)
        if isinstance(self.model, OLS) and self.model.offset is not None:
            resid = resid - self.model.offset
        return resid

    # TODO: fix writable example
    @cache_writable()
    def scale(self):
        """
        A scale factor for the covariance matrix.

        The Default value is ssr/(n-p).  Note that the square root of `scale`
        is often called the standard error of the regression.
        """
        wresid = self.wresid
        return np.dot(wresid, wresid) / self.df_resid

    @Appender(base.LikelihoodModelResults.remove_data.__doc__)
    def remove_data(self):
        # cov_params, bse and get_prediction need the scale, which is computed
        # from the residuals. remove_data keeps a computed scale.
        _ = self.scale
        super().remove_data()

    @cache_readonly
    def ssr(self):
        """Sum of squared (whitened) residuals"""
        wresid = self.wresid
        return np.dot(wresid, wresid)

    @cache_readonly
    def centered_tss(self):
        """The total (weighted) sum of squares centered about the mean"""
        model = self.model
        weights = model.weights
        sigma = model.sigma
        if weights is not None:
            endog = model.endog
            if isinstance(model, OLS) and model.offset is not None:
                # the total sum of squares of endog - offset
                endog = endog - model.offset
            mean = np.average(endog, weights=weights)
            return np.sum(weights * (endog - mean) ** 2)
        elif sigma is not None:
            # Exactly matches WLS when sigma is diagonal
            iota = np.ones_like(model.endog)
            iota = model.whiten(iota)
            mean = model.wendog.dot(iota) / iota.dot(iota)
            err = model.endog - mean
            err = model.whiten(err)
            return np.sum(err**2)
        else:
            centered_endog = model.wendog - model.wendog.mean()
            return np.dot(centered_endog, centered_endog)

    @cache_readonly
    def uncentered_tss(self):
        """
        Uncentered sum of squares.

        The sum of the squared values of the (whitened) endogenous response
        variable.
        """
        wendog = self.model.wendog
        return np.dot(wendog, wendog)

    @cache_readonly
    def ess(self):
        """
        The explained sum of squares.

        If a constant is present, the centered total sum of squares minus the
        sum of squared residuals. If there is no constant, the uncentered total
        sum of squares is used.
        """
        if self.k_constant:
            return self.centered_tss - self.ssr
        else:
            return self.uncentered_tss - self.ssr

    @cache_readonly
    def rsquared(self):
        """
        R-squared of the model.

        This is defined here as 1 - `ssr`/`centered_tss` if the constant is
        included in the model and 1 - `ssr`/`uncentered_tss` if the constant is
        omitted.

        .. versionchanged:: 0.16.0

           Returns nan when the dependent variable is constant, instead of a
           large negative or non-finite value.
        """
        if self.k_constant:
            if _constant_endog(self.model):
                return np.nan
            return 1 - np.divide(self.ssr, self.centered_tss)
        if np.all(self.uncentered_tss == 0):
            return np.nan
        return 1 - self.ssr / self.uncentered_tss

    @cache_readonly
    def rsquared_adj(self):
        """
        Adjusted R-squared.

        This is defined here as 1 - (`nobs`-1)/`df_resid` * (1-`rsquared`)
        if a constant is included and 1 - `nobs`/`df_resid` * (1-`rsquared`) if
        no constant is included.
        """
        return 1 - (
            np.divide(self.nobs - self.k_constant, self.df_resid) * (1 - self.rsquared)
        )

    @cache_readonly
    def mse_model(self):
        """
        Mean squared error the model.

        The explained sum of squares divided by the model degrees of freedom.
        """
        if np.all(self.df_model == 0.0):
            return np.full_like(self.ess, np.nan)
        return self.ess / self.df_model

    @cache_readonly
    def mse_resid(self):
        """
        Mean squared error of the residuals.

        The sum of squared residuals divided by the residual degrees of
        freedom.
        """
        if np.all(self.df_resid == 0.0):
            return np.full_like(self.ssr, np.nan)
        return self.ssr / self.df_resid

    @cache_readonly
    def mse_total(self):
        """
        Total mean squared error.

        The centered total sum of squares divided by ``nobs - 1`` if the
        model has a constant, and the uncentered total sum of squares divided
        by ``nobs`` if it does not.
        """
        if np.all(self.df_resid + self.df_model == 0.0):
            return np.full_like(self.centered_tss, np.nan)
        if self.k_constant:
            return self.centered_tss / (self.df_resid + self.df_model)
        else:
            return self.uncentered_tss / (self.df_resid + self.df_model)

    @cache_readonly
    def fvalue(self):
        """
        F-statistic of the fully specified model.

        Calculated as the mean squared error of the model divided by the mean
        squared error of the residuals if the nonrobust covariance is used.
        Otherwise computed using a Wald-like quadratic form that tests whether
        all coefficients (excluding the constant) are zero.

        .. versionchanged:: 0.16.0

           Returns nan when the model has a constant and the dependent
           variable is constant, as ``rsquared`` does, instead of a number
           computed from rounding noise.

        .. versionchanged:: 0.16.0

           With a robust ``cov_type`` and an implicit constant, for example a
           full set of dummy variables, the test that the fitted values are
           constant is computed. Before, nan was returned.
        """
        if self.k_constant and _constant_endog(self.model):
            return np.nan
        if self.cov_type != "nonrobust":
            # with heteroscedasticity or correlation robustness
            k_params = self.normalized_cov_params.shape[0]
            mat = np.eye(k_params)
            const_idx = self.model.data.const_idx
            if self.model.data.k_constant == 1:
                if const_idx is None:
                    # implicit constant, e.g., all dummies
                    mat = _implicit_constant_restrictions(
                        self.model.exog, int(self.df_model)
                    )
                else:
                    idx = lrange(k_params)
                    idx.pop(const_idx)
                    mat = mat[idx]  # remove constant
                if mat.size == 0:  # see  #3642
                    return np.nan
            if np.isnan(self.cov_params(r_matrix=mat)).any():
                # not identified, e.g. HC2/HC3 with leverage one, see #10659
                return np.nan
            ft = self.f_test(mat)
            # using backdoor to set another attribute that we already have
            self._cache["f_pvalue"] = float(ft.pvalue)
            return float(ft.fvalue)
        else:
            # for standard homoscedastic case
            return np.divide(self.mse_model, self.mse_resid)

    @cache_readonly
    def f_pvalue(self):
        """
        The p-value of the F-statistic

        .. versionchanged:: 0.16.0

           Nan where ``fvalue`` is nan because the dependent variable is
           constant.

        .. versionchanged:: 0.16.0

           With a robust ``cov_type``, the p-value of ``f_test``, for example
           with the number of groups minus 1 as denominator degrees of freedom
           if ``cov_type="cluster"``. Before, ``df_resid`` was used unless
           ``fvalue`` had been accessed first.
        """
        # Special case for df_model 0
        if self.df_model == 0:
            return np.full_like(self.fvalue, np.nan)
        fvalue = self.fvalue
        if "f_pvalue" in self._cache:
            # stored by fvalue, which uses f_test with a robust covariance
            return self._cache["f_pvalue"]
        return stats.f.sf(fvalue, self.df_model, self.df_resid)

    @cache_readonly
    def bse(self):
        """The standard errors of the parameter estimates"""
        return np.sqrt(np.diag(self.cov_params()))

    @cache_readonly
    def aic(self):
        r"""
        Akaike's information criteria.

        For a model with a constant :math:`-2llf + 2(df\_model + 1)`. For a
        model without a constant :math:`-2llf + 2(df\_model)`.
        """
        return self.info_criteria("aic")

    @cache_readonly
    def bic(self):
        r"""
        Bayes' information criteria.

        For a model with a constant :math:`-2llf + \log(n)(df\_model+1)`.
        For a model without a constant :math:`-2llf + \log(n)(df\_model)`.
        """
        return self.info_criteria("bic")

    @_returns_python_scalars
    def info_criteria(self, crit, dk_params=0):
        """
        Return an information criterion for the model.

        Parameters
        ----------
        crit : {'aic', 'bic', 'aicc', 'hqic'}
            One of 'aic', 'bic', 'aicc' or 'hqic'.
        dk_params : int or float, optional
            Correction to the number of parameters used in the information
            criterion. By default, only mean parameters are included, the
            scale parameter is not included in the parameter count.
            Use ``dk_params=1`` to include scale in the parameter count.

        Returns
        -------
        float
            Value of information criterion.

        References
        ----------
        .. [BurnhamAnderson2002] Burnham KP, Anderson KR (2002). Model Selection
           and Multimodel Inference; Springer New York.
        """
        crit = string_like(crit, "crit", options=("aic", "bic", "aicc", "hqic"))
        k_params = self.df_model + self.k_constant + dk_params

        if crit == "aic":
            return -2 * self.llf + 2 * k_params
        elif crit == "bic":
            bic = -2 * self.llf + np.log(self.nobs) * k_params
            return bic
        elif crit == "aicc":
            from statsmodels.tools.eval_measures import aicc

            return aicc(self.llf, self.nobs, k_params)
        else:  # crit == "hqic"
            from statsmodels.tools.eval_measures import hqic

            return hqic(self.llf, self.nobs, k_params)

    @cache_readonly
    def eigenvals(self):
        """
        Return eigenvalues sorted in decreasing order.

        The eigenvalues of the inner product of the whitened exogenous
        variables, ``wexog.T @ wexog``. There is one for each parameter.

        .. versionchanged:: 0.16.0

           With fewer observations than parameters, the zero eigenvalues are
           included, so that ``condition_number`` is inf. Before, only one
           eigenvalue for each observation was returned.
        """
        if self._wexog_singular_values is not None:
            eigvals = self._wexog_singular_values**2
            # the thin SVD of an n x k wexog has min(n, k) singular values;
            # X'X has k eigenvalues, k - n of them zero when n < k
            k_params = self.params.shape[0]
            if eigvals.shape[0] < k_params:
                n_zero = k_params - eigvals.shape[0]
                eigvals = np.concatenate([eigvals, np.zeros(n_zero)])
        else:
            wx = self.model.wexog
            eigvals = np.linalg.eigvalsh(wx.T @ wx)
        return np.sort(eigvals)[::-1]

    @cache_readonly
    def condition_number(self):
        """
        Return condition number of exogenous matrix.

        Calculated as ratio of largest to smallest singular value of the
        exogenous variables. This value is the same as the square root of
        the ratio of the largest to smallest eigenvalue of the inner-product
        of the exogenous variables.

        .. versionchanged:: 0.16.0

           inf when there are fewer observations than parameters, see
           ``eigenvals``. Before, the zero eigenvalues were left out and a
           finite value was returned.
        """
        eigvals = self.eigenvals
        if eigvals[-1] > 0:
            return np.sqrt(eigvals[0] / eigvals[-1])
        else:
            return np.inf

    def _HCCM(self, scale):
        H = np.dot(self.model.pinv_wexog, scale[:, None] * self.model.pinv_wexog.T)
        return H

    def _abat_diagonal(self, a, b):
        # equivalent to np.diag(a @ b @ a.T)
        return np.einsum("ij,ik,kj->i", a, a, b)

    @cache_readonly
    def cov_HC0(self):
        """
        Heteroscedasticity robust covariance matrix. See HC0_se.

        A DataFrame indexed by the parameter names if the model was fit
        with pandas data.

        .. versionchanged:: 0.16.0

           Wrapped for pandas data; before, an ndarray was returned.
        """
        self.het_scale = self.wresid**2
        cov_HC0 = self._HCCM(self.het_scale)
        return cov_HC0

    @cache_readonly
    def cov_HC1(self):
        """
        Heteroscedasticity robust covariance matrix. See HC1_se.

        A DataFrame indexed by the parameter names if the model was fit
        with pandas data.

        .. versionchanged:: 0.16.0

           Wrapped for pandas data; before, an ndarray was returned.
        """
        self.het_scale = self.nobs / (self.df_resid) * (self.wresid**2)
        cov_HC1 = self._HCCM(self.het_scale)
        return cov_HC1

    @cache_readonly
    def cov_HC2(self):
        """
        Heteroscedasticity robust covariance matrix. See HC2_se.

        A DataFrame indexed by the parameter names if the model was fit
        with pandas data.

        .. versionchanged:: 0.16.0

           Wrapped for pandas data; before, an ndarray was returned.
        """
        import statsmodels.stats.sandwich_covariance as sw

        h, lev_one = sw._hc_leverage(self)
        self.het_scale = self.wresid**2 / (1 - h)
        cov_HC2 = sw._nan_lev_one_params(self, self._HCCM(self.het_scale), lev_one)
        return cov_HC2

    @cache_readonly
    def cov_HC3(self):
        """
        Heteroscedasticity robust covariance matrix. See HC3_se.

        A DataFrame indexed by the parameter names if the model was fit
        with pandas data.

        .. versionchanged:: 0.16.0

           Wrapped for pandas data; before, an ndarray was returned.
        """
        import statsmodels.stats.sandwich_covariance as sw

        h, lev_one = sw._hc_leverage(self)
        self.het_scale = (self.wresid / (1 - h)) ** 2
        cov_HC3 = sw._nan_lev_one_params(self, self._HCCM(self.het_scale), lev_one)
        return cov_HC3

    @cache_readonly
    def HC0_se(self):
        """
        White's (1980) heteroskedasticity robust standard errors.

        Defined as sqrt(diag(X.T X)^(-1)X.T diag(e_i^(2)) X(X.T X)^(-1)
        where e_i = resid[i].

        When HC0_se or cov_HC0 is called the RegressionResults instance will
        then have another attribute `het_scale`, which is in this case is just
        resid**2.

        """
        return np.sqrt(np.diag(self.cov_HC0))

    @cache_readonly
    def HC1_se(self):
        """
        MacKinnon and White's (1985) heteroskedasticity robust standard errors.

        Defined as sqrt(diag(n/(n-p)*HC_0).

        When HC1_se or cov_HC1 is called the RegressionResults instance will
        then have another attribute `het_scale`, which is in this case is
        n/(n-p)*resid**2.

        """
        return np.sqrt(np.diag(self.cov_HC1))

    @cache_readonly
    def HC2_se(self):
        """
        MacKinnon and White's (1985) heteroskedasticity robust standard errors.

        Defined as (X.T X)^(-1)X.T diag(e_i^(2)/(1-h_ii)) X(X.T X)^(-1)
        where h_ii = x_i(X.T X)^(-1)x_i.T

        When HC2_se or cov_HC2 is called the RegressionResults instance will
        then have another attribute `het_scale`, which is in this case is
        resid^(2)/(1-h_ii).

        .. versionchanged:: 0.16.0

           Observations with leverage one are dropped from the sandwich with a
           ``ValueWarning``, and the variance of the parameters that depend on
           them is ``nan``. Before, it depended on floating point rounding.

        """
        return np.sqrt(np.diag(self.cov_HC2))

    @cache_readonly
    def HC3_se(self):
        """
        MacKinnon and White's (1985) heteroskedasticity robust standard errors.

        Defined as (X.T X)^(-1)X.T diag(e_i^(2)/(1-h_ii)^(2)) X(X.T X)^(-1)
        where h_ii = x_i(X.T X)^(-1)x_i.T.

        When HC3_se or cov_HC3 is called the RegressionResults instance will
        then have another attribute `het_scale`, which is in this case is
        resid^(2)/(1-h_ii)^(2).

        .. versionchanged:: 0.16.0

           Observations with leverage one are dropped from the sandwich with a
           ``ValueWarning``, and the variance of the parameters that depend on
           them is ``nan``. Before, it depended on floating point rounding.

        """
        return np.sqrt(np.diag(self.cov_HC3))

    @cache_readonly
    def resid_pearson(self):
        """
        Residuals, normalized to have unit variance.

        Returns
        -------
        ndarray or Series
            The array `wresid` normalized by the sqrt of the scale to have
            unit variance. A Series with the row labels of the data if the
            model was fit with pandas data.

            .. versionchanged:: 0.16.0

               Wrapped for pandas data; before, an ndarray was returned.
        """
        eps = np.finfo(self.wresid.dtype).eps
        if np.sqrt(self.scale) < 10 * eps * self.model.endog.mean():
            # do not divide if scale is zero close to numerical precision
            warnings.warn(
                "All residuals are 0, cannot compute normed residuals.",
                RuntimeWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            return self.wresid
        else:
            return self.wresid / np.sqrt(self.scale)

    def _is_nested(self, restricted):
        """
        Check whether the restricted model is nested in the current model.

        Parameters
        ----------
        restricted : RegressionResults
            Results of the candidate restricted model.

        Returns
        -------
        nested : bool
            True if nested, otherwise false

        Notes
        -----
        The responses must be identical and the restricted model's whitened
        design must span a proper subspace of the full model's whitened design.

        Appending the restricted design must not change the numerical rank
        of the full design. The rank of the combined matrix is decided by the
        rule of ``fit``, on its columns scaled to unit norm, so that the units
        of the regressors of either model do not matter.

        """
        if self.model.nobs != restricted.model.nobs or not np.array_equal(
            self.model.endog, restricted.model.endog
        ):
            return False

        full_rank = self.model.rank
        restricted_rank = restricted.model.rank
        if full_rank <= restricted_rank:
            return False
        if restricted_rank == 0:
            return True

        full = np.asarray(self.model.wexog, dtype=float)
        small = np.asarray(restricted.model.wexog, dtype=float)
        return column_scaled_rank(np.column_stack((full, small))) == full_rank

    def _warn_if_not_nested(self, restricted):
        # F and LR comparisons also accept summaries without a design matrix.
        model = getattr(restricted, "model", None)
        if not isinstance(model, RegressionModel):
            return
        if self.model.wexog is None or model.wexog is None:
            return  # remove_data() leaves only the summary statistics.
        if not self._is_nested(restricted):
            warnings.warn(
                "The restricted model is not nested in the full model. "
                "The comparison is invalid.",
                InvalidTestWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

    @_returns_python_scalars
    def compare_lm_test(self, restricted, demean=True, use_lr=False, fix_psd=True):
        """
        Use Lagrange Multiplier test to test a set of linear restrictions.

        Parameters
        ----------
        restricted : RegressionResults
            Results of a lower-rank model fit to the same response in the
            same observation order. Each restricted regressor must be a
            linear combination of the full model's regressors after whitening.
        demean : bool, optional
            Flag indicating whether to demean the scores based on the
            residuals from the restricted model.  If True, the covariance of
            the scores are used and the LM test is identical to the large
            sample version of the LR test.
        use_lr : bool, optional
            A flag indicating whether to estimate the covariance of the model
            scores using the unrestricted model. Setting this to True improves
            the power of the test.
        fix_psd : bool, optional
            Only used with two-way clustering. If True, the default, and the
            two-way cluster covariance of the scores is not positive
            definite, its negative eigenvalues and those that are zero up to
            rounding error are set to zero and its pseudo-inverse is used, so
            that the statistic is neither negative nor infinite. A positive
            definite covariance is used as it is. If False, the covariance is
            always used as it is, and the statistic can be negative. See
            Notes.

            .. versionadded:: 0.16.0

        Returns
        -------
        lm_value : float
            The test statistic which has a chi2 distributed.
        p_value : float
            The p-value of the test statistic.
        df_diff : int
            The degrees of freedom of the restriction, i.e., difference in df
            between models.

        Raises
        ------
        ValueError
            If the restricted model is not nested in the current model.

            .. versionchanged:: 0.16.0

               The check now compares the responses and the column spaces
               of the whitened designs. Previously, unrelated regressors
               could pass if they were orthogonal to the full model's
               residuals, and the check depended on the scale of the data.
        TypeError
            If `fix_psd` is not a bool.

        Notes
        -----
        The covariance of the scores follows the ``cov_type`` of this
        results instance; with "HAC" it uses the same ``maxlags`` and kernel.

        .. versionchanged:: 0.16.0

           With ``cov_type="HAC"`` the kernel of the results is used; before,
           the Bartlett kernel was always used.

        With two-way clustering (``cov_type="cluster"`` with two columns of
        groups) the covariance of the scores is the sum
        :math:`S_1 + S_2 - S_{12}` of the one-way cluster covariances of the
        two groupings minus that of their intersection (Cameron, Gelbach and
        Miller, 2011). This sum need not be positive semi-definite, and the
        statistic can then be negative. With ``fix_psd=True`` the sum is
        scaled to :math:`D^{-1/2}(S_1 + S_2 - S_{12})D^{-1/2}`, where
        :math:`D` is the diagonal of :math:`S_1 + S_2 + S_{12}`, so that its
        eigenvalues do not depend on the units of the regressors. If the
        scaled sum has eigenvalues that are negative or zero up to rounding
        error, at most :math:`10 k \\epsilon` with :math:`k` the number of
        regressors and :math:`\\epsilon` the machine epsilon, they are set
        to zero, as Cameron, Gelbach and Miller (2011) suggest for the
        negative ones, and the pseudo-inverse of the result is used, so that
        only the part of the scaled mean score in the space of the positive
        eigenvalues enters the statistic. Eigenvalues that are zero up to
        rounding error come from a singular covariance, for example when the
        clusters of one grouping are nested in fewer clusters of the other
        than there are regressors.

        .. versionchanged:: 0.16.0

           Two-way clustering is supported, also with labels that are not
           numbers, such as strings; before, it raised.

        The LM test examines whether the scores from the restricted model are
        0. If the null is true, and the restrictions are valid, then the
        parameters of the restricted model should be close to the minimum of
        the sum of squared errors, and so the scores should be close to zero,
        on average.

        .. versionchanged:: 0.16.0

           A restricted model fit with pandas data no longer raises.
        """
        from numpy.linalg import inv

        import statsmodels.stats.sandwich_covariance as sw

        fix_psd = bool_like(fix_psd, "fix_psd", strict=True)
        if not self._is_nested(restricted):
            raise ValueError("Restricted model is not nested by full model.")

        # restricted may be a wrapped results instance with a Series wresid
        wresid = np.asarray(restricted.wresid)
        wexog = self.model.wexog
        scores = wexog * wresid[:, None]

        n = self.nobs
        df_full = self.df_resid
        df_restr = restricted.df_resid
        df_diff = df_restr - df_full

        s = scores.mean(axis=0)
        if use_lr:
            scores = wexog * self.wresid[:, None]
            demean = False

        if demean:
            scores = scores - scores.mean(0)[None, :]
        # Form matters here.  If homoskedastics can be sigma^2 (X'X)^-1
        # If Heteroskedastic then the form below is fine
        # If HAC then need to use HAC
        # If Cluster, should use cluster

        cov_type = self.cov_type
        if cov_type == "nonrobust":
            sigma2 = np.mean(wresid**2)
            xpx = np.dot(wexog.T, wexog) / n
            s_inv = inv(sigma2 * xpx)
        elif cov_type in ("HC0", "HC1", "HC2", "HC3"):
            s_inv = inv(np.dot(scores.T, scores) / n)
        elif cov_type == "HAC":
            maxlags = self.cov_kwds["maxlags"]
            weights_func = self.cov_kwds["weights_func"]
            s_hac = sw.S_hac_simple(scores, maxlags, weights_func=weights_func)
            s_inv = inv(s_hac / n)
        elif cov_type == "cluster":
            # cluster robust standard errors
            groups = array_like(self.cov_kwds["groups"], "groups", dtype=None)
            # TODO: Might need demean option in S_crosssection by group?
            # S_crosssection needs integer labels, and nullable integer labels
            # are float after the conversion: use the integer group codes
            from statsmodels.tools.grouputils import combine_indices

            s_inv = None
            if groups.ndim == 2:
                # two-way: S(groups 0) + S(groups 1) - S(intersection),
                # Cameron, Gelbach and Miller (2011)
                s_parts = [
                    sw.S_crosssection(scores, codes)
                    for codes in (
                        combine_indices(groups[:, 0])[0],
                        combine_indices(groups[:, 1])[0],
                        # from the codes of the groupings, as combine_indices
                        # cannot combine object arrays such as strings
                        sw._combine_groups(groups[:, 0], groups[:, 1]),
                    )
                ]
                s_cluster = s_parts[0] + s_parts[1] - s_parts[2]
                if fix_psd:
                    # scale by the diagonal of the sum of the three terms,
                    # which are positive semi-definite: the eigenvalues then
                    # do not depend on the units of the regressors, and
                    # their rounding error is about k * eps
                    scale = np.sqrt(sum(np.diag(part) for part in s_parts))
                    eigval, eigvec = np.linalg.eigh(s_cluster / np.outer(scale, scale))
                    keep = eigval > 10 * eigval.shape[0] * np.finfo(np.float64).eps
                    if not keep.all():
                        # set the negative eigenvalues (CGM, 2011) and those
                        # that are zero up to rounding to zero, and use the
                        # pseudo-inverse of the scaled sum
                        eigvec = eigvec[:, keep] / scale[:, None]
                        s_inv = n * (eigvec / eigval[keep]) @ eigvec.T
            else:
                s_cluster = sw.S_crosssection(scores, combine_indices(groups)[0])
            if s_inv is None:
                s_inv = inv(s_cluster / n)
        else:
            raise ValueError(
                "Only nonrobust, HC, HAC and cluster are " + "currently connected"
            )

        lm_value = n * (s @ s_inv @ s.T)
        p_value = stats.chi2.sf(lm_value, df_diff)
        return lm_value, p_value, df_diff

    @_returns_python_scalars
    def compare_f_test(self, restricted):
        """
        Use F test to test whether restricted model is correct.

        Parameters
        ----------
        restricted : Result instance
            The restricted model is assumed to be nested in the
            current model. The result instance of the restricted model
            is required to have two attributes, residual sum of
            squares, `ssr`, residual degrees of freedom, `df_resid`.

        Returns
        -------
        f_value : float
            The test statistic which has an F distribution.
        p_value : float
            The p-value of the test statistic.
        df_diff : int
            The degrees of freedom of the restriction, i.e., difference in
            df between models.

        Warns
        -----
        InvalidTestWarning
            If either model uses a robust covariance estimator or the
            regression models are not nested.

            .. versionchanged:: 0.16.0

               When both designs are available, the test now warns if the
               nesting conditions in `compare_lm_test` fail. It still returns
               the statistic and p-value, but the inference is invalid.

        Notes
        -----

        This test compares the residual sum of squares of the two
        models.  This is not a valid test, if there is unspecified
        heteroscedasticity or correlation. This method will issue a
        warning if this is detected but still return the results under
        the assumption of homoscedasticity and no autocorrelation
        (sphericity).

        """
        self._warn_if_not_nested(restricted)
        has_robust1 = self.cov_type != "nonrobust"
        has_robust2 = getattr(restricted, "cov_type", "nonrobust") != "nonrobust"

        if has_robust1 or has_robust2:
            warnings.warn(
                "F test for comparison is likely invalid with robust covariance, "
                "proceeding anyway",
                InvalidTestWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        ssr_full = self.ssr
        ssr_restr = restricted.ssr
        df_full = self.df_resid
        df_restr = restricted.df_resid

        df_diff = df_restr - df_full
        f_value = np.divide(ssr_restr - ssr_full, df_diff) / ssr_full * df_full
        p_value = stats.f.sf(f_value, df_diff, df_full)
        return f_value, p_value, df_diff

    @_returns_python_scalars
    def compare_lr_test(self, restricted, large_sample=False, fix_psd=True):
        """
        Likelihood ratio test to test whether restricted model is correct.

        Parameters
        ----------
        restricted : Result instance
            Results of the nested model. The standard test requires the
            log-likelihood ``llf`` and residual degrees of freedom ``df_resid``.
            The large-sample test requires the inputs of `compare_lm_test`.

        large_sample : bool, optional
            Flag indicating whether to use a heteroskedasticity robust version
            of the LR test, which is a modified LM test.
        fix_psd : bool, optional
            Only used with ``large_sample=True`` and two-way clustering, and
            ignored otherwise: the standard test does not use the covariance
            of the scores. If True, the default, the negative eigenvalues of
            the two-way covariance of the scores are set to zero. See
            `compare_lm_test`.

            .. versionadded:: 0.16.0

        Returns
        -------
        CompareLRTestResult
            A NamedTuple with fields:

            statistic : float
                The likelihood ratio which is chisquare distributed with
                df_diff degrees of freedom.
            pvalue : float
                The p-value of the test statistic.
            df_diff : int
                The degrees of freedom of the restriction, i.e., difference
                in df between models.

            The result supports tuple unpacking and indexing, so existing
            code that treats it as a 3-tuple continues to work unchanged.

        Raises
        ------
        ValueError
            If ``large_sample=True`` and `compare_lm_test` rejects the
            restricted model as non-nested.
        TypeError
            If `fix_psd` is not a bool.

        Warns
        -----
        InvalidTestWarning
            If ``large_sample=False`` and either model uses a robust
            covariance estimator or the regression models are not nested.

            .. versionchanged:: 0.16.0

               When both designs are available, the standard test now warns
               if the nesting conditions in `compare_lm_test` fail. It still
               returns the statistic and p-value, but the inference is invalid.

        Notes
        -----
        The exact likelihood ratio is valid for homoskedastic data,
        and is defined as

        .. math:: D=-2\\log\\left(\\frac{\\mathcal{L}_{null}}
           {\\mathcal{L}_{alternative}}\\right)

        where :math:`\\mathcal{L}` is the likelihood of the
        model. With :math:`D` distributed as chisquare with df equal
        to difference in number of parameters or equivalently
        difference in residual degrees of freedom.

        The large sample version of the likelihood ratio is defined as

        .. math:: D=n s^{\\prime}S^{-1}s

        where :math:`s=n^{-1}\\sum_{i=1}^{n} s_{i}`

        .. math:: s_{i} = x_{i,alternative} \\epsilon_{i,null}

        is the average score of the model evaluated using the
        residuals from null model and the regressors from the
        alternative model and :math:`S` is the covariance of the
        scores, :math:`s_{i}`.  The covariance of the scores is
        estimated using the same estimator as in the alternative
        model.

        This test compares the loglikelihood of the two models.  This
        may not be a valid test, if there is unspecified
        heteroscedasticity or correlation. This method will issue a
        warning if this is detected but still return the results
        without taking unspecified heteroscedasticity or correlation
        into account.

        """
        fix_psd = bool_like(fix_psd, "fix_psd", strict=True)
        # See mailing list discussion October 17,
        if large_sample:
            # compare_lm_test always returns a plain 3-tuple (lm_value,
            # p_value, df_diff) today; unpack positionally so the result
            # here is self-consistent regardless of `large_sample`.
            lrstat, lr_pvalue, lrdf = self.compare_lm_test(
                restricted, use_lr=True, fix_psd=fix_psd
            )
        else:
            self._warn_if_not_nested(restricted)
            has_robust1 = self.cov_type != "nonrobust"
            has_robust2 = getattr(restricted, "cov_type", "nonrobust") != "nonrobust"

            if has_robust1 or has_robust2:
                warnings.warn(
                    "Likelihood Ratio test is likely invalid with robust covariance, "
                    "proceeding anyway",
                    InvalidTestWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )

            llf_full = self.llf
            llf_restr = restricted.llf
            df_full = self.df_resid
            df_restr = restricted.df_resid

            lrdf = df_restr - df_full
            lrstat = -2 * (llf_restr - llf_full)
            lr_pvalue = stats.chi2.sf(lrstat, lrdf)

        return CompareLRTestResult(lrstat, lr_pvalue, lrdf)

    def get_robustcov_results(self, cov_type="HC1", use_t=None, **kwargs):
        """
        Create new results instance with robust covariance as default.

        Parameters
        ----------
        cov_type : str, optional
            The type of robust sandwich estimator to use. See Notes below.
            The default is "HC1".
        use_t : bool, optional
            If true, then the t distribution is used for inference.
            If false, then the normal distribution is used.
            If `use_t` is None, then the `use_t` of this results instance is
            kept. That is True for the default (nonrobust) fit and False
            for a fit with a robust ``cov_type``, unless ``use_t`` was
            passed to ``fit``.

            .. deprecated:: 0.16.0

               A value that is not a bool or None emits a ``FutureWarning``
               and is converted with ``bool``. It will raise a
               ``TypeError`` after statsmodels 0.18 is released.
        **kwargs
            Required or optional arguments for robust covariance calculation.
            See Notes below.

        Returns
        -------
        RegressionResults
            This method creates a new results instance with the
            requested robust covariance as the default covariance of
            the parameters.  Inferential statistics like p-values and
            hypothesis tests will be based on this covariance matrix.

            .. versionchanged:: 0.16.0

               ``n_groups`` (the number of clusters, groups or time
               periods, set when the degrees of freedom are adjusted) is
               an attribute of the new results instance. Before, it was
               set on the results instance this method was called on.

        Notes
        -----
        The following covariance types and required or optional arguments are
        currently available:

        - 'fixed scale' uses a predefined scale

          ``scale``: float, optional
            Argument to set the scale. Default is 1.

        - 'HC0', 'HC1', 'HC2', 'HC3': heteroscedasticity robust covariance

          - no keyword arguments

        - 'HAC': heteroskedasticity-autocorrelation robust covariance

          ``maxlags`` : int, required
            number of lags to use

          ``kernel`` : callable or str, optional
            Available kernels are 'bartlett' (default), 'uniform',
            and 'quadratic_spectral'.

          ``use_correction``: bool, optional
            If true, use small sample correction

        - 'cluster': clustered covariance estimator (CRV1)

          ``groups`` : array_like of int, required
            Integer-valued index of clusters or groups.

            .. versionchanged:: 0.16.0

               Negative integers are accepted. They raised a ValueError.

          ``use_correction``: bool, optional
            If True the sandwich covariance is calculated with a small
            sample correction.
            If False the sandwich covariance is calculated without
            small sample correction.

          ``df_correction``: bool, optional
            If True (default), then the degrees of freedom for the
            inferential statistics and hypothesis tests, such as
            pvalues, f_pvalue, conf_int, and t_test and f_test, are
            based on the number of groups minus one instead of the
            total number of observations minus the number of explanatory
            variables. `df_resid` of the results instance is also
            adjusted. When `use_t` is also True, then pvalues are
            computed using the Student's t distribution using the
            corrected values. These may differ substantially from
            p-values based on the normal if the number of groups is
            small.
            If False, then `df_resid` of the results instance is not
            adjusted.


        - 'cluster-crv3': clustered covariance estimator (CRV3)

          ``groups`` : array_like of int, required
            Integer-valued index of clusters or groups.

          ``use_correction``: bool, optional
            If True the sandwich covariance is calculated with a small
            sample correction.
            If False the sandwich covariance is calculated without
            small sample correction.

          ``df_correction``: bool, optional
            If True (default), then the degrees of freedom for the
            inferential statistics and hypothesis tests, such as
            pvalues, f_pvalue, conf_int, and t_test and f_test, are
            based on the number of groups minus one instead of the
            total number of observations minus the number of explanatory
            variables. `df_resid` of the results instance is also
            adjusted. When `use_t` is also True, then pvalues are
            computed using the Student's t distribution using the
            corrected values. These may differ substantially from
            p-values based on the normal if the number of groups is
            small.
            If False, then `df_resid` of the results instance is not
            adjusted.

        - 'cluster-jk': clustered covariance estimator via a cluster-jk

          ``groups`` : array_like of int, required
            Integer-valued index of clusters or groups.

          ``use_correction``: bool, optional
            If True the sandwich covariance is calculated with a small
            sample correction.
            If False the sandwich covariance is calculated without
            small sample correction.

          ``df_correction``: bool, optional
            If True (default), then the degrees of freedom for the
            inferential statistics and hypothesis tests, such as
            pvalues, f_pvalue, conf_int, and t_test and f_test, are
            based on the number of groups minus one instead of the
            total number of observations minus the number of explanatory
            variables. `df_resid` of the results instance is also
            adjusted. When `use_t` is also True, then pvalues are
            computed using the Student's t distribution using the
            corrected values. These may differ substantially from
            p-values based on the normal if the number of groups is
            small.
            If False, then `df_resid` of the results instance is not
            adjusted.

        - 'hac-groupsum': Driscoll and Kraay, heteroscedasticity and
          autocorrelation robust covariance for panel data

          ``time`` : array_like, required
            index of time periods
          ``groups`` : array_like, optional
            The panel unit of each observation. It is only used for the
            degrees of freedom of ``df_correction``, and the observations can
            be in any order.

            .. versionadded:: 0.16.0

          ``maxlags`` : int, required
            number of lags to use
          ``kernel`` : callable or str, optional
            Available kernels are 'bartlett' (default), 'uniform',
            and 'quadratic_spectral'.
          ``use_correction`` : {False, 'hac', 'cluster'}, optional
            If False the sandwich covariance is calculated without small
            sample correction. If `use_correction = 'cluster'` (default),
            then the same small sample correction as in the case of
            `covtype='cluster'` is used, with the time periods, the distinct
            values of ``time``, as the clusters, not the panel units.
          ``df_correction`` : bool, optional
            The adjustment to df_resid, see cov_type 'cluster' above. The
            degrees of freedom are the number of panel units minus one, as in
            Stata's ``xtscc``. The units are the distinct values of ``groups``
            if it is given. Otherwise, the number of units is one plus the
            number of times ``time`` decreases from one observation to the
            next, so the data have to be stacked by unit with ``time``
            increasing within each unit. Without ``groups``, two consecutive
            observations with the same ``time`` raise a ``ValueError`` if
            ``time`` never decreases (data stacked by period), and issue a
            ``FutureWarning`` otherwise.

            .. versionchanged:: 0.16.0

               Without ``groups``, two consecutive observations with the same
               ``time`` raise a ``ValueError`` if ``time`` never decreases.
               Such data, stacked by period, were counted as one unit, so that
               the degrees of freedom were 0 and the F test, and with
               ``use_t=True`` the p-values and confidence intervals, were nan.
               If ``time`` also decreases, the number of units is counted as
               before, with a ``FutureWarning``: this count is right only for
               data stacked by unit, and such data without ``groups`` will
               raise a ``ValueError`` after statsmodels 0.18 is released.

        - 'hac-panel': heteroscedasticity and autocorrelation robust standard
          errors in panel data. The data needs to be sorted in this case, the
          time series for each panel unit or cluster need to be stacked. The
          membership to a time series of an individual or group can be either
          specified by group indicators or by increasing time periods. One of
          ``groups`` or ``time`` is required.

          ``groups`` : array_like of int
            indicator for groups
          ``time`` : array_like of int
            index of time periods
          ``maxlags`` : int, required
            number of lags to use
          ``kernel`` : callable or str, optional
            Available kernels are 'bartlett' (default), 'uniform',
            and 'quadratic_spectral'.
          ``use_correction`` : {False, 'hac', 'cluster'}, optional
            If False the sandwich covariance is calculated without
            small sample correction.
          ``df_correction`` : bool, optional
            Adjustment to df_resid, see cov_type 'cluster' above

        **Reminder**: ``use_correction`` in "hac-groupsum" and "hac-panel" is
        not bool, needs to be in {False, 'hac', 'cluster'}.

        .. deprecated:: 0.16.0

           A keyword that no ``cov_type`` uses, such as a misspelled one, gives
           a ``FutureWarning`` and has no effect. It will raise a ``TypeError``
           after statsmodels 0.18 is released.

        .. versionchanged:: 0.16.0

           ``time`` of "hac-groupsum" accepts a list, a Series or another
           array_like; before, only an ndarray worked.

        .. versionchanged:: 0.16.0

           If the model dropped rows with missing values (``missing="drop"``),
           ``groups`` and ``time`` can have one row for each row of the data
           before they were dropped. The rows that the model dropped are then
           dropped from them too. Before, they needed one row for each
           observation that the model used, so that an array aligned with the
           original data raised an exception. An array that has one row for
           each observation used is still accepted. Any other length raises a
           ``ValueError``.

        """
        from statsmodels.base.covtype import (
            _ROBUST_COV_KWDS,
            _drop_missing_rows_cov_kwds,
            _hac_groupsum_groups,
            _hac_groupsum_n_groups,
            _match_cov_kwds_rows,
            _warn_unknown_cov_kwds,
            descriptions,
            normalize_cov_type,
        )
        import statsmodels.stats.sandwich_covariance as sw

        cov_type = normalize_cov_type(cov_type)

        use_self = kwargs.pop("use_self", False)
        if cov_type.upper() not in ("HC0", "HC1", "HC2", "HC3"):
            # HCx raises if any kwargs
            _warn_unknown_cov_kwds(kwargs, (*_ROBUST_COV_KWDS, "scale"))
        kwargs = _match_cov_kwds_rows(self.model, kwargs)
        kwargs = _drop_missing_rows_cov_kwds(self.model, kwargs, cov_type)
        if "kernel" in kwargs:
            kwargs["weights_func"] = kwargs.pop("kernel")
        if "weights_func" in kwargs and not callable(kwargs["weights_func"]):
            kwargs["weights_func"] = sw.kernel_dict[kwargs["weights_func"]]
        # TODO: make separate function that returns a robust cov plus info

        if use_self:
            res = self
        else:
            res = self.__class__(
                self.model,
                self.params,
                normalized_cov_params=self.normalized_cov_params,
                scale=self.scale,
            )
        res.cov_type = cov_type
        # use_t might already be defined by the class, and already set

        use_t = _validate_use_t(use_t)
        if use_t is None:
            use_t = self.use_t
        res.cov_kwds = {"use_t": use_t}  # store for information
        res.use_t = use_t

        adjust_df = False
        if cov_type.lower() in [
            "cluster",
            "cluster-crv3",
            "cluster-jk",
            "hac-panel",
            "hac-groupsum",
        ]:
            df_correction = kwargs.get("df_correction", None)
            # TODO: check also use_correction, do I need all combinations?

            if df_correction is not False:  # i.e., in [None, True]:
                # user did not explicitly set it to False

                adjust_df = True
        res.cov_kwds["adjust_df"] = adjust_df

        # verify and set kwargs, and calculate cov
        # TODO: this should be outsourced in a function so we can reuse it in
        #       other models
        # TODO: make it DRYer   repeated code for checking kwargs
        n_groups = 0
        if cov_type in ["fixed scale", "fixed_scale"]:
            res.cov_kwds["description"] = descriptions["fixed_scale"]

            res.cov_kwds["scale"] = scale = kwargs.get("scale", 1.0)
            res.scale = scale
            res.cov_params_default = scale * res.normalized_cov_params
        elif cov_type.upper() in ("HC0", "HC1", "HC2", "HC3"):
            if kwargs:
                raise ValueError(
                    "heteroscedasticity robust covariance does not use keywords"
                )
            res.cov_kwds["description"] = descriptions[cov_type.upper()]
            res.cov_params_default = getattr(self, "cov_" + cov_type.upper())
        elif cov_type.lower() == "hac":
            # TODO: check if required, default in cov_hac_simple

            maxlags = kwargs["maxlags"]
            res.cov_kwds["maxlags"] = maxlags
            weights_func = kwargs.get("weights_func", sw.weights_bartlett)
            res.cov_kwds["weights_func"] = weights_func
            use_correction = kwargs.get("use_correction", False)
            res.cov_kwds["use_correction"] = use_correction
            res.cov_kwds["description"] = descriptions["HAC"].format(
                maxlags=maxlags, correction=["without", "with"][use_correction]
            )

            res.cov_params_default = sw.cov_hac_simple(
                self,
                nlags=maxlags,
                weights_func=weights_func,
                use_correction=use_correction,
            )
        elif cov_type.lower() in ["cluster", "cluster-crv3", "cluster-jk"]:
            # cluster robust standard errors, one- or two-way

            if cov_type.lower() == "cluster-jk":
                crv_type = "cluster-jk"
            elif cov_type.lower() == "cluster-crv3":
                crv_type = "cluster-crv3"
            else:
                crv_type = "cluster"
            groups = kwargs["groups"]
            if not hasattr(groups, "shape"):
                groups = [np.squeeze(np.asarray(group)) for group in groups]
                groups = np.asarray(groups).T
            if groups.ndim >= 2:
                groups = groups.squeeze()
            res.cov_kwds["groups"] = groups
            use_correction = kwargs.get("use_correction", True)
            res.cov_kwds["use_correction"] = use_correction
            if groups.ndim == 1:
                if adjust_df:
                    # need to find number of groups
                    # duplicate work

                    res.n_groups = n_groups = len(np.unique(groups))
                # groups has been matched to the rows already
                res.cov_params_default = sw.cov_cluster(
                    self,
                    np.asarray(groups),
                    use_correction=use_correction,
                    crv_type=crv_type,
                )
            elif groups.ndim == 2:
                if hasattr(groups, "values"):
                    groups = array_like(groups, "groups", dtype=None)
                if adjust_df:
                    # need to find number of groups
                    # duplicate work

                    n_groups0 = len(np.unique(groups[:, 0]))
                    n_groups1 = len(np.unique(groups[:, 1]))
                    res.n_groups = (n_groups0, n_groups1)
                    n_groups = min(n_groups0, n_groups1)  # use for adjust_df
                # Note: sw.cov_cluster_2groups has 3 returns

                res.cov_params_default = sw.cov_cluster_2groups(
                    self, groups, use_correction=use_correction, crv_type=crv_type
                )[0]
            else:
                raise ValueError("only two groups are supported")
            res.cov_kwds["description"] = descriptions[crv_type]
        elif cov_type.lower() == "hac-panel":
            # cluster robust standard errors

            res.cov_kwds["time"] = time = kwargs.get("time", None)
            res.cov_kwds["groups"] = groups = kwargs.get("groups", None)
            res.cov_kwds["maxlags"] = maxlags = kwargs["maxlags"]
            use_correction = kwargs.get("use_correction", "hac")
            res.cov_kwds["use_correction"] = use_correction
            weights_func = kwargs.get("weights_func", sw.weights_bartlett)
            res.cov_kwds["weights_func"] = weights_func
            if groups is not None:
                groups = np.asarray(groups)
                tt = (np.nonzero(groups[:-1] != groups[1:])[0] + 1).tolist()
                nobs_ = len(groups)
            elif time is not None:
                time = np.asarray(time)
                # TODO: clumsy time index in cov_nw_panel

                tt = (np.nonzero(time[1:] < time[:-1])[0] + 1).tolist()
                nobs_ = len(time)
            else:
                raise ValueError("either time or groups needs to be given")
            groupidx = lzip([0] + tt, tt + [nobs_])
            res.n_groups = n_groups = len(groupidx)
            res.cov_params_default = sw.cov_nw_panel(
                self,
                maxlags,
                groupidx,
                weights_func=weights_func,
                use_correction=use_correction,
            )
            res.cov_kwds["description"] = descriptions["HAC-Panel"]
        elif cov_type.lower() == "hac-groupsum":
            # Driscoll-Kraay standard errors

            res.cov_kwds["time"] = time = np.asarray(kwargs["time"])
            res.cov_kwds["maxlags"] = maxlags = kwargs["maxlags"]
            use_correction = kwargs.get("use_correction", "cluster")
            res.cov_kwds["use_correction"] = use_correction
            weights_func = kwargs.get("weights_func", sw.weights_bartlett)
            res.cov_kwds["weights_func"] = weights_func
            groups = _hac_groupsum_groups(kwargs, self.model.endog.shape[0])
            res.cov_kwds["groups"] = groups
            if adjust_df:
                # the number of panel units for the degrees of freedom
                res.n_groups = n_groups = _hac_groupsum_n_groups(time, groups)
            res.cov_params_default = sw.cov_nw_groupsum(
                self,
                maxlags,
                time,
                weights_func=weights_func,
                use_correction=use_correction,
            )
            res.cov_kwds["description"] = descriptions["HAC-Groupsum"]
        else:
            raise ValueError(
                "cov_type not recognized. See docstring for available options "
                "and spelling"
            )
        if n_groups and adjust_df:
            # Note: df_resid is used for scale and others, add new attribute
            res.df_resid_inference = n_groups - 1

        return res

    @Appender(pred.get_prediction.__doc__)
    def get_prediction(
        self, exog=None, transform=True, weights=None, row_labels=None, pred_kwds=None
    ):

        return pred.get_prediction(
            self,
            exog=exog,
            transform=transform,
            weights=weights,
            row_labels=row_labels,
            pred_kwds=pred_kwds,
        )

    def summary(
        self,
        yname: str | None = None,
        xname: Sequence[str] | None = None,
        title: str | None = None,
        alpha: float = 0.05,
        slim: bool = False,
    ):
        """
        Summarize the Regression Results.

        Parameters
        ----------
        yname : str, optional
            Name of endogenous (response) variable. The Default is `y`.
        xname : list of str, optional
            Names for the exogenous variables. Default is `var_##` for ## in
            the number of regressors. Must match the number of parameters
            in the model.
        title : str, optional
            Title for the top table. If not None, then this replaces the
            default title.
        alpha : float, optional
            The significance level for the confidence intervals.
        slim : bool, optional
            Flag indicating to produce reduced set or diagnostic information.
            Default is False.

        Returns
        -------
        Summary
            Instance holding the summary tables and text, which can be printed
            or converted to various output formats.

        See Also
        --------
        statsmodels.iolib.summary.Summary : A class that holds summary results.

        Notes
        -----
        For more information on regression results and diagnostic table,
        see our documentation of `Examples/Linear Regression Models/Regression diagnostics`.

        """
        from statsmodels.stats.stattools import (
            durbin_watson,
            jarque_bera,
            omni_normtest,
        )

        alpha = float_like(alpha, "alpha", optional=False)
        slim = bool_like(slim, "slim", optional=False, strict=True)

        # Cache the data-dependent scalars computed below as a plain dict
        # (not cache_readonly) so that summary() keeps working after
        # remove_data() has cleared wresid/model.exog and the like.
        cache = self.__dict__.setdefault("_summary_cache", {})

        def cached(key, compute):
            if key not in cache:
                cache[key] = compute()
            return cache[key]

        eigvals = cached("eigvals", lambda: self.eigenvals)
        condno = cached("condno", lambda: self.condition_number)

        # TODO: Avoid adding attributes in non-__init__
        self.diagn = dict(condno=condno, mineigval=eigvals[-1])

        # TODO not used yet
        # diagn_left_header = ['Models stats']
        # diagn_right_header = ['Residual stats']

        # TODO: requiring list/iterable is a bit annoying
        #   need more control over formatting
        # TODO: default do not work if it's not identically spelled

        top_left = [
            ("Dep. Variable:", None),
            ("Model:", None),
            ("Method:", ["Least Squares"]),
            ("Date:", None),
            ("Time:", None),
            ("No. Observations:", None),
            ("Df Residuals:", None),
            ("Df Model:", None),
        ]

        top_left.append(("Covariance Type:", [self.cov_type]))

        rsquared_type = "" if self.k_constant else " (uncentered)"
        rsquared = cached("rsquared", lambda: self.rsquared)
        rsquared_adj = cached("rsquared_adj", lambda: self.rsquared_adj)
        fvalue = cached("fvalue", lambda: self.fvalue)
        f_pvalue = cached("f_pvalue", lambda: self.f_pvalue)
        aic = cached("aic", lambda: self.aic)
        bic = cached("bic", lambda: self.bic)
        top_right = [
            ("R-squared" + rsquared_type + ":", [f"{rsquared:#8.3f}"]),
            ("Adj. R-squared" + rsquared_type + ":", [f"{rsquared_adj:#8.3f}"]),
            ("F-statistic:", [f"{fvalue:#8.4g}"]),
            ("Prob (F-statistic):", [f"{f_pvalue:#6.3g}"]),
            ("Log-Likelihood:", None),
            ("AIC:", [f"{aic:#8.4g}"]),
            ("BIC:", [f"{bic:#8.4g}"]),
        ]

        if slim:
            slimlist = [
                "Dep. Variable:",
                "Model:",
                "No. Observations:",
                "Covariance Type:",
                "R-squared:",
                "Adj. R-squared:",
                "F-statistic:",
                "Prob (F-statistic):",
            ]
            diagn_left = diagn_right = []
            top_left = [elem for elem in top_left if elem[0] in slimlist]
            top_right = [elem for elem in top_right if elem[0] in slimlist]
            top_right = top_right + [("", [""])] * (len(top_left) - len(top_right))
        else:
            jb, jbpv, skew, kurtosis = cached(
                "jarque_bera", lambda: jarque_bera(self.wresid)
            )
            omni, omnipv = cached("omni_normtest", lambda: omni_normtest(self.wresid))
            dw = cached("durbin_watson", lambda: durbin_watson(self.wresid))

            self.diagn.update(
                jb=jb,
                jbpv=jbpv,
                skew=skew,
                kurtosis=kurtosis,
                omni=omni,
                omnipv=omnipv,
            )

            diagn_left = [
                ("Omnibus:", [f"{omni:#6.3f}"]),
                ("Prob(Omnibus):", [f"{omnipv:#6.3f}"]),
                ("Skew:", [f"{skew:#6.3f}"]),
                ("Kurtosis:", [f"{kurtosis:#6.3f}"]),
            ]

            diagn_right = [
                ("Durbin-Watson:", [f"{dw:#8.3f}"]),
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
        smry.add_table_params(
            self, yname=yname, xname=xname, alpha=alpha, use_t=self.use_t
        )
        if not slim:
            smry.add_table_2cols(
                self,
                gleft=diagn_left,
                gright=diagn_right,
                yname=yname,
                title="",
            )

        # add warnings/notes, added to text format only
        etext = []
        if not self.k_constant:
            etext.append(
                "R² is computed without centering (uncentered) since the "
                "model does not contain a constant."
            )
        etext.append(self.cov_kwds["description"])
        rank_deficient = cached(
            "rank_deficient",
            lambda: self.model.wexog.shape[0] < self.model.wexog.shape[1],
        )
        if rank_deficient:
            wstr = "The input rank is higher than the number of observations."
            etext.append(wstr)
        if eigvals[-1] < 1e-10:
            wstr = "The smallest eigenvalue is %6.3g. This might indicate "
            wstr += "that there are\n"
            wstr += "strong multicollinearity problems or that the design "
            wstr += "matrix is singular."
            wstr = wstr % eigvals[-1]
            etext.append(wstr)
        elif condno > 1000:  # TODO: what is recommended?
            wstr = "The condition number is large, %6.3g. This might "
            wstr += "indicate that there are\n"
            wstr += "strong multicollinearity or other numerical "
            wstr += "problems."
            wstr = wstr % condno
            etext.append(wstr)

        # etext always holds the covariance description
        etext = [f"[{i + 1}] {text}" for i, text in enumerate(etext)]
        etext.insert(0, "Notes:")
        smry.add_extra_txt(etext)

        return smry

    def summary2(
        self,
        yname: str | None = None,
        xname: Sequence[str] | None = None,
        title: str | None = None,
        alpha: float = 0.05,
        float_format: str = "%.4f",
    ):
        """
        Experimental summary function to summarize the regression results.

        Parameters
        ----------
        yname : str, optional
            The name of the dependent variable (optional).
        xname : list of str, optional
            Names for the exogenous variables. Default is `var_##` for ## in
            the number of regressors. Must match the number of parameters
            in the model.
        title : str, optional
            Title for the top table. If not None, then this replaces the
            default title.
        alpha : float, optional
            The significance level for the confidence intervals.
        float_format : str, optional
            The format for floats in parameters summary.

        Returns
        -------
        Summary
            Instance holding the summary tables and text, which can be printed
            or converted to various output formats.

        See Also
        --------
        statsmodels.iolib.summary2.Summary
            A class that holds summary results.

        """
        # Diagnostics
        from statsmodels.stats.stattools import (
            durbin_watson,
            jarque_bera,
            omni_normtest,
        )

        jb, jbpv, skew, kurtosis = jarque_bera(self.wresid)
        omni, omnipv = omni_normtest(self.wresid)
        dw = durbin_watson(self.wresid)
        eigvals = self.eigenvals
        condno = self.condition_number
        diagnostic = {
            "Omnibus:": f"{omni:.3f}",
            "Prob(Omnibus):": f"{omnipv:.3f}",
            "Skew:": f"{skew:.3f}",
            "Kurtosis:": f"{kurtosis:.3f}",
            "Durbin-Watson:": f"{dw:.3f}",
            "Jarque-Bera (JB):": f"{jb:.3f}",
            "Prob(JB):": f"{jbpv:.3f}",
            "Condition No.:": f"{condno:.0f}",
        }

        # Summary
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
        smry.add_dict(diagnostic)

        etext = []

        if not self.k_constant:
            etext.append(
                "R² is computed without centering (uncentered) since the "
                "model does not contain a constant."
            )
        etext.append(self.cov_kwds["description"])
        if self.model.wexog.shape[0] < self.model.wexog.shape[1]:
            wstr = "The input rank is higher than the number of observations."
            etext.append(wstr)

        # Warnings
        if eigvals[-1] < 1e-10:
            warn = (
                f"The smallest eigenvalue is {eigvals[-1]:6.3g}. This might "
                "indicate that there are strong multicollinearity problems or "
                "that the design matrix is singular."
            )
            etext.append(warn)
        elif condno > 1000:
            warn = (
                f"The condition number is large, {condno:6.3g}. This might "
                "indicate that there are strong multicollinearity or other "
                "numerical problems."
            )
            etext.append(warn)

        # etext always holds the covariance description
        etext = [f"[{i + 1}] {text}" for i, text in enumerate(etext)]
        etext.insert(0, "Notes:")

        for line in etext:
            smry.add_text(line)

        return smry


class WLSResults(RegressionResults):
    """
    Results class for a WLS model.

    .. versionadded:: 0.16.0

       WLS results were RegressionResults instances.

    Parameters
    ----------
    model : RegressionModel
        The regression model instance.
    params : ndarray
        The estimated parameters.
    normalized_cov_params : ndarray
        The normalized covariance parameters.
    scale : float
        The estimated scale of the residuals.
    cov_type : str
        The covariance estimator used in the results.
    cov_kwds : dict
        Additional keywords used in the covariance specification.
    use_t : bool
        Flag indicating to use the Student's t in inference.
    **kwargs
        Additional keyword arguments used to initialize the results.

    See Also
    --------
    RegressionResults
        Results store for WLS and GLS models.

    Notes
    -----
    Most of the methods and attributes are inherited from RegressionResults.
    The special method that is available for WLS, and not for GLS, is
    get_influence.
    """

    def get_influence(self):
        """
        Calculate influence and outlier measures.

        .. versionadded:: 0.16.0

        Returns
        -------
        OLSInfluence
            The instance containing methods to calculate the main influence and
            outlier measures for the WLS regression.

        See Also
        --------
        statsmodels.stats.outliers_influence.OLSInfluence
            A class that exposes methods to examine observation influence.
        """
        from statsmodels.stats.outliers_influence import OLSInfluence

        return OLSInfluence(self)


class OLSResults(RegressionResults):
    """
    Results class for an OLS model.

    Parameters
    ----------
    model : RegressionModel
        The regression model instance.
    params : ndarray
        The estimated parameters.
    normalized_cov_params : ndarray
        The normalized covariance parameters.
    scale : float
        The estimated scale of the residuals.
    cov_type : str
        The covariance estimator used in the results.
    cov_kwds : dict
        Additional keywords used in the covariance specification.
    use_t : bool, optional
        Flag indicating to use the Student's t in inference. If None, the
        default, True for ``cov_type="nonrobust"`` and False otherwise.

        .. deprecated:: 0.16.0

           A value that is not a bool or None, such as ``1`` or ``"yes"``,
           emits a ``FutureWarning`` and is converted with ``bool``. It will
           raise a ``TypeError`` after statsmodels 0.18 is released.
    **kwargs
        Additional keyword arguments used to initialize the results.

    See Also
    --------
    RegressionResults
        Results store for WLS and GLS models.

    Notes
    -----
    Most of the methods and attributes are inherited from RegressionResults.
    The special methods that are only available for OLS are:

    - get_influence (also available for WLS)
    - outlier_test
    - el_test
    - conf_int_el

    """

    def get_influence(self):
        """
        Calculate influence and outlier measures.

        Returns
        -------
        OLSInfluence
            The instance containing methods to calculate the main influence and
            outlier measures for the OLS regression.

        See Also
        --------
        statsmodels.stats.outliers_influence.OLSInfluence
            A class that exposes methods to examine observation influence.

        """
        from statsmodels.stats.outliers_influence import OLSInfluence

        return OLSInfluence(self)

    def get_beta_coefficients(
        self, include_constant=False, standardize_endog=True
    ):
        """
        Compute standardized regression coefficients (beta weights).

        Standardized coefficients quantify the change in the dependent variable
        (in standard deviation units) associated with a one standard deviation
        change in an explanatory variable.

        Parameters
        ----------
        include_constant : bool, default False
            Whether to include the intercept in the returned table. If False
            (default), only slope coefficients are standardized and returned,
            matching Stata and R `lm.beta`. If True, the constant is included
            with beta = 0.
        standardize_endog : bool, default True
            If True (default), standardizes both explanatory variables (exog)
            and the dependent variable (endog), i.e.,
            `beta_j = b_j * (sd(X_j) / sd(Y))`.
            If False, standardizes only exog (semi-standardized coefficients).

        Returns
        -------
        BetaCoefficientsResults
            An object containing:
            - `params`: pd.Series (or np.ndarray) of standardized coefficients
            - `bse`: standard errors of the standardized coefficients
            - `tvalues`: t-statistics
            - `pvalues`: p-values
            - `conf_int()`: confidence intervals
            - `summary()`: SimpleTable representation
            - `summary_frame()`: pandas DataFrame representation

        Notes
        -----
        Standard errors, t-statistics, and p-values are computed via `t_test`
        applied to the linear transformation matrix `diag(sd(X) / sd(Y))`.
        Degrees of freedom and covariance types (e.g. robust/HC standard errors)
        configured on the results instance are fully respected.

        References
        ----------
        .. [1] Bring, J. (1994). "How to standardize regression coefficients."
               The American Statistician, 48(3), 209-213.
        """
        exog = np.asarray(self.model.exog)
        endog = np.asarray(self.model.endog)
        std_x = np.std(exog, axis=0, ddof=1)
        std_y = np.std(endog, ddof=1) if standardize_endog else 1.0

        if std_y == 0 or np.isnan(std_y):
            raise ValueError(
                "Dependent variable has zero variance; standardized "
                "coefficients cannot be computed."
            )

        k_vars = exog.shape[1]
        const_idx = getattr(self.model.data, "const_idx", None)

        is_const = np.isclose(std_x, 0)
        if const_idx is not None:
            is_const[const_idx] = True

        if include_constant:
            cols = list(range(k_vars))
        else:
            cols = [i for i in range(k_vars) if not is_const[i]]

        if len(cols) == 0:
            raise ValueError(
                "No slope variables found to standardize (all variables "
                "are constants)."
            )

        names = [self.model.exog_names[i] for i in cols]
        R = np.zeros((len(cols), k_vars))
        for r_idx, c_idx in enumerate(cols):
            if is_const[c_idx]:
                R[r_idx, c_idx] = 0.0
            else:
                R[r_idx, c_idx] = std_x[c_idx] / std_y

        contrast_res = self.t_test(R)
        is_pandas = hasattr(self.model.data, "orig_exog") and isinstance(
            self.model.data.orig_exog, (pd.DataFrame, pd.Series)
        )

        return BetaCoefficientsResults(contrast_res, names, is_pandas=is_pandas)

    beta_coefficients = get_beta_coefficients

    def outlier_test(
        self, method="bonf", alpha=0.05, labels=None, order=False, cutoff=None
    ):
        """
        Test observations for outliers according to method.

        Parameters
        ----------
        method : str, optional
            The method to use in the outlier test.  Must be one of:

            - `bonferroni` : one-step correction
            - `sidak` : one-step correction
            - `holm-sidak` :
            - `holm` :
            - `simes-hochberg` :
            - `hommel` :
            - `fdr_bh` : Benjamini/Hochberg
            - `fdr_by` : Benjamini/Yekutieli
            - `fdr_tsbh` : two stage fdr correction (non-negative)
            - `fdr_tsbky` : two stage fdr correction (non-negative)
            - `fdr_gbs` : adaptive step-down (Gavrilov, Benjamini, Sarkar)
            - `lfdr` : support line

            See `statsmodels.stats.multitest.multipletests` for details.
        alpha : float, optional
            The familywise error rate (FWER).
        labels : array_like, optional
            If `labels` is not None, then it will be used as index to the
            returned pandas DataFrame. See also Returns below.
        order : bool, optional
            Whether or not to order the results by the absolute value of the
            studentized residuals. If labels are provided they will also be
            sorted.
        cutoff : float, optional
            A value in [0, 1]. If cutoff is not None, then the return only
            includes observations with multiple testing corrected p-values
            strictly below the cutoff. The returned array or DataFrame can be
            empty.

        Returns
        -------
        ndarray or DataFrame
            A DataFrame if labels is not None or the model was fit with
            pandas data (its row labels are then used), otherwise an ndarray.
            The columns are the externally studentized residuals, the
            unadjusted p-value, and the corrected p-value according to method.

        Notes
        -----
        The unadjusted p-value is ``2 * stats.t.sf(abs(resid), df)`` where
        ``df = df_resid - 1``.

        """
        from statsmodels.stats.outliers_influence import outlier_test

        return outlier_test(
            self, method, alpha, labels=labels, order=order, cutoff=cutoff
        )

    @_returns_python_scalars
    def el_test(
        self,
        b0_vals,
        param_nums,
        return_weights=0,
        ret_params=0,
        method="nm",
        stochastic_exog=1,
        *,
        result_object: bool | None = None,
    ):
        """
        Test single or joint hypotheses using Empirical Likelihood.

        Parameters
        ----------
        b0_vals : array_like
            The hypothesized values of the parameters to be tested, one for
            each entry of `param_nums`.
        param_nums : array_like of int
            The positions of the parameters to be tested.
        return_weights : bool, optional
            If true, returns the weights that optimize the likelihood
            ratio at b0_vals. The default is False.
        ret_params : bool, optional
            If true, returns the parameter vector that maximizes the likelihood
            ratio at b0_vals.  Also returns the weights.  The default is False.
            Has no effect when ``len(param_nums) == len(params)``, since
            there are then no nuisance parameters to report.
        method : {'nm', 'powell'}, optional
            Can either be 'nm' for Nelder-Mead or 'powell' for Powell.  The
            optimization method that optimizes over nuisance parameters.
            The default is 'nm'.

            .. versionchanged:: 0.16.0

               A ``ConvergenceWarning`` is issued when the optimization does
               not converge.  The statistic was returned without a warning.
        stochastic_exog : bool, optional
            When True, the exogenous variables are assumed to be stochastic.
            When the regressors are nonstochastic, moment conditions are
            placed on the exogenous variables.  Confidence intervals for
            stochastic regressors are at least as large as non-stochastic
            regressors. The default is True.
        result_object : bool, optional
            Flag indicating whether to return the results as an
            ``ELTestResult`` NamedTuple instead of a plain tuple. When the
            nuisance parameters are produced -- ``ret_params`` is True and
            ``len(param_nums) < len(params)`` -- the NamedTuple holds the
            same four elements as the legacy tuple, so it unpacks
            identically and is always returned, with no warning. Every
            other combination returns the shorter legacy tuple by default
            and issues a ``FutureWarning``.

            .. deprecated:: 0.15.0

                In release 0.17.0 or after July 2027, whichever is later,
                the default will change to returning an ``ELTestResult``.
                Set ``result_object=True`` to opt in now, or
                ``result_object=False`` to silence the warning and keep the
                current return type.  ``ELTestResult`` will become mandatory
                in release 0.18.0 or after July 2028, whichever is later.

        Returns
        -------
        ELTestResult
            A NamedTuple with fields ``statistic``, ``pvalue``, ``weights`` and
            ``nuisance_params`` (``weights`` is ``None`` unless
            ``return_weights`` or ``ret_params`` is True;
            ``nuisance_params`` is ``None`` unless ``ret_params`` is True
            and ``len(param_nums) < len(params)``). See
            :class:`~statsmodels.regression.linear_model.ELTestResult`.

            This is returned whenever ``result_object=True``. It is also
            returned by default when the nuisance parameters were
            produced -- that is, when ``ret_params`` is True and
            ``len(param_nums) < len(params)`` -- because the NamedTuple
            then has exactly the same four elements as the legacy tuple
            and so unpacks identically; that case is adopted silently.

        Otherwise (the deprecated default), a plain tuple whose length
        depends on `return_weights` and `ret_params`, made up of a subset
        of:

        llr : float
            -2 times the log-likelihood ratio for the hypothesized values.
        pval : float
            The p-value of the test.
        weights : ndarray, optional
            The weights that optimize the likelihood ratio at b0_vals.
        nuisance_params : ndarray, optional
            The parameter vector that maximizes the likelihood ratio at
            b0_vals.

        Warns
        -----
        ConvergenceWarning
            If the optimization over the nuisance parameters does not
            converge.  The statistic is then the smallest value found, which
            may be too large, and the p-value may be too small.  Also if the
            Newton iteration for the Lagrange multiplier does not converge at
            the smallest value found, and no weights meet the hypothesis
            there, unless no weights meet it for any nuisance parameters as
            described in the notes.

            .. versionchanged:: 0.16.0

               The statistic was returned without a warning.

        Notes
        -----
        If every parameter is tested, the empirical likelihood ratio is 0
        unless 0 is strictly inside the convex hull of the estimating
        equations at `b0_vals`, since otherwise no positive weights on the
        observations solve them.  The test statistic is then infinite: the
        statistic is ``inf``, the p-value is 0 and the weights are nan.  A
        linear program checks this when the Newton iteration for the
        Lagrange multiplier does not converge.

        If the only parameter that is not tested is the coefficient of a
        constant column, positive weights meet the hypothesis only if their
        covariance of each tested regressor with
        ``endog - exog[:, param_nums] @ b0_vals`` is 0.  If the products of
        the differences of pairs of observations of the two have a common
        sign for some tested regressor, no weights do, and the statistic is
        ``inf``, the p-value is 0 and the weights and the nuisance parameter
        are nan.  For a single tested slope, these are the slopes outside
        the range of the slopes between pairs of observations.

        .. versionchanged:: 0.16.0

           Such `b0_vals` gave a large finite statistic, which depended on
           the iteration limit of the Newton iteration.

        If no weights meet the hypothesis at the least squares estimates in
        this case, the search also starts from the value of the constant
        with the smallest statistic among values at which some weights do,
        and the smaller minimum at which the Newton iteration converges is
        used.  With stochastic regressors, whether weights meet the
        hypothesis does not change between two consecutive values of the
        differences above divided by the constant, and a linear program
        checks a value between each pair, or between 64 pairs evenly spread
        over them if there are more.  If every pair is checked and none
        meets the hypothesis, the statistic is ``inf``.  For a single tested
        slope, a value is added from weights that mix equal weights with the
        pair of observations whose slope is the steepest of the needed sign.
        With ``stochastic_exog=False`` and the constant column first, the
        restrictions on the moments of the regressors make the equations
        linear in the weights and the constant, and a linear program finds
        a value, or shows that the statistic is ``inf``.

        .. versionchanged:: 0.16.0

           The search started from the least squares estimates only, and a
           hypothesis that weights meet, such as a slope between the
           smallest and the largest slope between pairs of observations,
           could give a large statistic with a warning that the Newton
           iteration did not converge.

        The optimization over the nuisance parameters is run in units of
        their least squares standard errors, so that the statistic does not
        depend on the units of the data.

        .. versionchanged:: 0.16.0

           The optimization had absolute tolerances, so that it stopped far
           from the minimum for data in small units and took steps of the
           size of the parameters.

        Examples
        --------
        >>> import statsmodels.api as sm
        >>> data = sm.datasets.stackloss.load()
        >>> endog = data.endog
        >>> exog = sm.add_constant(data.exog)
        >>> model = sm.OLS(endog, exog)
        >>> fitted = model.fit()
        >>> fitted.params
        const       -39.919674
        AIRFLOW       0.715640
        WATERTEMP     1.295286
        ACIDCONC     -0.152123
        dtype: float64
        >>> fitted.rsquared
        0.91357690

        Test that the slope on the first variable is 0

        >>> fitted.el_test([0], [1], result_object=True)
        ELTestResult(statistic=27.248146...,
                     pvalue=1.789466...e-07,
                     weights=None, nuisance_params=None)

        """
        result_object = bool_like(result_object, "result_object", optional=True)
        method = string_like(method, "method", options=("nm", "powell"))
        params = np.copy(self.params)
        opt_fun_inst = _ELRegOpts()  # to store weights
        nuisance_params = None
        if len(param_nums) == len(params):
            llr = opt_fun_inst._opt_nuis_regress(
                [],
                param_nums=param_nums,
                endog=self.model.endog,
                exog=self.model.exog,
                nobs=self.model.nobs,
                nvar=self.model.exog.shape[1],
                params=params,
                b0_vals=b0_vals,
                stochastic_exog=stochastic_exog,
            )
            est_vect = opt_fun_inst._est_vect
            if not opt_fun_inst._converged and not _inside_hull(est_vect):
                # the likelihood ratio is 0 outside the convex hull and on it
                llr = np.inf
                opt_fun_inst.new_weights = np.full(est_vect.shape[0], np.nan)
            # 1 - stats.chi2.cdf(llr, df) loses the upper tail
            pval = stats.chi2.sf(llr, len(param_nums))
            weights = opt_fun_inst.new_weights if return_weights else None
        else:
            # The search is over the nuisance parameters in units of their
            # standard errors, so that its steps and tolerances do not depend
            # on the units of the data
            units = np.delete(
                _param_units(self.model.endog, self.model.exog), param_nums
            )
            x0 = np.delete(params, param_nums) / units
            args = (
                param_nums,
                self.model.endog,
                self.model.exog,
                self.model.nobs,
                self.model.exog.shape[1],
                params,
                b0_vals,
                stochastic_exog,
            )

            def objective(scaled):
                return opt_fun_inst._opt_nuis_regress(units * scaled, *args)

            def search(start):
                if method == "nm":
                    opt = optimize.fmin(
                        objective,
                        start,
                        maxfun=10000,
                        maxiter=10000,
                        full_output=1,
                        disp=0,
                    )
                else:
                    opt = optimize.fmin_powell(
                        objective, start, full_output=1, disp=0
                    )
                # whether the Newton iteration converges at the minimum
                objective(opt[0])
                return opt, opt_fun_inst._converged

            objective(x0)
            start_converged = opt_fun_inst._converged
            opt, converged = search(x0)
            impossible = False
            if not start_converged:
                # No weights meet the hypothesis at the least squares
                # estimates.  The search also starts from the best of the
                # values of the constant at which some weights do, if this
                # finds any, and the smaller minimum at which the Newton
                # iteration converges is kept.
                values, impossible = _subset_starts(
                    self.model.endog,
                    self.model.exog,
                    param_nums,
                    b0_vals,
                    stochastic_exog,
                )
                best = None
                for value in values:
                    value = np.atleast_1d(value / units)
                    llr_value = objective(value)
                    if opt_fun_inst._converged and (
                        best is None or llr_value < best[1]
                    ):
                        best = (value, llr_value)
                if best is not None:
                    other, other_converged = search(best[0])
                    if (other_converged, -other[1]) > (converged, -opt[1]):
                        opt = other
            # the minimum and the warning flag, the last of the full output
            llr, warnflag = opt[1], opt[-1]
            # the weights and the parameters at the minimum, not at the last
            # point that was tried
            objective(opt[0])
            if not opt_fun_inst._converged and (
                impossible
                or _subset_impossible(
                    self.model.endog, self.model.exog, param_nums, b0_vals
                )
            ):
                # the Newton iteration fails for every value of the constant
                llr = np.inf
                opt_fun_inst.new_weights = np.full(len(self.model.endog), np.nan)
                new_params = np.array(opt_fun_inst.new_params, dtype=float)
                new_params[np.delete(np.arange(len(params)), param_nums)] = np.nan
                opt_fun_inst.new_params = new_params
            else:
                if warnflag:
                    name = "Nelder-Mead" if method == "nm" else "Powell"
                    warnings.warn(
                        f"The {name} optimization over the nuisance parameters "
                        "did not converge, so the statistic may be too large and "
                        "the p-value too small.",
                        ConvergenceWarning,
                        stacklevel=_stacklevel_outside_statsmodels(),
                    )
                if not opt_fun_inst._converged:
                    warnings.warn(
                        "The Newton iteration for the Lagrange multiplier did not "
                        "converge at the minimum over the nuisance parameters, so "
                        "the weights do not meet the hypothesis and the statistic "
                        "may be wrong.",
                        ConvergenceWarning,
                        stacklevel=_stacklevel_outside_statsmodels(),
                    )

            # 1 - stats.chi2.cdf(llr, df) loses the upper tail
            pval = stats.chi2.sf(llr, len(param_nums))
            if ret_params:
                weights = opt_fun_inst.new_weights
                nuisance_params = opt_fun_inst.new_params
            elif return_weights:
                weights = opt_fun_inst.new_weights
            else:
                weights = None

        # ELTestResult always carries all four fields, so it unpacks
        # identically to the legacy tuple only when the nuisance parameters
        # were produced as well; in that case it is adopted silently.
        unpacks_unchanged = nuisance_params is not None
        if result_object is None and not unpacks_unchanged:
            warnings.warn(
                "el_test currently returns a plain tuple whose length "
                "depends on the return_weights and ret_params arguments. "
                "In release 0.17 or after July 2027, whichever is later, "
                "the default behavior will switch to always returning an "
                "ELTestResult NamedTuple. Set result_object=True to "
                "switch now, or result_object=False to keep the current "
                "behavior and silence this warning.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        if result_object or unpacks_unchanged:
            return ELTestResult(llr, pval, weights, nuisance_params)
        if weights is not None:
            return llr, pval, weights
        return llr, pval

    def conf_int_el(
        self,
        param_num,
        sig=0.05,
        upper_bound=None,
        lower_bound=None,
        method="nm",
        stochastic_exog=True,
    ):
        """
        Compute the confidence interval using Empirical Likelihood.

        Parameters
        ----------
        param_num : int
            The parameter for which the confidence interval is desired.
        sig : float, optional
            The significance level.  Default is 0.05.
        upper_bound : float, optional
            The maximum value the upper limit can be.  Default is the
            upper limit of the 99% confidence interval under OLS assumptions.
        lower_bound : float, optional
            The minimum value the lower limit can be.  Default is the lower
            limit of the 99% confidence interval under OLS assumptions.
        method : {'nm', 'powell'}, optional
            Can either be 'nm' for Nelder-Mead or 'powell' for Powell.  The
            optimization method that optimizes over nuisance parameters.
            The default is 'nm'.
        stochastic_exog : bool, optional
            When True, the exogenous variables are assumed to be stochastic.
            When the regressors are nonstochastic, moment conditions are
            placed on the exogenous variables.  Confidence intervals for
            stochastic regressors are at least as large as non-stochastic
            regressors.  The default is True.

        Returns
        -------
        lowerl : float
            The lower bound of the confidence interval.
        upperl : float
            The upper bound of the confidence interval.

        See Also
        --------
        el_test : Test parameters using Empirical Likelihood.

        Notes
        -----
        This function uses brentq to find the value of beta where
        test_beta([beta], param_num)[1] is equal to the critical value.

        The function returns the results of each iteration of brentq at each
        value of beta.

        The current function value of the last printed optimization should be
        the critical value at the desired significance level. For alpha=.05,
        the value is 3.841459.

        To ensure optimization terminated successfully, it is suggested to do
        el_test([lower_limit], [param_num]).

        If the optimization does not terminate successfully, consider switching
        optimization algorithms.

        If optimization is still not successful, try changing the values of
        start_int_params.  If the current function value repeatedly jumps
        from a number between 0 and the critical value and a very large number
        (>50), the starting parameters of the interior minimization need
        to be changed.

        .. versionchanged:: 0.16.0

           The tolerance of the search for the limits is relative to the
           standard error of the parameter.  It was absolute, so that the
           limits were imprecise for data in small units.
        """
        r0 = stats.chi2.ppf(1 - sig, 1)
        if upper_bound is None:
            upper_bound = self.conf_int(0.01)[param_num][1]
        if lower_bound is None:
            lower_bound = self.conf_int(0.01)[param_num][0]
        # the default tolerance of brenth in units of the standard error
        xtol = 2e-12 * _param_units(self.model.endog, self.model.exog)[param_num]

        def f(b0):
            return (
                self.el_test(
                    np.array([b0]),
                    np.array([param_num]),
                    method=method,
                    stochastic_exog=stochastic_exog,
                    result_object=False,
                )[0]
                - r0
            )

        lowerl = optimize.brenth(f, lower_bound, self.params[param_num], xtol=xtol)
        upperl = optimize.brenth(f, self.params[param_num], upper_bound, xtol=xtol)
        #  ^ Seems to be faster than brentq in most cases
        return (lowerl, upperl)


class RegressionResultsWrapper(wrap.ResultsWrapper):
    """
    Wrapper that attaches pandas metadata to regression results.

    Attributes and methods of the wrapped results are returned as pandas
    objects, with the row labels and parameter names of the data, when the
    model was fit with pandas data.

    Parameters
    ----------
    results : RegressionResults
        The results instance to wrap.
    """

    # chisq, sresid, weights, bcov_unscaled and bcov_scaled are attributes of
    # RLMResults, whose wrapper inherits these. score_obsv to bsejhj are those
    # of the generic likelihood models, e.g. OrderedModel.
    _attrs = {
        "chisq": "columns",
        "sresid": "rows",
        "weights": "rows",
        "wresid": "rows",
        "resid_pearson": "rows",
        "bcov_unscaled": "cov",
        "bcov_scaled": "cov",
        "cov_HC0": "cov",
        "cov_HC1": "cov",
        "cov_HC2": "cov",
        "cov_HC3": "cov",
        "HC0_se": "columns",
        "HC1_se": "columns",
        "HC2_se": "columns",
        "HC3_se": "columns",
        "het_scale": "rows",
        "score_obsv": "rows_params",
        "hessv": "cov",
        "covjac": "cov",
        "covjhj": "cov",
        "bsejac": "columns",
        "bsejhj": "columns",
    }

    _wrap_attrs = wrap.union_dicts(base.LikelihoodResultsWrapper._attrs, _attrs)

    _methods = {}

    _wrap_methods = wrap.union_dicts(
        base.LikelihoodResultsWrapper._wrap_methods, _methods
    )

    def __init_subclass__(cls, **kwargs):
        # The wrappers of many other results classes (discrete, GLM, RLM, ...)
        # derive from this one. Their resid_pearson has other shapes (2-d for
        # MNLogit), so it is wrapped only where their own _attrs ask for it.
        super().__init_subclass__(**kwargs)
        declared = any(
            "resid_pearson" in klass.__dict__.get("_attrs", {})
            for klass in cls.__mro__
            if klass is not RegressionResultsWrapper
        )
        if not declared:
            cls._wrap_attrs = {
                key: how
                for key, how in cls._wrap_attrs.items()
                if key != "resid_pearson"
            }


wrap.populate_wrapper(RegressionResultsWrapper, RegressionResults)


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "ValueWarning": "statsmodels.tools.sm_exceptions:ValueWarning",
        "pinv_extended": "statsmodels.tools.tools:pinv_extended",
    },
)
