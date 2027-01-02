"""linear model with Theil prior probabilistic restrictions, generalized Ridge

Created on Tue Dec 20 00:10:10 2011

Author: Josef Perktold
License: BSD-3

``TheilGLS`` moved to :mod:`statsmodels.regression.penalized`. The classes
here are deprecated subclasses that keep the old defaults and names.
"""

from statsmodels.compat.python import lrange

import warnings

import numpy as np
from scipy import optimize

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.regression.penalized import (
    TheilGLS as _TheilGLS,
    TheilGLSResults as _TheilGLSResults,
)
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


def _warn_deprecated(name, replacement=None):
    prefix = f"statsmodels.sandbox.regression.penalized.{name}"
    if replacement is None:
        msg = (
            f"{prefix} is not used by statsmodels and is deprecated. It will "
            "be removed in statsmodels 0.18.0. It has no replacement."
        )
    else:
        msg = (
            f"{prefix} is deprecated and will be removed in statsmodels "
            f"0.18.0. Use {replacement} instead."
        )
    warnings.warn(msg, FutureWarning, stacklevel=_stacklevel_outside_statsmodels())


class TheilRegressionResults(_TheilGLSResults):
    """
    Results of TheilGLS

    .. deprecated:: 0.16.0

       ``TheilRegressionResults`` is deprecated and will be removed in
       statsmodels 0.18.0. Use
       :class:`statsmodels.regression.penalized.TheilGLSResults` instead,
       whose ``pen_weight``, ``hat_matrix_diag``, ``hat_matrix_trace`` and
       ``share_sample`` are ``penalization_factor``, ``hatmatrix_diag``,
       ``hatmatrix_trace()`` and ``share_data()`` here.

    .. versionchanged:: 0.16.0

       The hat matrix uses the inverse of the penalized cross-product
       matrix. Before, it used the sandwich covariance, so that
       ``hatmatrix_diag``, ``df_model``, ``df_resid``, ``share_data``,
       ``gcv``, ``cv`` and ``aicc`` were wrong. See
       :class:`statsmodels.regression.penalized.TheilGLSResults` for the
       definitions.
    """

    @property
    def penalization_factor(self):
        """The penalization weight, ``pen_weight``"""
        return self.pen_weight

    @property
    def hatmatrix_diag(self):
        """The diagonal of the hat matrix, ``hat_matrix_diag``"""
        return self.hat_matrix_diag

    def hatmatrix_trace(self):
        """The trace of the hat matrix, ``hat_matrix_trace``"""
        return self.hat_matrix_trace

    def share_data(self):
        """The share of the sample in the precision, ``share_sample``"""
        return self.share_sample


class TheilGLS(_TheilGLS):
    r"""GLS with stochastic restrictions

    .. deprecated:: 0.16.0

       ``TheilGLS`` is deprecated and will be removed in statsmodels 0.18.0.
       Use :class:`statsmodels.regression.penalized.TheilGLS` instead. This
       subclass keeps the old interface: ``fit`` uses
       ``cov_type="sandwich"`` by default and returns unwrapped results,
       ``select_pen_weight`` uses ``scipy.optimize.fmin`` from
       ``start_params``, and a restriction with a zero variance in
       ``sigma_prior`` is not used (the new class requires a positive
       definite ``sigma_prior``).

    .. versionchanged:: 0.16.0

       The estimates are computed by
       :class:`statsmodels.regression.penalized.TheilGLS`. The hat matrix,
       the degrees of freedom, ``share_data``, ``gcv``, ``cv`` and ``aicc``
       were wrong before, because the hat matrix used the sandwich
       covariance. The scale is now the error variance of the GLS fit without
       the restrictions, which the estimator uses. Before, it was the mean
       squared residual of the penalized fit with the wrong degrees of
       freedom.

    Parameters
    ----------
    endog : array_like, 1-D
        dependent or endogenous variable
    exog : array_like, 1D or 2D
        array of explanatory or exogenous variables
    r_matrix : None or array_like, 2D
        array of linear restrictions for stochastic constraint.
        default is identity matrix that does not penalize constant, if constant
        is detected to be in `exog`.
    q_matrix : None or array_like
        mean of the linear restrictions. If None, the it is set to zeros.
    sigma_prior : None or array_like
        A fully specified sigma_prior is a square matrix with the same number
        of rows and columns as there are constraints (number of rows of r_matrix).
        If sigma_prior is None, a scalar or one-dimensional, then a diagonal matrix
        is created. Its pseudo-inverse is the precision of the restrictions.
    sigma : None or array_like
        Sigma is the covariance matrix of the error term that is used in the same
        way as in GLS.
    """

    def __init__(
        self, endog, exog, r_matrix=None, q_matrix=None, sigma_prior=None, sigma=None
    ):
        _warn_deprecated(
            type(self).__name__, "statsmodels.regression.penalized.TheilGLS"
        )
        super().__init__(
            endog,
            exog,
            r_matrix=r_matrix,
            q_matrix=q_matrix,
            sigma_prior=sigma_prior,
            sigma=sigma,
        )
        self.sigma_prior_inv = np.linalg.pinv(self.sigma_prior)

    @staticmethod
    def _get_prior_root(sigma_prior):
        # the pseudo-inverse of sigma_prior is the precision, so that a zero
        # variance gives a restriction without information
        evals, evecs = np.linalg.eigh(np.linalg.pinv(sigma_prior))
        return np.sqrt(np.clip(evals, 0, None))[:, None] * evecs.T

    def fit(self, pen_weight=1.0, cov_type="sandwich", use_t=True):
        """Estimate parameters and return results instance

        Parameters
        ----------
        pen_weight : float
            penalization factor for the restriction, default is 1.
        cov_type : str, 'data-prior' or 'sandwich'
            'data-prior' assumes that the stochastic restriction reflects a
            previous sample. The covariance matrix of the parameter estimate
            is in this case the same form as the one of GLS.
            The covariance matrix for cov_type='sandwich' treats the stochastic
            restriction (R and q) as fixed and has a sandwich form analogously
            to M-estimators.
        use_t : bool
            If use_t is True, then confidence intervals and p-values in the
            results instance are based on the t distribution. If use_t is
            False, then they are based on the normal distribution.

        Returns
        -------
        results : TheilRegressionResults instance

        Notes
        -----
        See :meth:`statsmodels.regression.penalized.TheilGLS.fit`.
        """
        return self._fit(pen_weight, cov_type, None, use_t, warn=True)

    def select_pen_weight(self, method="aicc", start_params=1.0, optim_args=None):
        """find penalization factor that minimizes gcv or an information criterion

        Parameters
        ----------
        method : str
            the name of an attribute of the results class. Currently the following
            are available aic, aicc, bic, cv and gcv.
        start_params : float
            starting values for the minimization to find the penalization factor
            `lambd`. Not since there can be local minima, it is best to try
            different starting values.
        optim_args : None or dict
            optimization keyword arguments used with `scipy.optimize.fmin`

        Returns
        -------
        min_pen_weight : ndarray
            The penalization factor at which the target criterion is (locally)
            minimized, a 1-element array as returned by `scipy.optimize.fmin`.

        Notes
        -----
        This uses `scipy.optimize.fmin` as optimizer.
        """
        if optim_args is None:
            optim_args = {}

        def get_ic(lambd):
            lambd = float(np.squeeze(lambd))
            if lambd < 0:
                return np.inf
            return getattr(self._fit(lambd, "sandwich", None, True, warn=False), method)

        lambd = optimize.fmin(get_ic, start_params, **optim_args)
        return lambd


TheilGLS._results_class = TheilRegressionResults


# contrast/restriction matrices, temporary location


def coef_restriction_meandiff(n_coeffs, n_vars=None, position=0):
    """
    Restriction matrix of the deviations of coefficients from their mean

    .. deprecated:: 0.16.0

       ``coef_restriction_meandiff`` is deprecated and will be removed in
       statsmodels 0.18.0. Use ``np.eye(n_coeffs) - 1.0 / n_coeffs``
       instead.
    """
    _warn_deprecated("coef_restriction_meandiff", "np.eye(n_coeffs) - 1.0 / n_coeffs")
    reduced = np.eye(n_coeffs) - 1.0 / n_coeffs
    if n_vars is None:
        return reduced
    else:
        full = np.zeros((n_coeffs, n_vars))
        full[:, position : position + n_coeffs] = reduced
        return full


def coef_restriction_diffbase(n_coeffs, n_vars=None, position=0, base_idx=0):
    """
    Restriction matrix of the differences of a base coefficient and the others

    .. deprecated:: 0.16.0

       ``coef_restriction_diffbase`` is deprecated and will be removed in
       statsmodels 0.18.0. Use
       ``np.delete(np.eye(n_coeffs)[base_idx] - np.eye(n_coeffs), base_idx,
       axis=0)`` instead.
    """
    _warn_deprecated(
        "coef_restriction_diffbase",
        "np.delete(np.eye(n_coeffs)[base_idx] - np.eye(n_coeffs), base_idx, axis=0)",
    )
    reduced = -np.eye(n_coeffs)  # make all rows, drop one row later
    reduced[:, base_idx] = 1

    keep = lrange(n_coeffs)
    del keep[base_idx]
    reduced = np.take(reduced, keep, axis=0)

    if n_vars is None:
        return reduced
    else:
        full = np.zeros((n_coeffs - 1, n_vars))
        full[:, position : position + n_coeffs] = reduced
        return full


def _next_odd(d):
    return d + (1 - d % 2)


def next_odd(d):
    """
    The smallest odd integer that is at least d

    .. deprecated:: 0.16.0

       ``next_odd`` is not used by statsmodels and is deprecated. It will be
       removed in statsmodels 0.18.0.
    """
    _warn_deprecated("next_odd")
    return _next_odd(d)


def coef_restriction_diffseq(n_coeffs, degree=1, n_vars=None, position=0, base_idx=0):
    """
    Restriction matrix of the differences of consecutive coefficients

    .. deprecated:: 0.16.0

       ``coef_restriction_diffseq`` is deprecated and will be removed in
       statsmodels 0.18.0. Use
       ``np.diff(np.eye(n_coeffs), n=degree, axis=0)`` instead. It is known
       to fail for ``degree`` larger than 1, because it uses
       ``scipy.misc.central_diff_weights``, which SciPy removed.
    """
    _warn_deprecated(
        "coef_restriction_diffseq", "np.diff(np.eye(n_coeffs), n=degree, axis=0)"
    )
    # check boundaries, returns "valid" ?

    if degree == 1:
        diff_coeffs = [-1, 1]
        n_points = 2
    elif degree > 1:
        from scipy import misc

        n_points = _next_odd(degree + 1)  # next odd integer after degree+1
        diff_coeffs = misc.central_diff_weights(n_points, ndiv=degree)

    dff = np.concatenate((diff_coeffs, np.zeros(n_coeffs - len(diff_coeffs))))
    from scipy import linalg

    reduced = linalg.toeplitz(dff, np.zeros(n_coeffs - len(diff_coeffs) + 1)).T
    # reduced = np.kron(np.eye(n_coeffs-n_points), diff_coeffs)

    if n_vars is None:
        return reduced
    else:
        full = np.zeros((n_coeffs - 1, n_vars))
        full[:, position : position + n_coeffs] = reduced
        return full


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "GLS": "statsmodels.regression.linear_model:GLS",
        "OLS": "statsmodels.regression.linear_model:OLS",
        "RegressionResults": "statsmodels.regression.linear_model:RegressionResults",
        "atleast_2dcols": "statsmodels.regression.feasible_gls:atleast_2dcols",
        "cache_readonly": (
            "statsmodels.tools._decorators:cache_readonly",
            "Use functools.cached_property instead.",
        ),
    },
)
