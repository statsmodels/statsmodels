"""
Linear regression with stochastic linear restrictions

Theil-Goldberger mixed estimation combines the sample information of a
linear regression model with prior information on linear combinations of
its parameters that is itself uncertain.

Author: Josef Perktold
License: BSD-3
"""

from __future__ import annotations

from typing import NamedTuple
import warnings

import numpy as np
import pandas as pd
from scipy import optimize, stats

import statsmodels.base.wrapper as wrap
from statsmodels.formula._manager import FormulaManager
from statsmodels.regression.linear_model import (
    GLS,
    RegressionResults,
    RegressionResultsWrapper,
)
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._lstsq import default_rcond, numerical_rank
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    float_like,
    is_bool_like,
    string_like,
)
from statsmodels.tools.sm_exceptions import (
    SingularMatrixWarning,
    _stacklevel_outside_statsmodels,
)
from statsmodels.tools.tools import pinv_extended

__all__ = ["CompatibilityTestResult", "TheilGLS", "TheilGLSResults"]

_CRITERIA = ("aic", "aicc", "bic", "cv", "gcv")


class CompatibilityTestResult(NamedTuple):
    """
    Result of :meth:`TheilGLSResults.test_compatibility`.

    Attributes
    ----------
    statistic : float
        Theil's compatibility statistic.
    pvalue : float
        The p-value of the statistic from the chi-square distribution with
        ``df`` degrees of freedom.
    df : int
        The degrees of freedom, the number of stochastic restrictions.
    """

    statistic: float
    pvalue: float
    df: int


class _UnrestrictedFit(NamedTuple):
    # GLS fit of the model without the stochastic restrictions
    params: np.ndarray
    normalized_cov_params: np.ndarray
    scale: float
    df_resid: float


def _label_positions(labels, names, what, of_what):
    """
    Positions of `names` in the pandas labels `labels`

    Labels that are `names` in any order give the positions of `names` in
    them, and None if they are in the order of `names`. Otherwise, labels
    0, 1, ..., n - 1, the default of pandas, are positions, and so are any
    labels if `names` are 0, 1, ..., n - 1, the names of values without
    labels; None is returned. Other labels raise a ValueError.
    """
    labels = pd.Index(labels)
    names = pd.Index(names)
    if labels.equals(names):
        return None
    # n unique names that are all in the n labels are the labels in any order
    if len(labels) == len(names) and names.is_unique and names.isin(labels).all():
        return labels.get_indexer(names)
    if labels.equals(pd.RangeIndex(len(labels))) or names.equals(
        pd.RangeIndex(len(names))
    ):
        return None
    n = len(names)
    positions = ", ".join(map(str, range(n))) if n <= 3 else f"0, 1, ..., {n - 1}"
    raise ValueError(
        f"The labels of {what} must be {of_what} in any order, or {positions} "
        f"to use them by position, but they are {list(labels)} and {of_what} "
        f"are {list(names)}."
    )


class TheilGLS(GLS):
    r"""
    GLS with stochastic linear restrictions (Theil-Goldberger mixed estimation)

    .. versionadded:: 0.16.0

    Estimates the linear model

    .. math:: y = X \beta + u, \quad E(u) = 0, \quad Cov(u) = \sigma^2 \Omega

    using the additional information in the stochastic linear restrictions

    .. math:: r = R \beta + v, \quad E(v) = 0, \quad Cov(v) = \Psi

    where :math:`u` and :math:`v` are independent. :math:`r` is `q_matrix`,
    :math:`R` is `r_matrix`, :math:`\Psi` is `sigma_prior` and
    :math:`\Omega` is `sigma`.

    Parameters
    ----------
    endog : array_like
        The 1-d dependent variable.
    exog : array_like
        A nobs x k array of regressors. An intercept is not included by
        default and should be added by the user. See
        :func:`statsmodels.tools.add_constant`.
    r_matrix : array_like or str, optional
        The restriction matrix :math:`R`, with one row for each stochastic
        restriction and one column for each column of `exog`. A 1-d array is
        a single restriction. A str, or a list of str, gives the restrictions
        by the names of the regressors in the syntax of
        :meth:`~statsmodels.regression.linear_model.RegressionResults.t_test`,
        for example ``"x1 = 1, x2 - x3 = 0"``, and also gives `q_matrix`.
        The default is one restriction ``beta_j = 0`` for each regressor
        that is not the constant, which shrinks all slopes towards zero as
        in ridge regression.

        The columns of a DataFrame, or the index of a Series for a single
        restriction, are matched to the regressors by their labels. Labels
        that are the names of the columns of `exog` in any order are
        reordered to the order of `exog`. The labels 0, 1, ..., k - 1, as
        in a DataFrame created from an array, are positions. Other labels
        raise a ``ValueError``, unless the columns of a DataFrame `exog` are
        0, 1, ..., k - 1, which are not labels, and then they are positions.
    q_matrix : array_like, optional
        The prior mean :math:`r` of the restrictions, one value for each row
        of `r_matrix`. The default is zero. Not allowed if `r_matrix` is a
        str.

        The index of a Series or one-column DataFrame is matched to the
        labels of the restrictions: the index of a DataFrame `r_matrix`, or
        the names of the restricted regressors for the default `r_matrix`.
        Labels that are the labels of the restrictions in any order are
        reordered to the order of the restrictions, the labels 0, 1, ...,
        k_constraints - 1 are positions, and other labels raise a
        ``ValueError``. Restrictions without labels, given by an array, a
        str, a Series or a DataFrame with the index 0, 1, ...,
        k_constraints - 1, have the labels 0, 1, ..., k_constraints - 1, and
        any labels other than these numbers in another order are positions.
    sigma_prior : array_like, optional
        The covariance :math:`\Psi` of the restrictions, a symmetric positive
        definite matrix with one row and one column for each restriction. A
        scalar or a 1-d array gives a diagonal matrix of these variances.
        The default is the identity matrix.

        The index and the columns of a DataFrame, and the index of a Series
        of variances, are matched to the labels of the restrictions as the
        index of `q_matrix` is. The index and the columns of a DataFrame have
        to be in the same order.
    sigma : array_like, optional
        The covariance :math:`\Omega` of the errors, up to the scale
        :math:`\sigma^2`, as in :class:`~statsmodels.regression.linear_model.GLS`:
        a scalar, a 1-d array of variances or a nobs x nobs matrix. The
        default is the identity matrix.
    missing : str, optional
        Available options are "none", "drop", and "raise". If "none", no
        nan checking is done. If "drop", any observations with nans are
        dropped. If "raise", an error is raised. Default is "none".
    hasconst : None or bool, optional
        Indicates whether the RHS includes a user-supplied constant. If True,
        a constant is not checked for and ``k_constant`` is set to 1 and all
        result statistics are calculated as if a constant is present. If
        False, a constant is not checked for and ``k_constant`` is set to 0.
    **kwargs
        Extra arguments that are used to set model properties when using the
        formula interface.

    Attributes
    ----------
    r_matrix : ndarray
        The restriction matrix :math:`R`, k_constraints x k.
    q_matrix : ndarray
        The prior mean of the restrictions, 1-d with k_constraints values.
    sigma_prior : ndarray
        The covariance of the restrictions, k_constraints x k_constraints.
    k_constraints : int
        The number of stochastic restrictions.

    See Also
    --------
    statsmodels.regression.linear_model.GLS
        Generalized least squares without restrictions.
    statsmodels.gam.generalized_additive_model.GLMGam
        Generalized additive models with penalized splines.

    Notes
    -----
    The mixed estimator of Theil and Goldberger (1961) is the GLS estimator
    of the regression stacked with the restrictions, which are treated as
    additional observations. With the penalization weight :math:`\lambda`,
    `pen_weight` in :meth:`fit`, it is

    .. math::

       \hat\beta = (X'\Omega^{-1}X + \lambda \sigma^2 R'\Psi^{-1}R)^{-1}
                   (X'\Omega^{-1}y + \lambda \sigma^2 R'\Psi^{-1}r)

    The weight scales the precision of the restrictions, so that the prior
    covariance is :math:`\Psi / \lambda`. With :math:`\lambda = 1` this is
    the estimator of Theil and Goldberger, with :math:`\lambda = 0` it is
    the GLS estimator without restrictions, and as :math:`\lambda` goes to
    infinity it converges to the restricted GLS estimator that imposes
    :math:`R\beta = r`. The estimator is also a generalized ridge
    regression, and with a full rank square :math:`R` and known
    :math:`\sigma^2` it is the posterior mean for the normal prior
    :math:`\beta \sim N(R^{-1}r, R^{-1}\Psi R^{-1\prime} / \lambda)`. If
    :math:`R` has fewer rows than columns, the prior is informative only
    about some linear combinations of the parameters.

    The error variance :math:`\sigma^2` is unknown in general. As in Theil
    (1963), it is replaced by the estimate :math:`s^2` of the GLS fit
    without the restrictions, unless it is given as `scale` in :meth:`fit`.
    The same value is used in the covariance of the parameters, see
    :meth:`fit`, and it is the ``scale`` of the results.

    The prior covariance :math:`\Psi` is on the scale of the parameters, so
    the prior has to be chosen for the units of the regressors.

    The computations use the whitened data of GLS. The hat matrix is
    :math:`H = \tilde X A^{-1} \tilde X'` with :math:`\tilde X` the whitened
    `exog` and :math:`A = \tilde X'\tilde X + \lambda \sigma^2 R'\Psi^{-1}R`.
    Its trace, the effective number of parameters, is between the rank of
    :math:`X` minus the number of restrictions and the rank of :math:`X`.
    It defines the degrees of freedom of the results, see
    :class:`TheilGLSResults`.

    References
    ----------
    .. [1] Theil, H. and A. S. Goldberger (1961). "On pure and mixed
       statistical estimation in economics." International Economic Review,
       2(1), 65-78.
    .. [2] Theil, H. (1963). "On the use of incomplete prior information in
       regression analysis." Journal of the American Statistical
       Association, 58(302), 401-414.
    .. [3] Theil, H. (1971). Principles of Econometrics. New York: Wiley,
       chapter 7.

    Examples
    --------
    Prior information on two coefficients of a regression of total
    employment, for example from an earlier sample: the coefficient of
    ``GNP`` is 0.04 with a standard deviation of 0.005, and the coefficient of
    ``ARMED`` is -0.5 with a standard deviation of 0.25.

    >>> import statsmodels.api as sm
    >>> data = sm.datasets.longley.load_pandas()
    >>> exog = sm.add_constant(data.exog[["GNP", "UNEMP", "ARMED"]])
    >>> mod = sm.TheilGLS(
    ...     data.endog,
    ...     exog,
    ...     r_matrix=[[0, 1, 0, 0], [0, 0, 0, 1]],
    ...     q_matrix=[0.04, -0.5],
    ...     sigma_prior=[0.005**2, 0.25**2],
    ... )
    >>> res = mod.fit()
    >>> print(res.summary().tables[1])
    ==============================================================================
                     coef    std err          t      P>|t|      [0.025      0.975]
    ------------------------------------------------------------------------------
    const       5.333e+04    625.456     85.258      0.000     5.2e+04    5.47e+04
    GNP            0.0407      0.002     22.878      0.000       0.037       0.045
    UNEMP         -0.7938      0.185     -4.302      0.001      -1.196      -0.392
    ARMED         -0.4858      0.175     -2.779      0.017      -0.867      -0.105
    ==============================================================================

    Theil's test of the compatibility of the prior with the data, and the
    share of the sample in the precision of the estimates

    >>> res.test_compatibility()
    CompatibilityTestResult(statistic=0.027072, pvalue=0.986555, df=2)
    >>> res.share_sample
    0.846041
    """

    _results_class = None  # set after TheilGLSResults is defined
    _results_wrapper = None

    def __init__(
        self,
        endog,
        exog,
        r_matrix=None,
        q_matrix=None,
        sigma_prior=None,
        sigma=None,
        missing="none",
        hasconst=None,
        **kwargs,
    ):
        self._check_kwargs(kwargs)
        super().__init__(
            endog, exog, sigma=sigma, missing=missing, hasconst=hasconst, **kwargs
        )
        k_exog = self.exog.shape[1]

        if isinstance(r_matrix, str) or (
            isinstance(r_matrix, list)
            and len(r_matrix) > 0
            and all(isinstance(r, str) for r in r_matrix)
        ):
            if q_matrix is not None:
                raise ValueError(
                    "q_matrix must be None if r_matrix is a str, which gives "
                    "the values of the restrictions."
                )
            lc = FormulaManager().get_linear_constraints(r_matrix, self.exog_names)
            r_matrix = lc.constraint_matrix
            q_matrix = lc.constraint_values
        # The labels of the restrictions, to which the labels of q_matrix and
        # sigma_prior are matched, and their description in errors
        restriction_labels = None
        labels_of = "the labels of the rows of r_matrix"
        if r_matrix is None:
            r_matrix = np.eye(k_exog)
            restriction_labels = list(self.exog_names)
            const_idx = self.data.const_idx
            if const_idx is not None:
                r_matrix = np.delete(r_matrix, const_idx, axis=0)
                del restriction_labels[const_idx]
            # restriction j is beta_j = 0, labelled by the name of regressor j
            labels_of = "the names of the restricted regressors"
        else:
            r_matrix = self._match_labels(r_matrix)
            if isinstance(r_matrix, pd.DataFrame):
                restriction_labels = r_matrix.index
            r_matrix = array_like(r_matrix, "r_matrix", maxdim=2, allow_complex=False)
            r_matrix = np.atleast_2d(r_matrix)
        k_constraints = r_matrix.shape[0]
        if k_constraints == 0 and r_matrix.shape[1] == k_exog and self._is_sandbox:
            warnings.warn(
                "TheilGLS without any restriction, an r_matrix without rows, is "
                "deprecated and will raise a ValueError in statsmodels 0.18. The "
                "estimate is that of GLS. Use statsmodels.regression.linear_model."
                "GLS for a model without restrictions.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        elif r_matrix.shape[1] != k_exog or k_constraints == 0:
            raise ValueError(
                "r_matrix must have at least one row and one column for each "
                f"column of exog ({k_exog}), but it has shape {r_matrix.shape}."
            )
        if restriction_labels is None:
            # restrictions without labels
            restriction_labels = pd.RangeIndex(k_constraints)
        q_matrix = self._match_restriction_labels(
            q_matrix, "q_matrix", restriction_labels, labels_of
        )
        sigma_prior = self._match_restriction_labels(
            sigma_prior, "sigma_prior", restriction_labels, labels_of
        )

        if q_matrix is None:
            q_matrix = np.zeros(k_constraints)
        else:
            q_matrix = array_like(
                q_matrix, "q_matrix", maxdim=2, mindim=0, allow_complex=False
            ).ravel()
            if q_matrix.shape[0] != k_constraints:
                raise ValueError(
                    "q_matrix must have one value for each restriction, a row of "
                    f"r_matrix ({k_constraints}), but it has {q_matrix.shape[0]}."
                )

        if sigma_prior is None:
            sigma_prior = np.eye(k_constraints)
        else:
            sigma_prior = array_like(
                sigma_prior, "sigma_prior", maxdim=2, mindim=0, allow_complex=False
            )
            if sigma_prior.size == 1 and sigma_prior.ndim < 2:
                sigma_prior = sigma_prior.item() * np.eye(k_constraints)
            elif sigma_prior.ndim == 1:
                sigma_prior = np.diag(sigma_prior)
            if sigma_prior.shape != (k_constraints, k_constraints):
                raise ValueError(
                    "sigma_prior must be a scalar, a 1-d array with one value for "
                    "each restriction or a square matrix with one row for each "
                    f"restriction ({k_constraints}), but it has shape "
                    f"{sigma_prior.shape}."
                )

        for name, value in (
            ("r_matrix", r_matrix),
            ("q_matrix", q_matrix),
            ("sigma_prior", sigma_prior),
        ):
            if not np.isfinite(value).all():
                raise ValueError(f"{name} contains inf or nan")

        self.r_matrix = r_matrix
        self.q_matrix = q_matrix
        self.sigma_prior = sigma_prior
        self.k_constraints = k_constraints
        # C with C'C equal to the inverse of sigma_prior
        self._prior_root = self._get_prior_root(sigma_prior)
        self._init_keys.extend(["r_matrix", "q_matrix", "sigma_prior"])

    @property
    def _is_sandbox(self):
        # statsmodels.sandbox.regression.penalized.TheilGLS and its subclasses,
        # which accepted in statsmodels 0.15 some inputs that raise here
        return any(
            cls.__module__ == "statsmodels.sandbox.regression.penalized"
            for cls in type(self).__mro__
        )

    def _label_positions(self, labels, names, what, of_what, by_position=True):
        """
        As the function `_label_positions`

        The deprecated sandbox TheilGLS uses labels by position, with a
        FutureWarning, if none of them is the name of a restriction or of a
        regressor. `by_position` False turns this off.
        """
        try:
            return _label_positions(labels, names, what, of_what)
        except ValueError:
            known = {str(name).casefold() for name in (*names, *self.exog_names)}
            if not (
                by_position
                and self._is_sandbox
                # 0, 1, ..., n - 1 in another order asks for a reordering
                and set(labels) != set(range(len(labels)))
                and known.isdisjoint(str(label).casefold() for label in labels)
            ):
                raise
        warnings.warn(
            f"Labels of {what} that are not {of_what} are deprecated and will "
            "raise a ValueError in statsmodels 0.18. The values are used by "
            f"position. Pass an array, or label the values with {of_what}.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return None

    def _match_labels(self, r_matrix):
        """
        Match the labels of a pandas `r_matrix` to the regressors

        The columns of a DataFrame `r_matrix`, or the index of a Series, are
        matched to the names of the columns of exog, see
        ``_label_positions``. Other values are returned unchanged.
        """
        if isinstance(r_matrix, pd.Series):
            # a single restriction, with one value for each regressor
            pos = self._label_positions(
                r_matrix.index, self.exog_names, "r_matrix", "the names of exog"
            )
            return r_matrix if pos is None else r_matrix.iloc[pos]
        if not isinstance(r_matrix, pd.DataFrame):
            return r_matrix
        pos = self._label_positions(
            r_matrix.columns,
            self.exog_names,
            "the columns of r_matrix",
            "the names of exog",
        )
        return r_matrix if pos is None else r_matrix.iloc[:, pos]

    def _match_restriction_labels(self, value, name, restriction_labels, labels_of):
        """
        Match the labels of a pandas `q_matrix` or `sigma_prior` to the
        restrictions

        The index of a Series, or of a one-column DataFrame `q_matrix`, and
        both the index and the columns of a DataFrame `sigma_prior` are
        matched to `restriction_labels`, see ``_label_positions``. The rows
        and the columns of `sigma_prior` have to be in the same order. Other
        values are returned unchanged.
        """
        if isinstance(value, pd.DataFrame) and name == "sigma_prior":
            # labels are only used by position if the rows and columns agree
            agree = value.index.equals(value.columns) or any(
                isinstance(axis, pd.RangeIndex) for axis in value.axes
            )
            pos = self._label_positions(
                value.index,
                restriction_labels,
                f"the index of {name}",
                labels_of,
                by_position=agree,
            )
            pos_columns = self._label_positions(
                value.columns,
                restriction_labels,
                f"the columns of {name}",
                labels_of,
                by_position=agree,
            )
            same_order = (pos is None and pos_columns is None) or (
                pos is not None
                and pos_columns is not None
                and np.array_equal(pos, pos_columns)
            )
            if not same_order:
                raise ValueError(
                    f"The index and the columns of {name} must be in the same "
                    f"order, but they are {list(value.index)} and "
                    f"{list(value.columns)}, and {labels_of} are "
                    f"{list(restriction_labels)}."
                )
            return value if pos is None else value.iloc[pos, pos]
        if isinstance(value, pd.Series) or (
            isinstance(value, pd.DataFrame) and value.shape[1] == 1
        ):
            pos = self._label_positions(
                value.index, restriction_labels, f"the index of {name}", labels_of
            )
            return value if pos is None else value.iloc[pos]
        return value

    @staticmethod
    def _get_prior_root(sigma_prior):
        """Matrix C with C'C equal to the inverse of sigma_prior"""
        if not np.allclose(sigma_prior, sigma_prior.T, rtol=1e-10, atol=0):
            raise ValueError("sigma_prior must be symmetric")
        evals, evecs = np.linalg.eigh(sigma_prior)
        tol = default_rcond(*sigma_prior.shape) * np.abs(evals).max()
        if evals.min() <= tol:
            raise ValueError("sigma_prior must be positive definite")
        return evecs.T / np.sqrt(evals)[:, None]

    def _fit_unrestricted(self):
        """GLS fit without the stochastic restrictions, computed once"""
        fit = self.__dict__.get("_unrestricted")
        if fit is None:
            wexog = self.wexog
            rcond = default_rcond(*wexog.shape)
            pinv_wexog, singular_values = pinv_extended(wexog, rcond=rcond)
            rank = numerical_rank(singular_values, wexog.shape, rcond)
            params = pinv_wexog @ self.wendog
            wresid = self.wendog - wexog @ params
            df_resid = self.nobs - rank
            scale = wresid @ wresid / df_resid if df_resid > 0 else np.nan
            fit = _UnrestrictedFit(
                params, pinv_wexog @ pinv_wexog.T, float(scale), float(df_resid)
            )
            self._unrestricted = fit
        return fit

    def fit(self, pen_weight=1.0, cov_type="data-prior", scale=None, use_t=None):
        r"""
        Estimate the parameters

        Parameters
        ----------
        pen_weight : float, optional
            The penalization weight :math:`\lambda` that scales the precision
            of the restrictions, so that their covariance is
            ``sigma_prior / pen_weight``. The default is 1, the estimator of
            Theil and Goldberger. Zero gives the GLS estimator without the
            restrictions.
        cov_type : {"data-prior", "sandwich"}, optional
            The covariance of the parameter estimates, see Notes.
            "data-prior", the default, treats the restrictions as
            information from an independent sample or as a prior, and gives
            the posterior covariance. "sandwich" treats the restrictions as a
            fixed penalty and gives the sampling covariance of the penalized
            estimator.
        scale : float, optional
            The error variance :math:`\sigma^2` if it is known. The default
            is the estimate :math:`s^2` of the GLS fit without the
            restrictions, which needs more observations than the rank of
            `exog`.
        use_t : bool, optional
            Whether to use the t distribution, with the residual degrees of
            freedom of the fit without the restrictions, for inference on the
            parameters. The default is True if the scale is estimated and
            False if it is given.

        Returns
        -------
        TheilGLSResults
            The results instance.

        Notes
        -----
        With :math:`A = X'\Omega^{-1}X + \lambda \sigma^2 R'\Psi^{-1}R`,
        the covariance of the parameters for "data-prior" is

        .. math:: \sigma^2 A^{-1} = (X'\Omega^{-1}X / \sigma^2
                  + \lambda R'\Psi^{-1}R)^{-1}

        which is exact if :math:`\sigma^2` is known, and for "sandwich" it
        is

        .. math:: \sigma^2 A^{-1} X'\Omega^{-1}X A^{-1}

        The sandwich form is not robust to misspecified heteroscedasticity
        or correlation of the errors. Both use the same :math:`\sigma^2` as
        the estimator, :math:`s^2` of the fit without the restrictions or
        the given `scale`.
        """
        res = self._fit(pen_weight, cov_type, scale, use_t, warn=True)
        return self._results_wrapper(res)

    def _fit(self, pen_weight, cov_type, scale, use_t, warn):
        pen_weight = float_like(pen_weight, "pen_weight")
        if not (np.isfinite(pen_weight) and pen_weight >= 0):
            raise ValueError("pen_weight must be finite and non-negative")
        cov_type = string_like(cov_type, "cov_type", options=("data-prior", "sandwich"))
        scale = float_like(scale, "scale", optional=True)
        if scale is not None and not (np.isfinite(scale) and scale > 0):
            raise ValueError("scale must be finite and positive")
        # the integers 0 and 1, which the deprecated sandbox TheilGLS accepted
        if (
            self._is_sandbox
            and is_bool_like(use_t)
            and not is_bool_like(use_t, strict=True)
        ):
            warnings.warn(
                f"use_t={use_t} is deprecated and will raise a TypeError in "
                f"statsmodels 0.18. It is used as {bool(use_t)}. Pass "
                f"use_t={bool(use_t)} instead.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            use_t = bool(use_t)
        use_t = bool_like(use_t, "use_t", optional=True, strict=True)

        unrestricted = self._fit_unrestricted()
        if scale is None:
            if unrestricted.df_resid <= 0:
                raise ValueError(
                    "The error variance cannot be estimated from the fit without "
                    "the restrictions, which has no residual degrees of freedom. "
                    "Give scale."
                )
            sigma2 = unrestricted.scale
            use_t = True if use_t is None else use_t
        else:
            sigma2 = scale
            use_t = False if use_t is None else use_t

        wexog = self.wexog
        nobs = wexog.shape[0]
        factor = np.sqrt(pen_weight * sigma2)
        pen_exog = factor * (self._prior_root @ self.r_matrix)
        pen_endog = factor * (self._prior_root @ self.q_matrix)
        # least squares on the data stacked with the restrictions avoids
        # squaring the condition number of the design
        aug_exog = np.vstack((wexog, pen_exog))
        rcond = default_rcond(*aug_exog.shape)
        pinv_aug, singular_values = pinv_extended(aug_exog, rcond=rcond)
        rank = numerical_rank(singular_values, aug_exog.shape, rcond)
        if warn and rank < wexog.shape[1]:
            warnings.warn(
                "The design matrix and the restrictions together are "
                "rank-deficient. The model parameters are not uniquely "
                "determined.",
                SingularMatrixWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        params = pinv_aug @ np.concatenate((self.wendog, pen_endog))
        # pinv_aug = A^+ [X', L'] with L = pen_exog
        pinv_data = pinv_aug[:, :nobs]
        pinv_pen = pinv_aug[:, nobs:]
        if cov_type == "data-prior":
            normalized_cov_params = pinv_aug @ pinv_aug.T
        else:
            normalized_cov_params = pinv_data @ pinv_data.T
        hat_matrix_diag = np.einsum("ij,ji->i", wexog, pinv_data)
        edf = np.einsum("ij,ji->i", pinv_data, wexog)
        share_prior = np.trace(pinv_pen @ pen_exog) / wexog.shape[1]

        return self._results_class(
            self,
            params,
            normalized_cov_params,
            scale=sigma2,
            cov_type=cov_type,
            use_t=use_t,
            pen_weight=pen_weight,
            edf=edf,
            hat_matrix_diag=hat_matrix_diag,
            share_prior=share_prior,
            df_resid_inference=unrestricted.df_resid,
        )

    def select_pen_weight(self, criterion="aicc", bounds=(1e-8, 1e8), scale=None):
        """
        Find the penalization weight that minimizes a criterion

        Parameters
        ----------
        criterion : {"aicc", "aic", "bic", "gcv", "cv"}, optional
            The name of the attribute of :class:`TheilGLSResults` to
            minimize. The default is "aicc".
        bounds : tuple of float, optional
            The smallest and the largest penalization weight to consider,
            both positive. The default is (1e-8, 1e8).
        scale : float, optional
            The error variance if it is known, as in :meth:`fit`.

        Returns
        -------
        float
            The penalization weight that minimizes the criterion.

        Notes
        -----
        The criterion is computed on a grid of four weights per factor of
        ten between the bounds, equally spaced on the log scale. The weight
        of the smallest value is then refined by a bounded scalar
        minimization between its neighbours on the grid. A minimum at a
        bound means that the criterion decreases towards a weight of zero
        (no prior information) or of infinity (exact restrictions).
        """
        criterion = string_like(criterion, "criterion", options=_CRITERIA)
        bounds = array_like(bounds, "bounds", shape=(2,), allow_complex=False)
        if not (np.isfinite(bounds).all() and 0 < bounds[0] < bounds[1]):
            raise ValueError(
                "bounds must be two finite positive values in increasing order"
            )
        scale = float_like(scale, "scale", optional=True)

        def objective(log_pen_weight):
            res = self._fit(
                np.exp(log_pen_weight), "data-prior", scale, None, warn=False
            )
            return getattr(res, criterion)

        log_bounds = np.log(bounds)
        n_grid = int(np.ceil(4 * np.log10(bounds[1] / bounds[0]))) + 1
        grid = np.linspace(log_bounds[0], log_bounds[1], max(n_grid, 3))
        values = np.array([objective(value) for value in grid])
        idx = int(np.nanargmin(values))
        lower = grid[max(idx - 1, 0)]
        upper = grid[min(idx + 1, len(grid) - 1)]
        opt = optimize.minimize_scalar(
            objective,
            bounds=(lower, upper),
            method="bounded",
            options={"xatol": 1e-8},
        )
        best = opt.x if opt.fun <= values[idx] else grid[idx]
        return float(np.exp(best))


class TheilGLSResults(RegressionResults):
    r"""
    Results of a Theil-Goldberger mixed estimation

    .. versionadded:: 0.16.0

    Parameters
    ----------
    model : TheilGLS
        The model instance.
    params : ndarray
        The estimated parameters.
    normalized_cov_params : ndarray
        The covariance of the parameters divided by `scale`.
    scale : float
        The error variance used in the estimate.
    cov_type : {"data-prior", "sandwich"}, optional
        The type of the covariance of the parameters.
    use_t : bool, optional
        Whether to use the t distribution for inference.
    pen_weight : float
        The penalization weight.
    edf : ndarray
        The effective degrees of freedom of each parameter.
    hat_matrix_diag : ndarray
        The diagonal of the hat matrix.
    share_prior : float
        The share of the restrictions in the precision of the estimate.
    df_resid_inference : float
        The degrees of freedom of the estimated scale.

    Attributes
    ----------
    pen_weight : float
        The penalization weight :math:`\lambda`.
    scale : float
        The error variance :math:`\sigma^2` used in the estimator and the
        covariance of the parameters: the estimate of the GLS fit without the
        restrictions, or the scale given to ``fit``.
    edf : ndarray
        The effective degrees of freedom of each parameter, the diagonal of
        :math:`A^{-1}\tilde X'\tilde X`. Each is between 0 and 1 for a full
        rank `exog`, and they sum to ``hat_matrix_trace``.
    hat_matrix_diag : ndarray
        The diagonal of the hat matrix
        :math:`H = \tilde X A^{-1}\tilde X'` of the whitened data.
    hat_matrix_trace : float
        The trace of the hat matrix, the effective number of parameters.
    df_model : float
        ``hat_matrix_trace`` minus the number of constants.
    df_resid : float
        The effective residual degrees of freedom, ``nobs`` minus
        ``hat_matrix_trace``. ``mse_resid``, ``ssr / df_resid``, is the
        estimate of the error variance from the residuals of this fit.
    df_resid_inference : float
        The degrees of freedom of the t and F distributions in the inference
        on the parameters, the residual degrees of freedom of the fit
        without the restrictions, whose error variance is ``scale``.
    share_sample : float
        The share of the sample in the precision of the estimate (Theil,
        1963), :math:`tr(\tilde X'\tilde X A^{-1}) / k`, where :math:`k` is
        the number of parameters.
    share_prior : float
        The share of the restrictions in the precision of the estimate,
        :math:`tr(\lambda \sigma^2 R'\Psi^{-1}R A^{-1}) / k`. The two
        shares sum to one if the parameters are identified.
    cov_type : str
        "data-prior" or "sandwich", see ``TheilGLS.fit``.

    Notes
    -----
    :math:`\tilde X` is the whitened `exog` and
    :math:`A = \tilde X'\tilde X + \lambda \sigma^2 R'\Psi^{-1}R`.

    The information criteria and the cross-validation criteria use the
    effective number of parameters, ``hat_matrix_trace``. They can be used to
    choose the penalization weight, see ``TheilGLS.select_pen_weight``.

    Likelihood ratio, Lagrange multiplier and F tests that compare two fits,
    and heteroscedasticity robust covariances, are not available, because
    their formulas assume least squares estimates without restrictions.

    References
    ----------
    .. [1] Golub, G. H., M. Heath and G. Wahba (1979). "Generalized
       cross-validation as a method for choosing a good ridge parameter."
       Technometrics, 21(2), 215-223.
    .. [2] Hurvich, C. M., J. S. Simonoff and C.-L. Tsai (1998). "Smoothing
       parameter selection in nonparametric regression using an improved
       Akaike information criterion." Journal of the Royal Statistical
       Society, Series B, 60(2), 271-293.
    .. [3] Theil, H. (1963). "On the use of incomplete prior information in
       regression analysis." Journal of the American Statistical
       Association, 58(302), 401-414.
    """

    def __init__(
        self,
        model,
        params,
        normalized_cov_params,
        scale,
        cov_type="data-prior",
        use_t=True,
        *,
        pen_weight,
        edf,
        hat_matrix_diag,
        share_prior,
        df_resid_inference,
    ):
        super().__init__(
            model,
            params,
            normalized_cov_params=normalized_cov_params,
            scale=scale,
            use_t=use_t,
        )
        self._cache["scale"] = scale
        self.cov_type = cov_type
        if cov_type == "data-prior":
            description = (
                "Covariance of the parameters for the restrictions as "
                "independent prior information (data-prior)."
            )
        else:
            description = (
                "Covariance of the parameters for the restrictions as a fixed "
                "penalty (sandwich)."
            )
        self.cov_kwds = {"description": description}
        self.pen_weight = pen_weight
        self.edf = edf
        self.hat_matrix_diag = hat_matrix_diag
        # remove_data removes it with the other arrays of nobs values
        self._data_attr.append("hat_matrix_diag")
        self.hat_matrix_trace = float(edf.sum())
        self.df_model = self.hat_matrix_trace - model.k_constant
        self.df_resid = self.nobs - self.hat_matrix_trace
        self.df_resid_inference = df_resid_inference
        self.share_sample = self.hat_matrix_trace / edf.shape[0]
        self.share_prior = float(share_prior)

    @cache_readonly
    def gcv(self):
        r"""
        Generalized cross-validation criterion

        :math:`n \cdot SSR / (n - tr(H))^2`, see Golub, Heath and Wahba
        (1979), with the sum of squared whitened residuals :math:`SSR`.
        """
        return np.divide(
            self.nobs * self.ssr, (self.nobs - self.hat_matrix_trace) ** 2
        )

    @cache_readonly
    def cv(self):
        r"""
        Leave-one-out cross-validation criterion

        :math:`\sum_i (\tilde e_i / (1 - h_{ii}))^2 / n`, with the whitened
        residuals :math:`\tilde e_i` and the diagonal of the hat matrix
        :math:`h_{ii}`. For uncorrelated errors, this is the mean squared
        error of the prediction of each observation from the estimate
        without it.
        """
        return np.mean((self.wresid / (1.0 - self.hat_matrix_diag)) ** 2)

    @cache_readonly
    def aicc(self):
        r"""
        Corrected Akaike information criterion

        :math:`-2 llf + 2 n (tr(H) + 1) / (n - tr(H) - 2)`, the criterion
        of Hurvich, Simonoff and Tsai (1998) times the number of
        observations plus a constant. It counts the error variance as a
        parameter. It is inf if :math:`n - tr(H) - 2` is not positive.
        """
        df = self.nobs - self.hat_matrix_trace - 2
        if df <= 0:
            return np.inf
        return -2 * self.llf + 2 * self.nobs * (self.hat_matrix_trace + 1) / df

    def test_compatibility(self):
        r"""
        Theil's test of the compatibility of the restrictions with the data

        Returns
        -------
        CompatibilityTestResult
            The statistic, its p-value and its degrees of freedom. It can be
            unpacked as ``statistic, pvalue, df``.

        Notes
        -----
        The statistic of Theil (1963) compares the prior mean :math:`r` of
        the restrictions with the GLS estimate :math:`b` without the
        restrictions,

        .. math:: (r - Rb)'(\sigma^2 R (X'\Omega^{-1}X)^{-1} R'
                  + \Psi / \lambda)^{-1} (r - Rb)

        Under the null hypothesis that the prior information and the sample
        are compatible, it has a chi-square distribution with as many
        degrees of freedom as there are restrictions, which is exact if
        :math:`\sigma^2` is known and holds in large samples if it is
        estimated. The statistic is zero if the penalization weight
        :math:`\lambda` is zero.
        """
        model = self.model
        unrestricted = model._fit_unrestricted()
        r_matrix = model.r_matrix
        diff = model.q_matrix - r_matrix @ unrestricted.params
        cov_diff = (
            self.pen_weight
            * self.scale
            * (r_matrix @ unrestricted.normalized_cov_params @ r_matrix.T)
        )
        cov_diff += model.sigma_prior
        cov_inv = np.linalg.pinv(cov_diff, hermitian=True)
        statistic = self.pen_weight * diff @ cov_inv @ diff
        # NumPy 2.0 cannot compute the rank of the empty sigma_prior of the
        # deprecated sandbox TheilGLS without restrictions
        df = int(np.linalg.matrix_rank(model.sigma_prior)) if model.k_constraints else 0
        pvalue = stats.chi2.sf(statistic, df)
        return CompatibilityTestResult(float(statistic), float(pvalue), df)

    def summary(self, yname=None, xname=None, title=None, alpha=0.05):
        """
        Summarize the results

        Parameters
        ----------
        yname : str, optional
            The name of the dependent variable. The default is the name in
            the model.
        xname : list of str, optional
            The names of the regressors. The default is the names in the
            model.
        title : str, optional
            The title of the top table. The default is
            "TheilGLS Regression Results".
        alpha : float, optional
            The significance level of the confidence intervals.

        Returns
        -------
        Summary
            The summary tables and notes.
        """
        from statsmodels.iolib.summary import Summary

        alpha = float_like(alpha, "alpha")
        compat = self.test_compatibility()
        top_left = [
            ("Dep. Variable:", None),
            ("Model:", None),
            ("Method:", ["Mixed estimation"]),
            ("Date:", None),
            ("Time:", None),
            ("No. Observations:", None),
            ("Df Residuals:", [f"{self.df_resid:#8.4g}"]),
            ("Df Model:", [f"{self.df_model:#8.4g}"]),
            ("Covariance Type:", [self.cov_type]),
        ]
        rsquared_type = "" if self.k_constant else " (uncentered)"
        top_right = [
            ("R-squared" + rsquared_type + ":", [f"{self.rsquared:#8.3f}"]),
            ("Penalty weight:", [f"{self.pen_weight:#8.4g}"]),
            ("Effective df:", [f"{self.hat_matrix_trace:#8.4g}"]),
            ("Sample share:", [f"{self.share_sample:#8.3f}"]),
            ("Compatibility:", [f"{compat.statistic:#8.4g}"]),
            ("Prob (Compat.):", [f"{compat.pvalue:#6.3g}"]),
            ("Log-Likelihood:", None),
            ("AIC:", [f"{self.aic:#8.4g}"]),
            ("BIC:", [f"{self.bic:#8.4g}"]),
        ]
        if title is None:
            title = self.model.__class__.__name__ + " Regression Results"
        smry = Summary()
        smry.add_table_2cols(
            self, gleft=top_left, gright=top_right, yname=yname, title=title
        )
        smry.add_table_params(
            self, yname=yname, xname=xname, alpha=alpha, use_t=self.use_t
        )
        smry.add_extra_txt([self.cov_kwds["description"]])
        return smry

    def _not_available(self, *args, **kwargs):
        raise NotImplementedError(
            "This is not available for TheilGLS, whose estimates are "
            "penalized. Use wald_test, t_test or f_test, which use the "
            "covariance of the parameters."
        )

    def compare_f_test(self, restricted):
        """Not available for TheilGLS, see Notes of TheilGLSResults"""
        return self._not_available()

    def compare_lm_test(self, restricted, demean=True, use_lr=False):
        """Not available for TheilGLS, see Notes of TheilGLSResults"""
        return self._not_available()

    def compare_lr_test(self, restricted, large_sample=False):
        """Not available for TheilGLS, see Notes of TheilGLSResults"""
        return self._not_available()

    def get_robustcov_results(self, cov_type="HC1", use_t=None, **kwargs):
        """Not available for TheilGLS, see Notes of TheilGLSResults"""
        return self._not_available()

    def _HCCM(self, scale):
        # cov_HC0 to cov_HC3 and HC0_se to HC3_se
        return self._not_available()


class TheilGLSResultsWrapper(RegressionResultsWrapper):
    _attrs = {"edf": "columns", "hat_matrix_diag": "rows"}
    _wrap_attrs = wrap.union_dicts(RegressionResultsWrapper._wrap_attrs, _attrs)


wrap.populate_wrapper(TheilGLSResultsWrapper, TheilGLSResults)

TheilGLS._results_class = TheilGLSResults
TheilGLS._results_wrapper = TheilGLSResultsWrapper
