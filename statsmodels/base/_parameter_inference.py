"""
Created on Wed May 30 15:11:09 2018

@author: josef
"""

from dataclasses import dataclass
from typing import ClassVar
import warnings

import numpy as np
from scipy import linalg, stats

from statsmodels.stats.base import LimitedIterationMixin
from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import array_like, bool_like, string_like
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


@dataclass(frozen=True, slots=True)
class ScoreTestResult(LimitedIterationMixin[float]):
    """
    Result of :func:`_lm_robust` and :func:`score_test`.

    Parameters
    ----------
    statistic : float or ndarray
        Score/Lagrange multiplier test statistic. This is a chisquare
        statistic for ``hypothesis="joint"``, or an array of z-statistics,
        one per constraint, for ``hypothesis="separate"``.
    pvalue : float or ndarray
        p-value(s) of the test, based on `distribution`.
    distribution : {"chi2", "norm"}
        Name of the reference distribution used for `pvalue`.
    k_constraint : int or None, optional
        Number of constraints tested, equal to the degrees of freedom of
        the chi-square distribution. Only set for the joint hypothesis
        test (``distribution="chi2"``), otherwise None.

    Notes
    -----
    Unpacks as ``statistic, pvalue = result``. Other values are only
    accessible using attributes.
    """

    _iter_fields: ClassVar[tuple[str, ...]] = ("statistic", "pvalue")

    statistic: float
    pvalue: float
    distribution: str
    k_constraint: int | None = None


# this is a copy from stats._diagnostic_other to avoid circular imports
def _lm_robust(score, constraint_matrix, score_deriv_inv, cov_score):
    """general formula for score/LM test

    generalized score or lagrange multiplier test for implicit constraints

    `r(params) = 0`, with gradient `R = d r / d params`

    linear constraints are given by `R params - q = 0`

    It is assumed that all arrays are evaluated at the constrained estimates.


    Parameters
    ----------
    score : ndarray, 1-D
        derivative of objective function at estimated parameters
        of constrained model
    constraint_matrix : ndarray
        Linear restriction matrix or Jacobian of nonlinear constraints
        (denoted `R` below).
    score_deriv_inv : ndarray, symmetric, square
        inverse of second derivative of objective function (denoted `Ainv`
        below).
        TODO: could be inverse of OPG or any other estimator if information
        matrix equality holds
    cov_score : ndarray, symmetric, square
        covariance matrix of the score (denoted `B` below). This is the
        inner part of a sandwich estimator.

    Returns
    -------
    ScoreTestResult
        See :class:`ScoreTestResult` for a description of the attributes.

    Notes
    -----

    """
    # shorthand alias
    R, Ainv, B = constraint_matrix, score_deriv_inv, cov_score

    k_constraints = int(np.linalg.matrix_rank(R))
    tmp = R.dot(Ainv)
    wscore = tmp.dot(score)  # C Ainv score

    # information matrix identity does not hold
    inner = tmp.dot(B).dot(tmp.T)

    # lm_stat2 = wscore.dot(np.linalg.pinv(inner).dot(wscore))
    # Let's assume inner is invertible,
    # TODO: check if usecase for pinv exists
    lm_stat = float(wscore.dot(np.linalg.solve(inner, wscore)))
    pval = float(stats.chi2.sf(lm_stat, k_constraints))
    return ScoreTestResult(
        statistic=lm_stat,
        pvalue=pval,
        k_constraint=k_constraints,
        distribution="chi2",
    )


def _full_rank_exog_extra(exog, exog_extra, tol=1e-7):
    """
    Reduce the additional regressors of a variable addition test to full rank.

    Columns of `exog_extra` that are linear combinations of other columns of
    `exog_extra` or of `exog` do not add a restriction to the model, so the
    number of constraints of the score test is the rank of `exog_extra` after
    projecting out `exog`, and the test statistic has to be computed from a
    basis of that space, GH#5364.

    Parameters
    ----------
    exog : ndarray
        Explanatory variables of the restricted model, nobs x k_vars.
    exog_extra : array_like
        Additional explanatory variables, nobs x k_extra. A one dimensional
        array is one additional variable.
    tol : float, optional
        Relative tolerance for the rank. The columns of `exog_extra` are
        projected on `exog` and the residuals divided by the norms of the
        columns of `exog_extra`. The rank is the number of singular values of
        the scaled residuals larger than `tol`. For a single column, the
        column is redundant if its norm after projecting out `exog` is less
        than `tol` times its norm. For several columns it differs from the
        sequential rule of a pivoted QR decomposition, which drops a column
        if its norm after projecting out `exog` and the columns kept before
        it is less than `tol` times its norm. A tighter tolerance, such as
        1e-11, keeps columns that are linearly dependent on other columns up
        to noise of relative size 1e-9 or 1e-8.

    Returns
    -------
    exog_extra : ndarray
        The additional regressors as a 2-dim array. If the columns are
        linearly independent of each other and of `exog`, this is
        `exog_extra` unchanged. Otherwise it is an orthonormal basis of the
        columns of `exog_extra` after projecting out `exog`, with as many
        columns as the rank. The test statistic is invariant to this change
        of basis.
    k_rank : int
        The rank of `exog_extra` given `exog`, the number of constraints.

    Raises
    ------
    ValueError
        If `exog_extra` does not have as many rows as `exog` or contains nan
        or infinite values.
    ValueError
        If `exog_extra` has columns but its rank given `exog` is 0, i.e., all
        columns of `exog_extra` are in the span of `exog`.
    """
    # a 1-d exog_extra is a single column
    exog_extra = array_like(
        exog_extra, "exog_extra", dtype=np.floating, maxdim=2, ndim=2
    )
    if exog_extra.shape[0] != exog.shape[0]:
        raise ValueError(
            "exog_extra must have the same number of rows as exog, "
            f"{exog.shape[0]}, but has shape {exog_extra.shape}."
        )
    if not np.isfinite(exog_extra).all():
        raise ValueError("exog_extra contains nan or infinite values.")
    k_extra = exog_extra.shape[1]
    if k_extra == 0:
        return exog_extra, 0
    params = np.linalg.lstsq(exog, exog_extra, rcond=None)[0]
    resid = exog_extra - exog @ params
    norms = np.sqrt((exog_extra**2).sum(0))
    norms[norms == 0] = 1.0
    u, s, _ = np.linalg.svd(resid / norms, full_matrices=False)
    k_rank = int((s > tol).sum())
    if k_rank == 0:
        raise ValueError(
            "exog_extra is in the span of exog. All columns of exog_extra are "
            "linear combinations of the columns of exog, so they do not add "
            "any constraint to test."
        )
    if k_rank == k_extra:
        return exog_extra, k_extra
    return u[:, :k_rank], k_rank


@_returns_python_scalars
def score_test(
    self,
    exog_extra=None,
    params_constrained=None,
    hypothesis="joint",
    cov_type=None,
    cov_kwds=None,
    k_constraints=None,
    r_matrix=None,
    scale=None,
    observed=True,
    *,
    demean: bool | None = None,
    return_object: bool | None = None,
):
    """score test for restrictions or for omitted variables

    Null Hypothesis : constraints are satisfied

    Alternative Hypothesis : at least one of the constraints does not hold

    This allows to specify restricted and unrestricted model properties in
    three different ways

    - fit_constrained result: model contains score and hessian function for
      the full, unrestricted model, but the parameter estimate in the results
      instance is for the restricted model. This is the case if the model
      was estimated with fit_constrained.
    - restricted model with variable addition: If exog_extra is not None, then
      it is assumed that the current model is a model with zero restrictions
      and the unrestricted model is given by adding exog_extra as additional
      explanatory variables.
    - unrestricted model with restricted parameters explicitly provided. If
      params_constrained is not None, then the model is assumed to be for the
      unrestricted model, but the provided parameters are for the restricted
      model.
      TODO: This case will currently only work for `nonrobust` cov_type,
      otherwise we will also need the restriction matrix provided by the user.


    Parameters
    ----------
    exog_extra : array_like, tuple of array_like, or None, optional
        Explanatory variables that are jointly tested for inclusion in the
        model, i.e., omitted variables. A 2-tuple of array_like can be
        given to jointly test the addition of exogenous regressors to
        both the mean and a second (e.g., precision or scale) model
        component. Columns that are linear combinations of other columns
        of `exog_extra` or of the `exog` of the model, for example the
        linear term in a spline basis, do not add a constraint. The number
        of constraints is the rank of `exog_extra` after projecting out
        `exog`, and the joint test statistic is computed from a basis of
        that space, see Notes. This is not implemented for the 2-tuple.

        .. versionchanged:: 0.16.0

           For models with a second parameter component, such as
           NegativeBinomialP and GeneralizedPoisson, an array_like
           exog_extra is added to the mean, as with ``(exog_extra, None)``.
           Before, it raised an AttributeError.
    params_constrained : array_like, optional
        estimated parameter of the restricted model. This can be the
        parameter estimate for the current when testing for omitted
        variables.
    hypothesis : {'joint', 'separate'}, optional
        If hypothesis is 'joint', then the chisquare test results for the
        joint hypothesis that all constraints hold is returned.
        If hypothesis is 'separate', then z-test results for each parameter
        are returned. The z-statistic of a parameter that the constraints
        restrict is its score divided by the standard deviation of the score
        at the constrained estimates, which accounts for the estimation of
        the parameters that the constraints do not restrict. It is nan if
        that standard deviation is zero, for example for a column of
        exog_extra that is in the span of exog. The scores of the other
        parameters are zero at the constrained estimates.
        This is currently only implemented for cov_type="nonrobust".

        .. versionchanged:: 0.16.0

           The standard deviation of the score accounts for the estimation
           of the parameters that the constraints do not restrict. Before,
           it was the square root of the diagonal of the information matrix,
           so that the z-statistics were too small, and a single constraint
           did not give the same p-value as the joint test. This requires
           exog_extra or the results of fit_constrained. With
           params_constrained, the old statistics are returned with a
           FutureWarning, and an exception will be raised after statsmodels
           0.18 is released.
    cov_type : str, optional
        Warning: only partially implemented so far, currently only "nonrobust"
        and "HC0" are supported.
        If cov_type is None, then the cov_type specified in fit for the Wald
        tests is used.
        If the cov_type argument is not None, then it will be used instead of
        the Wald cov_type given in fit.

        .. versionchanged:: 0.16.0

           With "HC0", the test for omitted variables in a multinomial model
           such as MNLogit tests the parameters of the extra columns in all
           equations. Before, it tested the wrong parameters.
    cov_kwds : dict, optional
        Not used. The cov_types of the score test, "nonrobust" and "HC0",
        have no options.

        .. deprecated:: 0.16.0

            This parameter has no effect and will be removed after
            statsmodels 0.18 is released. Passing a value other than None
            gives a FutureWarning.
    k_constraints : int, optional
        Number of constraints that were used in the estimation of params
        restricted relative to the number of exog in the model.
        This must be provided if exog_extra is None and the results are not
        those of fit_constrained. With exog_extra, the number of constraints
        is the rank of exog_extra given the exog of the model, see Notes.
    r_matrix : array_like, optional
        Restriction matrix for the constraints. If not provided, it is
        constructed from `self.constraints` or from `exog_extra`.
    scale : float, optional
        Optional scale to use in the score and Hessian calculation, for
        example for the results of a fit_constrained estimation with fixed
        scale.
    observed : bool, optional
        If True, then the observed Hessian is used in calculating the
        covariance matrix of the score. If false then the expected
        information matrix is used. This currently only applies to GLM where
        EIM is available.
        Warning: This option might still change.
    demean : bool, optional
        Whether the covariance of the score for cov_type "HC0" centers the
        scores of the observations at their mean. If True, it is nobs times
        the sample covariance of score_obs, with divisor nobs - 1. If False,
        it is the uncentered outer product of score_obs, which gives the
        regression-based robust score statistic, see Notes. Not used for
        cov_type "nonrobust". The default, None, is the same as True and
        gives a FutureWarning when the "HC0" statistic is computed: after
        statsmodels 0.18 is released, the default changes to False. Pass
        False to use the uncentered statistic now, or True to keep the
        centered statistic.

        .. versionadded:: 0.16.0
    return_object : bool, optional
        No longer used. ``score_test`` always returns a ``ScoreTestResult``,
        which unpacks as the ``(statistic, pvalue)`` tuple this function has
        always returned, with ``k_constraint`` (and ``distribution``)
        available as attributes.

        .. deprecated:: 0.15.0

            This parameter has no effect and will be removed after
            statsmodels 0.18 is released.

        .. versionchanged:: 0.16.0

            Passing return_object gives a FutureWarning.

    Returns
    -------
    ScoreTestResult
        See :class:`ScoreTestResult` for a description of the attributes.
        For ``hypothesis="joint"``, `statistic` and `pvalue` are the
        chisquare test and `k_constraint` is the number of constraints. For
        ``hypothesis="separate"``, `statistic` and `pvalue` are arrays
        with one z-test for each parameter, followed by one for each column
        of `exog_extra`, and `k_constraint` is None.

    Notes
    -----
    Status: experimental, several options are not implemented yet or are not
    verified yet. Currently available options might also still change.

    cov_type is 'nonrobust':

    The covariance matrix for the score is based on the Hessian, i.e.
    observed information matrix or optionally on the expected information
    matrix.

    cov_type is 'HC0'

    The covariance matrix of the score is computed from score_obs, the
    scores of the observations at the constrained estimates. With
    ``demean=True``, it is nobs times the sample covariance of score_obs,
    that is, the outer product of the scores of the observations centered
    at their mean and divided by nobs - 1. The statistic is (nobs - 1) /
    nobs times the robust score statistic that uses the centered outer
    product of the scores. With ``demean=False``, it is the uncentered
    outer product of the scores. For omitted variables, the statistic is
    then the regression-based robust score statistic of Wooldridge (1991):
    nobs minus the sum of squared residuals of the regression of a column
    of ones on the scores of the parameters of `exog_extra` after
    projecting out the scores of the estimated parameters. Under the null
    hypothesis the mean of the scores converges to zero, and the centered
    and the uncentered outer product have the same limit.

    With ``freq_weights`` of a GLM, both are those of the data with each
    observation repeated according to its frequency weight.

    .. versionchanged:: 0.16.0

        With ``freq_weights``, the "HC0" statistic is that of the repeated
        observations. Before, the outer product used the square of the
        frequency weight of each row.

    Redundant columns in `exog_extra`

    The number of constraints is the rank of `exog_extra` after projecting
    out the `exog` of the model. The rank is the number of singular values
    larger than 1e-7 of the matrix of the residuals of this projection, with
    each column divided by the norm of the corresponding column of
    `exog_extra`. For a single column, the column is redundant if the norm
    of its residual is less than 1e-7 times its norm. For several columns
    this is not the sequential rule of a pivoted QR decomposition with the
    same tolerance, which drops a column if the norm of its residual after
    projecting out `exog` and the columns kept before it is less than 1e-7
    times its norm, so a column can be dropped here that the sequential
    rule keeps and the other way round. A tighter tolerance, such as 1e-11,
    keeps columns that are linearly dependent on other columns up to noise
    of relative size 1e-9 or 1e-8, which are dropped here.

    If `exog_extra` has redundant columns and `hypothesis` is "joint", then
    it is replaced by an orthonormal basis of its columns after projecting
    out `exog`. The test statistic is invariant to this change of basis, and
    the number of constraints and the degrees of freedom of the p-value are
    the rank of the basis. Without this, the number of columns is used as
    the number of constraints and the p-value is too large, or the
    covariance of the score is singular. If all columns of `exog_extra` are
    in the span of `exog`, then there is no constraint to test and a
    ValueError is raised.

    The projection is not weighted. For a GLM with `freq_weights` or
    `var_weights`, a column that differs from the span of `exog` only on
    observations with weights close to zero, for example 1e-12, adds no
    information to the statistic but is not redundant here, so it is counted
    in the degrees of freedom.

    .. versionchanged:: 0.16.0

        With `exog_extra` and ``hypothesis="joint"``, the number of
        constraints is the rank of `exog_extra` after projecting out `exog`
        instead of its number of columns, and the statistic is computed from
        a basis of the independent part, so both change if columns of
        `exog_extra` are redundant. A ValueError is raised if all columns
        are redundant, if `exog_extra` has nan or infinite values or if it
        does not have as many rows as `exog`.

        With ``hypothesis="joint"``, `statistic` and `pvalue` are floats.
        Before, they were arrays of shape (1,), except with `cov_type` "HC0".

    References
    ----------
    .. [1] Wooldridge, J. M. (1991). On the application of robust,
       regression-based diagnostics to models of conditional means and
       conditional variances. Journal of Econometrics, 47(1), 5-46.
    """
    hypothesis = string_like(
        hypothesis, "hypothesis", options=("joint", "separate"), lower=False
    )
    demean = bool_like(demean, "demean", optional=True, strict=True)
    if return_object is not None:
        warnings.warn(
            "return_object has no effect and will be removed after "
            "statsmodels 0.18 is released. score_test always returns a "
            "ScoreTestResult. Stop passing return_object to silence this "
            "warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    if cov_kwds is not None:
        warnings.warn(
            "cov_kwds has no effect and will be removed after statsmodels "
            "0.18 is released. The cov_types of score_test, nonrobust and "
            "HC0, have no options. Stop passing cov_kwds to silence this "
            "warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    # TODO: we are computing unnecessary things for cov_type nonrobust
    if hasattr(self, "_results"):
        # use numpy if we have wrapper, not relevant if method
        self = self._results
    model = self.model
    nobs = model.endog.shape[0]  # model.nobs
    # discrete Poisson does not have nobs
    if params_constrained is None:
        params_constrained = self.params
    cov_type = cov_type if cov_type is not None else self.cov_type

    if observed is False:
        hess_kwd = {"observed": False}
    else:
        hess_kwd = {}

    if exog_extra is None:

        if hasattr(self, "constraints"):
            if isinstance(self.constraints, tuple):
                r_matrix = self.constraints[0]
            else:
                r_matrix = self.constraints.coefs
            k_constraints = r_matrix.shape[0]

        elif k_constraints is None:
            raise ValueError(
                "if exog_extra is None, then k_constraints needs to be given"
            )

        # we need to use results scale as additional parameter
        if scale is not None:
            # we need to use results scale as additional parameter, gh #7840
            score_kwd = {"scale": scale}
            hess_kwd["scale"] = scale
        else:
            score_kwd = {}

        # duplicate computation of score, might not be needed
        score = model.score(params_constrained, **score_kwd)
        score_obs = model.score_obs(params_constrained, **score_kwd)
        hessian = model.hessian(params_constrained, **hess_kwd)

    else:
        if hasattr(self, "constraints"):
            raise NotImplementedError(
                "if exog_extra is not None, then self "
                "should not be a constrained fit result"
            )

        if isinstance(exog_extra, tuple):
            sh = _scorehess_extra(
                self, params_constrained, *exog_extra, hess_kwds=hess_kwd
            )
            score_obs, hessian, k_constraints, r_matrix = sh
            score = score_obs.sum(0)
        else:
            if hypothesis == "joint":
                # k_constraints is the rank of exog_extra given exog, and
                # redundant columns are replaced by a basis, GH#5364
                exog_extra, k_extra = _full_rank_exog_extra(model.exog, exog_extra)
            else:
                exog_extra = array_like(
                    exog_extra, "exog_extra", dtype=np.floating, mindim=2
                )
                k_extra = exog_extra.shape[1]
            ex = np.column_stack((model.exog, exog_extra))

            score_factor = model.score_factor(params_constrained)
            hessian_factor = model.hessian_factor(params_constrained, **hess_kwd)
            # see #4714
            from statsmodels.genmod.generalized_linear_model import GLM

            if isinstance(model, GLM):
                hessian_factor *= -1

            if isinstance(score_factor, tuple):
                # models with a second parameter component, such as
                # NegativeBinomialP and GeneralizedPoisson, have score and
                # Hessian factors for both components; exog_extra is added
                # to the mean component
                sh = _scorehess_extra(
                    self, params_constrained, exog_extra, None, hess_kwds=hess_kwd
                )
                score_obs, hessian, k_constraints, r_matrix = sh
            elif hessian_factor.ndim == 3:
                # Multinomial-type model: score_factor is (n, J-1),
                # hessian_factor is (n, J-1, J-1).
                # Each extra exog column adds J-1 parameters.
                n_eq = score_factor.shape[1]  # J-1
                k_constraints = k_extra * n_eq
                # The extended parameter vector of length (K + k_extra) * n_eq
                # has the K + k_extra parameters of each equation in turn.
                # r_matrix selects the last k_extra parameters of each
                # equation, those of the extra columns.
                K_ext = ex.shape[1]
                idx_extra = (
                    K_ext * np.arange(n_eq)[:, None]
                    + np.arange(K_ext - k_extra, K_ext)
                ).ravel()
                r_matrix = np.eye(n_eq * K_ext)[idx_extra]
                # score_obs: Kronecker product per observation
                # (n, J-1, K_ext) -> (n, (J-1)*K_ext)
                score_obs = (score_factor[:, :, None]
                             * ex[:, None, :]).reshape(nobs, -1)
                # Hessian: block matrix ((J-1)*K_ext, (J-1)*K_ext)
                # H[(j*K_ext):((j+1)*K_ext), (l*K_ext):((l+1)*K_ext)]
                #   = ex.T @ diag(hf[:, j, l]) @ ex
                hessian =np.empty((n_eq * K_ext, n_eq * K_ext))
                for j in range(n_eq):
                    for ll in range(n_eq):
                        hessian[j*K_ext:(j+1)*K_ext,
                                ll*K_ext:(ll+1)*K_ext] = (
                            (ex.T * hessian_factor[:, j, ll]) @ ex
                        )
            else:
                # models with a single linear predictor
                k_constraints = k_extra
                # TODO use diag instead of full np.eye
                r_matrix = np.eye(len(self.params) + k_constraints
                                  )[-k_constraints:]
                score_obs = (score_factor[:, None] * ex)
                hessian =np.dot(ex.T * hessian_factor, ex)

            score = score_obs.sum(0)

    if cov_type == "nonrobust":
        cov_score_test = -hessian
    elif cov_type.upper() == "HC0":
        if demean is None:
            warnings.warn(
                'score_test with cov_type="HC0" uses the covariance of the '
                "scores centered at their mean (demean=True). After "
                "statsmodels 0.18 is released, the default changes to the "
                "uncentered outer product of the scores (demean=False), the "
                "regression-based robust score statistic. Pass demean=False "
                "to use it now, or demean=True to keep the current statistic, "
                "to silence this warning.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            demean = True
        hinv = -np.linalg.inv(hessian)
        if getattr(model, "_has_freq_weights", False):
            # a row of score_obs is the sum over its freq_weights copies, the
            # covariance is that of the scores of the copies
            freq = model.freq_weights
            nobs = freq.sum()
            sobs = np.divide(
                score_obs,
                freq[:, None],
                out=np.zeros_like(score_obs),
                where=freq[:, None] > 0,
            )
            if demean:
                sobs -= freq @ sobs / nobs
            cov_score = (freq[:, None] * sobs).T @ sobs
            if demean:
                cov_score *= nobs / (nobs - 1)
        elif demean:
            cov_score = nobs * np.cov(score_obs.T)
        else:
            cov_score = score_obs.T @ score_obs
        # temporary to try out
        lm = _lm_robust(score, r_matrix, hinv, cov_score)
        return lm
        # alternative is to use only the center, but it is singular
        # https://github.com/statsmodels/statsmodels/pull/2096#issuecomment-393646205
        # cov_score_test_inv = cov_lm_robust(score, r_matrix, hinv,
        #                                   cov_score, cov_params=None)
    else:
        msg = 'Only cov_type "nonrobust" and "HC0" are available.'
        raise NotImplementedError(msg)

    if hypothesis == "joint":
        chi2stat = float(score.dot(np.linalg.solve(cov_score_test, score)))
        pval = float(stats.chi2.sf(chi2stat, k_constraints))
        # return a stats results instance instead?  Contrast?
        return ScoreTestResult(
            statistic=chi2stat,
            pvalue=pval,
            k_constraint=k_constraints,
            distribution="chi2",
        )
    else:  # hypothesis == "separate"
        bse = np.sqrt(np.diag(cov_score_test))
        if r_matrix is None:
            warnings.warn(
                "hypothesis='separate' without exog_extra and without the "
                "results of fit_constrained does not account for the "
                "estimation of the parameters that the constraints do not "
                "restrict, so that the z-statistics are too small. This will "
                "raise an exception after statsmodels 0.18 is released. Use "
                "the results of fit_constrained instead.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        else:
            # covariance of the score at the constrained estimates,
            # A - A N (N' A N)^{-1} N' A, where the columns of N are a basis
            # of the directions that the constraints do not restrict
            r_matrix = np.asarray(r_matrix)
            null_basis = linalg.null_space(r_matrix)
            a_n = cov_score_test @ null_basis
            cov_score = cov_score_test - a_n @ np.linalg.solve(
                null_basis.T @ a_n, a_n.T
            )
            restricted = np.any(r_matrix != 0, axis=0)
            var = np.diag(cov_score)[restricted]
            # the score has no variance, for example, for a column of
            # exog_extra in the span of exog
            no_var = var <= 1e-14 * bse[restricted] ** 2
            bse[restricted] = np.where(no_var, np.nan, np.sqrt(np.abs(var)))
        stat = score / bse
        pval = stats.norm.sf(np.abs(stat)) * 2
        return ScoreTestResult(
            statistic=stat,
            pvalue=pval,
            distribution="norm",
        )


def _scorehess_extra(
    self, params=None, exog_extra=None, exog2_extra=None, hess_kwds=None
):
    """Experimental helper function for variable addition score test.

    This uses score and hessian factor at the params which should be the
    params of the restricted model.

    """
    if hess_kwds is None:
        hess_kwds = {}
    # this corresponds to a model methods, so we need only the model
    model = self.model
    # as long as we have results instance, we can take params from it
    if params is None:
        params = self.params

    # get original exog from model, currently only if exactly 2
    exog_o1, exog_o2 = model._get_exogs()

    if exog_o2 is None:
        # if extra params is scalar, as in NB, GPP
        exog_o2 = np.ones((exog_o1.shape[0], 1))

    k_mean = exog_o1.shape[1]
    k_prec = exog_o2.shape[1]
    if exog_extra is not None:
        exog_extra = array_like(exog_extra, "exog_extra", dtype=np.floating)
        exog = np.column_stack((exog_o1, exog_extra))
    else:
        exog = exog_o1

    if exog2_extra is not None:
        exog2_extra = array_like(exog2_extra, "exog2_extra", dtype=np.floating)
        exog2 = np.column_stack((exog_o2, exog2_extra))
    else:
        exog2 = exog_o2

    k_mean_new = exog.shape[1]
    k_prec_new = exog2.shape[1]
    k_cm = k_mean_new - k_mean
    k_cp = k_prec_new - k_prec
    k_constraints = k_cm + k_cp

    index_mean = np.arange(k_mean, k_mean_new)
    index_prec = np.arange(k_mean_new + k_prec, k_mean_new + k_prec_new)

    r_matrix = np.zeros((k_constraints, len(params) + k_constraints))
    # print(exog.shape, exog2.shape)
    # print(r_matrix.shape, k_cm, k_cp, k_mean_new, k_prec_new)
    # print(index_mean, index_prec)
    r_matrix[:k_cm, index_mean] = np.eye(k_cm)
    r_matrix[k_cm : k_cm + k_cp, index_prec] = np.eye(k_cp)

    if hasattr(model, "score_hessian_factor"):
        sf, hf = model.score_hessian_factor(params, return_hessian=True, **hess_kwds)
    else:
        sf = model.score_factor(params)
        hf = model.hessian_factor(params, **hess_kwds)

    sf1, sf2 = sf
    hf11, hf12, hf22 = hf

    # elementwise product for each row (observation)
    d1 = sf1[:, None] * exog
    d2 = sf2[:, None] * exog2
    score_obs = np.column_stack((d1, d2))

    # elementwise product for each row (observation)
    d11 = (exog.T * hf11).dot(exog)
    d12 = (exog.T * hf12).dot(exog2)
    d22 = (exog2.T * hf22).dot(exog2)
    hessian = np.block([[d11, d12], [d12.T, d22]])
    return score_obs, hessian, k_constraints, r_matrix


def im_ratio(results):
    res = getattr(results, "_results", results)  # shortcut
    hess = res.model.hessian(res.params)
    if res.cov_type == "nonrobust":
        score_obs = res.model.score_obs(res.params)
        cov_score = score_obs.T @ score_obs
        hessneg_inv = np.linalg.inv(-hess)
        im_ratio = hessneg_inv @ cov_score
    else:
        im_ratio = res.cov_params() @ (-hess)
    return im_ratio


def _get_im_ratio(results):
    # the attribute of the results raises if im_ratio is not available
    if hasattr(results, "im_ratio"):
        return results.im_ratio
    return im_ratio(results)


@_returns_python_scalars
def tic(results):
    """Takeuchi information criterion for misspecified models"""
    imr = _get_im_ratio(results)
    tic = -2 * results.llf + 2 * np.trace(imr)
    return tic


@_returns_python_scalars
def gbic(results, gbicp=False):
    """generalized BIC for misspecified models

    References
    ----------
    Lv, Jinchi, and Jun S. Liu. 2014. "Model Selection Principles in
    Misspecified Models." Journal of the Royal Statistical Society.
    Series B (Statistical Methodology) 76 (1): 141-67.

    """
    self = getattr(results, "_results", results)
    k_params = self.df_model + 1
    nobs = k_params + self.df_resid
    imr = _get_im_ratio(results)
    imr_logdet = np.linalg.slogdet(imr)[1]
    gbic_val = -2 * self.llf + k_params * np.log(nobs) - imr_logdet  # LL equ. (20)
    gbicp_val = gbic_val + np.trace(imr)  # LL equ. (23)
    return gbic_val, gbicp_val
