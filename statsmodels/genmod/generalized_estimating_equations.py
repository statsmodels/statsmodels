"""
Procedures for fitting marginal regression models to dependent data
using Generalized Estimating Equations.

References
----------
KY Liang and S Zeger. "Longitudinal data analysis using
generalized linear models". Biometrika (1986) 73 (1): 13-22.

S Zeger and KY Liang. "Longitudinal Data Analysis for Discrete and
Continuous Outcomes". Biometrics Vol. 42, No. 1 (Mar., 1986),
pp. 121-130

A Rotnitzky and NP Jewell (1990). "Hypothesis testing of regression
parameters in semiparametric generalized linear models for cluster
correlated data", Biometrika, 77, 485-497.

Xu Guo and Wei Pan (2002). "Small sample performance of the score
test in GEE".
http://www.sph.umn.edu/faculty1/wp-content/uploads/2012/11/rr2002-013.pdf

LA Mancl LA, TA DeRouen (2001). A covariance estimator for GEE with
improved small-sample properties.  Biometrics. 2001 Mar;57(1):126-34.

G Kauermann and RJ Carroll (2001). A note on the efficiency of sandwich
covariance matrix estimation. Journal of the American Statistical
Association, 96(456), 1387-1396.

P Li and DT Redden (2015). Small sample performance of bias-corrected
sandwich estimators for cluster-randomized trials with binary outcomes.
Statistics in Medicine, 34(2), 281-296.
"""

from statsmodels.compat.numpy import np_matrix_rank
from statsmodels.compat.python import lzip

from collections import defaultdict
from types import SimpleNamespace
import warnings

import numpy as np
import pandas as pd
from scipy import linalg, special, stats

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.base.data import handle_data
import statsmodels.base.model as base
import statsmodels.base.wrapper as wrap
from statsmodels.discrete.discrete_margins import (
    _check_at_is_all,
    _check_discrete_args,
    _check_margeff_args,
    _effects_at,
    _get_const_index,
    _get_count_effects,
    _get_count_index,
    _get_dummy_effects,
    _get_dummy_index,
    _get_margeff_exog,
    _transform_names,
    margeff_cov_with_se,
)
from statsmodels.formula._manager import FormulaManager, _match_constraint_labels
from statsmodels.formula.formulatools import advance_eval_env, get_matrices_eval_env
from statsmodels.genmod import cov_struct as cov_structs, families
from statsmodels.genmod.families import varfuncs
from statsmodels.genmod.families.links import Identity, Link, Log
from statsmodels.genmod.generalized_linear_model import (
    GLM,
    GLMResults,
    GLMResultsWrapper,
)
from statsmodels.graphics._regressionplots_doc import (
    _plot_added_variable_doc,
    _plot_ceres_residuals_doc,
    _plot_partial_residuals_doc,
)

# used for wrapper:
import statsmodels.regression.linear_model as lm
from statsmodels.tools._decorators import cache_readonly, cached_data
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    is_float_like,
    string_like,
)
from statsmodels.tools._validation.validation import _check_complex
from statsmodels.tools.docstring_helpers import Appender
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    DomainWarning,
    IterationLimitWarning,
    ModelWarning,
    SingularMatrixWarning,
    SpecificationWarning,
    ValueWarning,
    _stacklevel_outside_statsmodels,
)

_COV_TYPES = (
    "robust",
    "naive",
    "bias_reduced",
    "kauermann_carroll",
    "fay_graubard",
    "morel_bokossa_neerchal",
)


class ParameterConstraint:
    """
    A class for managing linear equality constraints for a parameter
    vector.
    """

    def __init__(self, lhs, rhs, exog):
        """
        Parameters
        ----------
        lhs : ndarray
           A q x p matrix which is the left hand side of the
           constraint lhs * param = rhs.  The number of constraints is
           q >= 1 and p is the dimension of the parameter vector.
        rhs : ndarray
          A 1-dimensional vector of length q which is the right hand
          side of the constraint equation.
        exog : ndarray
          The n x p exogenous data for the full model.
        """

        # In case a row or column vector is passed (patsy linear
        # constraints passes a column vector).
        rhs = np.atleast_1d(rhs.squeeze())

        if rhs.ndim > 1:
            raise ValueError(
                "The right hand side of the constraint must be a vector."
            )

        if len(rhs) != lhs.shape[0]:
            raise ValueError(
                "The number of rows of the left hand "
                "side constraint matrix L must equal "
                "the length of the right hand side "
                "constraint vector R."
            )

        self.lhs = lhs
        self.rhs = rhs

        # The columns of lhs0 are an orthogonal basis for the
        # orthogonal complement to row(lhs), the columns of lhs1 are
        # an orthogonal basis for row(lhs).  The columns of lhsf =
        # [lhs0, lhs1] are mutually orthogonal.
        lhs_u, lhs_s, lhs_vt = np.linalg.svd(lhs.T, full_matrices=1)
        self.lhs0 = lhs_u[:, len(lhs_s) :]
        self.lhs1 = lhs_u[:, 0 : len(lhs_s)]
        self.lhsf = np.hstack((self.lhs0, self.lhs1))

        # param0 is one solution to the underdetermined system
        # L * param = R.
        self.param0 = np.dot(self.lhs1, np.dot(lhs_vt, self.rhs) / lhs_s)

        self._offset_increment = np.dot(exog, self.param0)

        self.orig_exog = exog
        self.exog_fulltrans = np.dot(exog, self.lhsf)

    def offset_increment(self):
        """
        Returns a vector that should be added to the offset vector to
        accommodate the constraint.
        """

        return self._offset_increment

    def reduced_exog(self):
        """
        Returns a linearly transformed exog matrix whose columns span
        the constrained model space.
        """
        return self.exog_fulltrans[:, 0 : self.lhs0.shape[1]]

    def restore_exog(self):
        """
        Returns the full exog matrix before it was reduced to
        satisfy the constraint.
        """
        return self.orig_exog

    def unpack_param(self, params):
        """
        Converts the parameter vector `params` from reduced to full
        coordinates.
        """

        return self.param0 + np.dot(self.lhs0, params)

    def unpack_cov(self, bcov):
        """
        Converts the covariance matrix `bcov` from reduced to full
        coordinates.
        """

        return np.dot(self.lhs0, np.dot(bcov, self.lhs0.T))


_gee_init_doc = """
    Marginal regression model fit using Generalized Estimating Equations.

    GEE can be used to fit Generalized Linear Models (GLMs) when the
    data have a grouped structure, and the observations are possibly
    correlated within groups but not between groups.

    Parameters
    ----------
    endog : array_like
        1d array of endogenous values (i.e., responses, outcomes,
        dependent variables, or 'Y' values).

        .. versionchanged:: 0.16.0
           A binomial endog with two columns (successes, failures) raises
           a ``ValueError``. Before, the proportions of successes were fit
           and the numbers of trials ignored.
    exog : array_like
        2d array of exogenous values (i.e., covariates, predictors,
        independent variables, regressors, or 'X' values). A `nobs x
        k` array where `nobs` is the number of observations and `k` is
        the number of regressors. An intercept is not included by
        default and should be added by the user. See
        `statsmodels.tools.add_constant`.
    groups : array_like
        A 1d array of length `nobs` containing the group labels.
    time : array_like, optional
        A 1d or 2d array of time (or other index) values, with one row
        per observation, used by some dependence structures to define
        similarity relationships among observations within a cluster.
        If not given, ``GEE`` uses the position of each observation among
        the rows of its group (0, 1, 2, ...), and ``OrdinalGEE`` and
        ``NominalGEE`` use zeros.

        .. versionchanged:: 0.16.0
           The default time of ``GEE`` is the position within the group
           also when the rows are not sorted by group. Before, it was not
           in the order of the rows then, so ``Stationary`` with
           ``grid=False`` and ``GEEResults.plot_isotropic_dependence``
           used wrong times.

        .. versionchanged:: 0.16.0
           Complex ``time`` with a nonzero imaginary part is deprecated and gives a
           ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
           released.
    family : family class instance, optional
%(family_doc)s
    cov_struct : CovStruct class instance, optional
        The default is Independence.  To specify an exchangeable
        structure use cov_struct = Exchangeable().  See
        statsmodels.genmod.cov_struct.CovStruct for more
        information.
    offset : array_like, optional
        An offset to be included in the fit.  If provided, must be
        an array whose length is the number of rows in exog.

        .. versionchanged:: 0.16.0
           ``OrdinalGEE`` and ``NominalGEE`` use an offset with one
           column, such as ``df[["off"]]``, as a 1d array. It raised a
           ``ValueError``.
    dep_data : array_like, optional
        Additional data passed to the dependence structure.

        .. deprecated:: 0.16.0

           A Series or DataFrame is paired
           with endog by position, with a
           ``LabelMatchingWarning`` where matching by label would change the
           result. After statsmodels 0.18 is released, it is matched by label,
           as it is now with the option ``future.match_labels``.
    constraint : tuple of ndarray, optional
        If provided, the constraint is a tuple (L, R) such that the
        model parameters are estimated under the constraint L *
        param = R, where L is a q x p matrix and R is a
        q-dimensional vector.  If constraint is provided, a score
        test is performed to compare the constrained model to the
        unconstrained model. The columns of a DataFrame L are matched to
        the names of exog, and the index of a pandas R to the index of a
        DataFrame L, see :ref:`labelled_inputs`.

        .. versionchanged:: 0.16.0
           With an offset, the fitted values and residuals no longer count
           the part of the linear predictor fixed by the constraint twice,
           and the offset that is passed in is no longer modified.
    update_dep : bool, optional
        If true, the dependence parameters are optimized, otherwise
        they are held fixed at their starting values.
    weights : array_like, optional
        An array of case weights to use in the analysis.
    %(extra_params)s

    See Also
    --------
    statsmodels.genmod.families.family
    :ref:`families`
    :ref:`links`

    Notes
    -----
    Only the following combinations make sense for family and link ::

                   + ident log logit probit cloglog pow opow nbinom loglog logc
      Gaussian     |   x    x                        x
      inv Gaussian |   x    x                        x
      binomial     |   x    x    x     x       x     x    x           x      x
      Poisson      |   x    x                        x
      neg binomial |   x    x                        x          x
      gamma        |   x    x                        x

    Not all of these link functions are currently available.

    Endog and exog are references so that if the data they refer
    to are already arrays and these arrays are changed, endog and
    exog will change.

    The "robust" covariance type is the standard "sandwich estimator"
    (e.g., Liang and Zeger (1986)).  It is the default here and in most
    other packages.  The "naive" estimator gives smaller standard
    errors, but is only correct if the working correlation structure
    is correctly specified.  The "bias reduced" estimator of Mancl and
    DeRouen (Biometrics, 2001) reduces the downward bias of the robust
    estimator.

    The robust covariance provided here follows Liang and Zeger (1986)
    and has no small-sample correction.  To obtain the robust
    standard errors reported in Stata, multiply by sqrt(N / (N - g)),
    where N is the total sample size, and g is the average group size.
    %(notes)s
    Examples
    --------
    %(example)s
"""

_gee_nointercept = """
    The ordinal GEE model should not have an intercept (either implicit
    or explicit), since it has an intercept for each threshold.  Use
    "0 + " in a formula to suppress the intercept.
"""

_gee_nominal_intercept = """
    The covariates of the nominal GEE model should include a constant.
    Each value of the response except the largest has its own coefficient
    for every covariate, so the constant gives each value its own
    intercept, the log-odds of the value against the largest value when
    the other covariates are zero.  Without a constant, these log-odds
    are fixed at zero, so that all values of the response are equally
    likely when the covariates are zero.  A formula includes the
    constant unless it is removed with "0 + ".
"""

_gee_family_doc = """\
        The default is Gaussian.  To specify the binomial
        distribution use `family=sm.families.Binomial()`. Each family
        can take a link instance as an argument.  See
        statsmodels.genmod.families.family for more information."""

_gee_exposure_doc = """\
exposure : array_like, optional
        Exposure values, only used with the log link. The logarithm of
        `exposure` is added to the offset.
    """

_gee_ordinal_family_doc = """\
        The only family supported is `Binomial`.  The default `Logit`
        link may be replaced with `probit` if desired."""

_gee_nominal_family_doc = """\
        The default value `None` uses a multinomial logit family
        specifically designed for use with GEE.  Setting this
        argument to a non-default value is not currently supported."""

_gee_fit_doc = """
    Fits a marginal regression model using generalized estimating
    equations (GEE).

    Parameters
    ----------
    maxiter : int, optional
        The maximum number of iterations
    ctol : float, optional
        The convergence criterion for stopping the Gauss-Seidel
        iterations
    start_params : array_like, optional
        A vector of starting values for the regression
        coefficients.  If None, a default is chosen.  With a
        constraint, the values are projected onto the constraint.
        The index of a Series is matched to the parameter names, see
        :ref:`labelled_inputs`.

        .. versionchanged:: 0.16.0
           With a constraint, the starting values of all regression
           coefficients are accepted, for example the estimates of
           another fit. They raised a ``ValueError``.
    params_niter : int, optional
        The number of Gauss-Seidel updates of the mean structure
        parameters that take place prior to each update of the
        dependence structure.
    first_dep_update : int, optional
        No dependence structure updates occur before this
        iteration number.
    cov_type : str, optional
        One of "robust", "naive", "bias_reduced", "kauermann_carroll",
        "fay_graubard" or "morel_bokossa_neerchal". The last four are
        small-sample corrections of the robust covariance by Mancl and
        DeRouen, Kauermann and Carroll, Fay and Graubard, and Morel,
        Bokossa and Neerchal. See Notes.

        .. versionchanged:: 0.16.0
           Added "kauermann_carroll", "fay_graubard" and
           "morel_bokossa_neerchal".

    ddof_scale : int, optional
        The scale parameter is estimated as the sum of squared
        Pearson residuals divided by `N - ddof_scale`, where N
        is the total sample size.  If `ddof_scale` is None, the
        rank of the design matrix is used, so that `N - ddof_scale`
        is `df_resid`.
    scaling_factor : float, optional
        The estimated covariance of the parameter estimates is
        scaled by this value.  Default is 1, Stata uses N / (N - g),
        where N is the total sample size and g is the average group
        size.
    scale : str or float, optional
        `scale` can be None, 'X2', or a float
        If a float, its value is used as the scale parameter.
        The default value is None, which uses `X2` (Pearson's
        chi-square) for Gamma, Gaussian, and Inverse Gaussian.
        The default is 1 for the Binomial and Poisson families.
    use_t : bool, optional
        If True, use the t distribution for inference, with the number
        of groups minus the number of parameters as degrees of freedom.
        The default is False, which uses the normal distribution.
        The number of parameters is subtracted, not 1 as for ``OLS`` with
        ``cov_type="cluster"`` or Stata's ``vce(cluster)``, so the t
        distribution has fewer degrees of freedom, and heavier tails, the
        more parameters the model has. Li and Redden (2015) found that,
        with a t distribution, the Kauermann-Carroll covariance keeps the
        size of the test close to its nominal level when there are few
        groups. A ``ValueError`` is raised if the number of groups is not
        larger than the number of parameters.

        .. versionadded:: 0.16.0

    Returns
    -------
    results : GEEResultsWrapper
        An instance of the GEEResults class or subclass.

    Raises
    ------
    ValueError
        If `cov_type` is "bias_reduced" or "kauermann_carroll" and a group
        has leverage 1, for example a single observation with its own dummy
        variable, or if the covariance of the parameter estimates is not
        finite, so that the leverages cannot be computed.

        .. versionchanged:: 0.16.0
           The ``ValueError`` replaces a ``LinAlgError`` and, for some
           families, a meaningless covariance.

    Notes
    -----
    If convergence difficulties occur, increase the values of
    `first_dep_update` and/or `params_niter`.  Setting
    `first_dep_update` to a greater value (e.g., ~10-20) causes the
    algorithm to move close to the GLM solution before attempting
    to identify the dependence structure.

    For the Gaussian family, there is no benefit to setting
    `params_niter` to a value greater than 1, since the mean
    structure parameters converge in one step.

    The small-sample covariances adjust the residuals of each group
    with its leverage matrix ``H``. ``cov_type="bias_reduced"`` (Mancl
    and DeRouen, 2001) uses ``(I - H)^{-1}`` and
    ``cov_type="kauermann_carroll"`` (Kauermann and Carroll, 2001) uses
    ``(I - H)^{-1/2}``. ``I - H`` is not symmetric unless the family is
    Gaussian and the working correlation is independence, and the
    principal square root is used. Its eigenvalues are positive, so the
    root is real, unless a group has leverage 1, for example a single
    observation with its own dummy variable. Both corrections are then
    not defined and a ``ValueError`` is raised. A leverage larger than
    ``1 - 1e-8`` counts as 1. Each group needs an
    ``O(m^3)`` matrix root, where ``m`` is the group size, which can be
    slow for large groups.

    ``cov_type="fay_graubard"`` (Fay and Graubard, 2001) multiplies the
    score of group ``i`` elementwise by
    ``(1 - min(b, diag(Omega_i Omega^{-1})))^{-1/2}``, where ``Omega_i``
    is the contribution of the group to the information ``Omega`` and
    ``b = 0.75``. ``cov_type="morel_bokossa_neerchal"`` (Morel, Bokossa
    and Neerchal, 2003) is ``c * cov_robust + delta * xi * cov_naive``
    with ``c = (N - 1) / (N - p) * K / (K - 1)``, ``delta = p / (K - p)``
    if ``K > (d + 1) p`` and ``1 / d`` otherwise, and
    ``xi = max(r, trace(cov_naive^{-1} cov_robust) / p)``, where ``N`` is
    the number of observations, ``K`` the number of groups and ``p`` the
    number of parameters. Here ``cov_robust`` is the uncorrected robust
    covariance and ``c`` multiplies only the robust term, not the trace
    in ``xi``. ``N`` is the number of rows of the data, also if weights
    are used, and for `OrdinalGEE` and `NominalGEE` the number of rows
    after the expansion to binary indicators. The formulas are those of
    the two papers, with the constants ``b = 0.75``, ``d = 2`` and
    ``r = 1``, which cannot be changed.

    ``cov_type="fay_graubard"`` and ``"morel_bokossa_neerchal"`` have
    been compared with other implementations of the two covariances for
    `GEE` with the Gaussian, Poisson and binomial families and the
    independence and exchangeable working correlations. `OrdinalGEE` and
    `NominalGEE` accept both values and return covariances, which have
    not been compared with another implementation.

    References
    ----------
    LA Mancl and TA DeRouen (2001). A covariance estimator for GEE with
    improved small-sample properties. Biometrics, 57(1), 126-134.

    G Kauermann and RJ Carroll (2001). A note on the efficiency of
    sandwich covariance matrix estimation. Journal of the American
    Statistical Association, 96(456), 1387-1396.

    P Li and DT Redden (2015). Small sample performance of bias-corrected
    sandwich estimators for cluster-randomized trials with binary
    outcomes. Statistics in Medicine, 34(2), 281-296.

    MP Fay and BI Graubard (2001). Small-sample adjustments for Wald-type
    tests using sandwich estimators. Biometrics, 57(4), 1198-1206.

    JG Morel, MC Bokossa and NK Neerchal (2003). Small sample correction
    for the variance of GEE estimators. Biometrical Journal, 45(4),
    395-409. doi:10.1002/bimj.200390021
"""

_gee_results_doc = """
    Attributes
    ----------

    cov_params_default : ndarray
        default covariance of the parameter estimates. Is chosen among one
        of the following six based on `cov_type`
    cov_robust : ndarray
        covariance of the parameter estimates that is robust
    cov_naive : ndarray
        covariance of the parameter estimates that is not robust to
        correlation or variance misspecification
    cov_robust_bc : ndarray or None
        covariance of the parameter estimates that is robust and bias
        reduced. None unless `cov_type` is "bias_reduced".
    cov_robust_kc : ndarray or None
        Kauermann-Carroll robust covariance of the parameter estimates.
        None unless `cov_type` is "kauermann_carroll".
    cov_robust_fg : ndarray or None
        Fay-Graubard robust covariance of the parameter estimates. None
        unless `cov_type` is "fay_graubard".
    cov_robust_mbn : ndarray or None
        Morel-Bokossa-Neerchal robust covariance of the parameter
        estimates. None unless `cov_type` is "morel_bokossa_neerchal".
    converged : bool
        indicator for convergence of the optimization.
        True if the norm of the score is smaller than a threshold
    cov_type : str
        string indicating whether a "robust", "naive", "bias_reduced",
        "kauermann_carroll", "fay_graubard" or "morel_bokossa_neerchal"
        covariance is used as default
    fit_history : dict
        Contains information about the iterations.
    fittedvalues : ndarray
        The fitted mean of `endog`, the inverse of the link function at
        the linear predictor, dot(exog, params) plus the offset and the
        log of the exposure.  For OrdinalGEE and NominalGEE, `endog` and
        `exog` are those of the model, with one row per observation and
        value of the response except the largest, and the fitted values
        are the probabilities of the binary indicators in `endog`.
    model : class instance
        Pointer to GEE model instance that called `fit`.
    normalized_cov_params : ndarray
        See GEE docstring
    params : ndarray
        The coefficients of the fitted model.  Note that
        interpretation of the coefficients often depends on the
        distribution family and the data.
    scale : float
        The estimate of the scale / dispersion for the model fit.
        See GEE.fit for more information.
    score_norm : float
        norm of the score at the end of the iterative estimation.
    bse : ndarray
        The standard errors of the fitted GEE parameters.

    Notes
    -----
    .. versionchanged:: 0.16.0

       With pandas data, the residuals, ``mu``, ``null``, the covariances of
       the parameter estimates and the result of ``standard_errors`` are
       pandas objects, as ``resid`` and ``bse``. They were arrays.
"""

_gee_example = """
    Logistic regression with autoregressive working dependence, using
    simulated data for 50 subjects with four visits each:

    >>> import numpy as np
    >>> import pandas as pd
    >>> import statsmodels.api as sm
    >>> rng = np.random.default_rng(12345)
    >>> data = pd.DataFrame({"subject": np.repeat(np.arange(50), 4)})
    >>> data["age"] = np.repeat(rng.integers(20, 60, 50), 4)
    >>> data["trt"] = np.repeat(rng.integers(0, 2, 50), 4)
    >>> data["base"] = np.repeat(rng.poisson(8, 50), 4)
    >>> effect = np.repeat(rng.normal(0, 0.5, 50), 4)
    >>> data["y"] = rng.poisson(np.exp(0.1 * data["base"] + effect))
    >>> endog = (data["y"] > 2).astype(int)
    >>> exog = sm.add_constant(data[["age", "trt", "base"]])
    >>> group = data["subject"]
    >>> family = sm.families.Binomial()
    >>> va = sm.cov_struct.Autoregressive(grid=True)
    >>> model = sm.GEE(endog, exog, group, family=family, cov_struct=va)
    >>> result = model.fit()
    >>> print(result.summary().tables[1])
    ==============================================================================
                     coef    std err          z      P>|z|      [0.025      0.975]
    ------------------------------------------------------------------------------
    const         -5.0575      1.368     -3.698      0.000      -7.738      -2.377
    age            0.0476      0.019      2.514      0.012       0.010       0.085
    trt            0.3646      0.418      0.872      0.383      -0.455       1.184
    base           0.3494      0.098      3.569      0.000       0.158       0.541
    ==============================================================================

    Use formulas to fit a Poisson GLM with independent working
    dependence:

    >>> import statsmodels.api as sm
    >>> fam = sm.families.Poisson()
    >>> ind = sm.cov_struct.Independence()
    >>> model = sm.GEE.from_formula("y ~ age + trt + base", "subject",
    ...                             data, cov_struct=ind, family=fam)
    >>> result = model.fit()
    >>> print(result.summary().tables[1])
    ==============================================================================
                     coef    std err          z      P>|z|      [0.025      0.975]
    ------------------------------------------------------------------------------
    Intercept     -0.6386      0.479     -1.333      0.182      -1.577       0.300
    age            0.0183      0.009      2.084      0.037       0.001       0.035
    trt            0.1927      0.149      1.291      0.197      -0.100       0.485
    base           0.0952      0.026      3.595      0.000       0.043       0.147
    ==============================================================================

    Equivalent, using the formula API:

    >>> import statsmodels.api as sm
    >>> import statsmodels.formula.api as smf
    >>> fam = sm.families.Poisson()
    >>> ind = sm.cov_struct.Independence()
    >>> model = smf.gee("y ~ age + trt + base", "subject",
    ...                 data, cov_struct=ind, family=fam)
    >>> result = model.fit()
    >>> result.params.round(3)
    Intercept   -0.639
    age          0.018
    trt          0.193
    base         0.095
    dtype: float64
"""

_gee_ordinal_example = """
    Fit an ordinal regression model using GEE, with "global
    odds ratio" dependence, using simulated data for 100 clusters of
    three observations:

    >>> import numpy as np
    >>> import pandas as pd
    >>> import statsmodels.api as sm
    >>> rng = np.random.default_rng(12345)
    >>> groups = np.repeat(np.arange(100), 3)
    >>> data = pd.DataFrame(rng.normal(size=(300, 2)), columns=["x1", "x2"])
    >>> latent = data["x1"] - data["x2"] + rng.logistic(size=300)
    >>> latent += np.repeat(rng.normal(size=100), 3)
    >>> data["y"] = np.digitize(latent, [-1, 1])
    >>> endog = data["y"]
    >>> exog = data[["x1", "x2"]]
    >>> gor = sm.cov_struct.GlobalOddsRatio("ordinal")
    >>> model = sm.OrdinalGEE(endog, exog, groups, cov_struct=gor)
    >>> result = model.fit()
    >>> print(result.summary().tables[1])
    ==============================================================================
                     coef    std err          z      P>|z|      [0.025      0.975]
    ------------------------------------------------------------------------------
    I(y>0.0)       0.8102      0.152      5.338      0.000       0.513       1.108
    I(y>1.0)      -0.8708      0.142     -6.127      0.000      -1.149      -0.592
    x1             0.9522      0.129      7.357      0.000       0.699       1.206
    x2            -0.7111      0.125     -5.708      0.000      -0.955      -0.467
    ==============================================================================

    Using formulas:

    >>> import statsmodels.formula.api as smf
    >>> model = smf.ordinal_gee("y ~ 0 + x1 + x2", groups, data,
    ...                         cov_struct=gor)
    >>> result = model.fit()
    >>> result.params.round(3)
    I(y>0.0)    0.810
    I(y>1.0)   -0.871
    x1          0.952
    x2         -0.711
    dtype: float64
"""

_gee_nominal_example = """
    Fit a nominal regression model using GEE, with independence
    working dependence and a constant added to the covariates, using
    simulated data for 100 clusters of three observations:

    >>> import numpy as np
    >>> import pandas as pd
    >>> import statsmodels.api as sm
    >>> import statsmodels.formula.api as smf
    >>> rng = np.random.default_rng(12345)
    >>> groups = np.repeat(np.arange(100), 3)
    >>> data = pd.DataFrame(rng.normal(size=(300, 2)), columns=["x1", "x2"])
    >>> utility = np.column_stack([data["x1"], data["x2"], np.zeros(300)])
    >>> data["y"] = np.argmax(utility + rng.gumbel(size=(300, 3)), axis=1)
    >>> endog = data["y"]
    >>> exog = data[["x1", "x2"]]
    >>> ind = sm.cov_struct.NominalIndependence()
    >>> exog = sm.add_constant(exog)
    >>> model = sm.NominalGEE(endog, exog, groups, cov_struct=ind)
    >>> result = model.fit()
    >>> print(result.summary().tables[1])
    ==============================================================================
                     coef    std err          z      P>|z|      [0.025      0.975]
    ------------------------------------------------------------------------------
    const[0.0]     0.1123      0.190      0.590      0.555      -0.261       0.486
    x1[0.0]        1.2763      0.213      5.981      0.000       0.858       1.695
    x2[0.0]        0.0270      0.201      0.134      0.893      -0.367       0.421
    const[1.0]     0.1298      0.164      0.791      0.429      -0.192       0.452
    x1[1.0]        0.0957      0.162      0.592      0.554      -0.221       0.412
    x2[1.0]        1.2066      0.201      6.003      0.000       0.813       1.601
    ==============================================================================

    Using formulas, which include the constant:

    >>> import statsmodels.api as sm
    >>> model = sm.NominalGEE.from_formula("y ~ x1 + x2", groups,
    ...                                    data, cov_struct=ind)
    >>> result = model.fit()
    >>> result.params.round(3)
    Intercept[0.0]    0.112
    x1[0.0]           1.276
    x2[0.0]           0.027
    Intercept[1.0]    0.130
    x1[1.0]           0.096
    x2[1.0]           1.207
    dtype: float64

    Using the formula API:

    >>> import statsmodels.formula.api as smf
    >>> model = smf.nominal_gee("y ~ x1 + x2", groups, data,
    ...                         cov_struct=ind)
    >>> result = model.fit()
    >>> result.params.round(3)
    Intercept[0.0]    0.112
    x1[0.0]           1.276
    x2[0.0]           0.027
    Intercept[1.0]    0.130
    x1[1.0]           0.096
    x2[1.0]           1.207
    dtype: float64
"""


def _check_args(endog, exog, groups, time, offset, exposure):

    if endog.size != exog.shape[0]:
        raise ValueError(
            "Leading dimension of 'exog' should match length of 'endog'"
        )

    if groups.size != endog.size:
        raise ValueError("'groups' and 'endog' should have the same size")

    # time can have several columns, with one row per observation
    if time is not None and (time.shape[0] != endog.size):
        raise ValueError("'time' and 'endog' should have the same number of rows")

    if offset is not None and (offset.size != endog.size):
        raise ValueError("'offset' and 'endog' should have the same size")

    if exposure is not None and (exposure.size != endog.size):
        raise ValueError("'exposure' and 'endog' should have the same size")


def _time_with_two_dims(time):
    """
    A time with shape (nobs, 1, 1, ...) as a column, with a FutureWarning.
    """
    if np.ndim(time) <= 2 or np.shape(time)[1:] != (1,) * (np.ndim(time) - 1):
        return time
    warnings.warn(
        "Passing time with more than 2 dimensions is deprecated and will raise "
        "a ValueError in statsmodels 0.18. The trailing dimensions of length 1 "
        "are dropped. Pass time with one or two dimensions.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    return np.reshape(time, (-1, 1))


def _drop_unit_weights(weights):
    """
    None for a scalar or 2d weights of ones, with a FutureWarning.

    OrdinalGEE and NominalGEE ignored weights, which is right for these. Other
    values are returned unchanged.
    """
    if weights is None or np.squeeze(weights).ndim == 1:
        return weights
    if not np.all(np.asarray(weights) == 1):
        return weights
    warnings.warn(
        "Passing weights of ones that are not a 1d array is deprecated and will "
        "raise a ValueError in statsmodels 0.18. The weights are ignored, which "
        "gives the unweighted fit. Pass weights=None or one weight for each "
        "observation.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    return None


class GEE(GLM):

    # inputs with one row for each observation, see Model._row_inputs
    _row_inputs = ("groups", "time", "offset", "exposure", "weights")

    __doc__ = (
        "    Marginal Regression Model using Generalized Estimating "
        "Equations.\n"
        + _gee_init_doc
        % {
            "extra_params": _gee_exposure_doc + base._missing_param_doc,
            "family_doc": _gee_family_doc,
            "example": _gee_example,
            "notes": """
    .. versionchanged:: 0.16.0

       ``from_formula`` drops the rows with a missing value in a variable
       of the formula from ``weights`` and ``dep_data``, as from the other
       variables. Data with missing values raised a ``ValueError``.

    .. versionchanged:: 0.16.0

       ``time`` can have several columns, as documented, and an ``offset``
       or ``exposure`` with one column, such as ``df[["off"]]``, is used as
       a 1d array. Both raised a ``ValueError``.

    .. deprecated:: 0.16.0

       A ``time`` with more than two dimensions, whose trailing dimensions
       have length 1, gives a ``FutureWarning`` and the trailing dimensions
       are dropped. It will raise a ``ValueError`` after statsmodels 0.18 is
       released.
""",
        }
    )

    cached_means = None

    def __init__(
        self,
        endog,
        exog,
        groups,
        time=None,
        family=None,
        cov_struct=None,
        missing="none",
        offset=None,
        exposure=None,
        dep_data=None,
        constraint=None,
        update_dep=True,
        weights=None,
        **kwargs,
    ):

        if type(self) is GEE:
            self._check_kwargs(kwargs)
        from statsmodels.base.data import _match_extra_rows

        extras = _match_extra_rows(
            type(self).__name__,
            endog,
            {
                "groups": groups,
                "time": time,
                "offset": offset,
                "exposure": exposure,
                "weights": weights,
                "dep_data": dep_data,
            },
            kwargs,
        )
        groups, time = extras["groups"], extras["time"]
        offset, exposure = extras["offset"], extras["exposure"]
        weights, dep_data = extras["weights"], extras["dep_data"]
        if family is not None:
            if not isinstance(family.link, tuple(family.safe_links)):
                msg = (
                    "The {0} link function does not respect the "
                    "domain of the {1} family."
                )
                warnings.warn(
                    msg.format(
                        family.link.__class__.__name__, family.__class__.__name__
                    ),
                    DomainWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )

        groups = np.asarray(groups)  # in case groups is pandas
        # keep the dtype of time, Unstructured needs integer times
        time = _time_with_two_dims(time)
        time = array_like(
            time, "time", dtype=None, maxdim=2, optional=True, allow_complex=False
        )
        weights = array_like(weights, "weights", ndim=1, optional=True)
        # An offset or exposure with one column, such as df[["off"]], is used
        # as a 1d array, as weights are. Other shapes keep their names and
        # are checked by GLM and _check_args.
        if np.shape(offset)[1:] == (1,):
            offset = array_like(offset, "offset", ndim=1)
        if np.shape(exposure)[1:] == (1,):
            exposure = array_like(exposure, "exposure", ndim=1)

        if "missing_idx" in kwargs and kwargs["missing_idx"] is not None:
            # If here, we are entering from super.from_formula; missing
            # has already been dropped from endog and exog, but not from
            # the other variables.
            ii = ~kwargs["missing_idx"]
            groups = groups[ii]
            if time is not None:
                time = time[ii]
            if offset is not None:
                offset = offset[ii]
            if exposure is not None:
                exposure = exposure[ii]
            if weights is not None:
                weights = weights[ii]
            if dep_data is not None:
                dep_data = dep_data[ii]
            del kwargs["missing_idx"]

        self.missing = missing
        self.dep_data = dep_data
        self.constraint = constraint
        self.update_dep = update_dep

        self._fit_history = defaultdict(list)

        # Pass groups, time, offset, and dep_data so they are
        # processed for missing data along with endog and exog.
        # Calling super creates self.exog, self.endog, etc. as
        # ndarrays and the original exog, endog, etc. are
        # self.data.endog, etc.
        with warnings.catch_warnings():
            # GEE has warned about the link above, GLM would warn again
            warnings.filterwarnings(
                "ignore", "The .* link function does not respect", DomainWarning
            )
            super().__init__(
                endog,
                exog,
                groups=groups,
                time=time,
                offset=offset,
                exposure=exposure,
                weights=weights,
                dep_data=dep_data,
                missing=missing,
                family=family,
                **kwargs,
            )

        # GLM turns a binomial endog with two columns into proportions and
        # keeps the numbers of trials, which the estimating equations of GEE
        # do not use
        if np.any(self.n_trials != 1):
            raise ValueError(
                "GEE does not use the numbers of trials of a binomial endog "
                "with two columns (successes, failures). Use the proportions "
                "of successes as endog and the numbers of trials as weights."
            )

        _check_args(
            self.endog,
            self.exog,
            self.groups,
            self.time,
            getattr(self, "offset", None),
            getattr(self, "exposure", None),
        )

        self._init_keys.extend(["update_dep", "constraint", "family", "cov_struct"])
        # remove keys added by super that are not supported
        self._init_keys.remove("freq_weights")
        self._init_keys.remove("var_weights")
        # keys that GLM does not have, the null model is a GLM
        self._null_drop_keys = [
            "groups",
            "time",
            "weights",
            "dep_data",
            "update_dep",
            "constraint",
            "cov_struct",
        ]

        # Handle the family argument
        if family is None:
            family = families.Gaussian()
        elif not issubclass(family.__class__, families.Family):
            raise ValueError("GEE: `family` must be a genmod family instance")
        self.family = family

        # Handle the cov_struct argument
        if cov_struct is None:
            cov_struct = cov_structs.Independence()
        elif not issubclass(cov_struct.__class__, cov_structs.CovStruct):
            raise ValueError(
                "GEE: `cov_struct` must be a genmod cov_struct instance"
            )

        self.cov_struct = cov_struct

        # Handle the constraint
        self.constraint = None
        if constraint is not None:
            if len(constraint) != 2:
                raise ValueError("GEE: `constraint` must be a 2-tuple.")
            constraint = _match_constraint_labels(
                tuple(constraint),
                self.exog_names,
                type(self).__name__,
                "constraint",
                to_numpy=False,
            )
            if constraint[0].shape[1] != self.exog.shape[1]:
                raise ValueError(
                    "GEE: the left hand side of the constraint must have "
                    "the same number of columns as the exog matrix."
                )
            self.constraint = ParameterConstraint(
                constraint[0], constraint[1], self.exog
            )

            # Not in place: without exposure, _offset_exposure is the offset
            # of the model, which can share its memory with the user's data.
            self._offset_exposure = (
                self._offset_exposure + self.constraint.offset_increment()
            )
            self.exog = self.constraint.reduced_exog()

        # Create list of row indices for each group
        group_labels, ix = np.unique(self.groups, return_inverse=True)
        se = pd.Series(index=np.arange(len(ix)), dtype="int")
        gb = se.groupby(ix).groups
        dk = [(lb, np.asarray(gb[k])) for k, lb in enumerate(group_labels)]
        self.group_indices = dict(dk)
        self.group_labels = group_labels

        # Convert the data to the internal representation, which is a
        # list of arrays, corresponding to the groups.
        self.endog_li = self.cluster_list(self.endog)
        self.exog_li = self.cluster_list(self.exog)

        if self.weights is not None:
            self.weights_li = self.cluster_list(self.weights)

        self.num_group = len(self.endog_li)

        # Time defaults to a 1d grid with equal spacing within each group,
        # in the order of the rows like the time that is given
        if self.time is not None:
            if self.time.ndim == 1:
                self.time = self.time[:, None]
        else:
            self.time = np.empty((len(self.endog), 1))
            for ix in self.group_indices.values():
                self.time[ix, 0] = np.arange(len(ix))
        self.time_li = self.cluster_list(self.time)

        if self._offset_exposure is None or (
            np.isscalar(self._offset_exposure) and self._offset_exposure == 0.0
        ):
            self.offset_li = None
        else:
            self.offset_li = self.cluster_list(self._offset_exposure)
        if constraint is not None:
            self.constraint.exog_fulltrans_li = self.cluster_list(
                self.constraint.exog_fulltrans
            )

        self.family = family

        self.cov_struct.initialize(self)

        # Total sample size
        group_ns = [len(y) for y in self.endog_li]
        self.nobs = sum(group_ns)
        # Rank based, matching the other models, so that a singular design
        # cannot give a negative df_resid or a negative scale, see #1928
        rank = np_matrix_rank(self.exog)
        self.df_model = rank - 1  # assumes constant
        self.df_resid = self.nobs - rank

        # Skip the covariance updates if all groups have a single
        # observation (reduces to fitting a GLM).
        maxgroup = max([len(x) for x in self.endog_li])
        if maxgroup == 1:
            self.update_dep = False

    # Override to allow groups and time to be passed as variable
    # names.
    @classmethod
    def from_formula(
        cls,
        formula,
        groups,
        data,
        subset=None,
        time=None,
        offset=None,
        exposure=None,
        *args,
        **kwargs,
    ):
        """
        Create a GEE model instance from a formula and dataframe.

        Parameters
        ----------
        formula : str or generic Formula object
            The formula specifying the model
        groups : array_like or str
            Array of grouping labels.  If a string, this is the name
            of a variable in `data` that contains the grouping labels.
        data : array_like
            The data for the model.
        subset : array_like, optional
            An array-like object of booleans, integers, or index
            values that indicate the subset of the data to used when
            fitting the model.

            .. versionchanged:: 0.16.0

               The columns named by `groups`, `time`, `offset`,
               `exposure` and `dep_data` are taken from the same rows.
               Naming them raised an error when `subset` was given.
               Arrays given for `groups`, `time`, `offset` or `exposure`
               have one value per selected row, as before.
        time : array_like or str, optional
            The time values, used for dependence structures involving
            distances between observations.  If a string, this is the
            name of a variable in `data` that contains the time
            values.
        offset : array_like or str, optional
            The offset values, added to the linear predictor.  If a
            string, this is the name of a variable in `data` that
            contains the offset values.
        exposure : array_like or str, optional
            The exposure values, only used if the link function is the
            logarithm function, in which case the log of `exposure`
            is added to the offset (if any).  If a string, this is the
            name of a variable in `data` that contains the exposure
            values.
        missing : str, optional
            Available options are 'none', 'drop', and 'raise'. If 'none',
            no nan checking is done. If 'drop', any observations with nans
            are dropped. If 'raise', an error is raised. Default is 'none'.
        *args
            These are passed to the model
        **kwargs
            These are passed to the model with two exceptions. `dep_data`
            is processed as described below. ``eval_env`` is the namespace
            in which variables of the formula that are not in ``data`` are
            looked up. None (the default) or 1 is the namespace that calls
            ``from_formula``, and an integer k is the namespace k stack
            frames above ``from_formula``. -1 is an empty namespace, and a
            dict maps names to values.

            .. versionchanged:: 0.16.0

               An integer counts stack frames as in other models. Before, it
               referred to one frame lower: 2 was the calling namespace.
        dep_data : str or sequence of str, optional
            Data used for estimating the dependence structure.  See
            specific dependence structure classes (e.g., Nested) for
            details.  If `dep_data` is a string, it is interpreted as
            a formula that is applied to `data`, with the same
            ``eval_env`` as the formula. Otherwise it is a sequence
            of names of columns in `data`.

        Returns
        -------
        model : GEE model instance

        Notes
        -----
        `data` must define __getitem__ with the keys in the formula
        terms args and kwargs are passed on to the model
        instantiation. E.g., a numpy structured or rec array, a
        dictionary, or a pandas DataFrame.
        """

        if subset is not None:
            # Take the columns named by groups, time, offset, exposure and
            # dep_data from the same rows as the variables of the formula
            data = data.loc[subset]
            subset = None

        groups_name = "Groups"
        if isinstance(groups, str):
            groups_name = groups
            groups = data[groups]

        if isinstance(time, str):
            time = data[time]

        if isinstance(offset, str):
            offset = data[offset]

        if isinstance(exposure, str):
            exposure = data[exposure]

        dep_data = kwargs.get("dep_data")
        dep_data_names = None
        if dep_data is not None:
            if isinstance(dep_data, str):
                eval_env = get_matrices_eval_env(kwargs.get("eval_env"))
                dep_data = FormulaManager().get_matrices(
                    dep_data, data, eval_env=eval_env, pandas=True
                )
                dep_data_names = dep_data.columns.tolist()
            else:
                dep_data_names = list(dep_data)
                dep_data = data[dep_data]
            kwargs["dep_data"] = np.asarray(dep_data)

        family = None
        if "family" in kwargs:
            family = kwargs["family"]
            del kwargs["family"]

        advance_eval_env(kwargs)
        model = super().from_formula(
            formula,
            data,
            *args,
            subset=subset,
            groups=groups,
            time=time,
            offset=offset,
            exposure=exposure,
            family=family,
            **kwargs,
        )

        if dep_data_names is not None:
            model._dep_data_names = dep_data_names
        model._groups_name = groups_name

        return model

    def cluster_list(self, array):
        """
        Returns `array` split into subarrays corresponding to the
        cluster structure.

        Parameters
        ----------
        array : ndarray
            A 1d or 2d array with one row per observation.

        Returns
        -------
        list of ndarray
            The rows of `array` for each group, in the order of
            `group_labels`.
        """

        if array.ndim == 1:
            return [np.array(array[self.group_indices[k]]) for k in self.group_labels]
        else:
            return [
                np.array(array[self.group_indices[k], :]) for k in self.group_labels
            ]

    def compare_score_test(self, submodel):
        """
        Perform a score test for the given submodel against this model.

        Parameters
        ----------
        submodel : GEEResults instance
            A fitted GEE model that is a submodel of this model.

        Returns
        -------
        dict
            A dictionary with keys "statistic", "p-value", and "df",
            containing the score test statistic, its chi^2 p-value,
            and the degrees of freedom used to compute the p-value.

        Notes
        -----
        The score test can be performed without calling 'fit' on the
        larger model.  The provided submodel must be obtained from a
        fitted GEE.

        This method performs the same score test as can be obtained by
        fitting the GEE with a linear constraint and calling `score_test`
        on the results.

        References
        ----------
        Xu Guo and Wei Pan (2002). "Small sample performance of the score
        test in GEE".
        http://www.sph.umn.edu/faculty1/wp-content/uploads/2012/11/rr2002-013.pdf
        """

        # Since the model has not been fit, its scaletype has not been
        # set.  So give it the scaletype of the submodel.
        self.scaletype = submodel.model.scaletype

        # Check consistency between model and submodel (not a comprehensive
        # check)
        submod = submodel.model
        if self.exog.shape[0] != submod.exog.shape[0]:
            msg = "Model and submodel have different numbers of cases."
            raise ValueError(msg)
        if self.exog.shape[1] == submod.exog.shape[1]:
            msg = "Model and submodel have the same number of variables"
            warnings.warn(
                msg, SpecificationWarning, stacklevel=_stacklevel_outside_statsmodels()
            )
        if not isinstance(self.family, type(submod.family)):
            msg = "Model and submodel have different GLM families."
            warnings.warn(
                msg, SpecificationWarning, stacklevel=_stacklevel_outside_statsmodels()
            )
        if not isinstance(self.cov_struct, type(submod.cov_struct)):
            warnings.warn(
                "Model and submodel have different GEE covariance structures.",
                SpecificationWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        if not np.equal(self.weights, submod.weights).all():
            msg = "Model and submodel should have the same weights."
            warnings.warn(
                msg, SpecificationWarning, stacklevel=_stacklevel_outside_statsmodels()
            )

        # Get the positions of the submodel variables in the
        # parent model
        qm, qc = _score_test_submodel(self, submodel.model)
        if qm is None:
            msg = "The provided model is not a submodel."
            raise ValueError(msg)

        # Embed the submodel params into a params vector for the
        # parent model
        params_ex = np.dot(qm, submodel.params)

        # Attempt to preserve the state of the parent model
        cov_struct_save = self.cov_struct
        import copy

        cached_means_save = copy.deepcopy(self.cached_means)

        # Get the score vector of the submodel params in
        # the parent model
        self.cov_struct = submodel.cov_struct
        self.update_cached_means(params_ex)
        _, score = self._update_mean_params()
        if score is None:
            msg = "Singular matrix encountered in GEE score test"
            warnings.warn(
                msg, ConvergenceWarning, stacklevel=_stacklevel_outside_statsmodels()
            )
            return None

        if not hasattr(self, "ddof_scale"):
            self.ddof_scale = self.nobs - self.df_resid

        if not hasattr(self, "scaling_factor"):
            self.scaling_factor = 1

        _, ncov1, cmat = self._covmat()
        score2 = np.dot(qc.T, score)

        try:
            amat = np.linalg.inv(ncov1)
        except np.linalg.LinAlgError:
            amat = np.linalg.pinv(ncov1)

        bmat_11 = np.dot(qm.T, np.dot(cmat, qm))
        bmat_22 = np.dot(qc.T, np.dot(cmat, qc))
        bmat_12 = np.dot(qm.T, np.dot(cmat, qc))

        amat_11 = np.dot(qm.T, np.dot(amat, qm))
        amat_12 = np.dot(qm.T, np.dot(amat, qc))

        try:
            ab = np.linalg.solve(amat_11, bmat_12)
        except np.linalg.LinAlgError:
            ab = np.dot(np.linalg.pinv(amat_11), bmat_12)

        score_cov = bmat_22 - np.dot(amat_12.T, ab)

        try:
            aa = np.linalg.solve(amat_11, amat_12)
        except np.linalg.LinAlgError:
            aa = np.dot(np.linalg.pinv(amat_11), amat_12)

        score_cov -= np.dot(bmat_12.T, aa)

        try:
            ab = np.linalg.solve(amat_11, bmat_11)
        except np.linalg.LinAlgError:
            ab = np.dot(np.linalg.pinv(amat_11), bmat_11)

        try:
            aa = np.linalg.solve(amat_11, amat_12)
        except np.linalg.LinAlgError:
            aa = np.dot(np.linalg.pinv(amat_11), amat_12)

        score_cov += np.dot(amat_12.T, np.dot(ab, aa))

        # Attempt to restore state
        self.cov_struct = cov_struct_save
        self.cached_means = cached_means_save

        from scipy.stats.distributions import chi2

        try:
            sc2 = np.linalg.solve(score_cov, score2)
        except np.linalg.LinAlgError:
            sc2 = np.dot(np.linalg.pinv(score_cov), score2)
        score_statistic = np.dot(score2, sc2)
        score_df = len(score2)
        # 1 - chi2.cdf(score_statistic, score_df) loses the upper tail
        score_pvalue = chi2.sf(score_statistic, score_df)
        return {
            "statistic": float(score_statistic),
            "df": score_df,
            "p-value": float(score_pvalue),
        }

    def estimate_scale(self):
        """
        Estimate the dispersion/scale.
        """

        if self.scaletype is None:
            if isinstance(
                self.family,
                (
                    families.Binomial,
                    families.Poisson,
                    families.NegativeBinomial,
                    _Multinomial,
                ),
            ):
                return 1.0
        elif is_float_like(self.scaletype):
            return float(self.scaletype)

        endog = self.endog_li
        cached_means = self.cached_means
        nobs = self.nobs
        varfunc = self.family.variance

        scale = 0.0
        fsum = 0.0
        for i in range(self.num_group):

            expval, _ = cached_means[i]
            sdev = np.sqrt(varfunc(expval))
            resid = (endog[i] - expval) / sdev

            if self.weights is not None:
                f = self.weights_li[i]
                scale += np.sum(f * (resid**2))
                fsum += f.sum()
            else:
                scale += np.sum(resid**2)
                fsum += len(resid)

        scale /= fsum * (nobs - self.ddof_scale) / float(nobs)

        return float(scale)

    def mean_deriv(self, exog, lin_pred):
        """
        Derivative of the expected endog with respect to the parameters.

        Parameters
        ----------
        exog : array_like
           The exogenous data at which the derivative is computed.
        lin_pred : array_like
           The values of the linear predictor.

        Returns
        -------
        ndarray
            The value of the derivative of the expected endog with respect
            to the parameter vector.

        Notes
        -----
        If there is an offset or exposure, it should be added to
        `lin_pred` prior to calling this function.
        """

        idl = self.family.link.inverse_deriv(lin_pred)
        dmat = exog * idl[:, None]
        return dmat

    def mean_deriv_exog(self, exog, params, offset_exposure=None):
        """
        Derivative of the expected endog with respect to exog.

        Parameters
        ----------
        exog : array_like
            Values of the independent variables at which the derivative
            is calculated.
        params : array_like
            Parameter values at which the derivative is calculated.
        offset_exposure : array_like, optional
            Combined offset and exposure.

        Returns
        -------
        ndarray
            The derivative of the expected endog with respect to exog.
        """

        lin_pred = np.dot(exog, params)
        if offset_exposure is not None:
            lin_pred += offset_exposure

        idl = self.family.link.inverse_deriv(lin_pred)
        dmat = np.outer(idl, params)
        return dmat

    def _update_mean_params(self):
        """
        Returns
        -------
        update : ndarray
            The update vector such that params + update is the next
            iterate when solving the score equations.
        score : ndarray
            The current value of the score equations, not
            incorporating the scale parameter.  If desired,
            multiply this vector by the scale parameter to
            incorporate the scale.
        """

        endog = self.endog_li
        exog = self.exog_li
        weights = getattr(self, "weights_li", None)

        cached_means = self.cached_means

        varfunc = self.family.variance

        bmat, score = 0, 0
        for i in range(self.num_group):

            expval, lpr = cached_means[i]
            resid = endog[i] - expval
            dmat = self.mean_deriv(exog[i], lpr)
            sdev = np.sqrt(varfunc(expval))

            if weights is not None:
                w = weights[i]
                wresid = resid * w
                wdmat = dmat * w[:, None]
            else:
                wresid = resid
                wdmat = dmat

            rslt = self.cov_struct.covariance_matrix_solve(
                expval, i, sdev, (wdmat, wresid)
            )
            if rslt is None:
                return None, None
            vinv_d, vinv_resid = tuple(rslt)

            bmat += np.dot(dmat.T, vinv_d)
            score += np.dot(dmat.T, vinv_resid)

        try:
            update = np.linalg.solve(bmat, score)
        except np.linalg.LinAlgError:
            update = np.dot(np.linalg.pinv(bmat), score)

        self._fit_history["cov_adjust"].append(self.cov_struct.cov_adjust)

        return update, score

    def update_cached_means(self, mean_params):
        """
        cached_means should always contain the most recent calculation
        of the group-wise mean vectors.  This function should be
        called every time the regression parameters are changed, to
        keep the cached means up to date.

        Parameters
        ----------
        mean_params : array_like
            The regression parameters at which the means are computed.
        """

        exog = self.exog_li
        offset = self.offset_li

        linkinv = self.family.link.inverse

        self.cached_means = []

        for i in range(self.num_group):

            lpr = np.dot(exog[i], mean_params)
            if offset is not None:
                lpr += offset[i]
            expval = linkinv(lpr)

            self.cached_means.append((expval, lpr))

    def _covmat(self):
        """
        Returns the sampling covariance matrix of the regression
        parameters and related quantities.

        Returns
        -------
        cov_robust : ndarray
           The robust, or sandwich estimate of the covariance, which
           is meaningful even if the working covariance structure is
           incorrectly specified.
        cov_naive : ndarray
           The model-based estimate of the covariance, which is
           meaningful if the covariance structure is correctly
           specified.
        cmat : ndarray
           The center matrix of the sandwich expression, used in
           obtaining score test results.
        """

        endog = self.endog_li
        exog = self.exog_li
        weights = getattr(self, "weights_li", None)
        varfunc = self.family.variance
        cached_means = self.cached_means

        # Calculate the naive (model-based) and robust (sandwich)
        # covariances.
        bmat, cmat = 0, 0
        for i in range(self.num_group):

            expval, lpr = cached_means[i]
            resid = endog[i] - expval
            dmat = self.mean_deriv(exog[i], lpr)
            sdev = np.sqrt(varfunc(expval))

            if weights is not None:
                w = weights[i]
                wresid = resid * w
                wdmat = dmat * w[:, None]
            else:
                wresid = resid
                wdmat = dmat

            rslt = self.cov_struct.covariance_matrix_solve(
                expval, i, sdev, (wdmat, wresid)
            )
            if rslt is None:
                return None, None, None
            vinv_d, vinv_resid = tuple(rslt)

            bmat += np.dot(dmat.T, vinv_d)
            dvinv_resid = np.dot(dmat.T, vinv_resid)
            cmat += np.outer(dvinv_resid, dvinv_resid)

        scale = self.estimate_scale()

        try:
            bmati = np.linalg.inv(bmat)
        except np.linalg.LinAlgError:
            bmati = np.linalg.pinv(bmat)

        cov_naive = bmati * scale
        cov_robust = np.dot(bmati, np.dot(cmat, bmati))

        cov_naive *= self.scaling_factor
        cov_robust *= self.scaling_factor
        return cov_robust, cov_naive, cmat

    # Calculate the bias-corrected sandwich estimate of Mancl and
    # DeRouen.
    def _bc_covmat(self, cov_naive, method="md"):
        """Mancl-DeRouen ("md") or Kauermann-Carroll ("kc") covariance."""

        cov_naive = cov_naive / self.scaling_factor
        if not np.isfinite(cov_naive).all():
            name = {"md": "bias_reduced", "kc": "kauermann_carroll"}[method]
            raise ValueError(
                f"The covariance of the parameters is not finite, so the "
                f'leverages needed by cov_type="{name}" cannot be computed.'
            )
        endog = self.endog_li
        exog = self.exog_li
        varfunc = self.family.variance
        cached_means = self.cached_means
        scale = self.estimate_scale()

        bcm = 0
        for i in range(self.num_group):

            expval, lpr = cached_means[i]
            resid = endog[i] - expval
            dmat = self.mean_deriv(exog[i], lpr)
            sdev = np.sqrt(varfunc(expval))

            rslt = self.cov_struct.covariance_matrix_solve(expval, i, sdev, (dmat,))
            if rslt is None:
                return None
            vinv_d = rslt[0]
            vinv_d /= scale

            hmat = np.dot(vinv_d, cov_naive)
            hmat = np.dot(hmat, dmat.T).T

            f = self.weights_li[i] if self.weights is not None else 1.0

            # a leverage of 1 leaves the correction undefined; the nonzero
            # eigenvalues of hmat are those of this p x p matrix
            lev = np.linalg.eigvals(cov_naive @ (vinv_d.T @ dmat)).real
            if lev.max() > 1 - 1e-8:
                name = {"md": "bias_reduced", "kc": "kauermann_carroll"}[method]
                raise ValueError(
                    f"Group {self.group_labels[i]} has leverage 1, for example a "
                    f"single observation with its own dummy variable, so "
                    f'cov_type="{name}" is not defined. Use cov_type="robust" or '
                    f"drop the group."
                )

            imh = np.eye(len(resid)) - hmat
            if method == "kc":
                # principal root, since I - H is not symmetric in general
                imh = linalg.sqrtm(imh).real
            aresid = np.linalg.solve(imh, resid)
            rslt = self.cov_struct.covariance_matrix_solve(expval, i, sdev, (aresid,))
            if rslt is None:
                return None
            srt = rslt[0]
            srt = f * np.dot(dmat.T, srt) / scale
            bcm += np.outer(srt, srt)

        cov_robust_bc = np.dot(cov_naive, np.dot(bcm, cov_naive))
        cov_robust_bc *= self.scaling_factor

        return cov_robust_bc

    def _fg_mbn_covmat(self, method):
        """Fay-Graubard ("fg") or Morel-Bokossa-Neerchal ("mbn") covariance."""

        endog = self.endog_li
        exog = self.exog_li
        weights = getattr(self, "weights_li", None)
        varfunc = self.family.variance

        bmats, scores = [], []
        for i in range(self.num_group):
            expval, lpr = self.cached_means[i]
            resid = endog[i] - expval
            dmat = self.mean_deriv(exog[i], lpr)
            sdev = np.sqrt(varfunc(expval))
            if weights is not None:
                w = weights[i]
                resid = resid * w
                wdmat = dmat * w[:, None]
            else:
                wdmat = dmat
            rslt = self.cov_struct.covariance_matrix_solve(
                expval, i, sdev, (wdmat, resid)
            )
            if rslt is None:
                return None
            vinv_d, vinv_resid = rslt
            bmats.append(np.dot(dmat.T, vinv_d))
            scores.append(np.dot(dmat.T, vinv_resid))

        bmat = sum(bmats)
        try:
            bmati = np.linalg.inv(bmat)
        except np.linalg.LinAlgError:
            bmati = np.linalg.pinv(bmat)
        scores = np.asarray(scores)

        if method == "fg":
            # scale each score by (1 - min(b, diag(Omega_i Omega^{-1})))^{-1/2}
            bound = 0.75
            lev = np.array([np.diag(bm @ bmati) for bm in bmats])
            scores = scores / np.sqrt(1 - np.minimum(bound, lev))
            cov = bmati @ (scores.T @ scores) @ bmati
        else:
            # c * robust + delta * xi * naive, with d = 2 and r = 1
            d, r = 2.0, 1.0
            k_params = bmati.shape[0]
            n_groups = self.num_group
            nobs = self.nobs
            if n_groups < 2:
                raise ValueError(
                    'cov_type="morel_bokossa_neerchal" requires more than one group'
                )
            if nobs <= k_params:
                raise ValueError(
                    'cov_type="morel_bokossa_neerchal" requires more observations '
                    "than parameters"
                )
            meat = scores.T @ scores
            scale = self.estimate_scale()
            c = (nobs - 1) / (nobs - k_params) * n_groups / (n_groups - 1)
            if n_groups > (d + 1) * k_params:
                delta = k_params / (n_groups - k_params)
            else:
                delta = 1 / d
            xi = max(r, np.trace(bmati @ meat) / (k_params * scale))
            cov = c * (bmati @ meat @ bmati) + delta * xi * scale * bmati

        return cov * self.scaling_factor

    def _cluster_influence(self, params):
        """Leverage and one-step parameter change from deleting each group."""

        self.update_cached_means(params)
        weights = getattr(self, "weights_li", None)
        varfunc = self.family.variance

        dmats, gmats, resids = [], [], []
        for i in range(self.num_group):
            expval, lpr = self.cached_means[i]
            resid = self.endog_li[i] - expval
            dmat = self.mean_deriv(self.exog_li[i], lpr)
            sdev = np.sqrt(varfunc(expval))
            rslt = self.cov_struct.covariance_matrix_solve(expval, i, sdev, (dmat,))
            # D' V^{-1} W, the weight of the group's residuals in the score
            gmat = rslt[0].T
            if weights is not None:
                gmat = gmat * weights[i]
            dmats.append(dmat)
            gmats.append(gmat)
            resids.append(resid)

        bmati = np.linalg.inv(sum(g @ d for g, d in zip(gmats, dmats, strict=True)))
        leverage = np.empty(self.num_group)
        d_params = np.empty((self.num_group, len(bmati)))
        for i, (dmat, gmat, resid) in enumerate(zip(dmats, gmats, resids, strict=True)):
            # nonzero eigenvalues of the hat matrix D B^{-1} D' V^{-1} W
            lev = np.linalg.eigvals(bmati @ gmat @ dmat).real
            leverage[i] = lev.sum()
            if lev.max() > 1 - 1e-8:
                d_params[i] = np.nan
                continue
            hmat = dmat @ bmati @ gmat
            aresid = np.linalg.solve(np.eye(len(resid)) - hmat, resid)
            d_params[i] = bmati @ (gmat @ aresid)

        return leverage, d_params

    def _starting_params(self):

        if np.isscalar(self._offset_exposure):
            offset = None
        else:
            offset = self._offset_exposure

        with warnings.catch_warnings():
            # GEE has warned about the link, and GLM.__init__ about an endog
            # outside of the support of the family, when the model was created
            warnings.filterwarnings(
                "ignore", "The .* link function does not respect", DomainWarning
            )
            warnings.filterwarnings(
                "ignore", "endog has .* values outside of the support", DomainWarning
            )
            model = GLM(
                self.endog,
                self.exog,
                family=self.family,
                offset=offset,
                freq_weights=self.weights,
            )
        result = model.fit()
        return result.params

    @Appender(_gee_fit_doc)
    def fit(
        self,
        maxiter=60,
        ctol=1e-6,
        start_params=None,
        params_niter=1,
        first_dep_update=0,
        cov_type="robust",
        ddof_scale=None,
        scaling_factor=1.0,
        scale=None,
        use_t=False,
    ):

        cov_type = string_like(cov_type, "cov_type", options=_COV_TYPES)
        k_params = self.nobs - self.df_resid
        if use_t and self.num_group <= k_params:
            raise ValueError(
                f"use_t requires more groups ({self.num_group}) than "
                f"parameters ({k_params:g})."
            )

        self.scaletype = scale

        # Subtract this number from the total sample size when
        # normalizing the scale parameter estimate.
        if ddof_scale is None:
            self.ddof_scale = self.nobs - self.df_resid
        else:
            if not ddof_scale >= 0:
                raise ValueError("ddof_scale must be a non-negative number or None")
            self.ddof_scale = ddof_scale

        self.scaling_factor = scaling_factor

        self._fit_history = defaultdict(list)

        if self.weights is not None and cov_type == "naive":
            raise ValueError("when using weights, cov_type may not be naive")

        if self.constraint is not None:
            # A previous fit restored the full design for its results, see
            # _handle_constraint; the fit uses the design reduced by the
            # constraint, as exog_li does
            self.exog = self.constraint.reduced_exog()

        if start_params is None:
            mean_params = self._starting_params()
        else:
            start_params = base._match_params(
                self, start_params, f"{type(self).__name__}.fit"
            )
            start_params = array_like(start_params, "start_params", ndim=1)
            if (
                self.constraint is not None
                and len(start_params) == self.constraint.lhs0.shape[0]
            ):
                # Values of the full model, as in the results. The fit uses
                # the design reduced by the constraint, with params = param0 +
                # lhs0 @ reduced params and lhs0' param0 = 0, so this projects
                # them onto the constraint.
                start_params = np.dot(self.constraint.lhs0.T, start_params)
            mean_params = start_params.copy()

        self.update_cached_means(mean_params)

        del_params = -1.0
        num_assoc_updates = 0
        for itr in range(maxiter):

            update, score = self._update_mean_params()
            if update is None:
                warnings.warn(
                    "Singular matrix encountered in GEE update",
                    ConvergenceWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                break
            mean_params += update
            self.update_cached_means(mean_params)

            # L2 norm of the change in mean structure parameters at
            # this iteration.
            del_params = np.sqrt(np.sum(score**2))

            self._fit_history["params"].append(mean_params.copy())
            self._fit_history["score"].append(score)
            self._fit_history["dep_params"].append(self.cov_struct.dep_params)

            # Do not exit until the association parameters have been
            # updated at least once.
            if del_params < ctol and (
                num_assoc_updates > 0 or self.update_dep is False
            ):
                break

            # Update the dependence structure
            if (
                self.update_dep
                and (itr % params_niter) == 0
                and (itr >= first_dep_update)
            ):
                self._update_assoc(mean_params)
                num_assoc_updates += 1

        if del_params >= ctol:
            warnings.warn(
                "Iteration limit reached prior to convergence",
                IterationLimitWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        bcov, ncov, _ = self._covmat()
        if bcov is None:
            warnings.warn(
                "Estimated covariance structure for GEE estimates is singular",
                ConvergenceWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            return None
        bc_cov = kc_cov = fg_cov = mbn_cov = None
        if cov_type == "bias_reduced":
            bc_cov = self._bc_covmat(ncov)
        elif cov_type == "kauermann_carroll":
            kc_cov = self._bc_covmat(ncov, method="kc")
        elif cov_type == "fay_graubard":
            fg_cov = self._fg_mbn_covmat("fg")
        elif cov_type == "morel_bokossa_neerchal":
            mbn_cov = self._fg_mbn_covmat("mbn")

        if self.constraint is not None:
            x = mean_params.copy()
            mean_params, bcov = self._handle_constraint(mean_params, bcov)
            if mean_params is None:
                warnings.warn(
                    "Unable to estimate constrained GEE parameters.",
                    ConvergenceWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                return None

            y, ncov = self._handle_constraint(x, ncov)
            if y is None:
                warnings.warn(
                    "Unable to estimate constrained GEE parameters.",
                    ConvergenceWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                return None

            if bc_cov is not None:
                y, bc_cov = self._handle_constraint(x, bc_cov)
                if y is None:
                    warnings.warn(
                        "Unable to estimate constrained GEE parameters.",
                        ConvergenceWarning,
                        stacklevel=_stacklevel_outside_statsmodels(),
                    )
                    return None
            if kc_cov is not None:
                y, kc_cov = self._handle_constraint(x, kc_cov)
                if y is None:
                    warnings.warn(
                        "Unable to estimate constrained GEE parameters.",
                        ConvergenceWarning,
                        stacklevel=_stacklevel_outside_statsmodels(),
                    )
                    return None
            if fg_cov is not None:
                y, fg_cov = self._handle_constraint(x, fg_cov)
            if mbn_cov is not None:
                y, mbn_cov = self._handle_constraint(x, mbn_cov)

        scale = self.estimate_scale()

        # kwargs to add to results instance, need to be available in __init__
        res_kwds = dict(
            cov_type=cov_type,
            cov_robust=bcov,
            cov_naive=ncov,
            cov_robust_bc=bc_cov,
            cov_robust_kc=kc_cov,
            cov_robust_fg=fg_cov,
            cov_robust_mbn=mbn_cov,
        )

        # The superclass constructor will multiply the covariance
        # matrix argument bcov by scale, which we do not want, so we
        # divide bcov by the scale parameter here
        results = GEEResults(
            self,
            mean_params,
            bcov / scale,
            scale,
            cov_type=cov_type,
            use_t=use_t,
            attr_kwds=res_kwds,
        )

        # attributes not needed during results__init__
        results.fit_history = self._fit_history
        self.fit_history = defaultdict(list)
        results.score_norm = float(del_params)
        results.converged = bool(del_params < ctol)
        results.cov_struct = self.cov_struct
        results.params_niter = params_niter
        results.first_dep_update = first_dep_update
        results.ctol = ctol
        results.maxiter = maxiter

        # These will be copied over to subclasses when upgrading.
        results._props = [
            "cov_type",
            "use_t",
            "cov_params_default",
            "cov_robust",
            "cov_naive",
            "cov_robust_bc",
            "cov_robust_kc",
            "cov_robust_fg",
            "cov_robust_mbn",
            "fit_history",
            "score_norm",
            "converged",
            "cov_struct",
            "params_niter",
            "first_dep_update",
            "ctol",
            "maxiter",
        ]

        return GEEResultsWrapper(results)

    def _update_regularized(self, params, pen_wt, scad_param, eps):

        sn, hm = 0, 0

        for i in range(self.num_group):

            expval, _ = self.cached_means[i]
            resid = self.endog_li[i] - expval
            sdev = np.sqrt(self.family.variance(expval))

            ex = self.exog_li[i] * sdev[:, None] ** 2
            rslt = self.cov_struct.covariance_matrix_solve(expval, i, sdev, (resid, ex))
            sn0 = rslt[0]
            sn += np.dot(ex.T, sn0)
            hm0 = rslt[1]
            hm += np.dot(ex.T, hm0)

        # Wang et al. divide sn here by num_group, but that
        # seems to be incorrect

        ap = np.abs(params)
        clipped = np.clip(scad_param * pen_wt - ap, 0, np.inf)
        en = pen_wt * clipped * (ap > pen_wt)
        en /= (scad_param - 1) * pen_wt
        en += pen_wt * (ap <= pen_wt)
        en /= eps + ap

        hm.flat[:: hm.shape[0] + 1] += self.num_group * en
        sn -= self.num_group * en * params
        try:
            update = np.linalg.solve(hm, sn)
        except np.linalg.LinAlgError:
            update = np.dot(np.linalg.pinv(hm), sn)
            msg = "Encountered singularity in regularized GEE update"
            warnings.warn(
                msg, SingularMatrixWarning, stacklevel=_stacklevel_outside_statsmodels()
            )

        return update, hm

    def _regularized_covmat(self, mean_params):

        self.update_cached_means(mean_params)

        ma = 0

        for i in range(self.num_group):

            expval, _ = self.cached_means[i]
            resid = self.endog_li[i] - expval
            sdev = np.sqrt(self.family.variance(expval))

            ex = self.exog_li[i] * sdev[:, None] ** 2
            rslt = self.cov_struct.covariance_matrix_solve(expval, i, sdev, (resid,))
            ma0 = np.dot(ex.T, rslt[0])
            ma += np.outer(ma0, ma0)

        return ma

    def fit_regularized(
        self,
        pen_wt,
        scad_param=3.7,
        maxiter=100,
        ddof_scale=None,
        update_assoc=5,
        ctol=1e-5,
        ztol=1e-3,
        eps=1e-6,
        scale=None,
    ):
        """
        Regularized estimation for GEE.

        Parameters
        ----------
        pen_wt : float
            The penalty weight (a non-negative scalar).
        scad_param : float, optional
            Non-negative scalar determining the shape of the Scad
            penalty.
        maxiter : int, optional
            The maximum number of iterations.
        ddof_scale : int, optional
            Value to subtract from `nobs` when calculating the
            denominator degrees of freedom for t-statistics, defaults
            to the rank of `exog`.
        update_assoc : int, optional
            The dependence parameters are updated every `update_assoc`
            iterations of the mean structure parameter updates.
        ctol : float, optional
            Convergence criterion, default is one order of magnitude
            smaller than proposed in section 3.1 of Wang et al.
        ztol : float, optional
            Coefficients smaller than this value are treated as
            being zero, default is based on section 5 of Wang et al.
        eps : float, optional
            Non-negative numerical constant, see section 3.2 of Wang et al.
        scale : float or str, optional
            If a float, this value is used as the scale parameter.
            If "X2", the scale parameter is always estimated using
            Pearson's chi-square method (e.g., as in a quasi-Poisson
            analysis).  If None, the default approach for the family
            is used to estimate the scale parameter.

        Returns
        -------
        GEEResults instance.  Note that not all methods of the results
        class make sense when the model has been fit with regularization.

        Notes
        -----
        This implementation assumes that the link is canonical.

        .. versionchanged:: 0.16.0
           The standard errors do not depend on the scale parameter. They were
           divided by the scale, and so were wrong unless it was 1, for example
           with the Gaussian family.

        .. versionchanged:: 0.16.0
           A model with a ``constraint`` raises ``NotImplementedError``.
           The estimates were those of the design reduced by the
           constraint, not of the model's regressors.

        References
        ----------
        Wang L, Zhou J, Qu A. (2012). Penalized generalized estimating
        equations for high-dimensional longitudinal data analysis.
        Biometrics. 2012 Jun;68(2):353-60.
        doi: 10.1111/j.1541-0420.2011.01678.x.
        https://www.ncbi.nlm.nih.gov/pubmed/21955051
        http://users.stat.umn.edu/~wangx346/research/GEE_selection.pdf
        """
        if self.constraint is not None:
            # The penalized fit would work on the design reduced by the
            # constraint, and penalize its coefficients, not the model's
            raise NotImplementedError(
                "fit_regularized does not support a model with a constraint"
            )

        self.scaletype = scale

        mean_params = np.zeros(self.exog.shape[1])
        self.update_cached_means(mean_params)
        converged = False
        fit_history = defaultdict(list)

        # Subtract this number from the total sample size when
        # normalizing the scale parameter estimate.
        if ddof_scale is None:
            self.ddof_scale = self.nobs - self.df_resid
        else:
            if not ddof_scale >= 0:
                raise ValueError("ddof_scale must be a non-negative number or None")
            self.ddof_scale = ddof_scale

        # Keep this private for now.  In some cases the early steps are
        # very small so it seems necessary to ensure a certain minimum
        # number of iterations before testing for convergence.
        miniter = 20

        for itr in range(maxiter):

            update, hm = self._update_regularized(mean_params, pen_wt, scad_param, eps)
            if update is None:
                msg = "Singular matrix encountered in regularized GEE update"
                warnings.warn(
                    msg,
                    ConvergenceWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                break
            if itr > miniter and np.sqrt(np.sum(update**2)) < ctol:
                converged = True
                break
            mean_params += update
            fit_history["params"].append(mean_params.copy())
            self.update_cached_means(mean_params)

            if itr != 0 and (itr % update_assoc == 0):
                self._update_assoc(mean_params)

        if not converged:
            msg = "GEE.fit_regularized did not converge"
            warnings.warn(
                msg, ConvergenceWarning, stacklevel=_stacklevel_outside_statsmodels()
            )

        mean_params[np.abs(mean_params) < ztol] = 0

        self._update_assoc(mean_params)
        ma = self._regularized_covmat(mean_params)
        cov = np.linalg.solve(hm, ma)
        cov = np.linalg.solve(hm, cov.T)

        # kwargs to add to results instance, need to be available in __init__
        res_kwds = dict(cov_type="robust", cov_robust=cov)

        scale = self.estimate_scale()
        rslt = GEEResults(self, mean_params, cov, scale, attr_kwds=res_kwds)
        rslt.fit_history = fit_history

        return GEEResultsWrapper(rslt)

    def _handle_constraint(self, mean_params, bcov):
        """
        Expand the parameter estimate `mean_params` and covariance matrix
        `bcov` to the coordinate system of the unconstrained model.

        Parameters
        ----------
        mean_params : array_like
            A parameter vector estimate for the reduced model.
        bcov : array_like
            The covariance matrix of mean_params.

        Returns
        -------
        mean_params : ndarray
            The input parameter vector mean_params, expanded to the
            coordinate system of the full model
        bcov : ndarray
            The input covariance matrix bcov, expanded to the
            coordinate system of the full model
        """

        # The number of variables in the full model
        red_p = len(mean_params)
        full_p = self.constraint.lhs.shape[1]
        mean_params0 = np.r_[mean_params, np.zeros(full_p - red_p)]

        # Get the score vector under the full model.
        save_exog_li = self.exog_li
        self.exog_li = self.constraint.exog_fulltrans_li
        import copy

        save_cached_means = copy.deepcopy(self.cached_means)
        self.update_cached_means(mean_params0)
        _, score = self._update_mean_params()

        if score is None:
            warnings.warn(
                "Singular matrix encountered in GEE score test",
                ConvergenceWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            return None, None

        _, ncov1, cmat = self._covmat()
        scale = self.estimate_scale()
        cmat = cmat / scale**2
        score2 = score[red_p:] / scale
        amat = np.linalg.inv(ncov1)

        bmat_11 = cmat[0:red_p, 0:red_p]
        bmat_22 = cmat[red_p:, red_p:]
        bmat_12 = cmat[0:red_p, red_p:]
        amat_11 = amat[0:red_p, 0:red_p]
        amat_12 = amat[0:red_p, red_p:]

        score_cov = bmat_22 - np.dot(amat_12.T, np.linalg.solve(amat_11, bmat_12))
        score_cov -= np.dot(bmat_12.T, np.linalg.solve(amat_11, amat_12))
        score_cov += np.dot(
            amat_12.T,
            np.dot(
                np.linalg.solve(amat_11, bmat_11), np.linalg.solve(amat_11, amat_12)
            ),
        )

        from scipy.stats.distributions import chi2

        score_statistic = np.dot(score2, np.linalg.solve(score_cov, score2))
        score_df = len(score2)
        # 1 - chi2.cdf(score_statistic, score_df) loses the upper tail
        score_pvalue = chi2.sf(score_statistic, score_df)
        self.score_test_results = {
            "statistic": float(score_statistic),
            "df": score_df,
            "p-value": float(score_pvalue),
        }

        mean_params = self.constraint.unpack_param(mean_params)
        bcov = self.constraint.unpack_cov(bcov)

        self.exog_li = save_exog_li
        self.cached_means = save_cached_means
        self.exog = self.constraint.restore_exog()

        return mean_params, bcov

    def _update_assoc(self, params):
        """
        Update the association parameters
        """

        self.cov_struct.update(params)

    def _margeff_exog(self):
        # The design at which get_margeff evaluates the marginal effects,
        # and the number of equations, one effect per regressor and equation
        return self.exog, 1

    def _derivative_exog(
        self, params, exog, transform="dydx", dummy_idx=None, count_idx=None
    ):
        """
        For computing marginal effects, returns dF(XB) / dX where F(.)
        is the fitted mean.

        transform can be 'dydx', 'dyex', 'eydx', or 'eyex'.

        Not all of these make sense in the presence of discrete regressors,
        but checks are done in the results in get_margeff.
        """
        # This form should be appropriate for group 1 probit, logit,
        # logistic, cloglog, heckprob, xtprobit.
        margeff = self.mean_deriv_exog(exog, params)

        if "ex" in transform:
            margeff *= exog
        if "ey" in transform:
            margeff /= self.predict(params, exog)[:, None]
        if count_idx is not None:
            from statsmodels.discrete.discrete_margins import (
                _get_count_effects,
            )

            margeff = _get_count_effects(
                margeff, exog, count_idx, transform, self, params
            )
        if dummy_idx is not None:
            from statsmodels.discrete.discrete_margins import (
                _get_dummy_effects,
            )

            margeff = _get_dummy_effects(
                margeff, exog, dummy_idx, transform, self, params
            )
        return margeff

    def _qic_penalty(self, params, scale, cov_params):
        """Reduced params, means and trace of the QIC penalty."""

        varfunc = self.family.variance

        if self.constraint is not None:
            # params and cov_params are those of the full model, as in the
            # results. The fit uses the design reduced by the constraint, with
            # params = param0 + lhs0 @ reduced params and lhs0' param0 = 0.
            lhs0 = self.constraint.lhs0
            params = np.dot(lhs0.T, params)
            cov_params = np.dot(lhs0.T, np.dot(cov_params, lhs0))

        means = []
        omega = 0.0
        # omega^-1 is the model-based covariance assuming independence,
        # omega = D' V^-1 D with V = scale * diag(varfunc(mean))

        for i in range(self.num_group):
            lpr = np.dot(self.exog_li[i], params)
            if self.offset_li is not None:
                lpr += self.offset_li[i]
            expval = self.family.link.inverse(lpr)
            means.append(expval)
            dmat = self.mean_deriv(self.exog_li[i], lpr)
            omega += np.dot(dmat.T, dmat / varfunc(expval)[:, None]) / scale

        means = np.concatenate(means)

        return params, means, float(np.trace(np.dot(omega, cov_params)))

    def qic(self, params, scale, cov_params, n_step=1000):
        """
        Returns quasi-information criteria and quasi-likelihood values.

        Parameters
        ----------
        params : array_like
            The GEE estimates of the regression parameters. For a model
            with a constraint, those of the full model, as in the results.
        scale : float
            Estimated scale parameter
        cov_params : array_like
            An estimate of the covariance matrix for the
            model parameters.  Conventionally this is the robust
            covariance matrix. For a model with a constraint, that of the
            parameters of the full model, as in the results.
        n_step : int, optional
            The number of points in the trapezoidal approximation
            to the quasi-likelihood function.

        Returns
        -------
        ql : float
            The quasi-likelihood value
        qic : float
            A QIC that can be used to compare the mean and covariance
            structures of the model.
        qicu : float
            A simplified QIC that can be used to compare mean structures
            but not covariance structures

        Notes
        -----
        The quasi-likelihood used here is obtained by numerically evaluating
        Wedderburn's integral representation of the quasi-likelihood function.
        This approach is valid for all families and  links.  Many other
        packages use analytical expressions for quasi-likelihoods that are
        valid in special cases where the link function is canonical.  These
        analytical expressions may omit additive constants that only depend
        on the data.  Therefore, the numerical values of our QL and QIC values
        will differ from the values reported by other packages.  However only
        the differences between two QIC values calculated for different models
        using the same data are meaningful.  Our QIC should produce the same
        QIC differences as other software. See [Pan2001]_ for details.

        When using the QIC for models with unknown scale parameter, use a
        common estimate of the scale parameter for all models being compared.

        .. versionchanged:: 0.16.0

           The penalty of the QIC uses the model-based information under
           independence, which includes the inverse of the variance function
           of the family.  It was only correct for the Gaussian family.

        .. versionchanged:: 0.16.0

           The quasi-likelihood and the penalty are evaluated at `params`.
           They used the means of the last fit of the model, whatever
           `params` was. For a model with a constraint, QICu counts the
           parameters that the constraint does not fix; such a model
           raised an error.

        References
        ----------
        .. [Pan2001] W. Pan (2001).  Akaike's information criterion in generalized
               estimating equations.  Biometrics (57) 1.
        """

        params, means, trace = self._qic_penalty(params, scale, cov_params)
        varfunc = self.family.variance

        # The quasi-likelihood, use change of variables so the integration is
        # from -1 to 1.
        endog_li = np.concatenate(self.endog_li)
        du = means - endog_li
        qv = np.empty(n_step)
        xv = np.linspace(-0.99999, 1, n_step)
        for i, g in enumerate(xv):
            u = endog_li + (g + 1) * du / 2.0
            vu = varfunc(u)
            qv[i] = -np.sum(du**2 * (g + 1) / vu)
        qv /= 4 * scale

        from scipy.integrate import trapezoid

        ql = float(trapezoid(qv, dx=xv[1] - xv[0]))

        # the number of parameters that are not fixed by a constraint
        qicu = -2 * ql + 2 * len(params)
        qic = -2 * ql + 2 * trace

        return ql, qic, qicu


class _ExpandedMeanModel:
    """
    View of a GEE model whose predict is GLM.predict.

    The predict methods of OrdinalGEE and NominalGEE return the
    probabilities of all categories, with one row per observation. The
    fitted values, the prediction results, and the marginal effects of a
    binary response, use the mean of the expanded design, with one indicator
    row per observation and threshold (OrdinalGEE) or category except the
    largest (NominalGEE), which GLM.predict returns. For other GEE models
    the view behaves as the model.
    """

    def __init__(self, model):
        self._model = model

    def __getattr__(self, name):
        return getattr(self._model, name)

    def predict(self, params, exog=None, *args, **kwargs):
        return GLM.predict(self._model, params, exog, *args, **kwargs)


class _ExpandedMeanResults:
    """
    View of GEE results whose model is an _ExpandedMeanModel.
    """

    def __init__(self, results):
        self._results = results
        self.model = _ExpandedMeanModel(results.model)

    def __getattr__(self, name):
        return getattr(self._results, name)


class GEEResults(GLMResults):

    __doc__ = (
        "This class summarizes the fit of a marginal regression model "
        "using GEE.\n"
        """
    .. deprecated:: 0.16.0

       The argument ``regularized`` is not used. It will be removed after
       statsmodels 0.18 is released.
""" + _gee_results_doc
    )

    def __init__(
        self,
        model,
        params,
        cov_params,
        scale,
        cov_type="robust",
        use_t=False,
        regularized=None,
        **kwds,
    ):

        if regularized is not None:
            warnings.warn(
                "regularized is not used and is deprecated. It will be removed "
                "after statsmodels 0.18 is released.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        cov_type = string_like(cov_type, "cov_type", options=_COV_TYPES)
        super().__init__(
            model, params, normalized_cov_params=cov_params, scale=scale, use_t=use_t
        )

        # not added by super
        self.df_resid = model.df_resid
        self.df_model = model.df_model
        self.family = model.family
        # t inference uses clusters, not observations
        self.df_resid_inference = model.num_group - (model.nobs - model.df_resid)

        attr_kwds = kwds.pop("attr_kwds", {})
        self.__dict__.update(attr_kwds)

        # we do not do this if the cov_type has already been set
        # subclasses can set it through attr_kwds
        if not (hasattr(self, "cov_type") and hasattr(self, "cov_params_default")):
            self.cov_type = cov_type  # keep alias
            if cov_type == "robust":
                cov = self.cov_robust
            elif cov_type == "naive":
                cov = self.cov_naive
            elif cov_type == "bias_reduced":
                cov = self.cov_robust_bc
            elif cov_type == "kauermann_carroll":
                cov = self.cov_robust_kc
            elif cov_type == "fay_graubard":
                cov = self.cov_robust_fg
            elif cov_type == "morel_bokossa_neerchal":
                cov = self.cov_robust_mbn

            self.cov_params_default = cov

    @cached_data
    def mu(self):
        """
        The fitted mean of ``model.endog``.

        For ``OrdinalGEE`` these are the probabilities ``P(y > c)`` of the
        thresholds ``c``, and for ``NominalGEE`` the probabilities of the
        categories except the largest one, with one value per observation
        and threshold or category, in the order of the rows of
        ``model.endog``. ``predict`` returns the probabilities of all
        categories, with one row per observation.
        """
        return GLM.predict(self.model, self.params)

    def get_prediction(
        self,
        exog=None,
        exposure=None,
        offset=None,
        transform=True,
        which=None,
        average=False,
        agg_weights=None,
        row_labels=None,
    ):
        # The predictions are those of the mean of the expanded design, as
        # mu, also for NominalGEE, whose predict returns the probabilities
        # of all categories
        return GLMResults.get_prediction(
            _ExpandedMeanResults(self),
            exog=exog,
            exposure=exposure,
            offset=offset,
            transform=transform,
            which=which,
            average=average,
            agg_weights=agg_weights,
            row_labels=row_labels,
        )

    get_prediction.__doc__ = GLMResults.get_prediction.__doc__

    @cache_readonly
    def resid(self):
        """
        The response residuals.
        """
        return self.resid_response

    def standard_errors(self, cov_type="robust"):
        """
        This is a convenience function that returns the standard
        errors for any covariance type.  The value of `bse` is the
        standard errors for whichever covariance type is specified as
        an argument to `fit` (defaults to "robust").

        Parameters
        ----------
        cov_type : {"robust", "naive", "bias_reduced", "kauermann_carroll", \
"fay_graubard", "morel_bokossa_neerchal"}, optional
            Determines the covariance used to compute standard errors.
            Defaults to "robust". The case is ignored.

        Returns
        -------
        ndarray
            The standard errors of the parameter estimates.

        Raises
        ------
        ValueError
            If `cov_type` is not one of the values above, or if the
            covariance is not available. "bias_reduced", "kauermann_carroll",
            "fay_graubard" and "morel_bokossa_neerchal" are only computed by
            a fit with that `cov_type`.
        """

        # Check covariance_type
        covariance_type = cov_type.lower()
        allowed_covariances = [
            "robust",
            "naive",
            "bias_reduced",
            "kauermann_carroll",
            "fay_graubard",
            "morel_bokossa_neerchal",
        ]
        if covariance_type not in allowed_covariances:
            msg = "GEE: `covariance_type` must be one of " + ", ".join(
                allowed_covariances
            )
            raise ValueError(msg)

        if covariance_type == "robust":
            return np.sqrt(np.diag(self.cov_robust))
        elif covariance_type == "naive":
            return np.sqrt(np.diag(self.cov_naive))
        elif covariance_type == "bias_reduced":
            if self.cov_robust_bc is None:
                raise ValueError("GEE: `bias_reduced` covariance not available")
            return np.sqrt(np.diag(self.cov_robust_bc))
        elif covariance_type == "kauermann_carroll":
            if getattr(self, "cov_robust_kc", None) is None:
                raise ValueError("GEE: `kauermann_carroll` covariance not available")
            return np.sqrt(np.diag(self.cov_robust_kc))
        elif covariance_type == "fay_graubard":
            if getattr(self, "cov_robust_fg", None) is None:
                raise ValueError("GEE: `fay_graubard` covariance not available")
            return np.sqrt(np.diag(self.cov_robust_fg))
        elif covariance_type == "morel_bokossa_neerchal":
            if getattr(self, "cov_robust_mbn", None) is None:
                raise ValueError(
                    "GEE: `morel_bokossa_neerchal` covariance not available"
                )
            return np.sqrt(np.diag(self.cov_robust_mbn))

    # Need to override to allow for different covariance types.
    @cache_readonly
    def bse(self):
        return self.standard_errors(self.cov_type)

    def score_test(self):
        """
        Return the results of a score test for a linear constraint.

        Returns
        -------
        dict
            A dictionary containing the p-value ("p-value"), the test
            statistic ("statistic") and the degrees of freedom ("df") of the
            score test.

        Raises
        ------
        ValueError
            If the model was not fit with a constraint.

        Notes
        -----
        See also GEE.compare_score_test for an alternative way to perform
        a score test.  GEEResults.score_test is more general, in that it
        supports testing arbitrary linear equality constraints.   However
        GEE.compare_score_test might be easier to use when comparing
        two explicit models.

        References
        ----------
        Xu Guo and Wei Pan (2002). "Small sample performance of the score
        test in GEE".
        http://www.sph.umn.edu/faculty1/wp-content/uploads/2012/11/rr2002-013.pdf
        """

        if not hasattr(self.model, "score_test_results"):
            msg = "score_test on results instance only available when "
            msg += " model was fit with constraints"
            raise ValueError(msg)

        return self.model.score_test_results

    @cache_readonly
    def resid_split(self):
        """
        Returns the residuals, the endogenous data minus the fitted
        values from the model.  The residuals are returned as a list
        of arrays containing the residuals for each cluster.
        """
        sresid = []
        for v in self.model.group_labels:
            ii = self.model.group_indices[v]
            sresid.append(self.resid[ii])
        return sresid

    @cache_readonly
    def resid_centered(self):
        """
        Returns the residuals centered within each group.
        """
        cresid = self.resid.copy()
        for v in self.model.group_labels:
            ii = self.model.group_indices[v]
            cresid[ii] -= cresid[ii].mean()
        return cresid

    @cache_readonly
    def resid_centered_split(self):
        """
        Returns the residuals centered within each group.  The
        residuals are returned as a list of arrays containing the
        centered residuals for each cluster.
        """
        sresid = []
        for v in self.model.group_labels:
            ii = self.model.group_indices[v]
            sresid.append(self.centered_resid[ii])
        return sresid

    def qic(self, scale=None, n_step=1000):
        """
        Returns the QIC and QICu information criteria.

        Parameters
        ----------
        scale : float, optional
            The scale parameter. If None, the scale estimate of the fit is
            used and a ``ModelWarning`` is issued, since QIC values obtained
            with different scale estimates cannot be compared.
        n_step : int, optional
            The number of points in the trapezoidal approximation to the
            quasi-likelihood function.

        Returns
        -------
        qic : float
            The QIC, which compares the mean and the covariance structures.
        qicu : float
            The QICu, which only compares the mean structures.

        See Also
        --------
        GEE.qic : The quasi-likelihood and the two criteria.
        """

        # It is easy to forget to set the scale parameter.  Sometimes
        # this is intentional, so we warn.
        if scale is None:
            warnings.warn(
                "QIC values obtained using scale=None are not "
                "appropriate for comparing models",
                ModelWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        if scale is None:
            scale = self.scale

        _, qic, qicu = self.model.qic(
            self.params, scale, self.cov_params(), n_step=n_step
        )

        return qic, qicu

    def cic(self, scale=None):
        """
        Return the correlation information criterion (CIC).

        Parameters
        ----------
        scale : float, optional
            The scale parameter. If None, the scale estimate of the fit is
            used and a ``ModelWarning`` is issued, since CIC values obtained
            with different scale estimates cannot be compared.

        Returns
        -------
        float
            The CIC. Smaller values indicate a better working correlation
            structure.

        See Also
        --------
        GEEResults.qic : The QIC and QICu information criteria.

        Notes
        -----
        The CIC of [HinWang2009]_ is :math:`\\mathrm{tr}(\\Omega_I V_R)`, where
        :math:`\\Omega_I` is the model-based information of the mean
        parameters under working independence and :math:`V_R` is the robust
        covariance matrix of the fit, whatever ``cov_type`` is. It is half
        the penalty of the QIC and does not contain the quasi-likelihood.
        Compare models that have the same mean structure and differ in the
        working correlation, using a common scale parameter.

        .. versionadded:: 0.16.0

        References
        ----------
        .. [HinWang2009] L.-Y. Hin and Y.-G. Wang (2009).  Working-correlation-
               structure identification in generalized estimating equations.
               Statistics in Medicine 28 (4), 642-658.
        """

        if scale is None:
            warnings.warn(
                "CIC values obtained using scale=None are not "
                "appropriate for comparing models",
                ModelWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            scale = self.scale

        _, _, trace = self.model._qic_penalty(self.params, scale, self.cov_robust)

        return trace

    def get_influence(self):
        """
        Get an instance of GEEInfluence with cluster deletion diagnostics.

        Returns
        -------
        GEEInfluence
            The leverage of each group and the one-step change in the
            parameters, and Cook's distance, from deleting each group.

        See Also
        --------
        statsmodels.stats.outliers_influence.GEEInfluence
            The diagnostics and their definitions.

        Notes
        -----
        .. versionchanged:: 0.16.0

           Returns a ``GEEInfluence`` instance. Before, the method was
           inherited from ``GLMResults`` and raised a ``TypeError``.
        """
        from statsmodels.stats.outliers_influence import GEEInfluence

        return GEEInfluence(self)

    # FIXME: alias to be removed, temporary backwards compatibility
    split_resid = resid_split
    centered_resid = resid_centered
    split_centered_resid = resid_centered_split

    @Appender(_plot_added_variable_doc % {"extra_params_doc": ""})
    def plot_added_variable(
        self,
        focus_exog,
        resid_type=None,
        use_glm_weights=True,
        fit_kwargs=None,
        ax=None,
    ):

        from statsmodels.graphics.regressionplots import plot_added_variable

        fig = plot_added_variable(
            self,
            focus_exog,
            resid_type=resid_type,
            use_glm_weights=use_glm_weights,
            fit_kwargs=fit_kwargs,
            ax=ax,
        )

        return fig

    @Appender(_plot_partial_residuals_doc % {"extra_params_doc": ""})
    def plot_partial_residuals(self, focus_exog, ax=None):

        from statsmodels.graphics.regressionplots import plot_partial_residuals

        return plot_partial_residuals(self, focus_exog, ax=ax)

    @Appender(_plot_ceres_residuals_doc % {"extra_params_doc": ""})
    def plot_ceres_residuals(self, focus_exog, frac=0.66, cond_means=None, ax=None):

        from statsmodels.graphics.regressionplots import plot_ceres_residuals

        return plot_ceres_residuals(
            self, focus_exog, frac, cond_means=cond_means, ax=ax
        )

    def conf_int(self, alpha=0.05, cov_type=None):
        """
        Returns confidence intervals for the fitted parameters.

        Parameters
        ----------
        alpha : float, optional
             The `alpha` level for the confidence interval.  i.e., The
             default `alpha` = .05 returns a 95% confidence interval.
        cov_type : {"robust", "naive", "bias_reduced", "kauermann_carroll", \
"fay_graubard", "morel_bokossa_neerchal"}, optional
             The covariance type used for computing standard errors. If
             None, the `cov_type` of the fit is used. See `GEE` and
             `standard_errors` for details.

        Returns
        -------
        ndarray or DataFrame
            The lower and upper limits in the two columns, one row per
            parameter. A DataFrame if the data of the model are pandas
            objects.

        Notes
        -----
        The confidence interval is based on the t distribution with
        ``df_resid_inference`` degrees of freedom if ``use_t`` is True,
        and on the normal distribution otherwise.
        """
        # super does not allow to specify cov_type and method is not
        # implemented,
        # FIXME: remove this method here
        if cov_type is None:
            bse = self.bse
        else:
            bse = self.standard_errors(cov_type=cov_type)
        params = self.params
        if self.use_t:
            q = stats.t.ppf(1 - alpha / 2, self.df_resid_inference)
        else:
            q = stats.norm.ppf(1 - alpha / 2)

        lower = params - q * bse
        upper = params + q * bse
        return np.asarray(lzip(lower, upper))

    def summary(self, yname=None, xname=None, title=None, alpha=0.05):
        """
        Summarize the GEE regression results

        Parameters
        ----------
        yname : str, optional
            The name of the endogenous variable. Default is the name in the
            model.
        xname : list of str, optional
            Names for the exogenous variables. Default is the names in the
            model. Must match the number of parameters in the model
        title : str, optional
            Title for the top table. If not None, then this replaces
            the default title
        alpha : float, optional
            significance level for the confidence intervals

        Returns
        -------
        Summary
            this holds the summary tables and text, which can be
            printed or converted to various output formats.

        See Also
        --------
        statsmodels.iolib.summary.Summary : class to hold summary results

        Notes
        -----
        .. versionchanged:: 0.16.0

           The names of the offset and of the exposure are shown if the model
           has them.
        """
        from statsmodels.iolib.summary2 import _offset_exposure_items

        top_left = [
            ("Dep. Variable:", None),
            ("Model:", None),
            ("Method:", ["Generalized"]),
            ("", ["Estimating Equations"]),
            ("Family:", [self.model.family.__class__.__name__]),
            ("Dependence structure:", [self.model.cov_struct.__class__.__name__]),
            ("Date:", None),
            (
                "Covariance type: ",
                [
                    self.cov_type,
                ],
            ),
        ]
        top_left.extend(
            (label, [name]) for label, name in _offset_exposure_items(self.model)
        )

        NY = [len(y) for y in self.model.endog_li]

        top_right = [
            ("No. Observations:", [sum(NY)]),
            ("No. clusters:", [len(self.model.endog_li)]),
            ("Min. cluster size:", [min(NY)]),
            ("Max. cluster size:", [max(NY)]),
            ("Mean cluster size:", [f"{np.mean(NY):.1f}"]),
            ("Num. iterations:", ["{:d}".format(len(self.fit_history["params"]))]),
            ("Scale:", [f"{self.scale:.3f}"]),
            ("Time:", None),
        ]

        # The skew and kurtosis of the residuals, kept for a summary after
        # remove_data(), which deletes the residuals
        def _resid_moments():
            resid = self.resid
            centered = self.centered_resid
            return (
                stats.skew(resid),
                stats.kurtosis(resid),
                stats.skew(centered),
                stats.kurtosis(centered),
            )

        skew1, kurt1, skew2, kurt2 = self._summary_cache(
            "resid_moments", _resid_moments
        )

        diagn_left = [
            ("Skew:", [f"{skew1:12.4f}"]),
            ("Centered skew:", [f"{skew2:12.4f}"]),
        ]

        diagn_right = [
            ("Kurtosis:", [f"{kurt1:12.4f}"]),
            ("Centered kurtosis:", [f"{kurt2:12.4f}"]),
        ]

        if title is None:
            title = self.model.__class__.__name__ + " " + "Regression Results"

        # Override the exog variable names if xname is provided as an
        # argument.
        if xname is None:
            xname = self.model.exog_names

        if yname is None:
            yname = self.model.endog_names

        # Create summary table instance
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
        smry.add_table_2cols(
            self,
            gleft=diagn_left,
            gright=diagn_right,
            yname=yname,
            title="",
        )

        return smry

    def get_margeff(
        self, at="overall", method="dydx", atexog=None, dummy=False, count=False
    ):
        """
        Get marginal effects of the fitted model

        .. versionchanged:: 0.16.0

           P-values and confidence intervals follow ``use_t`` of the results.

        .. versionchanged:: 0.16.0

           ``dummy=True`` and ``count=True`` are available for a binary
           ``OrdinalGEE`` or ``NominalGEE`` without an offset. They raised
           ``NotImplementedError``, because these models had an offset of
           zeros when none was given; their ``offset`` is now None.

        .. versionchanged:: 0.16.0

           For a ``NominalGEE`` with more than two categories, the marginal
           effects are those of the probabilities of all categories, with
           one column per category, as for ``MNLogit``. They raised
           ``NotImplementedError``. They are not available for such a model
           with an offset.

        .. versionchanged:: 0.16.0

           For an ``OrdinalGEE`` with more than two categories, the marginal
           effects are those of the probabilities of all categories, with
           one column per category, as for ``OrderedModel``. They had rows
           for the indicators of the thresholds, and the effect of a
           covariate was the derivative of ``P(y > c)`` averaged over the
           thresholds ``c``. They are not available for such a model with an
           offset.

        .. versionchanged:: 0.16.0

           A model with an ``offset`` raises ``NotImplementedError`` if the
           marginal effects depend on the offset. The offset was ignored, so
           that these effects were those of an offset of zero. The effects
           that do not depend on it are still available: "dydx" and "dyex"
           with an identity link, and "eydx" and "eyex" with a log link.

        Parameters
        ----------
        at : {"overall", "mean", "median", "zero", "all"}, optional
            Options are:

            - 'overall', The average of the marginal effects at each
              observation.
            - 'mean', The marginal effects at the mean of each regressor.
            - 'median', The marginal effects at the median of each regressor.
            - 'zero', The marginal effects at zero for each regressor.
            - 'all', The marginal effects at each observation. If `at` is 'all'
              only margeff will be available.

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
            for discrete variables.
        atexog : dict or ndarray, optional
            Optionally, you can provide the exogenous variables over which to
            get the marginal effects.  A dictionary maps the zero-indexed
            column number to the value, or the values, of that column. An
            ndarray with the same number of columns as exog replaces exog.
            Default is None for all independent variables less the constant.
        dummy : bool, optional
            If False, treats binary variables (if present) as continuous.  This
            is the default.  Else if True, treats binary variables as
            changing from 0 to 1.  Note that any variable that is either 0 or 1
            is treated as binary.  Each binary variable is treated separately
            for now.
        count : bool, optional
            If False, treats count variables (if present) as continuous.  This
            is the default.  Else if True, the marginal effect is half the
            change in the prediction when the variable changes from its value
            minus one to its value plus one.

        Returns
        -------
        GEEMargins
            The marginal effects instance corresponding to the input options.

        Notes
        -----
        When using after Poisson, returns the expected number of events
        per period, assuming that the model is loglinear.

        If the model was fit with ``use_t=True``, p-values and confidence
        intervals use the t distribution with ``df_resid_inference``
        degrees of freedom, as for the parameters.
        """
        if np.any(self.model.offset):
            # The offset cancels in changes of a linear mean, and in changes
            # of the log of an exponential mean
            link = self.model.family.link
            no_effect = Log if "ey" in str(method).lower() else Identity
            if not isinstance(link, no_effect):
                raise NotImplementedError("Margins with offset are not available.")

        if self.model.constraint is not None:
            warnings.warn(
                "marginal effects ignore constraints",
                ValueWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        return GEEMargins(self, (at, method, atexog, dummy, count))

    def plot_isotropic_dependence(self, ax=None, xpoints=10, min_n=50):
        """
        Create a plot of the pairwise products of within-group
        residuals against the corresponding time differences.  This
        plot can be used to assess the possible form of an isotropic
        covariance structure.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            An axes on which to draw the graph.  If None, new
            figure and axes objects are created
        xpoints : int or array_like, optional
            If scalar, the number of points equally spaced points on
            the time difference axis used to define bins for
            calculating local means.  If an array, the specific points
            that define the bins.
        min_n : int, optional
            The minimum sample size in a bin for the mean residual
            product to be included on the plot.

        Returns
        -------
        matplotlib.figure.Figure
            The figure that contains `ax`, or a new figure if `ax` is None.
        """

        from statsmodels.graphics import utils as gutils

        resid = self.model.cluster_list(self.resid)
        time = self.model.cluster_list(self.model.time)

        # All within-group pairwise time distances (xdt) and the
        # corresponding products of scaled residuals (xre).
        xre, xdt = [], []
        for re, ti in zip(resid, time, strict=True):
            ix = np.tril_indices(re.shape[0], 0)
            re = re[ix[0]] * re[ix[1]] / self.scale**2
            xre.append(re)
            dists = np.sqrt(((ti[ix[0], :] - ti[ix[1], :]) ** 2).sum(1))
            xdt.append(dists)

        xre = np.concatenate(xre)
        xdt = np.concatenate(xdt)

        if ax is None:
            fig, ax = gutils.create_mpl_ax(ax)
        else:
            fig = ax.get_figure()

        # Convert to a correlation
        ii = np.flatnonzero(xdt == 0)
        v0 = np.mean(xre[ii])
        xre /= v0

        # Use the simple average to smooth, since fancier smoothers
        # that trim and downweight outliers give biased results (we
        # need the actual mean of a skewed distribution).
        if np.isscalar(xpoints):
            xpoints = np.linspace(0, max(xdt), xpoints)
        dg = np.digitize(xdt, xpoints)
        dgu = np.unique(dg)
        hist = np.asarray([np.sum(dg == k) for k in dgu])
        ii = np.flatnonzero(hist >= min_n)
        dgu = dgu[ii]
        dgy = np.asarray([np.mean(xre[dg == k]) for k in dgu])
        dgx = np.asarray([np.mean(xdt[dg == k]) for k in dgu])

        ax.plot(dgx, dgy, "-", color="orange", lw=5)
        ax.set_xlabel("Time difference")
        ax.set_ylabel("Product of scaled residuals")

        return fig

    def sensitivity_params(self, dep_params_first, dep_params_last, num_steps):
        """
        Refits the GEE model using a sequence of values for the
        dependence parameters.

        Parameters
        ----------
        dep_params_first : float or ndarray
            The first dep_params in the sequence
        dep_params_last : float or ndarray
            The last dep_params in the sequence
        num_steps : int
            The number of dep_params in the sequence

        Returns
        -------
        results : list of GEEResultsWrapper
            The GEEResults objects resulting from the fits.
        """

        model = self.model

        import copy

        cov_struct = copy.deepcopy(self.model.cov_struct)

        # We are fixing the dependence structure in each run.
        update_dep = model.update_dep
        model.update_dep = False

        dep_params = []
        results = []
        for x in np.linspace(0, 1, num_steps):

            dp = x * dep_params_last + (1 - x) * dep_params_first
            dep_params.append(dp)

            model.cov_struct = copy.deepcopy(cov_struct)
            model.cov_struct.dep_params = dp
            rslt = model.fit(
                start_params=self.params,
                ctol=self.ctol,
                params_niter=self.params_niter,
                first_dep_update=self.first_dep_update,
                cov_type=self.cov_type,
            )
            results.append(rslt)

        model.update_dep = update_dep

        return results

    # FIXME: alias to be removed, temporary backwards compatibility
    params_sensitivity = sensitivity_params


class GEEResultsWrapper(lm.RegressionResultsWrapper):
    # GEEResults inherits from GLMResults
    _attrs = wrap.union_dicts(
        GLMResultsWrapper._attrs,
        {
            "centered_resid": "rows",
            "resid_centered": "rows",
            "cov_naive": "cov",
            "cov_robust": "cov",
            "cov_robust_bc": "cov",
            "cov_robust_kc": "cov",
            "cov_robust_fg": "cov",
            "cov_robust_mbn": "cov",
        },
    )
    _wrap_attrs = wrap.union_dicts(lm.RegressionResultsWrapper._wrap_attrs, _attrs)
    _methods = {"standard_errors": "columns"}
    _wrap_methods = wrap.union_dicts(
        lm.RegressionResultsWrapper._wrap_methods, _methods
    )


wrap.populate_wrapper(GEEResultsWrapper, GEEResults)


class _MulticategoryGEEResults(GEEResults):
    """
    Methods shared by the results of OrdinalGEE and NominalGEE.
    """

    def _transform_predict_exog(self, exog, transform=True):
        # The exog of predict has the columns of the data used to create the
        # model, not those of the expanded design. With one covariate, a 1d
        # exog is a column, as for other models whose exog has one column,
        # unless it is a row of the expanded design, which predict still takes.
        if (
            np.ndim(exog) == 1
            and np.shape(self.model.exog_orig)[1] == 1
            and not self.model._is_expanded_exog(exog, "mean")
        ):
            if isinstance(exog, pd.Series):
                exog = exog.to_frame()
            else:
                exog = np.asarray(exog)[:, None]
        return super()._transform_predict_exog(exog, transform=transform)

    def _exog_offset_means(self):
        # The means of the covariates and of the offset over the observations
        # used in the fit, for plot_distribution. The offset is None if the
        # model has none.
        exog, offset = self.model._exog_fit()
        exog = array_like(exog, "exog", ndim=2)
        if offset is not None:
            offset = array_like(offset, "offset", ndim=1).mean()
        return exog.mean(0), offset


def _drop_scale_params_doc(doc):
    # OrdinalGEE.fit and NominalGEE.fit have no ddof_scale, scaling_factor
    # and scale, which are documented in this order before use_t
    start = doc.index("    ddof_scale :")
    end = doc.index("    use_t :")
    return doc[:start] + doc[end:]


_gee_multicategory_fit_doc = _drop_scale_params_doc(_gee_fit_doc)


class _MulticategoryGEE:
    """
    Methods shared by OrdinalGEE and NominalGEE.

    The data of these models are an expanded design with ``ncut`` rows per
    observation. ``predict`` takes the covariates of the data used to create
    the model, with one row per observation.
    """

    def __setstate__(self, state):
        super().__setstate__(state)
        # Models pickled by statsmodels 0.15 did not store ncut (OrdinalGEE),
        # and had an offset of zeros if none was given
        if "ncut" not in state:
            self.ncut = len(self.endog_values) - 1
        if self.offset_orig is None and self.offset is not None:
            self.offset = None
            self._has_offset = False

    def _set_data_orig(self, kwargs):
        if "model_spec" in kwargs:
            # The data of the model are the expanded design. The data of the
            # design used to create the model keep the formula, which
            # transforms the exog of predict, and build it again when a
            # pickle is loaded
            self.data_orig = handle_data(
                self.endog_orig,
                self.exog_orig,
                model_spec=kwargs["model_spec"],
                formula=kwargs.get("formula"),
            )

    @classmethod
    @Appender(GEE.from_formula.__doc__)
    def from_formula(cls, *args, **kwargs):
        advance_eval_env(kwargs)
        model = super().from_formula(*args, **kwargs)
        # The data frame builds the formula of the design again when a
        # pickle is loaded
        model.data_orig.frame = model.data.frame
        return model

    @property
    def model_spec(self):
        """
        The formula specification of the design used to create the model.

        It is None if the model was not created from a formula.

        .. versionadded:: 0.16.0
        """
        data_orig = getattr(self, "data_orig", None)
        return getattr(data_orig, "model_spec", None)

    def _exog_orig_names(self):
        # The names of the covariates of the data used to create the model
        if isinstance(self.exog_orig, pd.DataFrame):
            return list(self.exog_orig.columns)
        return [f"x{k:d}" for k in range(1, np.shape(self.exog_orig)[1] + 1)]

    def _exog_fit(self):
        # The covariates and the offset of the observations used in the fit,
        # with one row per observation, without those whose rows of the
        # expanded design were dropped as missing
        keep = np.ones(np.shape(self.exog_orig)[0], dtype=bool)
        nan_idx = getattr(self.data, "missing_row_idx", None)
        if nan_idx is not None:
            keep[np.asarray(nan_idx, dtype=np.intp) // self.ncut] = False
        exog = np.asarray(self.exog_orig)[keep]
        offset = None
        if self.offset_orig is not None:
            offset = np.asarray(self.offset_orig)[keep]
        return exog, offset

    def _predict_exog(self, params, exog, offset, k_params):
        # The validated covariates, parameters and offset of predict. Without
        # exog, those of the observations used in the fit.
        k_exog = np.shape(self.exog_orig)[1]
        if exog is None:
            exog, offset_fit = self._exog_fit()
            if offset is None:
                offset = offset_fit
        exog = array_like(exog, "exog", ndim=2, shape=(None, k_exog))
        params = array_like(params, "params", ndim=1, shape=(k_params,))
        if offset is not None and np.ndim(offset) == 0:
            # A scalar offset is used for all observations, as in GLM.predict
            offset = np.full(exog.shape[0], offset)
        offset = array_like(
            offset, "offset", ndim=1, shape=(exog.shape[0],), optional=True
        )
        return params, exog, offset

    def _predict_stacked(self, params, exog, exposure, offset, which):
        """
        The stacked predictions of statsmodels 0.15, with a FutureWarning.

        predict was GLM.predict of the design with ``ncut`` rows per
        observation. Returns None unless the arguments are those of that
        predict.
        """
        ncut = self.ncut
        k_exog = np.shape(self.exog_orig)[1]
        stacked_offset = False
        if exog is None and offset is not None and np.ndim(offset) == 1:
            # one value for each row of the expanded design, or one for all
            nrows = self.exog.shape[0]
            stacked_offset = len(offset) in (1, nrows) and len(offset) != nrows // ncut

        use_exposure = exposure is not None and isinstance(self.family.link, Log)
        if exog is not None:
            if not self._is_expanded_exog(exog, which):
                return None
            what, instead = (
                "the design matrix with ncut rows per observation as exog",
                f"Pass exog with one row per observation and {k_exog} columns.",
            )
        elif which == "var_unscaled":
            what, instead = (
                "which='var_unscaled'",
                "Compute p * (1 - p) from the probabilities p that predict returns.",
            )
        elif stacked_offset:
            what, instead = (
                "an offset with one value for each row of the expanded design",
                "Pass a scalar or one value per observation.",
            )
        elif use_exposure:
            what, instead = "exposure", "Pass offset=np.log(exposure)."
        else:
            return None

        warnings.warn(
            f"Passing {what} to predict is deprecated and will raise a "
            "ValueError in statsmodels 0.18. The values of the indicators of "
            f"the expanded design are returned as a 1d array. {instead}",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return GLM.predict(
            self,
            params,
            exog=exog,
            exposure=exposure,
            offset=offset,
            which=which,
        )

    def _margeff_exog(self):
        # A binary response has one indicator row per observation, and its
        # marginal effects are those of the mean of the expanded design, as
        # for a binomial GEE. With more categories the marginal effects are
        # those of the probabilities of all categories, evaluated on the
        # original covariates, as for MNLogit and OrderedModel.
        if self.ncut == 1:
            return super()._margeff_exog()
        if self.offset is not None:
            raise NotImplementedError("Margins with offset are not available.")
        exog, _ = self._exog_fit()
        return array_like(exog, "exog", ndim=2), self.ncut + 1

    def _qic_penalty(self, params, scale, cov_params):
        """Reduced params, means and trace of the QIC penalty."""
        params, means, _ = super()._qic_penalty(params, scale, cov_params)
        if self.constraint is not None:
            lhs0 = self.constraint.lhs0
            cov_params = np.dot(lhs0.T, np.dot(cov_params, lhs0))

        # Independence is that of the observations. The indicators of one
        # observation have the multinomial covariance.
        independence = self._independence()
        independence.initialize(self)
        weights_li = getattr(self, "weights_li", None)
        stops = np.cumsum([len(y) for y in self.endog_li])[:-1]
        omega = 0.0
        for i, expval in enumerate(np.split(means, stops)):
            lpr = np.dot(self.exog_li[i], params)
            if self.offset_li is not None:
                lpr += self.offset_li[i]
            dmat = self.mean_deriv(self.exog_li[i], lpr)
            vinv_d = independence.covariance_matrix_solve(expval, i, None, (dmat,))[0]
            if weights_li is not None:
                dmat = dmat * weights_li[i][:, None]
            omega += np.dot(dmat.T, vinv_d) / scale

        return params, means, float(np.trace(np.dot(omega, cov_params)))

    def qic(self, params, scale, cov_params, n_step=1000):
        """
        Returns quasi-information criteria and quasi-likelihood values.

        Parameters
        ----------
        params : array_like
            The GEE estimates of the regression parameters. For a model
            with a constraint, those of the full model, as in the results.
        scale : float
            The scale parameter, 1 for the multinomial distribution.
        cov_params : array_like
            An estimate of the covariance matrix for the
            model parameters.  Conventionally this is the robust
            covariance matrix. For a model with a constraint, that of the
            parameters of the full model, as in the results.
        n_step : int, optional
            Not used. The quasi-likelihood has a closed form.

        Returns
        -------
        ql : float
            The quasi-likelihood value
        qic : float
            A QIC that can be used to compare the mean and covariance
            structures of the model.
        qicu : float
            A simplified QIC that can be used to compare mean structures
            but not covariance structures

        Notes
        -----
        The quasi-likelihood is the multinomial log-likelihood of the
        observations, divided by `scale`, and the penalty of the QIC uses
        the model-based information under independence of the observations.
        The indicators of one observation are dependent.

        .. versionchanged:: 0.16.0

           The indicators of one observation were treated as independent
           binary observations, in the quasi-likelihood and in the penalty.
           The criteria of responses with more than two categories differ.
        """
        params, means, trace = self._qic_penalty(params, scale, cov_params)

        # one column for each category, one row for each observation
        endog = np.reshape(np.concatenate(self.endog_li), (-1, self.ncut))
        endog = self._category_values(endog)
        probs = self._category_values(np.reshape(means, (-1, self.ncut)))
        llobs = special.xlogy(endog, probs).sum(1)
        weights_li = getattr(self, "weights_li", None)
        if weights_li is not None:
            llobs = llobs * np.concatenate(weights_li)[:: self.ncut]
        ql = float(llobs.sum() / scale)

        # the number of parameters that are not fixed by a constraint
        qicu = -2 * ql + 2 * len(params)
        qic = -2 * ql + 2 * trace

        return ql, qic, qicu


class OrdinalGEE(_MulticategoryGEE, GEE):

    __doc__ = (
        "    Ordinal Response Marginal Regression Model using GEE\n"
        + _gee_init_doc
        % {
            "extra_params": base._missing_param_doc,
            "family_doc": _gee_ordinal_family_doc,
            "example": _gee_ordinal_example,
            "notes": _gee_nointercept
            + """
    .. versionchanged:: 0.16.0

       ``constraint``, ``dep_data``, ``update_dep`` and ``weights`` are
       used. ``constraint`` and ``dep_data`` were passed on as other
       arguments of GEE, and ``update_dep`` and ``weights`` were ignored.

    .. versionchanged:: 0.16.0

       ``from_formula`` drops the rows with missing values from the
       groups, time, offset, weights and dependence data, as from the
       response and the covariates. Data with missing values raised a
       ``ValueError``.

    .. versionchanged:: 0.16.0

       A 1d ``time`` is accepted, as documented. It raised an
       ``IndexError``.

    .. versionchanged:: 0.16.0

       A 1d ``exog`` is used as one covariate, as in GEE. It raised an
       ``IndexError``.

    .. versionchanged:: 0.16.0

       ``fit`` returns None with a ``ConvergenceWarning`` when the
       parameters cannot be estimated, as ``NominalGEE.fit`` does. It
       raised an ``AttributeError``.

    .. versionchanged:: 0.16.0

       Complex ``exog`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    .. versionchanged:: 0.16.0

       The values of the response in the names of the threshold
       parameters have one decimal, or as many as are needed to tell them
       apart. With one decimal, values such as 1.0 and 1.04 gave the same
       name.

    .. deprecated:: 0.16.0

       A ``time`` with more than two dimensions, whose trailing dimensions
       have length 1, and ``weights`` of ones that are not a 1d array give a
       ``FutureWarning``. The trailing dimensions are dropped and the weights
       are ignored. They will raise a ``ValueError`` after statsmodels 0.18
       is released.
""",
        }
    )

    def __init__(
        self,
        endog,
        exog,
        groups,
        time=None,
        family=None,
        cov_struct=None,
        missing="none",
        offset=None,
        dep_data=None,
        constraint=None,
        update_dep=True,
        weights=None,
        **kwargs,
    ):
        update_dep = bool_like(update_dep, "update_dep")
        from statsmodels.base.data import _match_extra_rows

        # before endog is expanded to one row for each category
        extras = _match_extra_rows(
            type(self).__name__,
            endog,
            {
                "groups": groups,
                "time": time,
                "offset": offset,
                "weights": weights,
                "dep_data": dep_data,
            },
            kwargs,
        )
        groups, time = extras["groups"], extras["time"]
        offset, weights = extras["offset"], extras["weights"]
        dep_data = extras["dep_data"]
        weights = _drop_unit_weights(weights)
        weights = array_like(weights, "weights", ndim=1, optional=True)
        dep_data = array_like(dep_data, "dep_data", dtype=None, maxdim=2, optional=True)
        # An offset with one column, such as df[["off"]], is used as a 1d
        # array, as weights are
        if np.shape(offset)[1:] == (1,):
            offset = array_like(offset, "offset", ndim=1)
        groups, time, offset, dep_data, weights = _drop_formula_missing(
            kwargs.pop("missing_idx", None), groups, time, offset, dep_data, weights
        )

        if family is None:
            family = families.Binomial()
        elif not isinstance(family, families.Binomial):
            raise ValueError("ordinal GEE must use a Binomial family")

        if cov_struct is None:
            cov_struct = cov_structs.OrdinalIndependence()

        endog, exog, groups, time, offset = self.setup_ordinal(
            endog, exog, groups, time, offset
        )
        if self.offset_orig is None:
            # setup_ordinal returns zeros, but the model has no offset, as a
            # GEE without one (the marginal effects of dummy and count
            # regressors are not available with an offset)
            offset = None

        # One row per observation and threshold, as in setup_ordinal
        ncut = len(self.endog_values) - 1
        if weights is not None:
            weights = np.repeat(weights, ncut)
        if dep_data is not None:
            dep_data = np.repeat(dep_data, ncut, axis=0)

        super().__init__(
            endog,
            exog,
            groups,
            time=time,
            family=family,
            cov_struct=cov_struct,
            missing=missing,
            offset=offset,
            dep_data=dep_data,
            constraint=constraint,
            update_dep=update_dep,
            weights=weights,
        )
        self._set_data_orig(kwargs)

    _independence = cov_structs.OrdinalIndependence

    def _category_values(self, values):
        # from the values of the indicators I(y > c), or their means, to
        # those of the categories
        return -np.diff(values, axis=1, prepend=1, append=0)

    def setup_ordinal(self, endog, exog, groups, time, offset):
        """
        Restructure ordinal data as binary indicators so that they can
        be analyzed using Generalized Estimating Equations.

        Parameters
        ----------
        endog : array_like
            The ordinal response.
        exog : array_like
            The covariates, without an intercept.
        groups : array_like
            The group labels.
        time : None or array_like
            The 1d or 2d array of time values, with one row per
            observation. If None, the time is zero.
        offset : None or array_like
            The offset. If None, the offset is zero.

        Returns
        -------
        endog : ndarray or Series
            The indicators ``I(endog > c)`` for each value ``c`` of endog
            except the largest, with one row per observation and value. A
            Series if `endog` is a Series.
        exog : DataFrame
            An intercept column for each value ``c``, followed by the rows
            of `exog`, each repeated once per value.
        groups : ndarray
            The group labels, repeated in the same way.
        time : ndarray
            The time values, repeated in the same way.
        offset : ndarray
            The offset, repeated in the same way.
        """

        exog = _check_complex(exog, "exog")
        exog = _exog_as_column(exog)
        self.endog_orig = endog.copy()
        self.exog_orig = exog.copy()
        self.groups_orig = groups.copy()
        if offset is not None:
            self.offset_orig = offset.copy()
        else:
            self.offset_orig = None
            offset = np.zeros(len(endog))
        time = _time_with_two_dims(time)
        if time is not None:
            self.time_orig = time.copy()
        else:
            self.time_orig = None
            time = np.zeros((len(endog), 1))

        exog = array_like(exog, "exog", dtype=np.floating)
        endog = np.asarray(endog)
        groups = np.asarray(groups)
        # One row per observation, as in GEE
        time = array_like(time, "time", dtype=None, mindim=2, maxdim=2)
        offset = np.asarray(offset)

        # The unique outcomes, except the greatest one.
        self.endog_values = np.unique(endog)
        endog_cuts = self.endog_values[0:-1]
        ncut = len(endog_cuts)
        self.ncut = ncut

        nrows = ncut * len(endog)
        exog_out = np.zeros((nrows, exog.shape[1]), dtype=np.float64)
        endog_out = np.zeros(nrows, dtype=np.float64)
        intercepts = np.zeros((nrows, ncut), dtype=np.float64)
        groups_out = np.zeros(nrows, dtype=groups.dtype)
        time_out = np.zeros((nrows, time.shape[1]), dtype=np.float64)
        offset_out = np.zeros(nrows, dtype=np.float64)

        jrow = 0
        zipper = zip(exog, endog, groups, time, offset, strict=True)
        for exog_row, endog_value, group_value, time_value, offset_value in zipper:

            # Loop over thresholds for the indicators
            for thresh_ix, thresh in enumerate(endog_cuts):

                exog_out[jrow, :] = exog_row
                endog_out[jrow] = int(np.squeeze(endog_value > thresh))
                intercepts[jrow, thresh_ix] = 1
                groups_out[jrow] = group_value
                time_out[jrow] = time_value
                offset_out[jrow] = offset_value
                jrow += 1

        exog_out = np.concatenate((intercepts, exog_out), axis=1)

        # exog column names, including intercepts
        xnames = [f"I(y>{v})" for v in _level_names(endog_cuts)]
        if type(self.exog_orig) is pd.DataFrame:
            xnames.extend(self.exog_orig.columns)
        else:
            xnames.extend([f"x{k:d}" for k in range(1, exog.shape[1] + 1)])
        exog_out = pd.DataFrame(exog_out, columns=xnames)

        # Preserve the endog name if there is one
        if type(self.endog_orig) is pd.Series:
            endog_out = pd.Series(endog_out, name=self.endog_orig.name)

        return endog_out, exog_out, groups_out, time_out, offset_out

    def _is_expanded_exog(self, exog, which):
        # Whether exog has the columns of the expanded design: an indicator of
        # one of the thresholds, followed by the covariates
        ncut = self.ncut
        k_exog = np.shape(self.exog_orig)[1]
        # a Series is a column of data, not a row of the design
        if k_exog == 1 and isinstance(exog, pd.Series):
            return False
        exog = np.asarray(exog)
        if exog.ndim == 1:
            exog = exog[None, :]
        if exog.ndim != 2 or exog.shape[1] != ncut + k_exog:
            return False
        icept = exog[:, :ncut]
        return bool(
            np.all((icept == 0) | (icept == 1)) and np.all((icept == 1).sum(1) == 1)
        )

    def predict(self, params, exog=None, exposure=None, offset=None, which="mean"):
        """
        Return the predicted category probabilities or linear predictors.

        .. versionchanged:: 0.16.0

           ``exog`` has one row per observation, as the data used to
           create the model, and the probabilities of all categories are
           returned. ``predict`` was inherited from GLM. It needed the
           design matrix with ``ncut`` indicator rows per observation, and
           it returned the probabilities ``P(y > c)`` of the thresholds
           ``c``, stacked into a 1d array.

        .. deprecated:: 0.16.0

           The arguments of the old ``predict`` give its 1d array with a
           ``FutureWarning``: the design matrix with ``ncut`` rows per
           observation as ``exog``, ``which="var_unscaled"``, an ``offset``
           with one value per row of that design, or one value in an array,
           and ``exposure`` with the log link. They will raise a
           ``ValueError`` after statsmodels 0.18 is released.

           With one covariate, a 1d array or list of the ``ncut`` indicators
           of one threshold followed by a value of the covariate is one row
           of that design, not ``ncut + 1`` observations. Pass these as a 2d
           ``exog`` with one column.

        Parameters
        ----------
        params : array_like
            The parameters of the model, as in the results: the ``ncut``
            intercepts of the thresholds, followed by the ``k``
            coefficients of the covariates.
        exog : array_like, optional
            The covariates, with one row per observation and the ``k``
            columns of the data used to create the model. If None, the
            observations used in the fit are used, without those dropped
            as missing.
        exposure : None
            Not supported. Exposure can only be used with the log link
            function, and a ``ValueError`` is raised if it is not None.
        offset : array_like, optional
            The offset, a scalar or one value per row of ``exog``. It is
            added to the linear predictors of all thresholds. If None and
            ``exog`` is None, the offset of the model is used. If None and
            ``exog`` is given, no offset is used.
        which : {"mean", "linear"}, optional
            The statistic to predict. Default is "mean".

            - "mean" returns the probabilities of the categories.
            - "linear" returns the linear predictors of the thresholds,
              the transformed probabilities ``P(y > c)`` of the thresholds
              ``c``.

        Returns
        -------
        ndarray
            With ``which="mean"``, an array of shape ``(nobs, ncut + 1)``
            whose columns are the categories in the order of
            ``endog_values``. With ``which="linear"``, an array of shape
            ``(nobs, ncut)`` whose columns are the thresholds, the
            categories except the largest.

        Warns
        -----
        ValueWarning
            If a predicted probability is negative, because the
            intercepts of the thresholds are not decreasing.

        Notes
        -----
        The model is

        .. math::

            P(y > c_j \\mid x) = F(a_j + x^\\prime b + \\mathrm{offset}),

        where :math:`F` is the inverse link function of the family, the
        logistic function by default. The probability of a category is the
        difference of those of consecutive thresholds. The intercepts
        :math:`a_j` are estimated without the constraint that they
        decrease, so that a probability can be negative.

        For the logit and probit links, :math:`P(y \\le c_j \\mid x) =
        F(-a_j - x^\\prime b)`. ``OrderedModel`` and R's ``MASS::polr``
        write this as :math:`F(\\zeta_j - x^\\prime \\beta)`, so that their
        thresholds are :math:`\\zeta_j = -a_j` and their coefficients are
        :math:`\\beta = b`. R's ``multgee::ordLORgee`` writes it as
        :math:`F(\\beta_{j0} + x^\\prime \\beta)`, so that
        :math:`\\beta_{j0} = -a_j` and :math:`\\beta = -b`. With the
        ``OrdinalIndependence`` working covariance and the logit link, the
        estimates are those of the cumulative logit model, so that the
        predicted probabilities are those of ``OrderedModel`` with
        ``distr="logit"``.
        """
        stacked = self._predict_stacked(params, exog, exposure, offset, which)
        if stacked is not None:
            return stacked
        which = string_like(which, "which", options=("mean", "linear"), lower=False)
        if exposure is not None:
            raise ValueError("exposure can only be used with the log link function")

        k_exog = np.shape(self.exog_orig)[1]
        params, exog, offset = self._predict_exog(
            params, exog, offset, self.ncut + k_exog
        )

        lin_pred = np.dot(exog, params[self.ncut :])[:, None] + params[: self.ncut]
        if offset is not None:
            lin_pred += offset[:, None]
        if which == "linear":
            return lin_pred

        # P(y > c) is 1 below the smallest category and 0 for the largest
        nobs = exog.shape[0]
        prob_larger = self.family.link.inverse(lin_pred)
        prob_larger = np.column_stack((np.ones(nobs), prob_larger, np.zeros(nobs)))
        prob = -np.diff(prob_larger, axis=1)
        if np.any(prob < 0):
            warnings.warn(
                "Some predicted probabilities are negative, because the "
                "intercepts of the thresholds are not decreasing.",
                ValueWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        return prob

    def _probs_and_dens(self, params, exog):
        # The probabilities of all categories, for the original covariates
        # and without an offset, and the derivatives of P(y > c) with respect
        # to their linear predictors. Unlike predict, it accepts complex
        # params, for the complex step derivatives of the margins.
        lin_pred = np.dot(exog, params[self.ncut :])[:, None] + params[: self.ncut]
        link = self.family.link
        # P(y > c) is 1 below the smallest category and 0 for the largest
        ones = np.ones((exog.shape[0], 1))
        prob_larger = np.column_stack((ones, link.inverse(lin_pred), 0 * ones))
        dens = np.column_stack((0 * ones, link.inverse_deriv(lin_pred), 0 * ones))
        return -np.diff(prob_larger, axis=1), dens

    def _derivative_exog(
        self, params, exog, transform="dydx", dummy_idx=None, count_idx=None
    ):
        if self.ncut == 1:
            # The marginal effects are those of the mean of the expanded
            # design, as for a binomial GEE, not of the probabilities that
            # predict returns
            return GEE._derivative_exog(
                _ExpandedMeanModel(self), params, exog, transform, dummy_idx, count_idx
            )

        # P_j = F(a_{j-1} + x'b) - F(a_j + x'b), so that
        # dP_j / dx = (f(a_{j-1} + x'b) - f(a_j + x'b)) b. exog has one row
        # per observation, see _margeff_exog. The result has one row per
        # observation, and the effects of the covariates on each category in
        # turn, as OrderedModel._derivative_exog.
        prob, dens = self._probs_and_dens(params, exog)
        dprob = dens[:, :-1] - dens[:, 1:]
        margeff = dprob[:, None, :] * params[self.ncut :][None, :, None]
        if "ex" in transform:
            margeff *= exog[:, :, None]
        if "ey" in transform:
            margeff /= prob[:, None, :]

        # predict for the helpers, which also accepts complex params
        view = SimpleNamespace(predict=lambda p, x: self._probs_and_dens(p, x)[0])
        if count_idx is not None:
            margeff = _get_count_effects(
                margeff, exog, count_idx, transform, view, params
            )
        if dummy_idx is not None:
            margeff = _get_dummy_effects(
                margeff, exog, dummy_idx, transform, view, params
            )
        return margeff.reshape(exog.shape[0], -1, order="F")

    def _derivative_predict(self, params, exog, transform="dydx"):
        # The derivative of the probabilities with respect to the parameters,
        # for the standard errors of the marginal effects of dummy and count
        # regressors
        if self.ncut == 1:
            # the derivative of the mean of the expanded design
            return GLM._derivative_predict(
                _ExpandedMeanModel(self), params, exog, transform
            )

        # dP(y > c_l) / da_k = f_l I(k == l) and dP(y > c_l) / db = f_l x,
        # with P(y > c) of 1 and 0 and f of 0 below the smallest and for the
        # largest category. Then P_j = P(y > c_{j-1}) - P(y > c_j). The
        # shape is (nobs, ncut + 1, ncut + k), as
        # OrderedModel._derivative_predict.
        prob, dens = self._probs_and_dens(params, exog)
        eye = np.vstack((np.zeros(self.ncut), np.eye(self.ncut), np.zeros(self.ncut)))
        dlarger = np.concatenate(
            (
                dens[:, :, None] * eye[None, :, :],
                dens[:, :, None] * exog[:, None, :],
            ),
            axis=2,
        )
        dmat = dlarger[:, :-1] - dlarger[:, 1:]
        if "ey" in transform:
            dmat /= prob[:, :, None]
        return dmat

    def _starting_params(self):
        exposure = getattr(self, "exposure", None)
        model = GEE(
            self.endog,
            self.exog,
            self.groups,
            time=self.time,
            family=families.Binomial(),
            offset=self.offset,
            exposure=exposure,
        )
        result = model.fit()
        return result.params

    @Appender(_gee_multicategory_fit_doc)
    def fit(
        self,
        maxiter=60,
        ctol=1e-6,
        start_params=None,
        params_niter=1,
        first_dep_update=0,
        cov_type="robust",
        use_t=False,
    ):

        rslt = super().fit(
            maxiter,
            ctol,
            start_params,
            params_niter,
            first_dep_update,
            cov_type=cov_type,
            use_t=use_t,
        )
        if rslt is None:
            warnings.warn(
                "GEE updates did not converge",
                ConvergenceWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            return None

        rslt = rslt._results  # use unwrapped instance
        res_kwds = {k: getattr(rslt, k) for k in rslt._props}
        # Convert the GEEResults to an OrdinalGEEResults
        ord_rslt = OrdinalGEEResults(
            self,
            rslt.params,
            rslt.cov_params() / rslt.scale,
            rslt.scale,
            cov_type=cov_type,
            use_t=use_t,
            attr_kwds=res_kwds,
        )

        return OrdinalGEEResultsWrapper(ord_rslt)


class OrdinalGEEResults(_MulticategoryGEEResults):

    __doc__ = (
        "This class summarizes the fit of a marginal regression model "
        "for an ordinal response using GEE.\n" + _gee_results_doc
    )

    def plot_distribution(self, ax=None, exog_values=None):
        """
        Plot the fitted probabilities of endog in an ordinal model,
        for specified values of the predictors.

        .. versionchanged:: 0.16.0

           A covariate whose name starts with "I(", such as a formula term
           ``I(x ** 2)``, is no longer taken for the intercept of a
           threshold, which raised a ``ValueError``.

        .. versionchanged:: 0.16.0

           The probabilities use the link function of the family and the
           offset of the model. The logistic function was used for every
           link, and the offset was ignored.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            An axes on which to draw the graph.  If None, new
            figure and axes objects are created
        exog_values : list of dict, optional
            A list of dictionaries, with each dictionary mapping
            variable names to values at which the variable is held
            fixed.  The values P(endog=y | exog) are plotted for all
            possible values of y, at the given exog value.  Variables
            not included in a dictionary are held fixed at the mean
            value, and so is the offset of the model, if it has one.

        Returns
        -------
        matplotlib.figure.Figure
            The figure that contains `ax`, or a new figure if `ax` is None.

        Examples
        --------
        We have a model with covariates 'age' and 'sex', and wish to
        plot the probabilities P(endog=y | exog) for males (sex=0) and
        for females (sex=1), as separate paths on the plot.  Since
        'age' is not included below in the map, it is held fixed at
        its mean value.

        >>> import numpy as np
        >>> import pandas as pd
        >>> import statsmodels.formula.api as smf
        >>> rng = np.random.default_rng(12345)
        >>> data = pd.DataFrame({"age": rng.uniform(20, 60, 300),
        ...                      "sex": rng.integers(0, 2, 300),
        ...                      "y": rng.integers(0, 3, 300)})
        >>> groups = np.repeat(np.arange(100), 3)
        >>> model = smf.ordinal_gee("y ~ 0 + age + sex", groups, data)
        >>> rslt = model.fit()
        >>> ev = [{"sex": 1}, {"sex": 0}]
        >>> fig = rslt.plot_distribution(exog_values=ev)
        """

        from statsmodels.graphics import utils as gutils

        if ax is None:
            fig, ax = gutils.create_mpl_ax(ax)
        else:
            fig = ax.get_figure()

        # If no covariate patterns are specified, create one with all
        # variables set to their mean values.
        if exog_values is None:
            exog_values = [
                {},
            ]

        exog_means, offset = self._exog_offset_means()
        # The names of the covariates follow those of the thresholds
        exog_names = self.model.exog_names[self.model.ncut :]

        for ev in exog_values:

            for k in ev.keys():
                if k not in self.model.exog_names:
                    raise ValueError(f"{k} is not a variable in the model")

            # User-specified values, the other covariates at their means
            exog = exog_means.copy()
            for i, vn in enumerate(exog_names):
                if vn in ev:
                    exog[i] = ev[vn]

            prob = self.model.predict(self.params, exog=exog[None, :], offset=offset)

            ax.plot(self.model.endog_values, prob[0], "o-")

        ax.set_xlabel("Response value")
        ax.set_ylabel("Probability")
        ax.set_ylim(0, 1)

        return fig


def _score_test_submodel(par, sub):
    """
    Return transformation matrices for design matrices.

    Parameters
    ----------
    par : instance
        The parent model
    sub : instance
        The sub-model

    Returns
    -------
    qm : ndarray
        Matrix mapping the design matrix of the parent to the design matrix
        for the sub-model.
    qc : ndarray
        Matrix mapping the design matrix of the parent to the orthogonal
        complement of the columnspace of the submodel in the columnspace
        of the parent.

    Notes
    -----
    Returns None, None if the provided submodel is not actually a submodel.
    """

    x1 = par.exog
    x2 = sub.exog

    u, s, vt = np.linalg.svd(x1, 0)
    v = vt.T

    # Get the orthogonal complement of col(x2) in col(x1).
    a, _ = np.linalg.qr(x2)
    a = u - np.dot(a, np.dot(a.T, u))
    x2c, sb, _ = np.linalg.svd(a, 0)
    x2c = x2c[:, sb > 1e-12]

    # x1 * qm = x2
    ii = np.flatnonzero(np.abs(s) > 1e-12)
    qm = np.dot(v[:, ii], np.dot(u[:, ii].T, x2) / s[ii, None])

    e = np.max(np.abs(x2 - np.dot(x1, qm)))
    if e > 1e-8:
        return None, None

    # x1 * qc = x2c
    qc = np.dot(v[:, ii], np.dot(u[:, ii].T, x2c) / s[ii, None])

    return qm, qc


def _drop_formula_missing(missing_idx, *arrays):
    # from_formula drops the rows with missing values in the variables of the
    # formula from endog and exog and passes their positions as missing_idx.
    # Drop the same rows from the other variables, which have one row per
    # observation.
    if missing_idx is None:
        return arrays
    keep = ~np.asarray(missing_idx)
    return tuple(None if x is None else np.asarray(x)[keep] for x in arrays)


def _level_names(levels):
    # The levels of the response in the parameter names of OrdinalGEE and
    # NominalGEE, with one decimal, or with as many as are needed to tell
    # them apart
    digits = 1
    names = [f"{v:.{digits}f}" for v in levels]
    while len(set(names)) < len(names):
        digits += 1
        names = [f"{v:.{digits}f}" for v in levels]
    return names


def _exog_as_column(exog):
    # OrdinalGEE and NominalGEE use a 1d exog as one covariate, as GEE does.
    # The name of a Series is the name of the covariate, as in GEE.
    if np.ndim(exog) != 1:
        return exog
    if isinstance(exog, pd.Series) and exog.name is not None:
        return exog.to_frame()
    return array_like(exog, "exog", ndim=2, dtype=None)


class OrdinalGEEResultsWrapper(GEEResultsWrapper):
    pass


wrap.populate_wrapper(OrdinalGEEResultsWrapper, OrdinalGEEResults)


_gee_nominal_notes = (
    _gee_nominal_intercept
    + """
    Use NominalIndependence, the default dependence structure, with the
    robust covariance of the estimates, the default of ``fit``, which is
    valid under any dependence within the clusters.  The global odds ratio
    is generally not a valid working dependence structure for a nominal
    response (see GlobalOddsRatio).

    .. deprecated:: 0.16.0

       ``GlobalOddsRatio("nominal")`` is deprecated and will raise a
       ``ValueError`` after statsmodels 0.18 is released.

    .. versionchanged:: 0.16.0

       The estimates and standard errors of a response with more than two
       categories changed, because the derivative of the mean left out
       terms. With NominalIndependence, the default, the estimates are the
       maximum likelihood estimates of the multinomial logit model.

    .. versionchanged:: 0.16.0

       ``constraint``, ``dep_data``, ``update_dep`` and ``weights`` are
       used. ``constraint`` and ``dep_data`` were passed on as other
       arguments of GEE, and ``update_dep`` and ``weights`` were ignored.

    .. versionchanged:: 0.16.0

       ``from_formula`` drops the rows with missing values from the
       groups, time, offset, weights and dependence data, as from the
       response and the covariates. Data with missing values raised a
       ``ValueError``.

    .. versionchanged:: 0.16.0

       A 1d ``time`` is accepted, as documented. It raised an
       ``IndexError``.

    .. versionchanged:: 0.16.0

       A 1d ``exog`` is used as one covariate, as in GEE. It raised an
       ``IndexError``.

    .. versionchanged:: 0.16.0

       The values of the response in the parameter names have one
       decimal, or as many as are needed to tell them apart. With one
       decimal, values such as 1.0 and 1.04 gave the same names.

    .. versionchanged:: 0.16.0

       Complex ``exog`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    .. deprecated:: 0.16.0

       A ``time`` with more than two dimensions, whose trailing dimensions
       have length 1, and ``weights`` of ones that are not a 1d array give a
       ``FutureWarning``. The trailing dimensions are dropped and the weights
       are ignored. They will raise a ``ValueError`` after statsmodels 0.18
       is released.
"""
)


class NominalGEE(_MulticategoryGEE, GEE):

    __doc__ = (
        "    Nominal Response Marginal Regression Model using GEE.\n"
        + _gee_init_doc
        % {
            "extra_params": base._missing_param_doc,
            "family_doc": _gee_nominal_family_doc,
            "example": _gee_nominal_example,
            "notes": _gee_nominal_notes,
        }
    )

    def __init__(
        self,
        endog,
        exog,
        groups,
        time=None,
        family=None,
        cov_struct=None,
        missing="none",
        offset=None,
        dep_data=None,
        constraint=None,
        update_dep=True,
        weights=None,
        **kwargs,
    ):
        update_dep = bool_like(update_dep, "update_dep")
        from statsmodels.base.data import _match_extra_rows

        # before endog is expanded to one row for each category
        extras = _match_extra_rows(
            type(self).__name__,
            endog,
            {
                "groups": groups,
                "time": time,
                "offset": offset,
                "weights": weights,
                "dep_data": dep_data,
            },
            kwargs,
        )
        groups, time = extras["groups"], extras["time"]
        offset, weights = extras["offset"], extras["weights"]
        dep_data = extras["dep_data"]
        weights = _drop_unit_weights(weights)
        weights = array_like(weights, "weights", ndim=1, optional=True)
        dep_data = array_like(dep_data, "dep_data", dtype=None, maxdim=2, optional=True)
        # An offset with one column, such as df[["off"]], is used as a 1d
        # array, as weights are
        if np.shape(offset)[1:] == (1,):
            offset = array_like(offset, "offset", ndim=1)
        groups, time, offset, dep_data, weights = _drop_formula_missing(
            kwargs.pop("missing_idx", None), groups, time, offset, dep_data, weights
        )

        endog, exog, groups, time, offset = self.setup_nominal(
            endog, exog, groups, time, offset
        )
        if self.offset_orig is None:
            # setup_nominal returns zeros, but the model has no offset, as a
            # GEE without one
            offset = None

        # One row per observation and category, as in setup_nominal
        if weights is not None:
            weights = np.repeat(weights, self.ncut)
        if dep_data is not None:
            dep_data = np.repeat(dep_data, self.ncut, axis=0)

        if family is None:
            family = _Multinomial(self.ncut + 1)

        if cov_struct is None:
            cov_struct = cov_structs.NominalIndependence()

        super().__init__(
            endog,
            exog,
            groups,
            time=time,
            family=family,
            cov_struct=cov_struct,
            missing=missing,
            offset=offset,
            dep_data=dep_data,
            constraint=constraint,
            update_dep=update_dep,
            weights=weights,
        )
        self._set_data_orig(kwargs)

    def _starting_params(self):
        exposure = getattr(self, "exposure", None)
        model = GEE(
            self.endog,
            self.exog,
            self.groups,
            time=self.time,
            family=families.Binomial(),
            offset=self.offset,
            exposure=exposure,
        )
        result = model.fit()
        return result.params

    _independence = cov_structs.NominalIndependence

    def _category_values(self, values):
        # from the values of the indicators I(y == c), or their means, to
        # those of all categories, the largest one last
        return np.column_stack((values, 1 - values.sum(1)))

    def setup_nominal(self, endog, exog, groups, time, offset):
        """
        Restructure nominal data as binary indicators so that they can
        be analyzed using Generalized Estimating Equations.

        Parameters
        ----------
        endog : array_like
            The nominal response.
        exog : array_like
            The covariates.
        groups : array_like
            The group labels.
        time : None or array_like
            The 1d or 2d array of time values, with one row per
            observation. If None, the time is zero.
        offset : None or array_like
            The offset. If None, the offset is zero.

        Returns
        -------
        endog : ndarray or Series
            The indicators ``I(endog == c)`` for each value ``c`` of endog
            except the largest, with one row per observation and value. A
            Series if `endog` is a Series.
        exog : DataFrame
            One block of columns per value ``c``. The row of an observation
            and a value holds the covariates in the block of that value and
            zeros elsewhere.
        groups : ndarray
            The group labels, repeated once per value.
        time : ndarray
            The time values, repeated once per value.
        offset : ndarray
            The offset, repeated once per value.
        """

        exog = _check_complex(exog, "exog")
        exog = _exog_as_column(exog)
        self.endog_orig = endog.copy()
        self.exog_orig = exog.copy()
        self.groups_orig = groups.copy()
        if offset is not None:
            self.offset_orig = offset.copy()
        else:
            self.offset_orig = None
            offset = np.zeros(len(endog))
        time = _time_with_two_dims(time)
        if time is not None:
            self.time_orig = time.copy()
        else:
            self.time_orig = None
            time = np.zeros((len(endog), 1))

        exog = array_like(exog, "exog", dtype=np.floating)
        endog = np.asarray(endog)
        groups = np.asarray(groups)
        # One row per observation, as in GEE
        time = array_like(time, "time", dtype=None, mindim=2, maxdim=2)
        offset = np.asarray(offset)

        # The unique outcomes, except the greatest one.
        self.endog_values = np.unique(endog)
        endog_cuts = self.endog_values[0:-1]
        ncut = len(endog_cuts)
        self.ncut = ncut

        nrows = len(endog_cuts) * exog.shape[0]
        ncols = len(endog_cuts) * exog.shape[1]
        exog_out = np.zeros((nrows, ncols), dtype=np.float64)
        endog_out = np.zeros(nrows, dtype=np.float64)
        groups_out = np.zeros(nrows, dtype=groups.dtype)
        time_out = np.zeros((nrows, time.shape[1]), dtype=np.float64)
        offset_out = np.zeros(nrows, dtype=np.float64)

        jrow = 0
        zipper = zip(exog, endog, groups, time, offset, strict=True)
        for exog_row, endog_value, group_value, time_value, offset_value in zipper:

            # Loop over thresholds for the indicators
            for thresh_ix, thresh in enumerate(endog_cuts):

                u = np.zeros(len(endog_cuts), dtype=np.float64)
                u[thresh_ix] = 1
                exog_out[jrow, :] = np.kron(u, exog_row)
                endog_out[jrow] = int(np.squeeze(endog_value == thresh))
                groups_out[jrow] = group_value
                time_out[jrow] = time_value
                offset_out[jrow] = offset_value
                jrow += 1

        # exog names
        xnames_in = self._exog_orig_names()
        xnames = []
        for tr in _level_names(endog_cuts):
            xnames.extend([f"{v}[{tr}]" for v in xnames_in])
        exog_out = pd.DataFrame(exog_out, columns=xnames)

        # Preserve endog name if there is one
        if isinstance(self.endog_orig, pd.Series):
            endog_out = pd.Series(endog_out, name=self.endog_orig.name)

        return endog_out, exog_out, groups_out, time_out, offset_out

    # A probability depends on the linear predictors of all categories, so its
    # confidence interval is not a transformation of that of a linear predictor
    _use_endpoint = False

    def _is_expanded_exog(self, exog, which):
        # Whether exog has the columns of the expanded design: ncut rows for
        # each observation, with its covariates in the block of the category of
        # the row and zeros elsewhere
        ncut = self.ncut
        k_exog = np.shape(self.exog_orig)[1]
        exog = np.asarray(exog)
        if exog.ndim != 2 or exog.shape[1] != ncut * k_exog or exog.shape[0] % ncut:
            return False
        # with two categories it is the design used to create the model, which
        # predict takes for all statistics but which="var_unscaled"
        if ncut == 1 and which != "var_unscaled":
            return False
        blocks = exog.reshape(-1, ncut, ncut, k_exog)
        # the covariates of the observations, from the row of the first category
        values = blocks[:, 0, 0]
        expected = np.eye(ncut)[None, :, :, None] * values[:, None, None, :]
        return np.array_equal(blocks, expected)

    def predict(self, params, exog=None, exposure=None, offset=None, which="mean"):
        """
        Return the predicted category probabilities or linear predictors.

        .. versionchanged:: 0.16.0

           ``exog`` has one row per observation, as the data used to
           create the model, and the probabilities of all categories are
           returned. ``predict`` was inherited from GLM. It needed the
           design matrix with ``ncut`` indicator rows per observation, and
           it returned the probabilities of the categories other than the
           largest one, stacked into a 1d array.

        .. deprecated:: 0.16.0

           The arguments of the old ``predict`` give its 1d array with a
           ``FutureWarning``: the design matrix with ``ncut`` rows per
           observation as ``exog``, ``which="var_unscaled"``, and an
           ``offset`` with one value per row of that design, or one value in
           an array. They will raise a ``ValueError`` after statsmodels 0.18
           is released.

        Parameters
        ----------
        params : array_like
            The parameters of the model, as in the results, with one block
            of ``k`` coefficients for each category except the largest.
        exog : array_like, optional
            The covariates, with one row per observation and the ``k``
            columns of the data used to create the model. If None, the
            observations used in the fit are used, without those dropped
            as missing.
        exposure : None
            Not supported. Exposure can only be used with the log link
            function, and a ``ValueError`` is raised if it is not None.
        offset : array_like, optional
            The offset, a scalar or one value per row of ``exog``. It is
            added to the linear predictors of all categories except the
            largest. If None and ``exog`` is None, the offset of the model
            is used. If None and ``exog`` is given, no offset is used.
        which : {"mean", "linear"}, optional
            The statistic to predict. Default is "mean".

            - "mean" returns the probabilities of the categories.
            - "linear" returns the linear predictors of the categories
              except the largest, the log odds of each category relative
              to the largest one.

        Returns
        -------
        ndarray
            With ``which="mean"``, an array of shape ``(nobs, ncut + 1)``
            whose columns are the categories in the order of
            ``endog_values``, so that the largest category, the reference
            category, is the last column. With ``which="linear"``, an
            array of shape ``(nobs, ncut)``.
        """
        stacked = self._predict_stacked(params, exog, exposure, offset, which)
        if stacked is not None:
            return stacked
        which = string_like(which, "which", options=("mean", "linear"), lower=False)
        if exposure is not None:
            raise ValueError("exposure can only be used with the log link function")

        k_exog = np.shape(self.exog_orig)[1]
        params, exog, offset = self._predict_exog(
            params, exog, offset, self.ncut * k_exog
        )

        lin_pred = np.dot(exog, params.reshape(self.ncut, k_exog).T)
        if offset is not None:
            lin_pred += offset[:, None]
        if which == "linear":
            return lin_pred

        # The linear predictor of the largest category, the reference
        # category, is 0
        lin_pred = np.column_stack((lin_pred, np.zeros(exog.shape[0])))
        return special.softmax(lin_pred, axis=1)

    def mean_deriv(self, exog, lin_pred):
        """
        Derivative of the expected endog with respect to the parameters.

        .. versionchanged:: 0.16.0

           The derivative of the probability of a category includes the
           terms of the other categories of the same observation, which
           were left out.

        Parameters
        ----------
        exog : array_like
           The exogenous data at which the derivative is computed,
           number of rows must be a multiple of `ncut`.
        lin_pred : array_like
           The values of the linear predictor, length must be multiple
           of `ncut`.

        Returns
        -------
        ndarray
            The derivative of the expected endog with respect to the
            parameters, one row per row of `exog`.
        """

        expval = np.exp(lin_pred)

        # Reshape so that each row contains all the indicators
        # corresponding to one multinomial observation.
        expval_m = np.reshape(expval, (len(expval) // self.ncut, self.ncut))

        # The normalizing constant for the multinomial probabilities.
        denom = 1 + expval_m.sum(1)
        denom = np.kron(denom, np.ones(self.ncut, dtype=np.float64))

        # The multinomial probabilities
        mprob = expval / denom

        # First term of the derivative: denom * expval' / denom^2 =
        # expval' / denom.
        dmat = mprob[:, None] * exog

        # Second term of the derivative: -expval * denom' / denom^2, where
        # denom' sums expval * exog over the rows of all categories of the
        # same observation
        ddenom = expval[:, None] * exog
        ddenom = np.reshape(ddenom, (-1, self.ncut, ddenom.shape[1])).sum(1)
        ddenom = np.repeat(ddenom, self.ncut, axis=0)
        dmat -= mprob[:, None] * ddenom / denom[:, None]

        return dmat

    def mean_deriv_exog(self, exog, params, offset_exposure=None):
        """
        Derivative of the expected endog with respect to exog for the
        multinomial model, used in analyzing marginal effects.

        .. versionchanged:: 0.16.0

           Raises ``NotImplementedError`` for a response with more than two
           categories, for which the derivative was wrong or raised a
           ``ValueError``. The marginal effects (``get_margeff``) of such a
           response use the derivative of the probabilities of all
           categories with respect to the covariates instead.

        Parameters
        ----------
        exog : array_like
           The exogenous data at which the derivative is computed,
           number of rows must be a multiple of `ncut`.
        params : array_like
           Parameter values at which the derivative is computed.
        offset_exposure : array_like, optional
           Offset and exposure are ignored for the multinomial family,
           with a warning if they are given.

        Returns
        -------
        ndarray
            The value of the derivative of the expected endog with respect
            to exog.

        Notes
        -----
        offset_exposure should be None for the multinomial family.
        """

        if self.ncut > 1:
            raise NotImplementedError(
                "The derivative with respect to exog, and the marginal "
                "effects, are only available for a binary response"
            )
        if offset_exposure is not None:
            warnings.warn(
                "Offset/exposure ignored for the multinomial family",
                ValueWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        lpr = np.dot(exog, params)
        expval = np.exp(lpr)

        expval_m = np.reshape(expval, (len(expval) // self.ncut, self.ncut))

        denom = 1 + expval_m.sum(1)
        denom = np.kron(denom, np.ones(self.ncut, dtype=np.float64))

        bmat0 = np.outer(np.ones(exog.shape[0]), params)

        # Masking matrix
        qmat = []
        for j in range(self.ncut):
            ee = np.zeros(self.ncut, dtype=np.float64)
            ee[j] = 1
            qmat.append(np.kron(ee, np.ones(len(params) // self.ncut)))
        qmat = np.array(qmat)
        qmat = np.kron(np.ones((exog.shape[0] // self.ncut, 1)), qmat)
        bmat = bmat0 * qmat

        dmat = expval[:, None] * bmat / denom[:, None]

        expval_mb = np.kron(expval_m, np.ones((self.ncut, 1)))
        expval_mb = np.kron(expval_mb, np.ones((1, self.ncut)))

        dmat -= expval[:, None] * (bmat * expval_mb) / denom[:, None] ** 2

        return dmat

    def _category_probs(self, params, exog):
        # The probabilities of all categories, the reference category last,
        # for the original covariates. Unlike predict, it accepts complex
        # params, for the complex step derivatives of the margins.
        k_exog = exog.shape[1]
        lin_pred = np.dot(exog, np.reshape(params, (self.ncut, k_exog)).T)
        lin_pred = np.column_stack((lin_pred, np.zeros(exog.shape[0])))
        lin_pred = lin_pred - lin_pred.real.max(1)[:, None]
        prob = np.exp(lin_pred)
        return prob / prob.sum(1)[:, None]

    def _derivative_exog(
        self, params, exog, transform="dydx", dummy_idx=None, count_idx=None
    ):
        if self.ncut == 1:
            # The marginal effects are those of the mean of the expanded
            # design, not of the probabilities that predict returns
            return GEE._derivative_exog(
                _ExpandedMeanModel(self), params, exog, transform, dummy_idx, count_idx
            )

        # dP_j / dx = P_j (b_j - sum_l P_l b_l) with b = 0 for the reference
        # category. exog has one row per observation, see _margeff_exog. The
        # result has one row per observation, and the effects of the
        # covariates on each category in turn, as MNLogit._derivative_exog.
        k_exog = exog.shape[1]
        coefs = np.reshape(params, (self.ncut, k_exog)).T
        coefs = np.column_stack((coefs, np.zeros(k_exog)))
        prob = self._category_probs(params, exog)
        # sum_l P_l b_l, with one row per observation
        mean_coefs = np.dot(prob, coefs.T)
        margeff = coefs[None, :, :] - mean_coefs[:, :, None]
        if "ey" not in transform:
            margeff = prob[:, None, :] * margeff
        if "ex" in transform:
            margeff *= exog[:, :, None]

        # predict for the helpers, which also accepts complex params
        view = SimpleNamespace(predict=self._category_probs)
        if count_idx is not None:
            margeff = _get_count_effects(
                margeff, exog, count_idx, transform, view, params
            )
        if dummy_idx is not None:
            margeff = _get_dummy_effects(
                margeff, exog, dummy_idx, transform, view, params
            )
        return margeff.reshape(exog.shape[0], -1, order="F")

    def _derivative_predict(self, params, exog, transform="dydx"):
        # The derivative of the probabilities with respect to the parameters,
        # for the standard errors of the marginal effects of dummy and count
        # regressors. GLM's version needs the derivative of the inverse link,
        # which the multinomial logit link does not have.
        if self.offset is not None:
            raise NotImplementedError("offset and exposure not supported")
        if self.ncut == 1:
            lin_pred = np.dot(exog, params)
            dmat = self.mean_deriv(exog, lin_pred)
            if "ey" in transform:
                dmat /= self.family.link.inverse(lin_pred)[:, None]
            return dmat

        # dP_j / db_l = P_j (I(j == l) - P_l) x for the categories l other
        # than the reference, with shape (nobs, ncut + 1, ncut * k), as
        # MNLogit._derivative_predict
        nobs, k_exog = exog.shape
        prob = self._category_probs(params, exog)
        eye = np.eye(self.ncut + 1)[:, : self.ncut]
        dprob = eye[None, :, :] - prob[:, None, : self.ncut]
        if "ey" not in transform:
            dprob = prob[:, :, None] * dprob
        dmat = dprob[:, :, :, None] * exog[:, None, None, :]
        return dmat.reshape(nobs, self.ncut + 1, self.ncut * k_exog)

    @Appender(_gee_multicategory_fit_doc)
    def fit(
        self,
        maxiter=60,
        ctol=1e-6,
        start_params=None,
        params_niter=1,
        first_dep_update=0,
        cov_type="robust",
        use_t=False,
    ):

        rslt = super().fit(
            maxiter,
            ctol,
            start_params,
            params_niter,
            first_dep_update,
            cov_type=cov_type,
            use_t=use_t,
        )
        if rslt is None:
            warnings.warn(
                "GEE updates did not converge",
                ConvergenceWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            return None

        rslt = rslt._results  # use unwrapped instance
        res_kwds = {k: getattr(rslt, k) for k in rslt._props}
        # Convert the GEEResults to a NominalGEEResults
        nom_rslt = NominalGEEResults(
            self,
            rslt.params,
            rslt.cov_params() / rslt.scale,
            rslt.scale,
            cov_type=cov_type,
            use_t=use_t,
            attr_kwds=res_kwds,
        )

        return NominalGEEResultsWrapper(nom_rslt)


class NominalGEEResults(_MulticategoryGEEResults):

    __doc__ = (
        "This class summarizes the fit of a marginal regression model "
        "for a nominal response using GEE.\n" + _gee_results_doc
    )

    @cached_data
    def resid_working(self):
        """
        Working residuals.

        .. versionchanged:: 0.16.0

           The working residuals are computed. They raised a ``TypeError``.

        For each observation, the working residuals are ``J^{-1} (y - mu)``,
        where ``y`` and ``mu`` are the indicators and the fitted
        probabilities of the categories except the largest, and
        ``J = diag(mu) - mu mu'`` is the derivative of ``mu`` with respect
        to the linear predictors. This is the multivariate form of the
        working residuals of a GLM, the response residuals divided by the
        derivative of the mean with respect to the linear predictor. It
        equals ``y / mu - y_0 / mu_0``, where ``y_0`` and ``mu_0`` are the
        indicator and the probability of the largest category. For a
        binary response they are ``(y - mu) / (mu (1 - mu))``.
        """
        ncut = self.model.ncut
        endog = np.reshape(self._endog, (-1, ncut))
        prob = np.reshape(self.mu, (-1, ncut))
        # J^{-1} = diag(1 / mu) + 1 1' / mu_0, so that J^{-1} (y - mu) is
        # y / mu - 1 + (sum(y) - sum(mu)) / mu_0 = y / mu - y_0 / mu_0
        base = (1 - endog.sum(1)) / (1 - prob.sum(1))
        return (endog / prob - base[:, None]).ravel()

    @staticmethod
    def _exog_name_index(name, exog_names):
        # The position of a covariate given in exog_values of
        # plot_distribution
        if name in exog_names:
            return exog_names.index(name)

        # Names used to be cut at the first "["
        full_names = [x for x in exog_names if x.split("[")[0] == name]
        if not full_names:
            raise ValueError(f"{name} is not a variable in the model")
        if len(full_names) > 1:
            raise ValueError(
                f"{name} is not a variable in the model. Use the names of its "
                f"columns: {', '.join(full_names)}"
            )
        warnings.warn(
            f"{name} is not the full name of a variable in the model. Use "
            f"{full_names[0]} instead. This will raise after statsmodels 0.18 "
            "is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return exog_names.index(full_names[0])

    def plot_distribution(self, ax=None, exog_values=None):
        """
        Plot the fitted probabilities of endog in an nominal model,
        for specified values of the predictors.

        .. versionchanged:: 0.16.0

           Variables not included in a dictionary are held fixed at their
           mean. For a response with more than two categories, they were
           held fixed at their mean divided by the number of categories
           minus one.

        .. versionchanged:: 0.16.0

           The probabilities include the offset of the model, which was
           ignored.

        .. versionchanged:: 0.16.0

           The keys of the dictionaries in ``exog_values`` are the full
           names of the covariates, such as ``"C(g)[T.b]"``. The names were
           cut at the first ``[``, so that only ``"C(g)"`` was accepted, and
           it set the first of the columns with that name. ``"C(g)"`` now
           raises a ``ValueError`` if there are several such columns.

        .. deprecated:: 0.16.0

           A name cut at the first ``[`` is deprecated if one column has it,
           and will raise after statsmodels 0.18 is released.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            An axes on which to draw the graph.  If None, new
            figure and axes objects are created
        exog_values : list of dict, optional
            A list of dictionaries, with each dictionary mapping
            variable names to values at which the variable is held
            fixed.  The values P(endog=y | exog) are plotted for all
            possible values of y, at the given exog value.  Variables
            not included in a dictionary are held fixed at the mean
            value, and so is the offset of the model, if it has one.  The
            names are those of the columns of the design, so that a
            categorical term of a formula has one name per dummy variable,
            such as ``"C(g)[T.b]"``.

        Returns
        -------
        matplotlib.figure.Figure
            The figure that contains `ax`, or a new figure if `ax` is None.

        Examples
        --------
        We have a model with covariates 'age' and 'sex', and wish to
        plot the probabilities P(endog=y | exog) for males (sex=0) and
        for females (sex=1), as separate paths on the plot.  Since
        'age' is not included below in the map, it is held fixed at
        its mean value.

        >>> import numpy as np
        >>> import pandas as pd
        >>> import statsmodels.formula.api as smf
        >>> rng = np.random.default_rng(12345)
        >>> data = pd.DataFrame({"age": rng.uniform(20, 60, 300),
        ...                      "sex": rng.integers(0, 2, 300),
        ...                      "y": rng.integers(0, 3, 300)})
        >>> groups = np.repeat(np.arange(100), 3)
        >>> model = smf.nominal_gee("y ~ age + sex", groups, data)
        >>> rslt = model.fit()
        >>> ex = [{"sex": 1}, {"sex": 0}]
        >>> fig = rslt.plot_distribution(exog_values=ex)
        """

        from statsmodels.graphics import utils as gutils

        if ax is None:
            fig, ax = gutils.create_mpl_ax(ax)
        else:
            fig = ax.get_figure()

        # If no covariate patterns are specified, create one with all
        # variables set to their mean values.
        if exog_values is None:
            exog_values = [
                {},
            ]

        exog_means, offset = self._exog_offset_means()
        exog_names = [str(x) for x in self.model._exog_orig_names()]

        for ev in exog_values:

            exog = exog_means.copy()

            for k in ev.keys():
                exog[self._exog_name_index(k, exog_names)] = ev[k]

            prob = self.model.predict(self.params, exog=exog[None, :], offset=offset)

            ax.plot(self.model.endog_values, prob[0], "o-")

        ax.set_xlabel("Response value")
        ax.set_ylabel("Probability")
        ax.set_xticks(self.model.endog_values)
        ax.set_xticklabels(self.model.endog_values)
        ax.set_ylim(0, 1)

        return fig


class NominalGEEResultsWrapper(GEEResultsWrapper):
    pass


wrap.populate_wrapper(NominalGEEResultsWrapper, NominalGEEResults)


class _MultinomialLogit(Link):
    """
    The multinomial logit transform, only for use with GEE.

    Notes
    -----
    The data are assumed coded as binary indicators, where each
    observed multinomial value y is coded as I(y == S[0]), ..., I(y ==
    S[-1]), where S is the set of possible response labels, excluding
    the largest one.  Therefore functions in this class should only
    be called using vector argument whose length is a multiple of |S|
    = ncut, which is an argument to be provided when initializing the
    class.

    Only the inverse transform is implemented.
    """

    def __init__(self, ncut):
        self.ncut = ncut

    def __call__(self, p):
        """
        The multinomial logit transform, which is not implemented.

        Parameters
        ----------
        p : array_like
            Probabilities

        Raises
        ------
        NotImplementedError
            Always. ``Link.__call__`` returns the exception class instead of
            raising it, so that the null model of the results failed later
            with a ``TypeError``.
        """
        raise NotImplementedError(
            "The multinomial logit link of NominalGEE only has the inverse transform"
        )

    def inverse(self, lpr):
        """
        Inverse of the multinomial logit transform, which gives the
        expected values of the data as a function of the linear
        predictors.

        Parameters
        ----------
        lpr : array_like
            The linear predictors.  Length must be divisible by `ncut`.

        Returns
        -------
        prob : ndarray
            Probabilities, or expected values
        """

        expval = np.exp(lpr)

        denom = 1 + np.reshape(expval, (len(expval) // self.ncut, self.ncut)).sum(1)
        denom = np.kron(denom, np.ones(self.ncut, dtype=np.float64))

        prob = expval / denom

        return prob


class _Multinomial(families.Family):
    """
    Pseudo-link function for fitting nominal multinomial models with
    GEE.  Not for use outside the GEE class.
    """

    links = [
        _MultinomialLogit,
    ]
    variance = varfuncs.binary
    safe_links = [
        _MultinomialLogit,
    ]

    def __init__(self, nlevels, check_link=True):
        """
        Parameters
        ----------
        nlevels : int
            The number of distinct categories for the multinomial
            distribution.
        check_link : bool, optional
            If True (default), then an exception is raised if the link is
            invalid for the family.
            If False, then the link is not checked.
        """
        self._check_link = check_link
        self.initialize(nlevels)

    def initialize(self, nlevels):
        self.ncut = nlevels - 1
        self.link = _MultinomialLogit(self.ncut)


class GEEMargins:
    """
    Estimated marginal effects for a regression model fit with GEE.

    Parameters
    ----------
    results : GEEResults
        The results instance of a fitted GEE model.
    args : tuple
        Args are passed to `get_margeff`. This is the same as
        results.get_margeff. See there for more information.
    kwargs : dict, optional
        Keyword args are passed to `get_margeff`. This is the same as
        results.get_margeff. See there for more information.

    Attributes
    ----------
    margeff : ndarray
        The marginal effects of the regressors that are not constant, with
        shape (k_effects,). For an OrdinalGEE or a NominalGEE with more than
        two categories the shape is (k_effects, k_categories), with the
        categories in the order of ``model.endog_values``. If `at` is "all",
        the shape has the number of observations as additional first
        dimension.
    margeff_se : ndarray
        The standard errors of the marginal effects, by the delta method,
        with the shape of `margeff`. Not available if `at` is "all".
    margeff_cov : ndarray
        The covariance of the marginal effects, by the delta method, stacked
        by category for an OrdinalGEE or a NominalGEE with more than two
        categories. Not available if `at` is "all".
    margeff_options : dict
        The values of `method` and `at`.
    """

    def __init__(self, results, args, kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        self._cache = {}
        self.results = results
        self.get_margeff(*args, **kwargs)

    def _reset(self):
        self._cache = {}

    def _dist(self):
        # follow use_t of the results, see GEEResults.conf_int
        if self.results.use_t:
            return stats.t(self.results.df_resid_inference)
        return stats.norm

    @property
    def _stat_name(self):
        return "t" if self.results.use_t else "z"

    @cache_readonly
    def tvalues(self):
        """
        The marginal effects divided by their standard errors.
        """
        _check_at_is_all(self.margeff_options)
        return self.margeff / self.margeff_se

    def summary_frame(self, alpha=0.05):
        """
        Returns a DataFrame summarizing the marginal effects.

        Parameters
        ----------
        alpha : float, optional
            Number between 0 and 1. The confidence intervals have the
            probability 1-alpha.

        Returns
        -------
        frame : DataFrame
            A DataFrame summarizing the marginal effects.
        """
        _check_at_is_all(self.margeff_options)
        from pandas import DataFrame

        names = [
            _transform_names[self.margeff_options["method"]],
            "Std. Err.",
            self._stat_name,
            f"Pr(>|{self._stat_name}|)",
            "Conf. Int. Low",
            "Cont. Int. Hi.",
        ]
        var_names, ynames = self._names()
        if ynames is not None:
            # one block of rows per category, as for MNLogit
            ci = self.conf_int(alpha)
            table = np.column_stack(
                [
                    v.ravel("F")
                    for v in [
                        self.margeff,
                        self.margeff_se,
                        self.tvalues,
                        self.pvalues,
                        ci[:, 0, :],
                        ci[:, 1, :],
                    ]
                ]
            )
            index = pd.MultiIndex.from_arrays(
                [np.repeat(ynames, len(var_names)), np.tile(var_names, len(ynames))],
                names=["endog", "exog"],
            )
            return DataFrame(table, columns=names, index=index)

        table = np.column_stack(
            (
                self.margeff,
                self.margeff_se,
                self.tvalues,
                self.pvalues,
                self.conf_int(alpha),
            )
        )
        return DataFrame(table, columns=names, index=var_names)

    def _names(self):
        # The names of the regressors with an effect, and the names of the
        # categories, or None if there is one equation
        model = self.results.model
        if self._k_eq == 1:
            ind = model.exog.var(0) != 0  # True if not a constant
            names = model.exog_names
            return [name for i, name in enumerate(names) if ind[i]], None
        exog, _ = model._margeff_exog()
        ind = exog.var(0) != 0
        names = model._exog_orig_names()
        var_names = [name for i, name in enumerate(names) if ind[i]]
        levels = _level_names(model.endog_values)
        return var_names, [f"{model.endog_names}={v}" for v in levels]

    @cache_readonly
    def pvalues(self):
        """
        The two-sided p-values of the marginal effects.
        """
        _check_at_is_all(self.margeff_options)
        return self._dist().sf(np.abs(self.tvalues)) * 2

    def conf_int(self, alpha=0.05):
        """
        Returns the confidence intervals of the marginal effects

        Parameters
        ----------
        alpha : float, optional
            Number between 0 and 1. The confidence intervals have the
            probability 1-alpha.

        Returns
        -------
        conf_int : ndarray
            An array with lower, upper confidence intervals for the marginal
            effects.
        """
        _check_at_is_all(self.margeff_options)
        me_se = self.margeff_se
        q = self._dist().ppf(1 - alpha / 2)
        lower = self.margeff - q * me_se
        upper = self.margeff + q * me_se
        return np.asarray(lzip(lower, upper))

    def summary(self, alpha=0.05):
        """
        Returns a summary table for marginal effects

        Parameters
        ----------
        alpha : float, optional
            Number between 0 and 1. The confidence intervals have the
            probability 1-alpha.

        Returns
        -------
        smry : Summary
            A Summary instance.
        """
        _check_at_is_all(self.margeff_options)
        results = self.results
        model = results.model
        title = model.__class__.__name__ + " Marginal Effects"
        method = self.margeff_options["method"]
        top_left = [
            ("Dep. Variable:", [model.endog_names]),
            ("Method:", [method]),
            ("At:", [self.margeff_options["at"]]),
        ]

        from statsmodels.iolib.summary import Summary, summary_params, table_extend

        smry = Summary()
        smry.add_table_2cols(
            self, gleft=top_left, gright=[], yname=model.endog_names, title=title
        )

        header = [
            "",
            _transform_names[method],
            "std err",
            self._stat_name,
            f"P>|{self._stat_name}|",
            f"[{alpha / 2}",
            f"{1 - alpha / 2}]",
        ]
        # NOTE: add_table_params is not general enough yet for margeff
        # could use a refactor with getattr instead of hard-coded params
        # tvalues etc.
        conf_int = self.conf_int(alpha)
        margeff = self.margeff
        margeff_se = self.margeff_se
        tvalues = self.tvalues
        pvalues = self.pvalues

        if self._k_eq > 1:
            # one table per category, as for MNLogit
            var_names, ynames = self._names()
            tables = []
            for eq, yname in enumerate(ynames):
                restup = (
                    results,
                    margeff[:, eq],
                    margeff_se[:, eq],
                    tvalues[:, eq],
                    pvalues[:, eq],
                    conf_int[:, :, eq],
                )
                table = summary_params(
                    restup,
                    xname=var_names,
                    alpha=alpha,
                    use_t=False,
                    skip_header=True,
                )
                table.title = yname
                table.insert_header_row(0, header)
                tables.append(table)
            smry.tables.append(table_extend(tables, keep_headers=True))
            return smry

        exog_names = model.exog_names[:]  # copy
        const_idx = model.data.const_idx
        if const_idx is not None:
            exog_names.pop(const_idx)

        restup = (results, margeff, margeff_se, tvalues, pvalues, conf_int)
        table = summary_params(
            restup,
            xname=exog_names,
            alpha=alpha,
            use_t=False,
            skip_header=True,
        )
        table.insert_header_row(0, header)

        smry.tables.append(table)
        return smry

    def get_margeff(
        self, at="overall", method="dydx", atexog=None, dummy=False, count=False
    ):
        """
        Compute the marginal effects and store them in this instance.

        The parameters are those of `GEEResults.get_margeff`.
        """

        self._reset()  # always reset the cache when this is called
        # TODO: if at is not all or overall, we can also put atexog values
        # in summary table head
        at, method = _check_margeff_args(at, method)
        self.margeff_options = dict(method=method, at=at)
        results = self.results
        model = results.model
        params = results.params
        exog, k_eq = model._margeff_exog()
        self._k_eq = k_eq
        exog = exog.copy()  # copy because values are changed
        if k_eq == 1:
            effects_idx = exog.var(0) != 0
            const_idx = model.data.const_idx
        else:
            # exog is not the design of the model, see _margeff_exog
            effects_idx, const_idx = _get_const_index(exog)

        if dummy:
            _check_discrete_args(at, method)
            dummy_idx, dummy = _get_dummy_index(exog, const_idx)
        else:
            dummy_idx = None

        if count:
            _check_discrete_args(at, method)
            count_idx, count = _get_count_index(exog, const_idx)
        else:
            count_idx = None

        # get the exogenous variables
        exog = _get_margeff_exog(exog, at, atexog, effects_idx)

        # get base marginal effects, handled by sub-classes
        effects = model._derivative_exog(params, exog, method, dummy_idx, count_idx)
        effects = _effects_at(effects, at)
        # the effects of each equation in turn
        k_effects = int(effects_idx.sum())
        effects_idx = np.tile(effects_idx, k_eq)

        if at == "all":
            self.margeff = effects[:, effects_idx]
            if k_eq > 1:
                self.margeff = self.margeff.reshape(-1, k_effects, k_eq, order="F")
        else:
            # Set standard error of the marginal effects by Delta method.
            margeff_cov, margeff_se = margeff_cov_with_se(
                model,
                params,
                exog,
                results.cov_params(),
                at,
                model._derivative_exog,
                dummy_idx,
                count_idx,
                method,
                k_eq,
            )

            # do not care about at constant
            self.margeff_cov = margeff_cov[effects_idx][:, effects_idx]
            self.margeff_se = margeff_se[effects_idx]
            self.margeff = effects[effects_idx]
            if k_eq > 1:
                shape = (k_effects, k_eq)
                self.margeff_se = self.margeff_se.reshape(shape, order="F")
                self.margeff = self.margeff.reshape(shape, order="F")


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "Substitution": "statsmodels.tools.docstring_helpers:Substitution",
    },
)
