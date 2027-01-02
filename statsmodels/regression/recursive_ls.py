"""
Recursive least squares model

Author: Chad Fulton
License: Simplified-BSD
"""

from statsmodels.compat.pandas import deprecate_kwarg

import datetime as dt

import numpy as np
import pandas as pd
from scipy.linalg import null_space, solve_triangular

import statsmodels.base.wrapper as wrap
from statsmodels.formula.formulatools import advance_eval_env
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._validation import is_int_like
from statsmodels.tools.data import _is_using_pandas
from statsmodels.tools.docstring import Docstring, Parameter
from statsmodels.tools.docstring_helpers import Appender
from statsmodels.tools.tools import Bunch
from statsmodels.tsa.base.mlemodel import _MLEModelBase
from statsmodels.tsa.statespace.initialization import Initialization
from statsmodels.tsa.statespace.mlemodel import (
    MLEModel,
    MLEResults,
    MLEResultsWrapper,
    PredictionResults,
    PredictionResultsWrapper,
)
from statsmodels.tsa.statespace.tools import concat

# Columns are alpha = 0.1, 0.05, 0.025, 0.01, 0.005
_cusum_squares_scalars = np.array([
    [1.0729830,   1.2238734,  1.3581015,  1.5174271,  1.6276236],
    [-0.6698868, -0.6700069, -0.6701218, -0.6702672, -0.6703724],
    [-0.5816458, -0.7351697, -0.8858694, -1.0847745, -1.2365861]
])


def _check_no_fit_kwargs(fit_kwargs):
    # RecursiveLS.fit has no options
    if fit_kwargs:
        raise TypeError(
            "RecursiveLS.fit takes no arguments, so fit_kwargs must be empty."
            f" Got {sorted(fit_kwargs)}."
        )


def _coefficient_basis(exog):
    # Triangular matrix T such that the Kalman filter can estimate the states
    # theta = T beta, or None if it can estimate the coefficients beta
    # directly. The filter treats forecast error variances below an absolute
    # tolerance as zero, and its covariance recursions lose precision for
    # ill conditioned regressors, so that large or nearly collinear regressors
    # gave wrong or NaN results. T makes the regressors orthonormal in the
    # first observations that identify all coefficients, so that the exact
    # diffuse periods are well conditioned
    # float32 data would give a float32 T
    exog = np.asarray(exog, dtype=np.float64)
    nobs, k_exog = exog.shape
    if nobs < max(k_exog, 2) or not np.all(np.isfinite(exog)):
        return None
    if (
        np.max(np.linalg.norm(exog, axis=1)) <= 1e2
        and np.linalg.svd(exog / nobs**0.5, compute_uv=False)[-1] >= 1e-2
    ):
        return None
    norms = np.linalg.norm(exog, axis=0)
    if np.any(norms == 0):
        return None
    normalized = exog / norms
    # Keep the results of rank deficient regressors
    if np.linalg.matrix_rank(normalized) < k_exog:
        return None
    lower, upper = k_exog, nobs
    while lower < upper:
        middle = (lower + upper) // 2
        if np.linalg.matrix_rank(normalized[:middle]) == k_exog:
            upper = middle
        else:
            lower = middle + 1
    return np.linalg.qr(exog[:lower], mode="r")


def _to_coefficients(results, basis):
    # Convert the output of the filter or smoother for the states
    # theta = basis @ beta into the output for the coefficients beta
    inverse = solve_triangular(basis, np.eye(len(basis)))
    conversions = {
        # states and gains
        "ij,j...->i...": [
            "initial_state", "filtered_state", "predicted_state",
            "smoothed_state", "_kalman_gain", "M", "M_diffuse", "tmp1",
        ],
        # covariances of the states
        "ij,jk...,lk->il...": [
            "initial_state_cov", "filtered_state_cov", "predicted_state_cov",
            "predicted_diffuse_state_cov", "smoothed_state_cov",
            "smoothed_state_autocov",
        ],
    }
    for subscripts, names in conversions.items():
        matrices = (inverse, inverse) if "lk" in subscripts else (inverse,)
        for name in names:
            value = getattr(results, name, None)
            if value is None:
                continue
            args = (matrices[0], value) + matrices[1:]
            setattr(results, name, np.einsum(subscripts, *args, optimize=True))
    # The smoothing estimators and their covariances transform inversely
    for name in [
        "scaled_smoothed_estimator", "scaled_smoothed_estimator_presample",
        "scaled_smoothed_diffuse_estimator",
    ]:
        value = getattr(results, name, None)
        if value is not None:
            setattr(results, name, np.einsum("ji,j...->i...", basis, value))
    for name in [
        "scaled_smoothed_estimator_cov",
        "scaled_smoothed_estimator_cov_presample",
        "scaled_smoothed_diffuse1_estimator_cov",
        "scaled_smoothed_diffuse2_estimator_cov",
    ]:
        value = getattr(results, name, None)
        if value is not None:
            value = np.einsum(
                "ji,jk...,kl->il...", basis, value, basis, optimize=True
            )
            setattr(results, name, value)
    value = getattr(results, "innovations_transition", None)
    if value is not None:
        results.innovations_transition = np.einsum(
            "ij,jk...,kl->il...", inverse, value, basis, optimize=True
        )
    if results.tmp3 is not None:
        results.tmp3 = np.einsum("ij...,jk->ik...", results.tmp3, basis)


def _correct_loglike(results, design, basis):
    # The exact diffuse likelihood depends on the parameterization of the
    # diffuse states: replace the variances of the diffuse forecast errors of
    # theta = basis @ beta with those of beta
    nobs_diffuse = results.nobs_diffuse
    variances = results.forecasts_error_diffuse_cov
    if results.llf_obs is None or variances.shape[2] < nobs_diffuse:
        # Only the sum is stored
        correction = -np.sum(np.log(np.abs(np.diag(basis))))
        results.llf += correction
        return
    diagonal = np.diagonal(variances)[:nobs_diffuse]
    # The observations that reduced the diffuse covariance, in order
    periods, variables = np.nonzero(diagonal > 1e-10)
    rows = design[variables, :, periods].astype(np.float64)
    # QR of the rows, with the variables in order of decreasing magnitude so
    # that it is accurate for variables in very different units
    order = np.argsort(-np.abs(rows).max(axis=0))
    exact = np.diag(np.linalg.qr(rows[:, order].T, mode="r")) ** 2
    np.add.at(
        results.llf_obs,
        periods,
        0.5 * np.log(diagonal[periods, variables] / exact),
    )
    variances[variables, variables, periods] = exact
    results.llf = np.sum(results.llf_obs[results.loglikelihood_burn:])


class RecursiveLS(MLEModel):
    r"""
    Recursive least squares

    Parameters
    ----------
    endog : array_like
        The observed time-series process :math:`y`
    exog : array_like
        Array of exogenous regressors, shaped nobs x k.
    constraints : {None, array_like, str, tuple}, optional
        - array : An r x k array where r is the number of restrictions to
          test and k is the number of regressors. It is assumed that the
          linear combination is equal to zero.
        - str : The full hypotheses to test can be given as a string.
        - tuple : A tuple of arrays in the form (R, q), ``q`` can be
          either a scalar or a length p row vector.
    **kwargs
        Keyword arguments may be used to provide default values for state
        space matrices or for Kalman filtering options. See
        `Representation`, and `KalmanFilter` for more details.

    Notes
    -----
    Recursive least squares (RLS) corresponds to expanding window ordinary
    least squares (OLS).

    This model applies the Kalman filter to compute recursive estimates of the
    coefficients and recursive residuals.

    Out-of-sample predictions and forecasts of the results (``forecast``,
    ``predict``, ``get_forecast`` and ``get_prediction``) require the
    regressors of the new periods through the ``exog`` argument, an array with
    one row per period from the end of the sample to the last period
    predicted and one column per regressor. This includes the constant if the
    model has one. For a model created with ``from_formula`` no formula is
    evaluated for the new periods, so ``exog`` must contain all columns of
    ``model.exog_names``, including ``Intercept`` for a model with a constant.

    If the regressors are large or nearly collinear, such as a year or a
    level in dollars next to a constant, the filter estimates a triangular
    transformation of the coefficients, which makes the regressors orthonormal
    in the first observations that identify all coefficients, and the results
    are converted back to the coefficients. The estimates before all
    coefficients are identified, in the first `nobs_diffuse` periods, are not
    unique and depend on the parameterization.

    .. versionchanged:: 0.16.0

       Large or nearly collinear regressors are transformed in the filter. The
       estimates, their covariances and the statistics of the results were
       inaccurate or NaN, for example for the Longley and macrodata data sets.

    .. versionchanged:: 0.16.0

       Integer and boolean data are converted to double, as in all state space
       models. The uncentered total sum of squares, and the R-squared of a
       model without a constant, overflowed for small integer data such as
       int8.

    References
    ----------
    .. [1] Durbin, James, and Siem Jan Koopman. 2012.
       Time Series Analysis by State Space Methods: Second Edition.
       Oxford University Press.

    """

    def __init__(self, endog, exog, constraints=None, **kwargs):
        # Standardize data
        endog_using_pandas = _is_using_pandas(endog, None)
        if not endog_using_pandas:
            endog = np.asanyarray(endog)

        exog_is_using_pandas = _is_using_pandas(exog, None)
        if not exog_is_using_pandas:
            exog = np.asarray(exog)

        # Make sure we have 2-dimensional array
        if exog.ndim == 1:
            if not exog_is_using_pandas:
                exog = exog[:, None]
            else:
                exog = pd.DataFrame(exog)

        self.k_exog = exog.shape[1]

        # The constraints as given, which clone passes on
        self.constraints = constraints

        # Handle constraints
        self.k_constraints = 0
        self._r_matrix = self._q_matrix = None
        if constraints is not None:
            from statsmodels.base.data import handle_data
            from statsmodels.formula._manager import FormulaManager
            data = handle_data(endog, exog, **kwargs)
            names = data.param_names
            lc = FormulaManager().get_linear_constraints(
                constraints, names, func="RecursiveLS", names="constraints"
            )
            self._r_matrix, self._q_matrix = lc.constraint_matrix, lc.constraint_values
            self.k_constraints = self._r_matrix.shape[0]

            nobs = len(endog)
            constraint_endog = np.zeros((nobs, len(self._r_matrix)))
            if endog_using_pandas:
                constraint_endog = pd.DataFrame(constraint_endog,
                                                index=endog.index)
                endog = concat([endog, constraint_endog], axis=1)
                # Complexity needed to handle multiple version of pandas
                # Pandas >= 2 can use endog.iloc[:, 1:] = self._q_matrix.T
                endog.iloc[:, 1:] = np.tile(self._q_matrix.T, (nobs, 1))
            else:
                endog = np.concatenate(
                    [np.asarray(endog).reshape(nobs, -1), constraint_endog], axis=1
                )
                endog[:, 1:] = np.tile(self._q_matrix.T, (nobs, 1))

        # Handle coefficient initialization
        kwargs.setdefault("initialization", "diffuse")

        # Remove some formula-specific kwargs
        formula_kwargs = ["missing", "missing_idx", "formula", "model_spec"]
        for name in formula_kwargs:
            kwargs.pop(name, None)

        # Initialize the state space representation
        super().__init__(
            endog, k_states=self.k_exog, exog=exog, **kwargs)

        # The arguments that clone copies to the new model, besides the
        # data: the constraints and the state space options
        self._init_keys += ["constraints"] + list(kwargs.keys())

        # Use univariate filtering by default
        self.ssm.filter_univariate = True

        # Concentrate the scale out of the likelihood function
        self.ssm.filter_concentrated = True

        # Setup the state space representation
        self["design"] = np.zeros((self.k_endog, self.k_states, self.nobs))
        self["design", 0] = self.exog[:, :, None].T
        if self._r_matrix is not None:
            self["design", 1:, :] = self._r_matrix[:, :, None]
        self["transition"] = np.eye(self.k_states)

        # Notice that the filter output does not depend on the measurement
        # variance, so we set it here to 1
        self["obs_cov", 0, 0] = 1.
        self["transition"] = np.eye(self.k_states)

        # Linear constraints are technically imposed by adding "fake" endog
        # variables that are used during filtering, but for all model- and
        # results-based purposes we want k_endog = 1.
        if self._r_matrix is not None:
            self.k_endog = 1

        # The reparameterization of the coefficients used in the filter, and
        # the initial state in it when these results are extended
        observed = ~np.isnan(self.endog[:, 0])
        self._basis = _coefficient_basis(self.exog[observed])
        self._basis_initialization = None

    def _run_filter(self, method, **kwargs):
        # Run `method`, the filter or the smoother of MLEModel, for the states
        # self._basis @ beta, and return its output for beta
        basis = self._basis
        initialization = self.ssm.initialization
        if basis is not None and initialization.initialization_type != "diffuse":
            # Other initializations are kept, except that of `extend`
            known = self._basis_initialization
            if known is None or known[0] is not initialization:
                basis = None
        if basis is None:
            return method([], transformed=True, cov_type="none",
                          return_ssm=True, **kwargs)

        design = self["design"]
        obs_intercept = self["obs_intercept"]
        new_design = np.einsum(
            "ij...,jk->ik...",
            design,
            solve_triangular(basis, np.eye(self.k_states)),
        )
        new_obs_intercept = obs_intercept.copy()
        if self._r_matrix is not None:
            # Scale the noiseless constraint rows to unit length, keeping the
            # constraints, so that their variances are not taken to be zero
            norms = np.linalg.norm(new_design[1:, :, 0], axis=1)
            new_design[1:] /= norms[:, None, None]
            values = self._q_matrix.ravel()
            new_obs_intercept = np.zeros((self.ssm.k_endog, 1))
            new_obs_intercept[1:, 0] = values - values / norms
        try:
            self["design"] = new_design
            self["obs_intercept"] = new_obs_intercept
            if initialization.initialization_type != "diffuse":
                self.ssm.initialization = self._basis_initialization[1]
            results = method([], transformed=True, cov_type="none",
                             return_ssm=True, **kwargs)
        finally:
            self["design"] = design
            self["obs_intercept"] = obs_intercept
            self.ssm.initialization = initialization

        results.design = design.copy(order="F")
        results.obs_intercept = obs_intercept.copy(order="F")
        results.initialization = initialization
        # `extend` continues the recursions of theta, which is more accurate
        # than converting beta back
        results._coefficient_basis = (
            basis,
            results.predicted_state[..., -1].copy(),
            results.predicted_state_cov[..., -1].copy(),
        )
        _to_coefficients(results, basis)
        if self._r_matrix is not None:
            # The coefficients that the constraints determine have no
            # variance, but the conversion leaves rounding errors, which can
            # be negative
            fixed = np.all(np.abs(null_space(self._r_matrix)) < 1e-10, axis=1)
            for name in [
                "filtered_state_cov", "predicted_state_cov",
                "smoothed_state_cov", "smoothed_state_autocov",
            ]:
                value = getattr(results, name, None)
                if value is not None:
                    value[fixed] = 0
                    value[:, fixed] = 0
        if results.nobs_diffuse > 0:
            _correct_loglike(results, design, basis)
        return results

    def loglike(self, params, *args, **kwargs):
        """
        Loglikelihood evaluation

        Parameters
        ----------
        params : array_like
            The model has no estimated parameters, so this must be empty.
        *args
            Passed to the method of MLEModel. Not used for regressors that the
            filter transforms, see the Notes of the class.
        **kwargs
            Passed to the method of MLEModel. Not used for regressors that the
            filter transforms, see the Notes of the class.

        Returns
        -------
        float
            The exact diffuse loglikelihood.
        """
        if self._basis is None:
            return super().loglike(params, *args, **kwargs)
        return self.filter(return_ssm=True).llf

    def loglikeobs(self, params, *args, **kwargs):
        """
        Loglikelihood of each observation

        Parameters
        ----------
        params : array_like
            The model has no estimated parameters, so this must be empty.
        *args
            Passed to the method of MLEModel. Not used for regressors that the
            filter transforms, see the Notes of the class.
        **kwargs
            Passed to the method of MLEModel. Not used for regressors that the
            filter transforms, see the Notes of the class.

        Returns
        -------
        ndarray
            The exact diffuse loglikelihood of each observation.
        """
        if self._basis is None:
            return super().loglikeobs(params, *args, **kwargs)
        return self.filter(return_ssm=True).llf_obs

    @classmethod
    def from_formula(cls, formula, data, subset=None, constraints=None, eval_env=None):
        """
        Create a `RecursiveLS` model instance from a formula and dataframe.

        Parameters
        ----------
        formula : str or generic Formula object
            The formula specifying the model.
        data : array_like
            The data for the model. See Notes.
        subset : array_like, optional
            An array-like object of booleans, integers, or index values that
            indicate the subset of df to use in the model. Assumes df is a
            `pandas.DataFrame`.
        constraints : {None, array_like, str, tuple}, optional
            See `RecursiveLS` for details.
        eval_env : int or dict, optional
            The namespace in which variables of the formula that are not in
            ``data`` are looked up. None (the default) or 1 is the namespace
            that calls ``from_formula``, an integer k the namespace k stack
            frames above it, -1 an empty namespace, and a dict maps names to
            values.

            .. versionadded:: 0.16.0

        Returns
        -------
        model : RecursiveLS instance
        """
        kwargs = {"eval_env": eval_env}
        advance_eval_env(kwargs)
        # Skip the from_formula of the MLE models, which raises, for the
        # formula support of the base model
        return super(_MLEModelBase, cls).from_formula(formula, data, subset,
                                                      constraints=constraints,
                                                      **kwargs)

    def clone(self, endog, exog=None, **kwargs):
        """
        Clone the model with new data and optionally new specification

        Parameters
        ----------
        endog : array_like
            The observed time-series process :math:`y`.
        exog : array_like
            Array of exogenous regressors for the new data, shaped nobs x k.
        **kwargs
            Keyword arguments to pass to the new model constructor, such as
            `constraints`. Those that are not specified are copied from the
            specification of the current model.

        Returns
        -------
        RecursiveLS

        Notes
        -----
        .. versionadded:: 0.16.0

           Before, clone raised NotImplementedError, and so did the methods
           of the results that need it: `append`, `extend`, `apply`, and
           `simulate` with `exog` beyond the end of the sample.
        """
        return self._clone_from_init_kwds(endog, exog=exog, **kwargs)

    def _validate_can_fix_params(self, param_names):
        raise ValueError("Linear constraints on coefficients should be given"
                         " using the `constraints` argument in constructing."
                         " the model. Other parameter constraints are not"
                         " available in the recursive least squares model.")

    def fit(self):
        """
        Fits the model by application of the Kalman filter

        Returns
        -------
        RecursiveLSResults
            The fitted results object.

        """
        smoother_results = self.smooth(return_ssm=True)

        with self.ssm.fixed_scale(smoother_results.scale):
            res = self.smooth()

        return res

    def filter(self, return_ssm=False, **kwargs):
        """
        Apply the Kalman filter to compute the recursive estimates

        Parameters
        ----------
        return_ssm : bool, optional
            If True, return the output of the state space model, a
            ``FilterResults`` instance, instead of a results object.
            Default is False.
        **kwargs
            Additional keyword arguments passed to ``MLEModel.filter``, and
            from there to the Kalman filter.

        Returns
        -------
        RecursiveLSResults or FilterResults
            The results of the recursive least squares model, whose ``params``
            and ``cov_params`` are the estimates from the entire sample.
        """
        # Get the state space output
        result = self._run_filter(super().filter, **kwargs)

        # Wrap in a results object
        if not return_ssm:
            params = result.filtered_state[:, -1]
            cov_kwds = {
                "custom_cov_type": "nonrobust",
                "custom_cov_params": result.filtered_state_cov[:, :, -1],
                "custom_description": ("Parameters and covariance matrix"
                                       " estimates are RLS estimates"
                                       " conditional on the entire sample.")
            }
            result = RecursiveLSResultsWrapper(
                RecursiveLSResults(self, params, result, cov_type="custom",
                                   cov_kwds=cov_kwds)
            )

        return result

    def smooth(self, return_ssm=False, **kwargs):
        """
        Apply the Kalman filter and smoother to compute the estimates

        Parameters
        ----------
        return_ssm : bool, optional
            If True, return the output of the state space model, a
            ``SmootherResults`` instance, instead of a results object.
            Default is False.
        **kwargs
            Additional keyword arguments passed to ``MLEModel.smooth``, and
            from there to the Kalman filter and smoother.

        Returns
        -------
        RecursiveLSResults or SmootherResults
            The results of the recursive least squares model, whose ``params``
            and ``cov_params`` are the estimates from the entire sample.
        """
        # Get the state space output
        result = self._run_filter(super().smooth, **kwargs)

        # Wrap in a results object
        if not return_ssm:
            params = result.filtered_state[:, -1]
            cov_kwds = {
                "custom_cov_type": "nonrobust",
                "custom_cov_params": result.filtered_state_cov[:, :, -1],
                "custom_description": ("Parameters and covariance matrix"
                                       " estimates are RLS estimates"
                                       " conditional on the entire sample.")
            }
            result = RecursiveLSResultsWrapper(
                RecursiveLSResults(self, params, result, cov_type="custom",
                                   cov_kwds=cov_kwds)
            )

        return result

    @property
    def endog_names(self):
        endog_names = super().endog_names
        return endog_names[0] if isinstance(endog_names, list) else endog_names

    @property
    def param_names(self):
        return self.exog_names

    @property
    def start_params(self):
        # Only parameter is the measurement disturbance standard deviation
        return np.zeros(0)

    def update(self, params, **kwargs):
        """
        Update the parameters of the model

        This model has no estimable parameters, since the regression
        coefficients are recursively estimated as part of the Kalman
        filter state vector rather than through a `params` vector.
        Consequently, this method is a no-op.

        Parameters
        ----------
        params : array_like
            Array of new parameters. Always empty for this model.
        **kwargs
            Additional keyword arguments. Not used.
        """

    @deprecate_kwarg("random_state", "rng")
    @Appender(MLEModel.simulate.__doc__)
    def simulate(self, params, nsimulations, *args, **kwargs):
        if self._r_matrix is None:
            return super().simulate(params, nsimulations, *args, **kwargs)
        return self._simulation_model().simulate(params, nsimulations, *args, **kwargs)

    def _simulation_model(self):
        # The constraints enter the state space form as further observations
        # without noise, through which the filter imposes them on the
        # coefficients. A simulation draws the dependent variable from given
        # coefficients, so it uses the model without them, with the variance
        # of the dependent variable of this model (scaled within fixed_scale)
        endog = self.data.orig_endog
        if isinstance(endog, pd.DataFrame):
            endog = endog.iloc[:, 0]
        else:
            endog = np.asarray(endog)[:, 0]
        mod = self.clone(endog, exog=self.data.orig_exog, constraints=None)
        mod.ssm["obs_cov"] = self.ssm["obs_cov"][:1, :1]
        return mod


_get_prediction_doc = Docstring(MLEResults.get_prediction.__doc__)
_get_prediction_doc.remove_parameters("dynamic")
_get_prediction_doc.insert_parameters(
    "end",
    Parameter(
        "dynamic",
        "bool, int, str, or datetime, optional",
        [
            "Integer offset relative to `start` at which to begin dynamic",
            "prediction. Can also be an absolute date string to parse or a",
            "datetime type (these are not interpreted as offsets).",
            "Prior to this observation, true endogenous values will be used for",
            "prediction; starting with this observation and continuing through",
            "the end of prediction, forecasted endogenous values will be used",
            "instead.",
            "",
            ".. versionchanged:: 0.16.0",
            "",
            "    A date string is the date at which dynamic prediction begins.",
            "    Its location was used as an offset relative to `start`, so",
            "    dynamic prediction began late unless `start` was the first",
            "    observation. A datetime raised a TypeError.",
        ],
    ),
)
_get_prediction_doc.replace_block(
    "Returns",
    Parameter(
        "predictions",
        "PredictionResults",
        [
            "PredictionResults instance containing in-sample predictions /",
            "out-of-sample forecasts and results including confidence intervals.",
            "",
            ".. versionchanged:: 0.16.0",
            "",
            "    With constraints, the predictions are those of the dependent",
            "    variable only. Before, they also held those of the extra",
            "    variables through which the constraints are imposed, as a",
            "    second column, and pandas data raised a TypeError.",
        ],
    ),
)
# The out-of-sample design comes from exog or the design keyword; the model
# is not extended
_get_prediction_doc.remove_parameters(["extend_model", "extend_kwargs"])


class RecursiveLSResults(MLEResults):
    """
    Class to hold results from fitting a recursive least squares model

    Parameters
    ----------
    model : RecursiveLS instance
        The fitted model instance
    params : ndarray
        The regression coefficients estimated from the entire sample.
    filter_results : KalmanFilter results
        The output of the Kalman filter or smoother of the model.
    cov_type : str, optional
        The covariance estimator. ``RecursiveLS.filter`` and
        ``RecursiveLS.smooth`` use "custom", with the covariance of the
        recursive estimates passed through ``cov_kwds``.
    **kwargs
        Additional keyword arguments passed to ``MLEResults``, such as
        ``cov_kwds``.

    Attributes
    ----------
    specification : Bunch
        The number of regressors, ``k_exog``, and of linear constraints,
        ``k_constraints``, of the model.

    See Also
    --------
    statsmodels.tsa.statespace.kalman_filter.FilterResults
    statsmodels.tsa.statespace.mlemodel.MLEResults

    """

    def __init__(self, model, params, filter_results, cov_type="opg",
                 **kwargs):
        super().__init__(
            model, params, filter_results, cov_type, **kwargs)

        # Since we are overriding params with things that are not MLE params,
        # need to adjust df's. Missing values of endog are not observations.
        q = max(self.loglikelihood_burn, self.k_diffuse_states)
        self.df_model = q - self.model.k_constraints
        n_missing = int(np.sum(~self._observed[self.loglikelihood_burn:]))
        self.df_resid = self.nobs_effective - n_missing - self.df_model

        # Save _init_kwds
        self._init_kwds = self.model._get_init_kwds()

        # Save the model specification
        self.specification = Bunch(k_exog=self.model.k_exog, k_constraints=self.model.k_constraints)

        # Adjust results to remove "faux" endog from the constraints
        if self.model._r_matrix is not None:
            for name in ["forecasts", "forecasts_error",
                         "forecasts_error_cov", "standardized_forecasts_error",
                         "forecasts_error_diffuse_cov"]:
                setattr(self, name, getattr(self, name)[0:1])

    @property
    def _observed(self):
        # The periods in which the dependent variable is observed. The
        # filter skips the others, whose recursive residual is NaN.
        return ~np.isnan(self.filter_results.endog[0])

    @property
    def recursive_coefficients(self):
        """
        Estimates of regression coefficients, recursively estimated

        Returns
        -------
        out : Bunch
            Has the following attributes:

            - `filtered`: a time series array with the filtered estimate of
                          the component
            - `filtered_cov`: a time series array with the filtered estimate of
                          the variance/covariance of the component
            - `smoothed`: a time series array with the smoothed estimate of
                          the component, or None if the results come from
                          ``RecursiveLS.filter``
            - `smoothed_cov`: a time series array with the smoothed estimate of
                          the variance/covariance of the component, or None
                          if the results come from ``RecursiveLS.filter``
            - `offset`: an integer giving the offset in the state vector where
                        this component begins

        """
        out = None
        spec = self.specification
        start = offset = 0
        end = offset + spec.k_exog
        out = Bunch(
            filtered=self.filtered_state[start:end],
            filtered_cov=self.filtered_state_cov[start:end, start:end],
            smoothed=None, smoothed_cov=None,
            offset=offset
        )
        if self.smoothed_state is not None:
            out.smoothed = self.smoothed_state[start:end]
        if self.smoothed_state_cov is not None:
            out.smoothed_cov = (
                self.smoothed_state_cov[start:end, start:end])
        return out

    @cache_readonly
    def resid_recursive(self):
        r"""
        Recursive residuals

        Returns
        -------
        resid_recursive : ndarray or Series
            An array of length `nobs` holding the recursive
            residuals.

            .. versionchanged:: 0.16.0

               This is a Series for pandas data. It was always an ndarray.

            .. versionchanged:: 0.16.0

               The residual is NaN in the periods in which the dependent
               variable is missing. It was 0.

        These quantities are defined in, for example, Harvey (1989)
        section 5.4. In fact, there he defines the standardized innovations in
        equation 5.4.1, but in his version they have non-unit variance, whereas
        the standardized forecast errors computed by the Kalman filter here
        assume unit variance. To convert to Harvey's definition, we need to
        multiply by the standard deviation.

        Harvey notes that in smaller samples, "although the second moment
        of the :math:`\tilde \sigma_*^{-1} \tilde v_t`'s is unity, the
        variance is not necessarily equal to unity as the mean need not be
        equal to zero", and he defines an alternative version (which are
        not provided here).

        """
        return (self.filter_results.standardized_forecasts_error[0] *
                self.scale**0.5)

    @cache_readonly
    def cusum(self):
        r"""
        Cumulative sum of standardized recursive residuals statistics

        An array of length `nobs - d` holding the CUSUM statistics, where
        `d` is ``max(nobs_diffuse, loglikelihood_burn)``, which is `k_exog`
        less the number of linear constraints by default. The CUSUM
        statistic takes the form:

        .. math::

            W_t = \frac{1}{\hat \sigma} \sum_{j=d+1}^t w_j

        where :math:`w_j` is the recursive residual at time :math:`j` and
        :math:`\hat \sigma` is the sample standard deviation (with `T - d - 1`
        degrees of freedom) of the recursive residuals :math:`w_{d+1}, \dots,
        w_T`.

        Excludes the first `d` datapoints. :math:`\hat \sigma` uses only
        the periods in which the dependent variable is observed, and the
        statistic does not change in the periods in which it is missing.

        .. versionchanged:: 0.16.0

           :math:`\hat \sigma` excludes the periods in which the dependent
           variable is missing. It included them with a zero residual.

        Due to differences in the way :math:`\hat \sigma` is calculated, the
        output of this function differs slightly from the output in the
        R package strucchange and the Stata contributed .ado file cusum6. The
        calculation in this package is consistent with the description of
        Brown et al. (1975)

        References
        ----------
        .. [1] Brown, R. L., J. Durbin, and J. M. Evans. 1975.
           "Techniques for Testing the Constancy of
           Regression Relationships over Time."
           Journal of the Royal Statistical Society.
           Series B (Methodological) 37 (2): 149-92.

        """
        d = max(self.nobs_diffuse, self.loglikelihood_burn)
        resid = self.resid_recursive[d:]
        sigma = np.std(resid[self._observed[d:]], ddof=1)
        # nancumsum: the missing periods do not change the sum
        return np.nancumsum(resid) / sigma

    @cache_readonly
    def cusum_squares(self):
        r"""
        Cumulative sum of squares of standardized recursive residuals
        statistics

        Returns
        -------
        cusum_squares : ndarray
            An array of length `nobs - d` holding the CUSUM of squares
            statistics, where `d` is ``max(nobs_diffuse, loglikelihood_burn)``,
            which is `k_exog` less the number of linear constraints by
            default.

        The CUSUM of squares statistic takes the form:

        .. math::

            s_t = \left ( \sum_{j=d+1}^t w_j^2 \right ) \Bigg /
                  \left ( \sum_{j=d+1}^T w_j^2 \right )

        where :math:`w_j` is the recursive residual at time :math:`j`.

        Excludes the first `d` datapoints.

        Based on the work of:

        Brown, R. L., J. Durbin, and J. M. Evans. 1975.
           "Techniques for Testing the Constancy of
           Regression Relationships over Time."
           Journal of the Royal Statistical Society.
           Series B (Methodological) 37 (2): 149-92.
        """
        d = max(self.nobs_diffuse, self.loglikelihood_burn)
        numer = np.nancumsum(self.resid_recursive[d:]**2)
        denom = numer[-1]
        return numer / denom

    @cache_readonly
    def llf_recursive_obs(self):
        """
        Loglikelihood at each observation, computed from recursive residuals

        .. versionchanged:: 0.16.0

           The log of the normal density is computed directly. It was the
           log of the density, which is -inf for a recursive residual of
           more than about 38 standard deviations.
        """
        from scipy.stats import norm
        return norm.logpdf(self.resid_recursive, loc=0, scale=self.scale**0.5)

    @cache_readonly
    def llf_recursive(self):
        """
        Loglikelihood defined by recursive residuals, equivalent to OLS

        The sum of ``llf_recursive_obs`` over the periods in which the
        dependent variable is observed.

        .. versionchanged:: 0.16.0

           The periods in which the dependent variable is missing are
           excluded. They were included with a zero residual.
        """
        return np.sum(self.llf_recursive_obs[self._observed])

    @cache_readonly
    def ssr(self):
        """
        Sum of squared recursive residuals

        .. versionchanged:: 0.16.0

           The periods in which the dependent variable is missing are not
           counted. They were, so that ``ssr`` was too large.

        .. versionchanged:: 0.16.0

           The recursive residuals before the last coefficient is identified,
           for example those before a dummy variable is first nonzero, are
           counted. ``ssr`` and the statistics computed from it, the scale and
           the standard errors did not include them.
        """
        # The residuals that the scale is computed from: those of the diffuse
        # periods that do not identify a coefficient, which with constraints
        # can be a residual of a constraint, and all the later ones
        start = max(self.loglikelihood_burn, self.nobs_diffuse)
        n_resid = (
            self.filter_results._nobs_diffuse_finite
            + np.sum(self._observed[start:])
        )
        return n_resid * self.filter_results.obs_cov[0, 0, 0]

    @cache_readonly
    def centered_tss(self):
        """
        Centered total sum of squares

        .. versionchanged:: 0.16.0

           With constraints, the mean is that of the dependent variable. It
           included the constraint values, which are imposed through extra
           rows of the endog of the state space model, so that the total sum
           of squares, ``ess`` and ``rsquared`` were wrong.

        .. versionchanged:: 0.16.0

           Missing values of the dependent variable are excluded. It was
           nan.
        """
        endog = self.filter_results.endog[0][self._observed]
        return np.sum((endog - np.mean(endog)) ** 2)

    @cache_readonly
    def uncentered_tss(self):
        """
        Uncentered total sum of squares

        .. versionchanged:: 0.16.0

           Missing values of the dependent variable are excluded. It was
           nan.
        """
        endog = self.filter_results.endog[0][self._observed]
        return np.sum(endog**2)

    @cache_readonly
    def ess(self):
        """Explained sum of squares"""
        if self.k_constant:
            return self.centered_tss - self.ssr
        else:
            return self.uncentered_tss - self.ssr

    @cache_readonly
    def rsquared(self):
        """R-squared"""
        if self.k_constant:
            return 1 - np.divide(self.ssr, self.centered_tss)
        else:
            return 1 - np.divide(self.ssr, self.uncentered_tss)

    @cache_readonly
    def mse_model(self):
        """
        Mean squared error of the model

        The explained sum of squares divided by the number of regression
        coefficients less the number of constraints, not counting the
        constant, as in OLS.

        .. versionchanged:: 0.16.0

           The constant is not counted for a model that has one. The
           divisor was ``df_model``, which counts it.
        """
        return self.ess / (self.df_model - self.k_constant)

    @cache_readonly
    def mse_resid(self):
        """Mean squared error of the residuals"""
        return self.ssr / self.df_resid

    @cache_readonly
    def mse_total(self):
        """
        Total mean squared error

        The centered total sum of squares divided by ``df_resid + df_model -
        1`` for a model with a constant, and the uncentered one divided by
        ``df_resid + df_model`` otherwise, as in OLS.

        .. versionchanged:: 0.16.0

           For a model with a constant, the divisor is ``df_resid + df_model
           - 1``. It was ``df_resid + df_model``.
        """
        if self.k_constant:
            return self.centered_tss / (self.df_resid + self.df_model - 1)
        else:
            return self.uncentered_tss / (self.df_resid + self.df_model)

    def _apply(self, mod, refit=False, fit_kwargs=None):
        # The coefficients are the state of the model and the scale is
        # concentrated out, so there are no parameters to keep: the results
        # for the data of `mod` are those of its fit, whether or not `refit`
        # is True
        _check_no_fit_kwargs(fit_kwargs)
        return mod.fit()

    def _extend(self, mod, fit_kwargs):
        # The recursions continue from the last predicted state, so that the
        # coefficients are those of the sample and the new observations
        # together. Its covariance includes the scale of these results,
        # which is kept
        if self.model.k_constraints:
            raise NotImplementedError(
                "Cannot yet extend the results of a model with constraints."
            )
        _check_no_fit_kwargs(fit_kwargs)
        mod.ssm.timing_init_filtered = False
        mod.ssm.initialization = Initialization(
            mod.k_states,
            "known",
            constant=self.predicted_state[..., -1],
            stationary_cov=self.predicted_state_cov[..., -1],
        )
        coefficient_basis = getattr(
            self.filter_results, "_coefficient_basis", None
        )
        if coefficient_basis is not None:
            mod._basis, state, state_cov = coefficient_basis
            mod._basis_initialization = (
                mod.ssm.initialization,
                Initialization(
                    mod.k_states,
                    "known",
                    constant=state,
                    stationary_cov=state_cov,
                ),
            )
        with mod.ssm.fixed_scale(self.scale):
            return mod.smooth()

    def _get_append_model(self, endog, exog, history_start, clone_kwargs):
        if self.model.k_constraints:
            raise NotImplementedError(
                "Cannot yet append observations to a model with constraints."
            )
        return super()._get_append_model(endog, exog, history_start, clone_kwargs)

    def _check_exog_orientation(self, exog, out_of_sample):
        # `design` has shape (k_exog, steps) but `exog` is (steps, k_exog), and
        # the shared validation would silently reshape a transposed array.
        k_exog = self.model.k_exog
        if exog is None or not out_of_sample or k_exog == 1:
            return
        shape = np.shape(exog)
        # Only an array of exactly the transposed shape would be reshaped
        # without an error
        if shape == (k_exog, out_of_sample) and shape[1] != k_exog:
            raise ValueError(
                "`exog` must have one row per new period and one column per "
                f"regressor, i.e. shape ({out_of_sample}, {k_exog}), got "
                f"{shape}. Note that this is the transpose of `design`."
            )

    @Appender(str(_get_prediction_doc))
    def get_prediction(self, start=None, end=None, dynamic=False,
                       information_set="predicted", signal_only=False,
                       index=None, exog=None, **kwargs):
        # Note: need to override this, because we currently do not support
        # dynamic prediction or forecasts when there are constraints.
        if start is None:
            start = self.model._index[0]

        # Handle start, end, dynamic
        start, end, out_of_sample, prediction_index = (
            self.model._get_prediction_index(start, end, index))

        # Handle `dynamic`
        # A Timestamp is a datetime
        if isinstance(dynamic, (bytes, str, dt.datetime)):
            dynamic, _, _ = self.model._get_index_loc(dynamic)
            # A key that covers several dates gives a slice of locations
            if isinstance(dynamic, slice):
                dynamic = dynamic.start
            # Convert to offset relative to start
            dynamic = dynamic - start

        if self.model._r_matrix is not None and (out_of_sample or dynamic):
            raise NotImplementedError("Cannot yet perform out-of-sample or"
                                      " dynamic prediction in models with"
                                      " constraints.")

        # Out-of-sample predictions need the exog values of the new periods,
        # which form the time-varying design matrix of the extension period.
        # An explicit `design` takes precedence and `exog` is then ignored.
        if "design" not in kwargs:
            self._check_exog_orientation(exog, out_of_sample)
            exog = self.model._validate_out_of_sample_exog(exog, out_of_sample)
            if exog is not None:
                kwargs["design"] = np.ascontiguousarray(exog.T[None, :, :])

        # Perform the prediction
        # This is a (k_endog x npredictions) array; do not want to squeeze in
        # case of npredictions = 1
        prediction_results = self.filter_results.predict(
            start, end + out_of_sample + 1, dynamic, **kwargs)

        # The constraints are imposed through extra endog variables. Keep
        # only the regression's own endog, as in the results: the prediction
        # results cache each array under its name with a leading underscore,
        # and compute the filtered and smoothed forecasts from these
        if self.model._r_matrix is not None:
            for name in ["endog", "design", "obs_intercept", "forecasts",
                         "forecasts_error"]:
                value = getattr(prediction_results, name)
                setattr(prediction_results, "_" + name, value[:1])
            for name in ["obs_cov", "forecasts_error_cov"]:
                value = getattr(prediction_results, name)
                setattr(prediction_results, "_" + name, value[:1, :1])

        # Return a new mlemodel.PredictionResults object
        res_obj = PredictionResults(self, prediction_results,
                                    information_set=information_set,
                                    signal_only=signal_only,
                                    row_labels=prediction_index)
        return PredictionResultsWrapper(res_obj)

    def plot_recursive_coefficient(self, variables=0, alpha=0.05,
                                   legend_loc="upper left", fig=None,
                                   figsize=None):
        r"""
        Plot the recursively estimated coefficients on a given variable

        Parameters
        ----------
        variables : int, str, or iterable of int or str, optional
            Integer index or string name of the variable whose coefficient will
            be plotted. Can also be an iterable of integers or strings. Default
            is the first variable.

            .. versionchanged:: 0.16.0

               A list is no longer modified: names in it were replaced by
               their positions. A tuple that holds a name, and an iterable
               without a length such as a generator, work; they raised a
               TypeError.

            .. versionchanged:: 0.16.0

               A 0-d integer array selects a variable, as the integer it
               holds does. A bool raises a TypeError.

        alpha : None or float, optional
            The confidence intervals for the coefficient are (1 - alpha) %
        legend_loc : str, optional
            The location of the legend in the plot. Default is upper left.
        fig : Figure, optional
            If given, subplots are created in this figure instead of in a new
            figure. Note that the grid will be created in the provided
            figure using `fig.add_subplot()`.
        figsize : tuple, optional
            If a figure is created, this argument allows specifying a size.
            The tuple is (width, height).

        Notes
        -----
        All plots contain (1 - `alpha`) %  confidence intervals.

        """
        # Get variables
        if isinstance(variables, str):
            variables = [variables]
        elif is_int_like(variables, strict=True):
            variables = [int(variables)]
        else:
            variables = list(variables)

        k_variables = len(variables)

        # If a string was given for `variable`, try to get it from exog names
        exog_names = self.model.exog_names
        for i in range(k_variables):
            variable = variables[i]
            if isinstance(variable, str):
                variables[i] = exog_names.index(variable)

        # Create the plot
        from scipy.stats import norm

        from statsmodels.graphics.utils import _import_mpl, create_mpl_fig
        plt = _import_mpl()
        fig = create_mpl_fig(fig, figsize)

        for i in range(k_variables):
            variable = variables[i]
            ax = fig.add_subplot(k_variables, 1, i + 1)

            # Get dates, if applicable
            if hasattr(self.data, "dates") and self.data.dates is not None:
                dates = self.data.dates._mpl_repr()
            else:
                dates = np.arange(self.nobs)
            d = max(self.nobs_diffuse, self.loglikelihood_burn)

            # Plot the coefficient
            coef = self.recursive_coefficients
            ax.plot(dates[d:], coef.filtered[variable, d:],
                    label=f"Recursive estimates: {exog_names[variable]}")

            # Legend
            handles, labels = ax.get_legend_handles_labels()

            # Get the critical value for confidence intervals
            if alpha is not None:
                critical_value = norm.ppf(1 - alpha / 2.)

                # Plot confidence intervals
                std_errors = np.sqrt(coef.filtered_cov[variable, variable, :])
                ci_lower = (
                    coef.filtered[variable] - critical_value * std_errors)
                ci_upper = (
                    coef.filtered[variable] + critical_value * std_errors)
                ci_poly = ax.fill_between(
                    dates[d:], ci_lower[d:], ci_upper[d:], alpha=0.2
                )
                ci_label = (f"${(1 - alpha)*100:.3g} \\%$ confidence interval")

                # Only add CI to legend for the first plot
                if i == 0:
                    # Proxy artist for fill_between legend entry
                    # See https://matplotlib.org/1.3.1/users/legend_guide.html
                    p = plt.Rectangle((0, 0), 1, 1,
                                      fc=ci_poly.get_facecolor()[0])

                    handles.append(p)
                    labels.append(ci_label)

            ax.legend(handles, labels, loc=legend_loc)

            # Remove xticks for all but the last plot
            if i < k_variables - 1:
                ax.xaxis.set_ticklabels([])

        fig.tight_layout()

        return fig

    def _cusum_significance_bounds(self, alpha, ddof=0, points=None):
        """
        Compute significance bounds for the CUSUM statistic

        Parameters
        ----------
        alpha : float
            The significance bound is alpha %.
        ddof : int, optional
            The number of periods additional to `k_exog` to exclude in
            constructing the bounds. Default is zero. This is usually used
            only for testing purposes.
        points : array_like, optional
            The points at which to evaluate the significance bounds. Default is
            two points, beginning and end of the sample.

        Notes
        -----
        Comparing against the cusum6 package for Stata, this does not produce
        exactly the same confidence bands (which are produced in cusum6 by
        lw, uw) because they burn the first k_exog + 1 periods instead of the
        first k_exog. If this change is performed
        (so that `tmp = (self.nobs - d - 1)**0.5`), then the output here
        matches cusum6.

        The cusum6 behavior does not seem to be consistent with
        Brown et al. (1975); it is likely they did that because they needed
        three initial observations to get the initial OLS estimates, whereas
        we do not need to do that.

        """
        # Get the constant associated with the significance level
        if alpha == 0.01:
            scalar = 1.143
        elif alpha == 0.05:
            scalar = 0.948
        elif alpha == 0.10:
            scalar = 0.850
        else:
            raise ValueError("Invalid significance level.")

        # Get the points for the significance bound lines
        d = max(self.nobs_diffuse, self.loglikelihood_burn)
        tmp = (self.nobs - d - ddof)**0.5

        def upper_line(x):
            return scalar * tmp + 2 * scalar * (x - d) / tmp

        if points is None:
            points = np.array([d, self.nobs])
        return -upper_line(points), upper_line(points)

    def plot_cusum(self, alpha=0.05, legend_loc="upper left",
                   fig=None, figsize=None):
        r"""
        Plot the CUSUM statistic and significance bounds

        Parameters
        ----------
        alpha : {0.01, 0.05, 0.1}, optional
            The significance level of the plotted bounds. Default is 0.05.

            .. versionchanged:: 0.16.0

               The bounds for 0.1 use the critical value 0.850 of Brown et
               al. (1975). They used 0.950, which is close to the value for
               0.05, so they were too wide.
        legend_loc : str, optional
            The location of the legend in the plot. Default is upper left.
        fig : Figure, optional
            If given, subplots are created in this figure instead of in a new
            figure. Note that the grid will be created in the provided
            figure using `fig.add_subplot()`.
        figsize : tuple, optional
            If a figure is created, this argument allows specifying a size.
            The tuple is (width, height).

        Notes
        -----
        Evidence of parameter instability may be found if the CUSUM statistic
        moves out of the significance bounds. The bounds are the lines through
        :math:`(d, \pm a \sqrt{T - d})` and :math:`(T, \pm 3 a \sqrt{T - d})`
        where :math:`d` is the number of observations excluded from the
        statistic and :math:`a` is 1.143, 0.948 and 0.850 for alpha 0.01, 0.05
        and 0.1. The statistic of period :math:`t`, :math:`t = d + 1, \dots,
        T`, is plotted at the date of that period, and the bounds are drawn
        from the first statistic to the last.

        .. versionchanged:: 0.16.0

           The bounds are evaluated at the periods of the statistics. Their
           values at period :math:`d` were drawn at the date of period
           :math:`d + 1`, the first statistic, so that the bounds were too
           narrow there.

        References
        ----------
        .. [1] Brown, R. L., J. Durbin, and J. M. Evans. 1975.
           "Techniques for Testing the Constancy of
           Regression Relationships over Time."
           Journal of the Royal Statistical Society.
           Series B (Methodological) 37 (2): 149-92.

        """
        # Create the plot
        from statsmodels.graphics.utils import _import_mpl, create_mpl_fig
        _import_mpl()
        fig = create_mpl_fig(fig, figsize)
        ax = fig.add_subplot(1, 1, 1)

        # Get dates, if applicable
        if hasattr(self.data, "dates") and self.data.dates is not None:
            dates = self.data.dates._mpl_repr()
        else:
            dates = np.arange(self.nobs)
        d = max(self.nobs_diffuse, self.loglikelihood_burn)

        # Plot cusum series and reference line
        ax.plot(dates[d:], self.cusum, label="CUSUM")
        ax.hlines(0, dates[d], dates[-1], color="k", alpha=0.3)

        # Plot significance bounds, from the first statistic, of period d + 1
        # at dates[d], to the last
        lower_line, upper_line = self._cusum_significance_bounds(
            alpha, points=np.array([d + 1, self.nobs]))
        ax.plot([dates[d], dates[-1]], upper_line, "k--",
                label=f"{int(alpha * 100):d}% significance")
        ax.plot([dates[d], dates[-1]], lower_line, "k--")

        ax.legend(loc=legend_loc)

        return fig

    def _cusum_squares_significance_bounds(self, alpha, points=None):
        """
        Compute significance bounds for the CUSUM of squares statistic

        Parameters
        ----------
        alpha : float
            The significance level, taken from {0.1, 0.05, 0.025, 0.01, 0.005}.
        points : array_like, optional
            The points at which to evaluate the significance bounds. Default is
            two points, beginning and end of the sample.

        Notes
        -----
        Comparing against the cusum6 package for Stata, this does not produce
        exactly the same confidence bands (which are produced in cusum6 by
        lww, uww) because they use a different method for computing the
        critical value; in particular, they use tabled values from
        Table C, pp. 364-365 of "The Econometric Analysis of Time Series"
        Harvey, (1990), and use the value given to 99 observations for any
        larger number of observations. In contrast, we use the approximating
        critical values suggested in Edgerton and Wells (1994) which allows
        computing relatively good approximations for any number of
        observations.

        """
        # Get the approximate critical value associated with the significance
        # level
        d = max(self.nobs_diffuse, self.loglikelihood_burn)
        n = 0.5 * (self.nobs - d) - 1
        try:
            ix = [0.1, 0.05, 0.025, 0.01, 0.005].index(alpha / 2)
        except ValueError as exc:
            raise ValueError("Invalid significance level.") from exc
        scalars = _cusum_squares_scalars[:, ix]
        crit = scalars[0] / n**0.5 + scalars[1] / n + scalars[2] / n**1.5

        # Get the points for the significance bound lines
        if points is None:
            points = np.array([d, self.nobs])
        line = (points - d) / (self.nobs - d)

        return line - crit, line + crit

    def plot_cusum_squares(self, alpha=0.05, legend_loc="upper left",
                           fig=None, figsize=None):
        r"""
        Plot the CUSUM of squares statistic and significance bounds

        Parameters
        ----------
        alpha : float, optional
            The plotted significance bounds are alpha %.
        legend_loc : str, optional
            The location of the legend in the plot. Default is upper left.
        fig : Figure, optional
            If given, subplots are created in this figure instead of in a new
            figure. Note that the grid will be created in the provided
            figure using `fig.add_subplot()`.
        figsize : tuple, optional
            If a figure is created, this argument allows specifying a size.
            The tuple is (width, height).

        Notes
        -----
        Evidence of parameter instability may be found if the CUSUM of squares
        statistic moves out of the significance bounds.

        The statistic of period :math:`t`, :math:`t = d + 1, \dots, T`, is
        plotted at the date of that period with the reference line
        :math:`(t - d) / (T - d)`, its expected value, which ends at 1, and
        the bounds around it.

        .. versionchanged:: 0.16.0

           The reference line and the bounds are evaluated at the periods of
           the statistics. They were shifted by one period, so that the
           reference line ended at :math:`(T - d - 1) / (T - d)` instead of
           1.

        Critical values used in creating the significance bounds are computed
        using the approximate formula of [1]_.

        References
        ----------
        .. [1] Edgerton, David, and Curt Wells. 1994.
           "Critical Values for the Cusumsq Statistic
           in Medium and Large Sized Samples."
           Oxford Bulletin of Economics and Statistics 56 (3): 355-65.
        .. [2] Brown, R. L., J. Durbin, and J. M. Evans. 1975.
           "Techniques for Testing the Constancy of
           Regression Relationships over Time."
           Journal of the Royal Statistical Society.
           Series B (Methodological) 37 (2): 149-92.

        """
        # Create the plot
        from statsmodels.graphics.utils import _import_mpl, create_mpl_fig
        _import_mpl()
        fig = create_mpl_fig(fig, figsize)
        ax = fig.add_subplot(1, 1, 1)

        # Get dates, if applicable
        if hasattr(self.data, "dates") and self.data.dates is not None:
            dates = self.data.dates._mpl_repr()
        else:
            dates = np.arange(self.nobs)
        d = max(self.nobs_diffuse, self.loglikelihood_burn)

        # Plot cusum series and reference line. The statistic of period t,
        # t = d + 1, ..., T, is at dates[t - 1]
        ax.plot(dates[d:], self.cusum_squares, label="CUSUM of squares")
        ref_line = (np.arange(d + 1, self.nobs + 1) - d) / (self.nobs - d)
        ax.plot(dates[d:], ref_line, "k", alpha=0.3)

        # Plot significance bounds
        lower_line, upper_line = self._cusum_squares_significance_bounds(
            alpha, points=np.array([d + 1, self.nobs]))
        ax.plot([dates[d], dates[-1]], upper_line, "k--",
                label=f"{int(alpha * 100):d}% significance")
        ax.plot([dates[d], dates[-1]], lower_line, "k--")

        ax.legend(loc=legend_loc)

        return fig


class RecursiveLSResultsWrapper(MLEResultsWrapper):
    """
    Wrapper that attaches pandas labels to the output of RecursiveLSResults

    Parameters
    ----------
    results : RecursiveLSResults
        The results instance to wrap.
    """

    _attrs = {"resid_recursive": "rows"}
    _wrap_attrs = wrap.union_dicts(MLEResultsWrapper._wrap_attrs,
                                   _attrs)
    _methods = {}
    _wrap_methods = wrap.union_dicts(MLEResultsWrapper._wrap_methods,
                                     _methods)


wrap.populate_wrapper(RecursiveLSResultsWrapper, RecursiveLSResults)
