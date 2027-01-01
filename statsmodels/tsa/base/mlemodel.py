"""
Base classes of the models estimated by maximum likelihood in tsa

The state space models (`statsmodels.tsa.statespace.mlemodel.MLEModel`) and
the ETS models (`statsmodels.tsa.exponential_smoothing.ets.ETSModel`) share
these methods: fixing parameters, the default parameter names, the
complex-step score, the information criteria and the diagnostic tests of the
standardized residuals.
"""

import contextlib
import warnings

import numpy as np
from scipy.stats import norm

from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._validation import string_like
from statsmodels.tools.eval_measures import aic, aicc, bic, hqic
from statsmodels.tools.numdiff import approx_fprime, approx_fprime_cs, approx_hess_cs
from statsmodels.tools.sm_exceptions import (
    PrecisionWarning,
    _stacklevel_outside_statsmodels,
)
from statsmodels.tools.tools import _pinv_rank
import statsmodels.tsa.base.tsa_model as tsbase
from statsmodels.tsa.stattools._stattools import breakvar_heteroskedasticity_test


def _relative_epsilon(params, s, floor=None):
    """
    Steps of numerical derivatives, relative to the parameters

    Parameters
    ----------
    params : ndarray
        Parameters at which the derivatives are evaluated.
    s : float
        Exponent of the steps, which are ``EPS**(1/s) * max(|params|, floor)``.
    floor : ndarray, optional
        Smallest scale of each step. The default, 0.1 for a parameter that is
        zero and 0 for the others, makes the steps relative to the parameters.

    Returns
    -------
    ndarray
        The step of each parameter.
    """
    abs_params = np.abs(params)
    if floor is None:
        floor = np.where(abs_params > 0, 0.0, 0.1)
    return np.finfo(float).eps ** (1.0 / s) * np.maximum(abs_params, floor)


class _MLEModelBase(tsbase.TimeSeriesModel):
    """
    Methods shared by MLEModel and the ETS base model StateSpaceMLEModel

    Parameters
    ----------
    endog : array_like
        The observed time-series process :math:`y`.
    exog : array_like, optional
        Array of exogenous regressors.
    dates : array_like, optional
        An array-like object of datetime objects. If a pandas object is given
        for endog or exog, it is assumed to have a DateIndex.
    freq : str, optional
        The frequency of the time-series. A Pandas offset or 'B', 'D', 'W',
        'M', 'A', or 'Q'. This is optional if dates are given.
    missing : str, optional
        Available options are 'none', 'drop', and 'raise'. If 'none', no nan
        checking is done. If 'drop', any observations with nans are dropped.
        If 'raise', an error is raised. Default is 'none'.
    **kwargs
        Keyword arguments stored so that the model can be recreated.
    """

    def __init__(
        self, endog, exog=None, dates=None, freq=None, missing="none", **kwargs
    ):
        super().__init__(
            endog=endog, exog=exog, dates=dates, freq=freq, missing=missing
        )

        # Store kwargs to recreate model
        self._init_kwargs = kwargs

        # Setup holder for fixed parameters
        self._has_fixed_params = False
        self._fixed_params = None
        self._params_index = None
        self._fixed_params_index = None
        self._free_params_index = None

    def clone(self, endog, exog=None, **kwargs):
        """
        Clone state space model with new data and optionally new specification

        Parameters
        ----------
        endog : array_like
            The observed time-series process :math:`y`
        exog : array_like, optional
            Array of exogenous regressors, shaped nobs x k. Default is no
            exogenous regressors.
        **kwargs
            Keyword arguments to pass to the new model class to change the
            model specification.

        Returns
        -------
        model : MLEModel subclass

        Notes
        -----
        This method must be implemented
        """
        raise NotImplementedError(
            "This method is not implemented in the base"
            " class and must be set up by each specific"
            " model."
        )

    def _validate_can_fix_params(self, param_names):
        for param_name in param_names:
            if param_name not in self.param_names:
                raise ValueError(f'Invalid parameter name passed: "{param_name}".')

    @contextlib.contextmanager
    def fix_params(self, params):
        """
        Fix parameters to specific values (context manager)

        Parameters
        ----------
        params : dict
            Dictionary describing the fixed parameter values, of the form
            `param_name: fixed_value`. See the `param_names` property for valid
            parameter names.

        Examples
        --------
        >>> import statsmodels.api as sm
        >>> endog = sm.datasets.macrodata.load_pandas().data['infl']
        >>> mod = sm.tsa.SARIMAX(endog, order=(1, 0, 1))
        >>> with mod.fix_params({'ar.L1': 0.5}):
        ...     res = mod.fit()
        """
        k_params = len(self.param_names)
        # Initialization (this is done here rather than in the constructor
        # because param_names may not be available at that point)
        if self._fixed_params is None:
            self._fixed_params = {}
            self._params_index = dict(
                zip(self.param_names, np.arange(k_params), strict=True)
            )

        # Cache the current fixed parameters
        cache_fixed_params = self._fixed_params.copy()
        cache_has_fixed_params = self._has_fixed_params
        cache_fixed_params_index = self._fixed_params_index
        cache_free_params_index = self._free_params_index

        # Validate parameter names and values
        all_fixed_param_names = set(params.keys()) | set(self._fixed_params.keys())
        self._validate_can_fix_params(all_fixed_param_names)

        # Set the new fixed parameters, keeping the order as given by
        # param_names
        self._fixed_params.update(params)
        self._fixed_params = {
            name: self._fixed_params[name]
            for name in self.param_names
            if name in self._fixed_params
        }

        # Update associated values
        self._has_fixed_params = True
        self._fixed_params_index = [
            self._params_index[key] for key in self._fixed_params
        ]
        self._free_params_index = list(
            set(np.arange(k_params)).difference(self._fixed_params_index)
        )

        try:
            yield
        finally:
            # Reset the fixed parameters
            self._has_fixed_params = cache_has_fixed_params
            self._fixed_params = cache_fixed_params
            self._fixed_params_index = cache_fixed_params_index
            self._free_params_index = cache_free_params_index

    def fit_constrained(self, constraints, start_params=None, **fit_kwds):
        """
        Fit the model with some parameters subject to equality constraints.

        Parameters
        ----------
        constraints : dict
            Dictionary of constraints, of the form `param_name: fixed_value`.
            See the `param_names` property for valid parameter names.
        start_params : array_like, optional
            Initial guess of the solution for the loglikelihood maximization.
            If None, the default is given by Model.start_params.
        **fit_kwds : keyword arguments
            fit_kwds are used in the optimization of the remaining parameters.

        Returns
        -------
        results : Results instance

        Examples
        --------
        >>> import statsmodels.api as sm
        >>> endog = sm.datasets.macrodata.load_pandas().data['infl']
        >>> mod = sm.tsa.SARIMAX(endog, order=(1, 0, 1))
        >>> res = mod.fit_constrained({'ar.L1': 0.5})
        """
        with self.fix_params(constraints):
            res = self.fit(start_params, **fit_kwds)
        return res

    def _wrap_results(
        self,
        params,
        result,
        return_raw,
        cov_type=None,
        cov_kwds=None,
        results_class=None,
        wrapper_class=None,
    ):
        if not return_raw:
            # Wrap in a results object
            result_kwargs = {}
            if cov_type is not None:
                result_kwargs["cov_type"] = cov_type
            if cov_kwds is not None:
                result_kwargs["cov_kwds"] = cov_kwds

            if results_class is None:
                results_class = self._res_classes["fit"][0]
            if wrapper_class is None:
                wrapper_class = self._res_classes["fit"][1]

            res = results_class(self, params, result, **result_kwargs)
            result = wrapper_class(res)
        return result

    @property
    def _nobs_loglike(self):
        """
        The number of observations in the loglikelihood

        The numerical Hessians are divided by it.
        """
        raise NotImplementedError

    @contextlib.contextmanager
    def _loglikeobs_for_steps(self, params, **kwargs):
        """
        The loglikelihood of each observation, for the steps of derivatives

        Yields a function of the parameters that returns the loglikelihood of
        each observation, called with the parameters near `params` (and
        `kwargs` given to `loglike`), whose scores give the scale of each
        parameter in one observation, or None if the model has none. Then the
        steps are floored at 0.1.
        """
        yield None

    def _step_floor(self, params, loglikeobs, complex_step, centered=False):
        # The smaller of 0.1 and the scale of each parameter in one
        # observation, the inverse of the root mean square of its scores.
        # Unlike a fixed floor of 0.1, this floor follows the units of the
        # data. A parameter that does not change the loglikelihood keeps 0.1.
        if loglikeobs is None:
            return np.full(params.shape, 0.1)
        if complex_step:
            score_obs = approx_fprime_cs(
                params, loglikeobs, epsilon=_relative_epsilon(params, 2)
            )
        else:
            score_obs = approx_fprime(
                params,
                loglikeobs,
                epsilon=_relative_epsilon(params, 3 if centered else 2),
                centered=centered,
            )
        with np.errstate(divide="ignore"):
            scale = np.sqrt(self._nobs_loglike / np.sum(score_obs**2, axis=0))
        return np.fmin(0.1, scale)

    def _finite_difference_epsilon(self, params, s, centered=False, **kwargs):
        """
        Steps of finite-difference derivatives of the loglikelihood

        The steps are ``EPS**(1/s) * max(|params|, floor)``, relative to the
        parameters as given (`kwargs` are passed to `loglike`). Steps
        relative to a parameter that is zero, or close to zero, would be so
        small that rounding errors dominate, so they are floored by the
        smaller of 0.1 and the scale of the parameter in one observation, the
        inverse of the root mean square of its scores. These scores are finite
        differences with steps relative to the parameters (those of a
        parameter of 0.1 for a parameter that is zero). Unlike a fixed floor of
        0.1, this floor follows the units of the data. It only matters for
        parameters below 0.1 in absolute value.
        """
        params = np.array(params, ndmin=1)
        floor = np.full(params.shape, 0.1)
        small = np.abs(params) < 0.1
        if np.any(small):
            with self._loglikeobs_for_steps(params, **kwargs) as loglikeobs:
                if loglikeobs is not None:

                    def loglikeobs_small(small_params):
                        full_params = params.copy()
                        full_params[small] = small_params
                        return loglikeobs(full_params)

                    floor[small] = self._step_floor(
                        params[small], loglikeobs_small, False, centered=centered
                    )
        return _relative_epsilon(params, s, floor=floor)

    def _score_complex_step(self, params, **kwargs):
        # the default epsilon can be too small
        # inversion_method = INVERT_UNIVARIATE | SOLVE_LU
        epsilon = _relative_epsilon(params, 2)
        kwargs["transformed"] = True
        kwargs["complex_step"] = True
        return approx_fprime_cs(params, self.loglike, epsilon=epsilon, kwargs=kwargs)

    def _score_finite_difference(self, params, approx_centered=False, **kwargs):
        kwargs["transformed"] = True
        epsilon = self._finite_difference_epsilon(
            params, 3 if approx_centered else 2, centered=approx_centered, **kwargs
        )
        return approx_fprime(
            params,
            self.loglike,
            epsilon=epsilon,
            kwargs=kwargs,
            centered=approx_centered,
        )

    def _hessian_finite_difference(self, params, approx_centered=False, **kwargs):
        params = np.array(params, ndmin=1)

        warnings.warn(
            "Calculation of the Hessian using finite differences"
            " is usually subject to substantial approximation"
            " errors.",
            PrecisionWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

        if not approx_centered:
            epsilon = self._finite_difference_epsilon(params, 3, **kwargs)
        else:
            epsilon = (
                self._finite_difference_epsilon(params, 4, centered=True, **kwargs) / 2
            )
        hessian = approx_fprime(
            params,
            self._score_finite_difference,
            epsilon=epsilon,
            kwargs=kwargs,
            centered=approx_centered,
        )

        return hessian / self._nobs_loglike

    def _hessian_complex_step(self, params, **kwargs):
        """
        Hessian matrix computed by second-order complex-step differentiation
        on the `loglike` function
        """
        params = np.array(params, ndmin=1)
        kwargs["transformed"] = True
        kwargs["complex_step"] = True
        # The second derivatives difference complex-step first derivatives
        # over real steps, which must be small relative to the scale on which
        # the loglikelihood changes with a parameter. That scale depends on the
        # units of the data (the variance of data in small units can be far
        # below 0.1, the usual floor of the steps), so the floor is lowered to
        # the scale of each parameter in one observation.
        with self._loglikeobs_for_steps(params, **kwargs) as loglikeobs:
            floor = self._step_floor(params, loglikeobs, True)
        epsilon = _relative_epsilon(params, 3, floor=floor)
        hessian = approx_hess_cs(params, self.loglike, epsilon=epsilon, kwargs=kwargs)

        return hessian / self._nobs_loglike

    @property
    def start_params(self):
        """(array) Starting parameters for maximum likelihood estimation"""
        if hasattr(self, "_start_params"):
            return self._start_params
        else:
            raise NotImplementedError

    @property
    def param_names(self):
        """
        (list of str) List of human readable parameter names (for parameters
        actually included in the model)

        Subclasses define them in ``_param_names``. Otherwise they are
        "param.0", "param.1", ..., one for each of the `start_params`, or
        an empty list if the model has no `start_params`.
        """
        if hasattr(self, "_param_names"):
            return self._param_names
        else:
            try:
                names = [f"param.{i:d}" for i in range(len(self.start_params))]
            except NotImplementedError:
                names = []
            return names

    @classmethod
    def from_formula(cls, formula, data, subset=None, drop_cols=None, *args, **kwargs):
        """Not implemented for state space models"""
        raise NotImplementedError


class _MLEResultsBase(tsbase.TimeSeriesModelResults):
    """
    Methods shared by MLEResults and the ETS base results StateSpaceMLEResults

    Parameters
    ----------
    model : Model instance
        The fitted model instance
    params : ndarray
        Fitted parameters
    scale : float, optional
        An optional scale parameter for the model. Default is 1.0.
    """

    def __init__(self, model, params, scale=1.0):
        self.data = model.data

        tsbase.TimeSeriesModelResults.__init__(
            self, model, params, normalized_cov_params=None, scale=scale
        )

        # Save the fixed parameters
        self._has_fixed_params = self.model._has_fixed_params
        self._fixed_params_index = self.model._fixed_params_index
        self._free_params_index = self.model._free_params_index
        # TODO: seems like maybe self.fixed_params should be the dictionary
        # itself, not just the keys?
        if self._has_fixed_params:
            self._fixed_params = self.model._fixed_params.copy()
            self.fixed_params = list(self._fixed_params.keys())
        else:
            self._fixed_params = None
            self.fixed_params = []
        self.param_names = [
            f"{name} (fixed)" if name in self.fixed_params else name
            for name in (self.data.param_names or [])
        ]

    @cache_readonly
    def aic(self):
        """
        (float) Akaike Information Criterion
        """
        return aic(self.llf, self.nobs_effective, self.df_model)

    @cache_readonly
    def aicc(self):
        """
        (float) Akaike Information Criterion with small sample correction
        """
        return aicc(self.llf, self.nobs_effective, self.df_model)

    @cache_readonly
    def bic(self):
        """
        (float) Bayes Information Criterion
        """
        return bic(self.llf, self.nobs_effective, self.df_model)

    @cache_readonly
    def hqic(self):
        """
        (float) Hannan-Quinn Information Criterion
        """
        # return (-2 * self.llf +
        #         2 * np.log(np.log(self.nobs_effective)) * self.df_model)
        return hqic(self.llf, self.nobs_effective, self.df_model)

    @cache_readonly
    def mae(self):
        """
        (float) Mean absolute error
        """
        return np.mean(np.abs(self.resid))

    @cache_readonly
    def mse(self):
        """
        (float) Mean squared error
        """
        return self.sse / self.nobs

    @cache_readonly
    def pvalues(self):
        """
        (array) The p-values associated with the z-statistics of the
        coefficients. Note that the coefficients are assumed to have a Normal
        distribution
        """
        pvalues = np.zeros_like(self.zvalues) * np.nan
        mask = np.ones_like(pvalues, dtype=bool)
        mask[self._free_params_index] = True
        mask &= ~np.isnan(self.zvalues)
        pvalues[mask] = norm.sf(np.abs(self.zvalues[mask])) * 2
        return pvalues

    @cache_readonly
    def sse(self):
        """
        (float) Sum of squared errors
        """
        return np.sum(self.resid**2)

    @cache_readonly
    def zvalues(self):
        """
        (array) The z-statistics for the coefficients
        """
        return self.params / self.bse

    def _cov_params_approx(self, approx_complex_step=True, approx_centered=False):
        evaluated_hessian = self.nobs_effective * self.model.hessian(
            params=self.params,
            transformed=True,
            includes_fixed=True,
            method="approx",
            approx_complex_step=approx_complex_step,
            approx_centered=approx_centered,
        )
        if len(self.fixed_params) > 0:
            mask = np.ix_(self._free_params_index, self._free_params_index)
            (tmp, rank) = _pinv_rank(evaluated_hessian[mask])
            neg_cov = np.zeros_like(evaluated_hessian) * np.nan
            neg_cov[mask] = tmp
        else:
            (neg_cov, rank) = _pinv_rank(evaluated_hessian)

        self.model.update(self.params, transformed=True, includes_fixed=True)
        if self._rank is None:
            self._rank = rank
        return -neg_cov

    @cache_readonly
    def cov_params_approx(self):
        """
        (array) The variance / covariance matrix. Computed using the numerical
        Hessian approximated by complex step or finite differences methods.
        """
        return self._cov_params_approx(
            self._cov_approx_complex_step, self._cov_approx_centered
        )

    def _diagnostic_burn(self):
        # The number of standardized forecast errors at the start that the
        # diagnostic tests leave out, and the number they use. For state space
        # models it is d = max(loglikelihood_burn, nobs_diffuse). This differs
        # from self.nobs_effective because here we want to exclude exact
        # diffuse periods, whereas self.nobs_effective only excludes
        # explicitly burned (usually approximate diffuse) periods.
        if hasattr(self, "loglikelihood_burn"):
            d = np.maximum(self.loglikelihood_burn, self.nobs_diffuse)
            return d, self.nobs - d
        return 0, self.nobs_effective

    def _diagnostic_resid(self):
        # The standardized forecast errors, shaped (k_endog, nobs)
        if hasattr(self, "filter_results"):
            return self.filter_results.standardized_forecasts_error
        resid = np.asarray(self.standardized_forecasts_error)
        if resid.ndim == 1:
            resid = resid[np.newaxis, :]
        return resid

    def _check_standardized_forecasts_error(self):
        if self.standardized_forecasts_error is None:
            raise ValueError(
                "Cannot compute test statistic when standardized"
                " forecast errors have not been computed."
            )

    def test_normality(self, method):
        """
        Test for normality of standardized residuals.

        Null hypothesis is normality.

        Parameters
        ----------
        method : {'jarquebera', None}
            The statistical test for normality. Must be 'jarquebera' for
            Jarque-Bera normality test. If None, an attempt is made to select
            an appropriate test.

        Returns
        -------
        output : ndarray
            An array with `(test_statistic, pvalue, skew, kurtosis)` for each
            endogenous variable, sized `(k_endog, 4)`.

        See Also
        --------
        statsmodels.stats.stattools.jarque_bera
            The Jarque-Bera test of normality.

        Notes
        -----
        For statespace models: let `d` = max(loglikelihood_burn, nobs_diffuse);
        this test is calculated ignoring the first `d` residuals.

        In the case of missing data, the maintained hypothesis is that the
        data are missing completely at random. This test is then run on the
        standardized residuals excluding those corresponding to missing
        observations.
        """
        if method is None:
            method = "jarquebera"
        _ = string_like(method, "method", options=("jarquebera",))
        self._check_standardized_forecasts_error()

        from statsmodels.stats.stattools import jarque_bera

        d, _ = self._diagnostic_burn()
        resid = self._diagnostic_resid()
        output = []
        for i in range(self.model.k_endog):
            resid_i = resid[i, d:]
            mask = ~np.isnan(resid_i)
            output.append(jarque_bera(resid_i[mask]))

        return np.array(output)

    def test_heteroskedasticity(
        self, method, alternative="two-sided", use_f=True, subset_length=1 / 3
    ):
        r"""
        Test for heteroskedasticity of standardized residuals

        Tests whether the sum-of-squares in the first subset of the sample (by
        default, the first third) is significantly different than the
        sum-of-squares in the last subset of the sample. Analogous to a
        Goldfeld-Quandt test. The null hypothesis is of no heteroskedasticity.

        Parameters
        ----------
        method : {'breakvar', None}
            The statistical test for heteroskedasticity. Must be 'breakvar'
            for test of a break in the variance. If None, an attempt is
            made to select an appropriate test.
        alternative : {'increasing', 'decreasing', 'two-sided'}, optional
            This specifies the alternative for the p-value calculation. Default
            is two-sided.
        use_f : bool, optional
            If True (default), compare the statistic against the F distribution,
            which assumes normally distributed residuals. If False, use a test
            based on the log of the ratio of the variances, which is valid in
            large samples without that assumption (see Notes).

            .. versionchanged:: 0.16.0

               ``use_f=False`` no longer compares :math:`h H(h)` against a
               chi-squared distribution, which rejected a true null hypothesis
               too often in samples of any size.
        subset_length : int or float, optional
            Length of the subsets to test (h in Notes below). A float in
            0 < subset_length < 1 is a fraction of the T - d residuals that
            are tested. A value of 1 or more is the number of observations and
            must be a whole number. Default is 1/3.

            .. versionadded:: 0.16.0

        Returns
        -------
        output : ndarray
            An array with `(test_statistic, pvalue)` for each endogenous
            variable. The array is then sized `(k_endog, 2)`. If the method is
            called as `het = res.test_heteroskedasticity()`, then `het[0]` is
            an array of size 2 corresponding to the first endogenous variable,
            where `het[0][0]` is the test statistic, and `het[0][1]` is the
            p-value.

        See Also
        --------
        statsmodels.tsa.stattools.breakvar_heteroskedasticity_test

        Notes
        -----
        The null hypothesis is of no heteroskedasticity. That means different
        things depending on which alternative is selected:

        - Increasing: Null hypothesis is that the variance is not increasing
          throughout the sample; that the sum-of-squares in the later
          subsample is *not* greater than the sum-of-squares in the earlier
          subsample.
        - Decreasing: Null hypothesis is that the variance is not decreasing
          throughout the sample; that the sum-of-squares in the earlier
          subsample is *not* greater than the sum-of-squares in the later
          subsample.
        - Two-sided: Null hypothesis is that the variance is not changing
          throughout the sample. Both that the sum-of-squares in the earlier
          subsample is not greater than the sum-of-squares in the later
          subsample *and* that the sum-of-squares in the later subsample is
          not greater than the sum-of-squares in the earlier subsample.

        For subsets of length :math:`h`, the test statistic is:

        .. math::

            H(h) = \sum_{t=T-h+1}^T  \tilde v_t^2
            \Bigg / \sum_{t=d+1}^{d+h} \tilde v_t^2

        where :math:`d` = max(loglikelihood_burn, nobs_diffuse) (usually
        corresponding to diffuse initialization under either the approximate
        or exact approach). If `subset_length` is a number of observations,
        :math:`h` is that number; if it is a fraction, :math:`h` is the
        fraction of :math:`T - d` rounded to the nearest integer.

        This statistic is tested against an :math:`F(h,h)` distribution, which is
        exact for independent and normally distributed residuals. With fat tails,
        the test rejects a true null hypothesis too often, also in large samples.

        With ``use_f=False``, the p-value is instead that of

        .. math::

            z = \frac{\log H(h)}{\sqrt{2 (\hat\kappa - 1) / h}}

        in the standard normal distribution, where :math:`\hat\kappa` is the
        kurtosis of the residuals in the two subsets, the mean of
        :math:`\tilde v_t^4` divided by the square of the mean of
        :math:`\tilde v_t^2` [2]_. This needs independent residuals with a finite
        fourth moment, but not a normal distribution.

        See section 5.4 of [1]_ for the above formula and discussion, as well
        as additional details.

        References
        ----------
        .. [1] Harvey, Andrew C. 1990. *Forecasting, Structural Time Series*
               *Models and the Kalman Filter.* Cambridge University Press.
        .. [2] Layard, M. W. J. 1973. "Robust Large-Sample Tests for
               Homogeneity of Variances." *Journal of the American Statistical
               Association* 68 (341): 195-198.
        """
        if method is None:
            method = "breakvar"
        _ = string_like(method, "method", options=("breakvar",))
        self._check_standardized_forecasts_error()

        d, _ = self._diagnostic_burn()
        resid = self._diagnostic_resid()

        test_statistics = []
        p_values = []
        for i in range(self.model.k_endog):
            _het_result = breakvar_heteroskedasticity_test(
                resid[i, d:],
                subset_length=subset_length,
                alternative=alternative,
                use_f=use_f,
            )
            test_statistics.append(_het_result.statistic)
            p_values.append(_het_result.pvalue)

        output = np.c_[test_statistics, p_values]
        return output

    def test_serial_correlation(self, method, df_adjust=False, lags=None):
        """
        Ljung-Box test for no serial correlation of standardized residuals

        Null hypothesis is no serial correlation.

        Parameters
        ----------
        method : {'ljungbox', 'boxpierce', None}
            The statistical test for serial correlation. If None, an attempt is
            made to select an appropriate test.
        df_adjust : bool, optional
            If True, the degrees of freedom consumed by the model is subtracted
            from the degrees-of-freedom used in the test so that the adjusted
            dof for the statistics are lags - model_df. In an ARMA model, this
            value is usually p+q where p is the AR order and q is the MA order.
            When using df_adjust, it is not possible to use tests based on
            fewer than model_df lags.
        lags : int or array_like of int, optional
            If lags is an integer then this is taken to be the largest lag
            that is included, the test result is reported for all smaller lag
            length.
            If lags is a list or array, then all lags are included up to the
            largest lag in the list, however only the tests for the lags in the
            list are reported.
            If lags is None, then the default maxlag is min(10, nobs // 5) for
            non-seasonal models and min(2*m, nobs // 5) for seasonal time
            series where m is the seasonal period.

        Returns
        -------
        output : ndarray
            An array with `(test_statistic, pvalue)` for each endogenous
            variable and each lag. The array is then sized
            `(k_endog, 2, lags)`. If the method is called as
            `ljungbox = res.test_serial_correlation()`, then `ljungbox[i]`
            holds the results of the Ljung-Box test (as would be returned by
            `statsmodels.stats.diagnostic.acorr_ljungbox`) for the `i` th
            endogenous variable.

        See Also
        --------
        statsmodels.stats.diagnostic.acorr_ljungbox
            Ljung-Box test for serial correlation.

        Notes
        -----
        For statespace models: let `d` = max(loglikelihood_burn, nobs_diffuse);
        this test is calculated ignoring the first `d` residuals.

        Output is nan for any endogenous variable which has missing values.
        """
        if method is None:
            method = "ljungbox"
        method = string_like(method, "method", options=("ljungbox", "boxpierce"))
        self._check_standardized_forecasts_error()

        from statsmodels.stats.diagnostic import acorr_ljungbox

        d, nobs_effective = self._diagnostic_burn()
        resid = self._diagnostic_resid()
        output = []

        # Default lags for acorr_ljungbox is 40, but may not always have
        # that many observations
        if lags is None:
            # non-seasonal ETS models have seasonal_periods = 1, other
            # non-seasonal models 0 or None
            seasonal_periods = getattr(self.model, "seasonal_periods", None) or 0
            if seasonal_periods > 1:
                lags = min(2 * seasonal_periods, nobs_effective // 5)
            else:
                lags = min(10, nobs_effective // 5)

        model_df = 0
        if df_adjust:
            # k_diffuse_states is set by MLEResults, which documents df_adjust
            model_df = max(0, self.df_model - self.k_diffuse_states - 1)

        cols = [2, 3] if method == "boxpierce" else [0, 1]
        for i in range(self.model.k_endog):
            results = acorr_ljungbox(
                resid[i][d:],
                lags=lags,
                boxpierce=(method == "boxpierce"),
                model_df=model_df,
            )
            output.append(np.asarray(results)[:, cols].T)

        output = np.c_[output]
        return output
