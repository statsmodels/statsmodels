"""
This module implements empirical likelihood regression that is forced through
the origin

This is different than regression not forced through the origin because the
maximum empirical likelihood estimate is calculated with a vector of ones in
the exogenous matrix but restricts the intercept parameter to be 0.  This
results in significantly more narrow confidence intervals and different
parameter estimates.

For notes on regression not forced through the origin, see empirical likelihood
methods in the OLSResults class.

References
----------
Owen, A.B. (2001). Empirical Likelihood.  Chapman and Hall. p. 82.

"""

import warnings

import numpy as np
from scipy import optimize
from scipy.stats import chi2

from statsmodels.emplike.descriptive import (
    EmpLikeTestResult,
    _check_test_values,
    _int_positions,
    _legacy_arg,
)
from statsmodels.emplike.elregress import _param_units
from statsmodels.regression.linear_model import OLS, RegressionResults
from statsmodels.tools._decorators import _python_scalar, _returns_python_scalars
from statsmodels.tools._validation import array_like, bool_like
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

# When descriptive merged, this will be changed
from statsmodels.tools.tools import add_constant


def _legacy_slope_position(param_nums):
    """
    Return the position of the first slope for param_nums=[True]

    The intercept was prepended to param_nums, so a single True tested the
    first slope.  Other bools tested the intercept or failed.
    """
    param_nums = np.asarray(param_nums)
    # item raises a ValueError unless param_nums holds a single value
    if param_nums.dtype.kind != "b" or not param_nums.item():
        raise TypeError("param_nums is not a single True")
    return np.ones(1, dtype=np.intp)


class ELOriginRegress:
    """
    Empirical Likelihood inference and estimation for linear regression
    through the origin

    Parameters
    ----------
    endog : array_like
        Array of response variables.
    exog : array_like
        Array of exogenous variables.  Assumes no array of ones

        .. versionchanged:: 0.16.0

           Lists are accepted.  Only arrays and pandas objects were
           accepted before.

    Attributes
    ----------
    endog : array_like
        Array of response variables
    exog : array_like
        Array of exogenous variables.  Assumes no array of ones.
    nobs : int
        Number of observations.
    nvar : float
        Number of exogenous regressors.
    """
    def __init__(self, endog, exog):
        self.endog = endog
        self.exog = exog
        exog_arr = array_like(exog, "exog", maxdim=2)
        self.nobs = exog_arr.shape[0]
        self.nvar = float(exog_arr.shape[1]) if exog_arr.ndim == 2 else 1.0

    def fit(self):
        """
        Fits the model and provides regression results

        Returns
        -------
        OriginResults
            Empirical likelihood regression results class.

        Notes
        -----
        .. versionchanged:: 0.16.0

           The search for the parameters is run in units of their least
           squares standard errors.  It had absolute tolerances, so that the
           parameters depended on the units of the data.
        """
        exog_with = add_constant(self.exog, prepend=True, has_constant="skip")
        restricted_model = OLS(self.endog, exog_with)
        restricted_fit = restricted_model.fit()
        restricted_el = restricted_fit.el_test(
            np.array([0]), np.array([0]), ret_params=1, result_object=False
        )
        params = np.squeeze(restricted_el[3])
        beta_hat_llr = restricted_el[0]
        llf = np.sum(np.log(restricted_el[2]))
        return OriginResults(restricted_model, params, beta_hat_llr, llf)

    def predict(self, params, exog=None):
        """
        Return fitted values for a regression through the origin

        Parameters
        ----------
        params : ndarray
            Parameters, including the (fixed at 0) intercept term,
            as returned by `fit`.
        exog : array_like, optional
            Exogenous variables to use for the prediction.  If None,
            the exog attached to the model is used.  The column of ones
            of the intercept is prepended when exog has one column fewer
            than params.  An exog with as many columns as params is used
            as given when one of its columns has a single nonzero value,
            such as the column of ones from ``add_constant`` or a single
            row, as when the exog of the model includes a column of ones.
            A 1-D exog is a single regressor.

            .. versionchanged:: 0.16.0

               The column of ones is prepended whatever the values in
               exog.  A regressor with a single value, as in one new row,
               was taken for the intercept, and the prediction raised a
               ``ValueError`` or, for a scalar exog, returned params times
               the scalar.

        Returns
        -------
        ndarray
            The predicted values, exog @ params.
        """
        params = array_like(params, "params", dtype=np.floating, maxdim=2)
        if exog is None:
            exog = self.exog
        # a scalar is a single observation
        exog = array_like(exog, "exog", dtype=np.floating, maxdim=2)
        if exog.ndim == 1:
            exog = exog[:, None]
        nparams = params.shape[0]
        ncols = exog.shape[1]
        if ncols == nparams - 1:
            # a regressor with a single value, as in one new row, is not the
            # model's constant
            exog = add_constant(exog, prepend=True, has_constant="add")
            return np.dot(exog, params)
        if ncols == nparams:
            # the column of ones is in exog: as add_constant finds it, a
            # column with a single nonzero value
            const = (np.ptp(exog, axis=0) == 0) & np.all(exog != 0, axis=0)
            if const.any():
                return np.dot(exog, params)
        missing = " and no constant column" if ncols == nparams else ""
        raise ValueError(
            f"exog must have {nparams - 1} columns, or {nparams} columns that "
            f"include a constant column such as the column of ones, to match "
            f"the {nparams} params; got {ncols} columns{missing}"
        )


class OriginResults(RegressionResults):
    """
    A Results class for empirical likelihood regression through the origin

    Parameters
    ----------
    model : OLS
        An OLS model with an intercept.
    params : ndarray
        Fitted parameters.
    est_llr : float
        -2 times the log likelihood ratio of the model with the intercept
        restricted to 0 at the maximum likelihood estimates of the
        parameters, relative to the unrestricted model.
    llf_el : float
        The log likelihood of the fitted model with the intercept restricted to 0.

    Attributes
    ----------
    model : OLS
        An OLS model with an intercept.
    params : ndarray
        Fitted parameters.
    llr : float
        -2 times the log likelihood ratio of the maximum empirical likelihood
        estimate.
    llf_el : float
        The log likelihood of the fitted model with the intercept restricted to 0.

    Notes
    -----
    IMPORTANT.  Since EL estimation does not drop the intercept parameter but
    instead estimates the slope parameters conditional on the intercept
    parameter being 0, the first element for params will be the intercept,
    which is restricted to 0.

    IMPORTANT.  This class inherits from RegressionResults but inference is
    conducted via empirical likelihood.  Therefore, any methods that
    require an estimate of the covariance matrix will not function.  Instead
    use el_test and conf_int_el to conduct inference.

    The results' model is the OLS model of endog on exog with a column of
    ones prepended. The `exog` passed to `predict` needs this column too,
    unlike the `exog` given to ELOriginRegress: use
    ``fitted.predict(sm.add_constant(exog, prepend=True, has_constant="add"))``,
    or ELOriginRegress.predict, which takes `exog` without the column.

    Examples
    --------
    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> data = sm.datasets.cancer.load()
    >>> model = sm.emplike.ELOriginRegress(data.endog, data.exog)
    >>> fitted = model.fit()
    >>> fitted.params #  0 is the intercept term.
    array([0.        , 0.0035185...])

    >>> res = fitted.el_test(np.array([.0034]), np.array([1]), result_object=True)
    >>> res.llr, res.pvalue
    (3.66966..., 0.0554112...)
    >>> fitted.conf_int_el(1)
    (0.0033971873..., 0.0036373147...)

    # No covariance matrix so normal inference is not valid
    >>> fitted.conf_int()
    Traceback (most recent call last):
     ...
    TypeError: unsupported operand type(s) for *: 'method' and 'float'
    """
    def __init__(self, model, params, est_llr, llf_el):
        self.model = model
        self.params = np.squeeze(params)
        self.llr = _python_scalar(est_llr)
        self.llf_el = _python_scalar(llf_el)
        self._llr_nonstochastic = None

    def _restricted_llr(self, stochastic_exog):
        """
        -2 log likelihood ratio of the intercept restricted to 0

        The slopes are profiled out with the same moment conditions on the
        regressors as the test, so that the difference is a likelihood ratio.
        """
        if stochastic_exog:
            return self.llr
        if self._llr_nonstochastic is None:
            self._llr_nonstochastic = self.model.fit().el_test(
                np.array([0]),
                np.array([0]),
                ret_params=True,
                stochastic_exog=False,
                result_object=True,
            ).statistic
        return self._llr_nonstochastic

    @_returns_python_scalars
    def el_test(
        self,
        b0_vals,
        param_nums,
        method="nm",
        stochastic_exog=1,
        return_weights=0,
        *,
        result_object=None,
    ):
        """
        Returns the llr and p-value for a hypothesized parameter value
        for a regression that goes through the origin

        Parameters
        ----------
        b0_vals : array_like
            The hypothesized values to be tested, one for each entry of
            ``param_nums``.
        param_nums : array_like of int
            Which parameters to test.  Note this uses python
            indexing but the '0' parameter refers to the intercept term,
            which is assumed 0.  Therefore, param_num should be > 0.  The
            p-value uses one degree of freedom for each tested parameter.

            .. versionchanged:: 0.16.0

               The p-value used one degree of freedom for each regressor,
               which made it too large when only some of several slopes
               were tested.

            .. versionchanged:: 0.16.0

               ``param_nums`` must hold distinct integer positions of the
               slopes, and ``b0_vals`` one value for each of them, or a
               ``TypeError`` or ``ValueError`` is raised.  A position that
               refers to the intercept, such as -3 with two regressors,
               tested the intercept, and ``b0_vals=None`` returned nan.

            .. deprecated:: 0.16.0

               ``param_nums=[True]``, which tested the first slope,
               issues a ``FutureWarning`` and will raise a ``TypeError``
               after statsmodels 0.18 is released.
        method : {"nm", "powell"}, optional
            Can either be 'nm' for Nelder-Mead or 'powell' for Powell.  The
            optimization method that optimizes over nuisance parameters.
            Default is 'nm'.
        stochastic_exog : bool, optional
            When True, the exogenous variables are assumed to be stochastic.
            When the regressors are nonstochastic, moment conditions are
            placed on the exogenous variables.  Confidence intervals for
            stochastic regressors are at least as large as non-stochastic
            regressors.  Default is True.

            .. versionchanged:: 0.16.0

               With nonstochastic regressors, the statistic is measured
               from the restricted model fitted with the same moment
               conditions.  It was measured from the model fitted with
               stochastic regressors, which made it too large.
        return_weights : bool, optional
            If true, returns the weights that optimize the likelihood
            ratio at b0_vals.  Default is False.

            .. deprecated:: 0.16.0

               Values other than True, False, 0 and 1 issue a
               ``FutureWarning`` and will raise a ``TypeError`` after
               statsmodels 0.18 is released.
        result_object : bool, optional
            Flag indicating whether to return the results as an
            ``EmpLikeTestResult`` NamedTuple instead of a plain tuple. When
            ``return_weights=True`` the NamedTuple holds the same three
            elements as the legacy tuple, so it unpacks identically and is
            always returned, with no warning. When ``return_weights=False``
            the legacy two-element tuple is returned by default and a
            ``FutureWarning`` is issued.

            .. deprecated:: 0.15.0

                In release 0.17.0 or after July 2027, whichever is later, the
                default will change to always return an
                ``EmpLikeTestResult``. Set ``result_object=True`` to opt in
                now, or ``result_object=False`` to silence the warning and
                keep the current return type.

        Returns
        -------
        EmpLikeTestResult or tuple
            If ``result_object=True`` or ``return_weights=True``, a
            NamedTuple with fields:

            llr : float
                -2 times the log likelihood ratio for the hypothesized
                values.
            pvalue : float
                The p-value corresponding to ``llr``.
            weights : ndarray or None
                The observation weights that optimize the likelihood ratio.
                ``None`` when ``return_weights`` is False, since they are
                not computed in that case.

            See :class:`~statsmodels.emplike.descriptive.EmpLikeTestResult`.

            Otherwise (the deprecated default), the plain ``(llr, pvalue)``
            tuple.

        Notes
        -----
        If every slope is tested, the empirical likelihood ratio is 0 unless
        0 is strictly inside the convex hull of the estimating equations at
        `b0_vals` and an intercept of 0, since otherwise no positive weights
        on the observations solve them.  The test statistic is then
        infinite: ``llr`` is ``inf``, the p-value is 0 and the weights are
        nan.

        .. versionchanged:: 0.16.0

           Such `b0_vals` gave a large finite statistic, which depended on
           the iteration limit of the Newton iteration for the Lagrange
           multiplier.
        """
        result_object = bool_like(result_object, "result_object", optional=True)
        stochastic_exog = bool_like(stochastic_exog, "stochastic_exog")
        return_weights = bool_like(return_weights, "return_weights")
        param_nums = _legacy_arg(
            param_nums,
            "param_nums",
            _int_positions,
            _legacy_slope_position,
            "integer positions",
        )
        # position 0 is the intercept, which is restricted to 0
        b0_vals, param_nums = _check_test_values(
            b0_vals, param_nums, len(self.params), first=1
        )
        b0_vals = np.hstack((0, b0_vals))
        param_nums = np.hstack((0, param_nums))
        test_res = self.model.fit().el_test(
            b0_vals,
            param_nums,
            method=method,
            stochastic_exog=stochastic_exog,
            return_weights=return_weights,
            result_object=False,
        )
        llr_test = test_res[0]
        llr_res = llr_test - self._restricted_llr(stochastic_exog)
        # one degree of freedom for each tested slope
        pval = chi2.sf(llr_res, len(param_nums) - 1)
        # The weights come from the underlying OLSResults.el_test, which only
        # computes them when return_weights is True, so they stay None here
        # otherwise.
        weights = test_res[2] if return_weights else None
        if result_object is None and not return_weights:
            warnings.warn(
                "OriginResults.el_test currently returns a plain tuple whose "
                "length depends on the return_weights argument. In release "
                "0.17.0 or after July 2027, whichever is later, the default "
                "behavior will switch to always returning an "
                "EmpLikeTestResult NamedTuple. Set result_object=True to "
                "switch now, or result_object=False to keep the current "
                "behavior and silence this warning.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        if result_object or return_weights:
            return EmpLikeTestResult(llr_res, pval, weights)
        return llr_res, pval

    def conf_int_el(
        self,
        param_num,
        upper_bound=None,
        lower_bound=None,
        sig=0.05,
        method="nm",
        stochastic_exog=True,
    ):
        """
        Returns the confidence interval for a regression parameter when the
        regression is forced through the origin

        Parameters
        ----------
        param_num : int
            The parameter number to be tested.  Note this uses python
            indexing but the '0' parameter refers to the intercept term.
        upper_bound : float, optional
            The maximum value the upper confidence limit can be.  The
            closer this is to the confidence limit, the quicker the
            computation.  Default is the upper limit of the 99.99% OLS
            confidence interval of the model with an intercept.
        lower_bound : float, optional
            The minimum value the lower confidence limit can be.
            Default is the lower limit of the 99.99% OLS confidence
            interval of the model with an intercept.
        sig : float, optional
            The significance level.  Default .05.
        method : {"nm", "powell"}, optional
            Algorithm to optimize over nuisance params.  Can be 'nm' or
            'powell'.  Default is 'nm'.
        stochastic_exog : bool, optional
            When True, the exogenous variables are assumed to be stochastic.
            When False, moment conditions are placed on the exogenous
            variables.  Default is True.

        Returns
        -------
        lowerl : float
            The lower confidence limit.
        upperl : float
            The upper confidence limit.

        Notes
        -----
        .. versionchanged:: 0.16.0

           The tolerance of the search for the limits is relative to the
           standard error of the parameter.  It was absolute, so that the
           limits were imprecise for data in small units.
        """
        r0 = chi2.ppf(1 - sig, 1)
        param_num = np.array([param_num])
        # the default tolerance of brentq in units of the standard error
        xtol = 2e-12 * _param_units(self.model.endog, self.model.exog)[param_num[0]]
        if upper_bound is None:
            ci = np.asarray(self.model.fit().conf_int(.0001))
            upper_bound = (np.squeeze(ci[param_num])[1])
        if lower_bound is None:
            ci = np.asarray(self.model.fit().conf_int(.0001))
            lower_bound = (np.squeeze(ci[param_num])[0])

        def f(b0):
            b0 = np.array([b0])
            val = self.el_test(
                b0,
                param_num,
                method=method,
                stochastic_exog=stochastic_exog,
                result_object=True,
            )
            return val.llr - r0

        _param = np.squeeze(self.params[param_num])
        lowerl = optimize.brentq(f, np.squeeze(lower_bound), _param, xtol=xtol)
        upperl = optimize.brentq(f, _param, np.squeeze(upper_bound), xtol=xtol)
        return (lowerl, upperl)
