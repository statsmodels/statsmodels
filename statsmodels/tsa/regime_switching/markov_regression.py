"""
Markov switching regression models

Author: Chad Fulton
License: BSD-3
"""
import numpy as np
import pandas as pd

from statsmodels.base.data import _make_exog_names
import statsmodels.base.wrapper as wrap
from statsmodels.tools._validation.labels import _match_to_first
from statsmodels.tools._validation.validation import _to_float
from statsmodels.tsa.regime_switching import markov_switching


class MarkovRegression(markov_switching.MarkovSwitching):
    r"""
    First-order k-regime Markov switching regression model

    Parameters
    ----------
    endog : array_like
        The endogenous variable.
    k_regimes : int
        The number of regimes.
    trend : {'n', 'c', 't', 'ct'}, optional
        Whether or not to include a trend. To include an intercept, time trend,
        or both, set `trend='c'`, `trend='t'`, or `trend='ct'`. For no trend,
        set `trend='n'`. Default is an intercept. The time trend is
        1, 2, ..., nobs.
    exog : array_like, optional
        Array of exogenous regressors, shaped (nobs, k), or (nobs,) for a
        single regressor.

        .. deprecated:: 0.16.0

           With a trend, a Series or DataFrame is paired with the
           observations of `endog` by position, with a
           ``LabelMatchingWarning`` where matching by label would change the
           result. After statsmodels 0.18 is released, its index is matched
           to the index of `endog`, as it is now with the option
           ``future.match_labels`` (see :ref:`labelled_inputs`). Without a
           trend, it is matched to the index of `endog` as for other
           models: the same labels in another order are reordered, and
           other labels raise a ``ValueError``.
    order : int, optional
        The order of the model describes the dependence of the likelihood on
        previous regimes. It is used by subclasses such as
        `MarkovAutoregression`. The likelihood of a Markov switching
        regression depends only on the current regime, so `order` should be
        left at its default of 0.
    exog_tvtp : array_like, optional
        Array of exogenous or lagged variables to use in calculating
        time-varying transition probabilities (TVTP). TVTP is only used if this
        variable is provided. If an intercept is desired, a column of ones must
        be explicitly included in this array.

        .. versionchanged:: 0.16.0

           Raises ``MissingDataError`` if ``exog_tvtp`` contains NaN or inf.
           The ``missing`` option does not apply to ``exog_tvtp``.

        .. deprecated:: 0.16.0

           A Series or DataFrame is paired with the observations of `endog`
           by position, with a ``LabelMatchingWarning`` where matching by
           label would change the result. After statsmodels 0.18 is
           released, its index is matched to the index of `endog`, as it is
           now with the option ``future.match_labels`` (see
           :ref:`labelled_inputs`).
    switching_trend : bool or sequence of bool, optional
        If a boolean, sets whether or not all trend coefficients are
        switching across regimes. If a sequence, should be of length equal
        to the number of trend variables, where each element is
        a boolean describing whether the corresponding coefficient is
        switching. Default is True.
    switching_exog : bool or sequence of bool, optional
        If a boolean, sets whether or not all regression coefficients are
        switching across regimes. If a sequence, should be of length equal
        to the number of exogenous variables, where each element is
        a boolean describing whether the corresponding coefficient is
        switching. Default is True.
    switching_variance : bool, optional
        Whether or not there is regime-specific heteroskedasticity, i.e.
        whether or not the error term has a switching variance. Default is
        False.

        .. versionchanged:: 0.16.0

           A sequence that contains False raises a TypeError. It gave a
           switching variance.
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

    Notes
    -----
    This model is new and API stability is not guaranteed, although changes
    will be made in a backwards compatible way if possible.

    The model can be written as:

    .. math::

        y_t = a_{S_t} + x_t' \beta_{S_t} + \varepsilon_t \\
        \varepsilon_t \sim N(0, \sigma_{S_t}^2)

    i.e., the model is a dynamic linear regression where the coefficients and
    the variance of the error term may be switching across regimes.

    .. versionchanged:: 0.16.0

       With a trend, the coefficients of a pandas `exog` are named after its
       columns, and the time trend is named "trend" (the columns of an
       ndarray `exog` are "x1", "x2", ... after it). Before, a pandas
       `exog` lost its column names, and the time trend was named like an
       exog column, such as "x1".

    The `trend` is accommodated by prepending columns to the `exog` array. Thus
    if `trend='c'`, the passed `exog` array should not already have a column of
    ones.

    .. versionchanged:: 0.16.0

       `trend` is case-insensitive. Before, an uppercase `trend` such as
       `'C'` was accepted, but no trend was added to the model.

    See the notebook `Markov switching dynamic regression
    <../examples/notebooks/generated/markov_regression.html>`__ for an
    overview.

    References
    ----------
    Kim, Chang-Jin, and Charles R. Nelson. 1999.
    "State-Space Models with Regime Switching:
    Classical and Gibbs-Sampling Approaches with Applications".
    MIT Press Books. The MIT Press.
    """

    def __init__(self, endog, k_regimes, trend="c", exog=None, order=0,
                 exog_tvtp=None, switching_trend=True, switching_exog=True,
                 switching_variance=False, dates=None, freq=None,
                 missing="none"):

        # Properties
        from statsmodels.tools._validation import string_like
        self.trend = string_like(trend, "trend", options=("n", "c", "ct", "t"))
        self.switching_trend = switching_trend
        self.switching_exog = switching_exog
        # bool() of a sequence is True even if it only holds False
        if np.ndim(switching_variance) and not np.all(switching_variance):
            raise TypeError(
                f"switching_variance must be a bool, got {switching_variance!r}"
            )
        self.switching_variance = switching_variance

        # Exogenous data. With a trend, exog is combined with it into an
        # array below, so its rows are matched to endog here; without one,
        # the model data match it to endog.
        if exog is not None and self.trend != "n":
            (exog,) = _match_to_first(
                endog, exog, names=["endog", "exog"], func=type(self).__name__
            ).arrays
        self.k_exog, exog = markov_switching.prepare_exog(_to_float(exog))

        # Trend
        nobs = len(endog)
        self.k_trend = 0
        self._k_exog = self.k_exog
        trend_exog = None
        if self.trend == "c":
            trend_exog = np.ones((nobs, 1))
            self.k_trend = 1
        elif self.trend == "t":
            trend_exog = (np.arange(nobs) + 1)[:, np.newaxis]
            self.k_trend = 1
        elif self.trend == "ct":
            trend_exog = np.c_[np.ones((nobs, 1)),
                               (np.arange(nobs) + 1)[:, np.newaxis]]
            self.k_trend = 2
        exog_names = None
        if trend_exog is not None:
            # Name the trend columns as other TSA models do, and keep the names
            # of the exog columns, which np.c_ drops
            trend_names = {"c": ["const"], "t": ["trend"], "ct": ["const", "trend"]}
            exog_names = trend_names[self.trend]
            if isinstance(exog, pd.DataFrame):
                exog_names += list(exog.columns)
            elif exog is not None:
                exog_names += _make_exog_names(exog)
            exog = trend_exog if exog is None else np.c_[trend_exog, exog]
            self._k_exog += self.k_trend

        # Initialize the base model
        super().__init__(
            endog, k_regimes, order=order, exog_tvtp=exog_tvtp, exog=exog,
            dates=dates, freq=freq, missing=missing)
        if exog_names is not None:
            self.data.xnames = exog_names

        # Switching options
        # A scalar (bool, numpy bool or 0/1) applies to every coefficient
        if np.ndim(self.switching_trend) == 0:
            self.switching_trend = [bool(self.switching_trend)] * self.k_trend
        elif len(self.switching_trend) != self.k_trend:
            raise ValueError("Invalid iterable passed to `switching_trend`.")
        if np.ndim(self.switching_exog) == 0:
            self.switching_exog = [bool(self.switching_exog)] * self.k_exog
        elif len(self.switching_exog) != self.k_exog:
            raise ValueError("Invalid iterable passed to `switching_exog`.")

        self.switching_coeffs = (
            np.r_[self.switching_trend,
                  self.switching_exog].astype(bool).tolist())

        # Parameters
        self.parameters["exog"] = self.switching_coeffs
        self.parameters["variance"] = [1] if self.switching_variance else [0]

    def predict_conditional(self, params):
        """
        In-sample prediction, conditional on the current regime

        Parameters
        ----------
        params : array_like
            Array of parameters at which to perform prediction.

        Returns
        -------
        predict : ndarray
            Array of predictions conditional on the current regime, shaped
            (k_regimes, 1, nobs). The second axis has length one because the
            prediction does not depend on the previous regime.
        """
        params = np.array(params, ndmin=1)

        # Since in the base model the values are the same across columns, we
        # only compute a single column, and then expand it below.
        predict = np.zeros((self.k_regimes, self.nobs), dtype=params.dtype)

        for i in range(self.k_regimes):
            # Predict
            if self._k_exog > 0:
                coeffs = params[self.parameters[i, "exog"]]
                predict[i] = np.dot(self.exog, coeffs)

        return predict[:, None, :]

    def _resid(self, params):
        predict = np.repeat(self.predict_conditional(params),
                            self.k_regimes, axis=1)
        return self.endog - predict

    def _conditional_loglikelihoods(self, params):
        """Compute loglikelihoods conditional on the current period's regime"""

        # Get residuals
        resid = self._resid(params)

        # Compute the conditional likelihoods
        variance = params[self.parameters["variance"]].squeeze()
        if self.switching_variance:
            variance = np.reshape(variance, (self.k_regimes, 1, 1))

        conditional_loglikelihoods = (
            -0.5 * resid**2 / variance - 0.5 * np.log(2 * np.pi * variance))

        return conditional_loglikelihoods

    @property
    def _res_classes(self):
        return {"fit": (MarkovRegressionResults,
                        MarkovRegressionResultsWrapper)}

    def _em_iteration(self, params0):
        """
        EM iteration

        Notes
        -----
        This uses the inherited _em_iteration method for computing the
        non-TVTP transition probabilities and then performs the EM step for
        regression coefficients and variances.
        """
        # Inherited parameters
        result, params1 = super()._em_iteration(params0)

        tmp = np.sqrt(result.smoothed_marginal_probabilities)

        # Regression coefficients
        coeffs = None
        if self._k_exog > 0:
            switching = self.parameters.switching["exog"]
            weights = tmp
            if self.switching_variance and not np.all(switching):
                # The regimes are pooled to estimate the coefficients that do
                # not switch, so each one is weighted by its variance
                weights = tmp / np.sqrt(
                    params0[self.parameters["variance"]])[:, None]
            coeffs = self._em_exog(
                result, self.endog, self.exog, switching, weights)
            for i in range(self.k_regimes):
                params1[self.parameters[i, "exog"]] = coeffs[i]

        # Variances
        params1[self.parameters["variance"]] = self._em_variance(
            result, self.endog, self.exog, coeffs, tmp)
        # params1[self.parameters['variance']] = 0.33282116

        return result, params1

    def _check_em_variance(self, variance):
        """
        Raise if the EM step estimated a variance that is not positive

        A variance of zero is on the boundary of the parameter space, where
        the likelihood is unbounded; it occurs when the smoothed probabilities
        of a regime are concentrated on observations that its coefficients
        fit exactly. A variance of NaN occurs when a regime has zero
        probability in every period. Either makes the next EM iteration fail.
        """
        names = np.asarray(self.param_names)[self.parameters["variance"]]
        for name, value in zip(names, np.atleast_1d(variance), strict=True):
            if not value > 0:
                raise ValueError(
                    f"The EM step estimated {name} = {value}. A variance of "
                    "zero is on the boundary of the parameter space, where "
                    "the likelihood is unbounded: a regime fits the "
                    "observations that it is assigned to exactly. A variance "
                    "of NaN means that a regime has zero probability in every "
                    "period. Use fewer regimes, switching_variance=False, "
                    "other start parameters or more observations."
                )

    def _em_exog(self, result, endog, exog, switching, tmp=None):
        """EM step for regression coefficients"""
        k_exog = exog.shape[1]
        coeffs = np.zeros((self.k_regimes, k_exog))
        if tmp is None:
            tmp = np.sqrt(result.smoothed_marginal_probabilities)

        if np.all(switching):
            switching_exog = exog[:, switching]
            for i in range(self.k_regimes):
                tmp_endog = tmp[i] * endog
                tmp_exog = tmp[i][:, np.newaxis] * switching_exog
                coeffs[i] = np.dot(np.linalg.pinv(tmp_exog), tmp_endog)
        else:
            # The coefficients that do not switch are estimated together with
            # those that do, by weighted least squares with a block of rows
            # for each regime
            n_fixed = np.sum(~switching)
            indicators = np.eye(self.k_regimes)
            design = np.vstack([
                tmp[i][:, np.newaxis] * np.hstack(
                    [exog[:, ~switching],
                     np.kron(indicators[i], exog[:, switching])])
                for i in range(self.k_regimes)])
            beta = np.dot(np.linalg.pinv(design), np.ravel(tmp * endog))
            coeffs[:, ~switching] = beta[:n_fixed]
            coeffs[:, switching] = beta[n_fixed:].reshape(
                self.k_regimes, np.sum(switching))

        return coeffs

    def _em_variance(self, result, endog, exog, betas, tmp):
        """EM step for variances"""
        k_exog = 0 if exog is None else exog.shape[1]

        if self.switching_variance:
            variance = np.zeros(self.k_regimes)
            for i in range(self.k_regimes):
                if k_exog > 0:
                    resid = endog - np.dot(exog, betas[i])
                else:
                    resid = endog
                variance[i] = (
                    np.sum(resid**2 *
                           result.smoothed_marginal_probabilities[i]) /
                    np.sum(result.smoothed_marginal_probabilities[i]))
        else:
            variance = 0
            for i in range(self.k_regimes):
                tmp_endog = tmp[i] * endog
                if k_exog > 0:
                    tmp_exog = tmp[i][:, np.newaxis] * exog
                    resid = tmp_endog - np.dot(tmp_exog, betas[i])
                else:
                    resid = tmp_endog
                variance += np.sum(resid**2)
            variance /= self.nobs
        self._check_em_variance(variance)
        return variance

    @property
    def start_params(self):
        """
        Starting parameters for maximum likelihood estimation

        These are not very sophisticated and / or good. We set equal transition
        probabilities and interpolate regression coefficients between zero and
        the OLS estimates, where the interpolation is based on the regime
        number. We rely heavily on the EM algorithm to quickly find much better
        starting parameters, which are then used by the typical scoring
        approach. `fit` also tries other start parameters, see its
        `start_params` argument.
        """
        # Inherited parameters
        params = markov_switching.MarkovSwitching.start_params.fget(self)

        # Regression coefficients
        if self._k_exog > 0:
            beta = np.dot(np.linalg.pinv(self.exog), self.endog)
            variance = np.var(self.endog - np.dot(self.exog, beta))

            if np.any(self.switching_coeffs):
                for i in range(self.k_regimes):
                    params[self.parameters[i, "exog"]] = (
                        beta * (i / self.k_regimes))
            else:
                params[self.parameters["exog"]] = beta
        else:
            variance = np.var(self.endog)

        # Variances
        if self.switching_variance:
            params[self.parameters["variance"]] = (
                np.linspace(variance / 10., variance, num=self.k_regimes))
        else:
            params[self.parameters["variance"]] = variance

        return params

    def _start_variance(self, resid, regimes):
        """Start parameters of the variance from the residuals of the regimes"""
        variance = np.mean(resid**2)
        if not self.switching_variance:
            return variance
        # At least one percent of the pooled variance, so that no regime starts
        # at zero
        return [max(np.mean(resid[regimes == i]**2), variance / 100)
                for i in range(self.k_regimes)]

    def _start_params_from_regimes(self, regimes):
        """
        Start parameters from an assignment of the observations to regimes

        Parameters
        ----------
        regimes : ndarray
            The regime, 0 to k_regimes - 1, of each observation.

        Returns
        -------
        ndarray
            The (constrained) parameters: least squares estimates for the
            coefficients and the variances, and a probability of 0.9 of
            staying in a regime.
        """
        params = self.start_params
        resid = self.endog

        if self._k_exog > 0:
            weights = np.equal.outer(np.arange(self.k_regimes), regimes)
            coeffs = self._em_exog(None, self.endog, self.exog,
                                   self.parameters.switching["exog"],
                                   weights.astype(float))
            for i in range(self.k_regimes):
                params[self.parameters[i, "exog"]] = coeffs[i]
            resid = self.endog - np.sum(self.exog * coeffs[regimes], axis=1)

        params[self.parameters["variance"]] = self._start_variance(
            resid, regimes)

        if not self.tvtp:
            transition = np.full((self.k_regimes,) * 2,
                                 0.1 / (self.k_regimes - 1))
            np.fill_diagonal(transition, 0.9)
            for i in range(self.k_regimes):
                params[self.parameters[i, "regime_transition"]] = (
                    transition[i, :-1])

        return params

    def _start_regimes(self):
        resid = self.endog
        if self._k_exog > 0:
            beta = np.dot(np.linalg.pinv(self.exog), self.endog)
            resid = self.endog - np.dot(self.exog, beta)

        # Regimes of equal size, by the order of the least squares residuals
        # (for regimes that differ in the level) and by time (for regimes that
        # last)
        nobs = len(resid)
        rank = np.argsort(np.argsort(resid, kind="stable"), kind="stable")
        return [order * self.k_regimes // nobs
                for order in (rank, np.arange(nobs))]

    @property
    def param_names(self):
        """
        List of human-readable parameter names for parameters included in the model

        .. versionchanged:: 0.16.0

           A coefficient that does not switch has no regime suffix, even when
           other coefficients switch. Before, it had the suffix of the last
           regime, such as `x2[1]`.
        """
        # Inherited parameters
        param_names = np.array(
            markov_switching.MarkovSwitching.param_names.fget(self),
            dtype=object)

        # Regression coefficients
        if np.any(self.switching_coeffs):
            for i in range(self.k_regimes):
                param_names[self.parameters[i, "exog"]] = [
                    f"{exog_name}[{i:d}]" if switching else exog_name
                    for exog_name, switching in zip(
                        self.exog_names, self.switching_coeffs, strict=True)]
        else:
            param_names[self.parameters["exog"]] = self.exog_names

        # Variances
        if self.switching_variance:
            for i in range(self.k_regimes):
                param_names[self.parameters[i, "variance"]] = f"sigma2[{i:d}]"
        else:
            param_names[self.parameters["variance"]] = "sigma2"

        return param_names.tolist()

    def transform_params(self, unconstrained):
        """
        Transform unconstrained parameters used by the optimizer to constrained
        parameters used in likelihood evaluation

        Parameters
        ----------
        unconstrained : array_like
            Array of unconstrained parameters used by the optimizer, to be
            transformed.

        Returns
        -------
        constrained : ndarray
            Array of constrained parameters which may be used in likelihood
            evaluation.
        """
        unconstrained = np.asarray(unconstrained)
        # Inherited parameters
        constrained = super().transform_params(
            unconstrained)

        # Nothing to do for regression coefficients
        constrained[self.parameters["exog"]] = (
            unconstrained[self.parameters["exog"]])

        # Force variances to be positive
        constrained[self.parameters["variance"]] = (
            unconstrained[self.parameters["variance"]]**2)

        return constrained

    def untransform_params(self, constrained):
        """
        Transform constrained parameters used in likelihood evaluation
        to unconstrained parameters used by the optimizer

        Parameters
        ----------
        constrained : array_like
            Array of constrained parameters used in likelihood evaluation, to
            be transformed.

        Returns
        -------
        unconstrained : ndarray
            Array of unconstrained parameters used by the optimizer.
        """
        constrained = np.asarray(constrained)
        # Inherited parameters
        unconstrained = super().untransform_params(
            constrained)

        # Nothing to do for regression coefficients
        unconstrained[self.parameters["exog"]] = (
            constrained[self.parameters["exog"]])

        # Force variances to be positive
        unconstrained[self.parameters["variance"]] = (
            constrained[self.parameters["variance"]]**0.5)

        return unconstrained


class MarkovRegressionResults(markov_switching.MarkovSwitchingResults):
    r"""
    Class to hold results from fitting a Markov switching regression model

    Parameters
    ----------
    model : MarkovRegression instance
        The fitted model instance
    params : ndarray
        Fitted parameters
    results : HamiltonFilterResults or KimSmootherResults instance
        The underlying filter and, optionally, smoother output
    cov_type : str, optional
        The type of covariance matrix estimator to use. Can be one of 'approx',
        'opg', 'robust', or 'none'. Default is 'opg'.
    cov_kwds : dict, optional
        Keywords for alternative covariance estimators.

    Attributes
    ----------
    model : Model instance
        A reference to the model that was fit.
    filter_results : HamiltonFilterResults or KimSmootherResults instance
        The underlying filter and, optionally, smoother output
    nobs : int
        The number of observations used to fit the model.
    params : ndarray
        The parameters of the model.
    scale : float
        This is currently set to 1.0 and not used by the model or its results.
    """


class MarkovRegressionResultsWrapper(
        markov_switching.MarkovSwitchingResultsWrapper):
    pass


wrap.populate_wrapper(MarkovRegressionResultsWrapper,
                      MarkovRegressionResults)
