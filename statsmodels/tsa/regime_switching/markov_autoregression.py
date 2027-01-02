"""
Markov switching autoregression models

Author: Chad Fulton
License: BSD-3
"""


import warnings

import numpy as np
from scipy import optimize

from statsmodels.base.covtype import _stacklevel_outside_statsmodels
import statsmodels.base.wrapper as wrap
from statsmodels.tools._validation import int_like
from statsmodels.tools.sm_exceptions import EstimationWarning
from statsmodels.tsa.regime_switching import markov_regression, markov_switching
from statsmodels.tsa.statespace.tools import (
    constrain_stationary_univariate,
    is_invertible,
    unconstrain_stationary_univariate,
)
from statsmodels.tsa.tsatools import lagmat


def _is_nonstationary(ar_params):
    """Whether finite autoregressive coefficients are not stationary"""
    return bool(
        np.all(np.isfinite(ar_params)) and not is_invertible(np.r_[1, -ar_params])
    )


def _inverse_relative_variance(ar_params):
    """
    Innovation variance divided by the variance of an autoregression

    This is the product of ``1 - r**2`` over the partial autocorrelations r.
    It is 1 if all coefficients are 0, and 0 if they are not stationary.
    """
    inverse = 1.0
    for k in range(len(ar_params), 0, -1):
        partial = ar_params[k - 1]
        factor = 1 - partial**2
        if factor.real <= 0:
            return 0.0
        inverse = inverse * factor
        ar_params = (
            ar_params[: k - 1] + partial * ar_params[: k - 1][::-1]
        ) / factor
    return inverse


def _mean_relative_variance(ar_params):
    """Mean of the relative variances of the rows of `ar_params`, or inf"""
    inverse = [_inverse_relative_variance(row) for row in ar_params]
    if any(value == 0 for value in inverse):
        return np.inf
    return sum(1 / value for value in inverse) / len(inverse)


def _constrain_stationary_joint(unconstrained):
    """
    Transform coefficients so that every row is a stationary autoregression

    Parameters
    ----------
    unconstrained : ndarray
        Unconstrained coefficients, shaped (k_regimes, order).

    Returns
    -------
    constrained : ndarray
        ``unconstrained[i, j] * scale ** (j + 1)``, the coefficients of
        stationary autoregressions. Coefficients that are equal in several
        rows stay equal.

    Notes
    -----
    The scale solves ``scale**2 * v == 1``, where v is the mean over the rows
    of the variance of the autoregression relative to its innovation
    variance. v increases with the scale, and it is infinite at the limit of
    stationarity, so there is one solution between 0 and 1. For one lag and
    one row, this is the transformation of `constrain_stationary_univariate`.
    """
    lags = np.arange(1, unconstrained.shape[1] + 1)
    if not np.all(np.isfinite(unconstrained)):
        return np.full_like(unconstrained, np.nan)

    def func(scale, coefficients):
        return scale**2 - 1 / _mean_relative_variance(coefficients * scale**lags)

    scale = optimize.brentq(func, 0, 1, args=(unconstrained.real,), xtol=1e-15)
    if np.iscomplexobj(unconstrained):
        # One Newton step carries the imaginary part, for derivatives by
        # complex steps
        step = 1e-20
        slope = func(scale + 1j * step, unconstrained.real).imag / step
        scale = scale - 1j * func(scale, unconstrained).imag / slope
    return unconstrained * scale**lags


def _unconstrain_stationary_joint(constrained):
    """Inverse of `_constrain_stationary_joint`"""
    lags = np.arange(1, constrained.shape[1] + 1)
    if not np.all(np.isfinite(constrained)):
        return np.full_like(constrained, np.nan)
    return constrained * _mean_relative_variance(constrained) ** (lags / 2)


class MarkovAutoregression(markov_regression.MarkovRegression):
    r"""
    Markov switching autoregression model

    Parameters
    ----------
    endog : array_like
        The endogenous variable.
    k_regimes : int
        The number of regimes.
    order : int
        The order of the autoregressive lag polynomial, at least 1.

        .. versionchanged:: 0.16.0

           An order below 1 raises ValueError. Before, ``order=0`` was
           accepted, but ``fit``, ``transform_params`` and, with the
           default index, ``predict`` failed.

        .. deprecated:: 0.16.0

           ``order=0`` is accepted with a FutureWarning, so that ``loglike``,
           ``filter`` and ``smooth`` can be used, as before. It will raise a
           ValueError in statsmodels 0.18. Use MarkovRegression.
    trend : {'n', 'c', 't', 'ct'}, optional
        Whether or not to include a trend. To include a constant, time trend,
        or both, set `trend='c'`, `trend='t'`, or `trend='ct'`. For no trend,
        set `trend='n'`. Default is a constant. The time trend counts every
        observation of `endog` from 1, including the first `order`
        observations, which only provide the initial lags.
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
    switching_ar : bool or sequence of bool, optional
        If a boolean, sets whether or not all autoregressive coefficients are
        switching across regimes. If a sequence, should be of length equal
        to `order`, where each element is a boolean describing whether the
        corresponding coefficient is switching. Default is True.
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

           With ``order`` of 2 or more, the error variance is that of the
           current regime. Before, the variance of the regime ``order - 1``
           periods earlier was used, so the log-likelihood, the estimates
           and the regime probabilities were wrong.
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

        .. versionchanged:: 0.16.0

           With 'drop', `fit` and `start_params` use the lags of the
           observations that are kept. They raised an error if an
           observation was dropped.

    Notes
    -----
    This model is new and API stability is not guaranteed, although changes
    will be made in a backwards compatible way if possible.

    The model can be written as:

    .. math::

        y_t = a_{S_t} + x_t' \beta_{S_t} + \phi_{1, S_t}
        (y_{t-1} - a_{S_{t-1}} - x_{t-1}' \beta_{S_{t-1}}) + \dots +
        \phi_{p, S_t} (y_{t-p} - a_{S_{t-p}} - x_{t-p}' \beta_{S_{t-p}}) +
        \varepsilon_t \\
        \varepsilon_t \sim N(0, \sigma_{S_t}^2)

    i.e., the model is an autoregression where the autoregressive
    coefficients, the mean of the process (possibly including trend or
    regression effects) and the variance of the error term may be switching
    across regimes.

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

    See the notebook `Markov switching autoregression
    <../examples/notebooks/generated/markov_autoregression.html>`__
    for an overview.

    `fit` estimates the autoregressive coefficients of each regime subject to
    stationarity. If the EM iterations that improve the starting parameters
    (``em_iter``) estimate coefficients that are not stationary, `fit` warns
    and starts the optimizer from the starting parameters before the EM
    iterations.

    .. versionchanged:: 0.16.0

       Before, `fit` started the optimizer from NaN and returned NaN
       autoregressive coefficients and a NaN log-likelihood.

    .. versionchanged:: 0.16.0

       If some autoregressive coefficients switch and a coefficient before
       the last lag does not, the transformation of the parameters that
       `fit` uses gives stationary coefficients in every regime. Before,
       only the last regime was certain to be stationary, so that `fit`
       could return coefficients that are not, and with an `order` of 3 or
       more, `untransform_params` was not the inverse of `transform_params`.

    References
    ----------
    Kim, Chang-Jin, and Charles R. Nelson. 1999.
    "State-Space Models with Regime Switching:
    Classical and Gibbs-Sampling Approaches with Applications".
    MIT Press Books. The MIT Press.
    """

    def __init__(self, endog, k_regimes, order, trend="c", exog=None,
                 exog_tvtp=None, switching_ar=True, switching_trend=True,
                 switching_exog=False, switching_variance=False,
                 dates=None, freq=None, missing="none"):

        order = int_like(order, "order")
        if order < 0:
            raise ValueError("The order of the autoregression must be at least 1.")
        if order == 0:
            warnings.warn(
                "order=0 is deprecated and will raise a ValueError in "
                "statsmodels 0.18. The model has no autoregressive terms and "
                "fit fails. Use MarkovRegression.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        # Properties
        self.switching_ar = switching_ar

        # Switching options
        # A scalar (bool, numpy bool or 0/1) applies to every coefficient
        if np.ndim(self.switching_ar) == 0:
            self.switching_ar = [bool(self.switching_ar)] * order
        elif len(self.switching_ar) != order:
            raise ValueError("Invalid iterable passed to `switching_ar`.")

        # Initialize the base model
        super().__init__(
            endog, k_regimes, trend=trend, exog=exog, order=order,
            exog_tvtp=exog_tvtp, switching_trend=switching_trend,
            switching_exog=switching_exog,
            switching_variance=switching_variance, dates=dates, freq=freq,
            missing=missing)

        # Sanity checks
        if self.nobs <= self.order:
            raise ValueError("Must have more observations than the order of"
                             " the autoregression.")

        # Autoregressive exog, the lags of the observations that
        # missing="drop" keeps
        self.exog_ar = lagmat(self.endog, self.order)[self.order:]

        # Reshape other datasets
        self.nobs -= self.order
        self.orig_endog = self.endog
        self.endog = self.endog[self.order:]
        if self._k_exog > 0:
            self.orig_exog = self.exog
            self.exog = self.exog[self.order:]

        # Reset the ModelData datasets
        self.data.endog, self.data.exog = (
            self.data._convert_endog_exog(self.endog, self.exog))

        # Reset indexes, if provided
        if self.data.row_labels is not None:
            self.data._cache["row_labels"] = (
                self.data.row_labels[self.order:])
        if self._index_generated:
            # not [: -self.order], which is empty for order=0
            self._index = self._index[: len(self._index) - self.order]
        else:
            self._index = self._index[self.order:]

        # Parameters
        self.parameters["autoregressive"] = self.switching_ar

        # Cache an array for holding slices
        self._predict_slices = [slice(None, None, None)] * (self.order + 1)

    def predict_conditional(self, params):
        """
        In-sample prediction, conditional on the current and previous regime

        Parameters
        ----------
        params : array_like
            Array of parameters at which to create predictions.

        Returns
        -------
        predict : ndarray
            Array of predictions conditional on the current regime and the
            regimes of the previous `order` periods, shaped
            (k_regimes,) * (order + 1) + (nobs,). The first axis is the
            current regime, the next one the regime one period earlier, and
            so on.
        """
        params = np.array(params, ndmin=1)

        # Prediction is based on:
        # y_t = x_t beta^{(S_t)} +
        #       \phi_1^{(S_t)} (y_{t-1} - x_{t-1} beta^{(S_t-1)}) + ...
        #       \phi_p^{(S_t)} (y_{t-p} - x_{t-p} beta^{(S_t-p)}) + eps_t
        if self._k_exog > 0:
            xb = []
            for i in range(self.k_regimes):
                coeffs = params[self.parameters[i, "exog"]]
                xb.append(np.dot(self.orig_exog, coeffs))

        predict = np.zeros(
            (self.k_regimes,) * (self.order + 1) + (self.nobs,),
            dtype=np.promote_types(np.float64, params.dtype))
        # Iterate over S_{t} = i
        for i in range(self.k_regimes):
            ar_coeffs = params[self.parameters[i, "autoregressive"]]

            # y_t - x_t beta^{(S_t)}
            ix = self._predict_slices[:]
            ix[0] = i
            ix = tuple(ix)
            if self._k_exog > 0:
                predict[ix] += xb[i][self.order:]

            # Iterate over j = 2, .., p
            for j in range(1, self.order + 1):
                for k in range(self.k_regimes):
                    # This gets a specific time-period / regime slice:
                    # S_{t} = i, S_{t-j} = k, across all other time-period /
                    # regime slices.
                    ix = self._predict_slices[:]
                    ix[0] = i
                    ix[j] = k
                    ix = tuple(ix)

                    start = self.order - j
                    end = -j
                    if self._k_exog > 0:
                        predict[ix] += ar_coeffs[j-1] * (
                            self.orig_endog[start:end] - xb[k][start:end])
                    else:
                        predict[ix] += ar_coeffs[j-1] * (
                            self.orig_endog[start:end])

        return predict

    def _resid(self, params):
        return self.endog - self.predict_conditional(params)

    def _conditional_loglikelihoods(self, params):
        """Compute loglikelihoods conditional on the current period's regime and the last `self.order` regimes"""
        # Get the residuals
        resid = self._resid(params)

        # Compute the conditional likelihoods
        variance = params[self.parameters["variance"]].squeeze()
        if self.switching_variance:
            # The variance depends on the current regime S_t, the first axis
            variance = np.reshape(
                variance, (self.k_regimes,) + (1,) * (self.order + 1))

        conditional_loglikelihoods = (
            -0.5 * resid**2 / variance - 0.5 * np.log(2 * np.pi * variance))

        return conditional_loglikelihoods

    @property
    def _res_classes(self):
        return {"fit": (MarkovAutoregressionResults,
                        MarkovAutoregressionResultsWrapper)}

    def _em_iteration(self, params0):
        """EM iteration"""
        # Inherited parameters
        result, params1 = markov_switching.MarkovSwitching._em_iteration(
            self, params0)

        tmp = np.sqrt(result.smoothed_marginal_probabilities)

        # Regression coefficients
        coeffs = None
        if self._k_exog > 0:
            coeffs = self._em_exog(result, self.endog, self.exog,
                                   self.parameters.switching["exog"], tmp)
            for i in range(self.k_regimes):
                params1[self.parameters[i, "exog"]] = coeffs[i]

        # Autoregressive
        if self._k_exog > 0:
            ar_coeffs, variance = self._em_autoregressive(
                result, coeffs)
        else:
            ar_coeffs = self._em_exog(
                result, self.endog, self.exog_ar,
                self.parameters.switching["autoregressive"])
            variance = self._em_variance(
                result, self.endog, self.exog_ar, ar_coeffs, tmp)
        for i in range(self.k_regimes):
            params1[self.parameters[i, "autoregressive"]] = ar_coeffs[i]
        params1[self.parameters["variance"]] = variance

        return result, params1

    def _em_autoregressive(self, result, betas):
        """EM step for autoregressive coefficients and variances"""
        tmp = np.sqrt(result.smoothed_marginal_probabilities)

        resid = np.zeros((self.k_regimes, self.nobs + self.order))
        resid[:] = self.orig_endog
        for i in range(self.k_regimes):
            resid[i] -= np.dot(self.orig_exog, betas[i])

        # The difference between this and `_em_exog` is that here we have a
        # different endog and exog for each regime
        coeffs = np.zeros((self.k_regimes,) + (self.order,))
        variance = np.zeros((self.k_regimes,))
        for i in range(self.k_regimes):
            endog = resid[i, self.order:]
            exog = lagmat(resid[i], self.order)[self.order:]
            tmp_endog = tmp[i] * endog
            tmp_exog = tmp[i][:, None] * exog

            coeffs[i] = np.dot(np.linalg.pinv(tmp_exog), tmp_endog)

            if self.switching_variance:
                tmp_resid = endog - np.dot(exog, coeffs[i])
                variance[i] = (np.sum(
                    tmp_resid**2 * result.smoothed_marginal_probabilities[i]) /
                    np.sum(result.smoothed_marginal_probabilities[i]))
            else:
                tmp_resid = tmp_endog - np.dot(tmp_exog, coeffs[i])
                variance[i] = np.sum(tmp_resid**2)

        # Variances
        if not self.switching_variance:
            variance = variance.sum() / self.nobs

        self._check_em_variance(variance)
        return coeffs, variance

    @property
    def start_params(self):
        """(array) Starting parameters for maximum likelihood estimation"""
        # Inherited parameters
        params = markov_switching.MarkovSwitching.start_params.fget(self)

        # OLS for starting parameters
        endog = self.endog.copy()
        if self._k_exog > 0:
            exog = np.c_[self.exog, self.exog_ar]
        else:
            exog = self.exog_ar

        beta = np.dot(np.linalg.pinv(exog), endog)
        variance = np.var(endog - np.dot(exog, beta))

        # Regression coefficients
        if self._k_exog > 0:
            if np.any(self.switching_coeffs):
                for i in range(self.k_regimes):
                    params[self.parameters[i, "exog"]] = (
                        beta[:self._k_exog] * (i / self.k_regimes))
            else:
                params[self.parameters["exog"]] = beta[:self._k_exog]

        # Autoregressive
        if np.any(self.switching_ar):
            for i in range(self.k_regimes):
                params[self.parameters[i, "autoregressive"]] = (
                    beta[self._k_exog:] * (i / self.k_regimes))
        else:
            params[self.parameters["autoregressive"]] = beta[self._k_exog:]

        # Variance
        if self.switching_variance:
            params[self.parameters["variance"]] = (
                np.linspace(variance / 10., variance, num=self.k_regimes))
        else:
            params[self.parameters["variance"]] = variance

        return params

    def _start_params_from_regimes(self, regimes):
        # The coefficients of exog, then the autoregression of the deviations
        # from the means of the regimes
        params = super()._start_params_from_regimes(regimes)
        resid = self.endog
        if self._k_exog > 0:
            coeffs = np.array([params[self.parameters[i, "exog"]]
                               for i in range(self.k_regimes)])
            resid = self.endog - np.sum(self.exog * coeffs[regimes], axis=1)

        lags = lagmat(resid, self.order)[self.order:]
        resid, regimes = resid[self.order:], regimes[self.order:]
        weights = np.equal.outer(np.arange(self.k_regimes), regimes)
        coeffs = self._em_exog(None, resid, lags,
                               self.parameters.switching["autoregressive"],
                               weights.astype(float))
        for i in range(self.k_regimes):
            # Shrink non-stationary estimates, which fit cannot start from
            while _is_nonstationary(coeffs[i]):
                coeffs[i] *= 0.9
            params[self.parameters[i, "autoregressive"]] = coeffs[i]

        resid = resid - np.sum(lags * coeffs[regimes], axis=1)
        params[self.parameters["variance"]] = self._start_variance(
            resid, regimes)
        return params

    @property
    def param_names(self):
        """
        (list of str) List of human readable parameter names (for parameters
        actually included in the model)

        .. versionchanged:: 0.16.0

           A coefficient that does not switch has no regime suffix, also when
           other coefficients switch. Before, it had the suffix of the last
           regime, such as `ar.L2[1]`.
        """
        # Inherited parameters
        param_names = np.array(
            markov_regression.MarkovRegression.param_names.fget(self),
            dtype=object)

        # Autoregressive
        if np.any(self.switching_ar):
            for i in range(self.k_regimes):
                param_names[self.parameters[i, "autoregressive"]] = [
                    f"ar.L{j+1:d}[{i:d}]" if switching else f"ar.L{j+1:d}"
                    for j, switching in enumerate(self.switching_ar)]
        else:
            param_names[self.parameters["autoregressive"]] = [
                f"ar.L{j+1:d}" for j in range(self.order)]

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

        # Autoregressive
        slices = [
            self.parameters[i, "autoregressive"] for i in range(self.k_regimes)
        ]
        if self._joint_ar_transform:
            ar_params = _constrain_stationary_joint(
                np.array([unconstrained[s] for s in slices]))
            for s, regime_params in zip(slices, ar_params, strict=True):
                constrained[s] = regime_params
        else:
            for s in slices:
                constrained[s] = constrain_stationary_univariate(
                    unconstrained[s])

        return constrained

    @property
    def _joint_ar_transform(self):
        """
        Whether the regimes need a joint transform to stationarity

        The last coefficient is the last partial autocorrelation, so regimes
        that only share this one can be transformed one by one. Any other
        shared coefficient depends on the coefficients that switch.
        """
        switching = np.asarray(self.switching_ar, dtype=bool)
        return bool(switching.any() and not switching[:-1].all())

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

        Raises
        ------
        ValueError
            If the autoregressive coefficients of a regime are finite but not
            stationary, so that no unconstrained parameters map to them.

            .. versionchanged:: 0.16.0

               Before, their unconstrained parameters were NaN.
        """
        constrained = np.asarray(constrained)
        # Inherited parameters
        unconstrained = super().untransform_params(
            constrained)

        # Autoregressive
        slices = [
            self.parameters[i, "autoregressive"] for i in range(self.k_regimes)
        ]
        for i, s in enumerate(slices):
            if _is_nonstationary(constrained[s]):
                raise ValueError(
                    "Could not untransform parameters: the autoregressive "
                    f"coefficients of regime {i} are not stationary."
                )
        if self._joint_ar_transform:
            ar_params = _unconstrain_stationary_joint(
                np.array([constrained[s] for s in slices]))
            for s, regime_params in zip(slices, ar_params, strict=True):
                unconstrained[s] = regime_params
        else:
            for s in slices:
                unconstrained[s] = unconstrain_stationary_univariate(
                    constrained[s])

        return unconstrained

    def _em_params_usable(self, params):
        # The EM step does not restrict the autoregressive coefficients, but
        # the optimizer can only start from stationary ones
        nonstationary = any(
            _is_nonstationary(params[self.parameters[i, "autoregressive"]])
            for i in range(self.k_regimes)
        )
        if nonstationary:
            warnings.warn(
                "Non-stationary starting autoregressive parameters estimated "
                "in EM iterations. Using the starting parameters before the EM "
                "iterations.",
                EstimationWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        return not nonstationary


class MarkovAutoregressionResults(markov_regression.MarkovRegressionResults):
    r"""
    Class to hold results from fitting a Markov switching autoregression model

    Parameters
    ----------
    model : MarkovAutoregression instance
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
        The number of observations used to fit the model, excluding the
        first `order` observations, which only provide the initial lags.
    params : ndarray
        The parameters of the model.
    scale : float
        This is currently set to 1.0 and not used by the model or its results.
    """


class MarkovAutoregressionResultsWrapper(
        markov_regression.MarkovRegressionResultsWrapper):
    pass


wrap.populate_wrapper(MarkovAutoregressionResultsWrapper,
                      MarkovAutoregressionResults)
