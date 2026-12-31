import warnings

import numpy as np

from statsmodels.regression.linear_model import OLS
from statsmodels.tools._decorators import _returns_python_scalars
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    is_int_like,
    string_like,
)
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    _stacklevel_outside_statsmodels,
)
from statsmodels.tools.tools import add_constant
import statsmodels.tsa._leybourne
from statsmodels.tsa.stattools._stattools import lagmat, pacf


class _ChangingDefault:
    """
    Default of a ``run`` argument that will change to the ``__call__`` one

    ``run`` uses ``current`` and warns that the default will be ``future``.
    The repr is that of ``current``, so that the signature shows the value
    that is used.
    """

    def __init__(self, current, future):
        self.current = current
        self.future = future

    def __repr__(self):
        return repr(self.current)


_RUN_ARLAGS = _ChangingDefault(1, None)
_RUN_METHOD = _ChangingDefault("mle", "ols")


def _fit_arima(arima):
    """
    Fit the ARIMA(p, 1, 1) model of method="mle" by BFGS

    The likelihood of a persistent series often has a second local maximum, so
    the model is fit from the default start values and from two others, and
    the fit with the highest loglikelihood is used.

    BFGS can report a loss of precision at the maximum of the likelihood: the
    increase that its gradient predicts is smaller than the rounding error of
    the likelihood, but the gradient is above the tolerance, as for the trend
    when the MA coefficient is -1. Such a fit is not warned about.
    """
    message = "Maximum Likelihood optimization failed to converge"
    kwargs = {"method_kwargs": {"method": "bfgs", "maxiter": 500}}
    p = arima.order[0]
    diff = np.diff(arima.endog[:, 0])
    with warnings.catch_warnings():
        # warned about below
        warnings.filterwarnings("ignore", message, ConvergenceWarning)
        res = arima.fit(**kwargs)
        # start values of the first AR coefficient and the MA coefficient: a
        # persistent AR part with a MA coefficient near -1, and the reverse signs
        for ar, ma in ((0.95, -0.95), (-0.5, 0.5)):
            trend = [np.mean(diff)] * (len(arima.param_names) - p - 2)
            start_params = trend + ([ar] + [0] * (p - 1) if p else [])
            start_params += [ma, np.var(diff)]
            other = arima.fit(start_params=start_params, **kwargs)
            # keep the default start unless the other one is at a higher point
            if other.llf > res.llf + 1e-6:
                res = other
    retvals = res.mle_retvals
    if not retvals["converged"]:
        # the increase of the loglikelihood that a Newton step with the
        # inverse Hessian of BFGS predicts, the gradient and the Hessian
        # being those of the average over the observations
        grad = retvals["gopt"]
        gain = 0.5 * arima.nobs * grad @ retvals["Hinv"] @ grad
        # warnflag 2 is the loss of precision
        if retvals["warnflag"] != 2 or not gain <= 1e-6:
            warnings.warn(
                f"{message}. Check mle_retvals",
                ConvergenceWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
    return res


class LeybourneMcCabeStationarity:
    """Class wrapper for Leybourne-McCabe stationarity test"""

    def __init__(self):
        """
        Asymptotic critical values for the two different models specified
        for the Leybourne-McCabe stationarity test. Asymptotic CVs are the
        same as the asymptotic CVs for the KPSS stationarity test.

        Notes
        -----
        The p-values are generated through Monte Carlo simulation using
        1,000,000 replications and 10,000 data points.
        """
        self.__leybourne_critical_values = {
            # constant-only model
            "c": statsmodels.tsa._leybourne.c,
            # constant-trend model
            "ct": statsmodels.tsa._leybourne.ct,
        }

    def __leybourne_crit(self, stat, model="c"):
        """
        Linear interpolation for Leybourne p-values and critical values

        Parameters
        ----------
        stat : float
            The Leybourne-McCabe test statistic
        model : {'c', 'ct'}, optional
            The model used when computing the test statistic. 'c' is default.

        Returns
        -------
        pvalue : float
            The interpolated p-value
        cvdict : dict
            Critical values for the test statistic at the 1%, 5%, and 10%
            levels

        Notes
        -----
        The p-values are linear interpolated from the quantiles of the
        simulated Leybourne-McCabe (KPSS) test statistic distribution
        """
        table = self.__leybourne_critical_values[model]
        # reverse the order
        y = table[:, 0]
        x = table[:, 1]
        # LM cv table contains quantiles multiplied by 100
        pvalue = np.interp(stat, x, y) / 100.0
        cv = [1.0, 5.0, 10.0]
        crit_value = np.interp(cv, np.flip(y), np.flip(x)).tolist()
        cvdict = {"1%": crit_value[0], "5%": crit_value[1], "10%": crit_value[2]}
        return pvalue, cvdict

    def _tsls_arima(self, x, arlags, model):
        """
        Two-stage least squares approach for estimating ARIMA(p, 1, 1)
        parameters as an alternative to MLE estimation in the case of
        solver non-convergence

        Parameters
        ----------
        x : array_like
            data series
        arlags : int
            AR(p) order
        model : {'c', 'ct'}
            Constant and trend order to include in regression
            * 'c'  : constant only
            * 'ct' : constant and trend

        Returns
        -------
        arparams : ndarray
            AR(1) coefficient plus constant
        theta : float
            MA(1) coefficient
        resid : ndarray
            residuals from second-stage regression
        """
        endog = np.diff(x, axis=0)
        exog = lagmat(endog, arlags, trim="both")
        # add constant if requested
        if model == "ct":
            exog = add_constant(exog)
        # remove extra terms from front of endog
        endog = endog[arlags:]
        if arlags > 0:
            resids = lagmat(OLS(endog, exog).fit().resid, 1, trim="forward")
        else:
            resids = lagmat(-endog, 1, trim="forward")
        # add negated residuals column to exog as MA(1) term
        exog = np.append(exog, -resids, axis=1)
        olsfit = OLS(endog, exog).fit()
        if model == "ct":
            arparams = olsfit.params[1 : (len(olsfit.params) - 1)]
        else:
            arparams = olsfit.params[0 : (len(olsfit.params) - 1)]
        theta = olsfit.params[len(olsfit.params) - 1]
        return arparams, theta, olsfit.resid

    def _autolag(self, x):
        """
        Empirical method for Leybourne-McCabe auto AR lag detection

        Set number of AR lags equal to the first PACF falling within the
        95% confidence interval. Maximum number of AR lags is limited to
        the smaller of 10 or 1/2 series length. Minimum is zero lags.

        Parameters
        ----------
        x : array_like
            data series

        Returns
        -------
        arlags : int
            AR(p) order
        """
        p = pacf(x, nlags=min(len(x) // 2, 10), method="ols")
        ci = 1.960 / np.sqrt(len(x))
        arlags = max(
            0, ([n - 1 for n, i in enumerate(p) if abs(i) < ci] + [len(p) - 1])[0]
        )
        return arlags

    @_returns_python_scalars
    def run(
        self,
        x,
        arlags=_RUN_ARLAGS,
        regression="c",
        method=_RUN_METHOD,
        varest="var94",
        *,
        rescale=None,
    ):
        """
        Leybourne-McCabe stationarity test

        The Leybourne-McCabe test can be used to test for stationarity in a
        univariate process.

        Parameters
        ----------
        x : array_like
            data series
        arlags : None or int, optional
            Number of autoregressive terms to include. If None, the number
            of lags is selected using the empirical autolag procedure. The
            default is None for ``leybourne(x)`` and 1 for
            ``leybourne.run(x)``, which warns that its default will change
            to None after statsmodels 0.18 is released.

            .. versionchanged:: 0.16.0

               A float with an integral value, such as 2.0, or a 0-d integer
               array is a number of terms, as an int is. They raised a
               ValueError. A bool raises the same ValueError. It raised a
               TypeError from a later step.

            .. deprecated:: 0.16.0

               The default 1 of ``leybourne.run`` is deprecated and will
               change to None, the default of ``leybourne(x)``. Pass
               ``arlags=None`` to use the future default now, or
               ``arlags=1`` to keep the current one.
        regression : {'c', 'ct'}, optional
            Constant and trend order to include in regression

            * 'c'  : constant only (default)
            * 'ct' : constant and trend

        method : {'mle', 'ols'}, optional
            Method used to estimate ARIMA(p, 1, 1) filter model

            * 'mle' : maximum likelihood, estimated with
              :class:`~statsmodels.tsa.arima.model.ARIMA`
            * 'ols' : two-stage least squares

            The default is 'ols' for ``leybourne(x)`` and 'mle' for
            ``leybourne.run(x)``, which warns that its default will change
            to 'ols' after statsmodels 0.18 is released.

            .. versionchanged:: 0.16.0

               With 'mle', the ARIMA model is fit by BFGS. The fit by
               L-BFGS-B used before could stop short of the maximum of the
               likelihood, at a saddle point or before it converged, and the
               statistic of such data changes. A ``ConvergenceWarning`` is not
               given if BFGS reports a loss of precision where the
               loglikelihood cannot be increased by more than about 1e-6.

            .. versionchanged:: 0.16.0

               The model is also fit from two more sets of starting values.
               The statistic changes for data, often persistent series, whose
               fit from the default start ends below the highest maximum.

            .. deprecated:: 0.16.0

               The default 'mle' of ``leybourne.run`` is deprecated and will
               change to 'ols', the default of ``leybourne(x)``. Pass
               ``method="ols"`` to use the future default now, or
               ``method="mle"`` to keep the current one.

        varest : {'var94', 'var99'}, optional
            Method used for residual variance estimation

            * 'var94' : method used in original Leybourne-McCabe paper (1994)
                        (default)
            * 'var99' : method used in follow-up paper (1999)

            .. versionchanged:: 0.16.0

               With method 'mle', 'var99' uses the invertible MA(1)
               coefficient. The likelihood has the same maximum at the MA(1)
               coefficient theta and at 1 / theta, the fit could end at
               either, and the statistic depended on which one.

        rescale : bool, optional
            Whether the ARIMA model of method 'mle' is fit to ``x`` less its
            first value, divided by the standard deviation of its first
            differences. The statistic should not depend on the units or the
            level of ``x``, but it does if the model is fit to ``x`` itself:
            the optimizer can stop at another point, the approximate diffuse
            initialization, with a variance of 1e6, has an effect if the
            values of ``x`` are large, and the first residual, which is in
            the variance of 'var99', is the first value of ``x``. If not
            given, the model is fit to ``x`` and, with ``method="mle"``, a
            ``FutureWarning`` is issued. It has no effect with method 'ols',
            which does not depend on the units or the level.

            .. versionadded:: 0.16.0

            .. deprecated:: 0.16.0

               The default will change to True after statsmodels 0.18 is
               released. Set ``rescale=True`` to switch now, or
               ``rescale=False`` to keep the current result and silence the
               warning.

        Returns
        -------
        lmstat : float
            test statistic
        pvalue : float
            based on MC-derived critical values
        arlags : int
            AR(p) order used to create the filtered series
        cvdict : dict
            critical values for the test statistic at the 1%, 5%, and 10%
            levels

        Notes
        -----
        The null, H0 is that the series is stationary.

        Basic process is to create a filtered series which removes the AR(p)
        effects from the series under test followed by an auxiliary regression
        similar to that of Kwiatkowski et al. (1992). The AR(p) coefficients
        are obtained by estimating an ARIMA(p, 1, 1) model. Two methods are
        provided for ARIMA estimation: MLE and two-stage least squares. The
        MLE is computed by BFGS from the default starting values of
        :class:`~statsmodels.tsa.arima.model.ARIMA` and from two other sets of
        starting values, and the fit with the highest likelihood is used. The
        likelihood can have more than one local maximum, and the fit can still
        end at one that is not the highest.

        Two methods are provided for residual variance estimation used in the
        calculation of the test statistic. The first method ('var94') is the
        mean of the squared residuals from the filtered regression. The second
        method ('var99') is the absolute value of the MA(1) coefficient times
        the mean of the squared residuals from the ARIMA(p, 1, 1) filtering
        model. The MLE does not enforce invertibility; when the fit ends at a
        non-invertible MA(1) coefficient theta, the invertible 1 / theta is
        used, which, with the variance scaled by theta ** 2, has the same
        likelihood and residuals.

        An empirical autolag procedure is provided. In this context, the number
        of lags is equal to the number of AR(p) terms used in the filtering
        step. The number of AR(p) terms is set equal to the first PACF
        falling within the 95% confidence interval. Maximum number of AR lags
        is limited to 1/2 series length.

        References
        ----------
        Kwiatkowski, D., Phillips, P.C.B., Schmidt, P. & Shin, Y. (1992).
        Testing the null hypothesis of stationarity against the alternative of
        a unit root. Journal of Econometrics, 54: 159-178.

        Leybourne, S.J., & McCabe, B.P.M. (1994). A consistent test for a
        unit root. Journal of Business and Economic Statistics, 12: 157-166.

        Leybourne, S.J., & McCabe, B.P.M. (1999). Modified stationarity tests
        with data-dependent model-selection rules. Journal of Business and
        Economic Statistics, 17: 264-270.

        Schwert, G W. (1987). Effects of model specification on tests for unit
        roots in macroeconomic data. Journal of Monetary Economics, 20: 73-103.
        """
        changing = [
            (name, value)
            for name, value in (("arlags", arlags), ("method", method))
            if isinstance(value, _ChangingDefault)
        ]
        default_method = isinstance(method, _ChangingDefault)
        if changing:
            current = " and ".join(f"{name}={val.current!r}" for name, val in changing)
            future = " and ".join(f"{name}={val.future!r}" for name, val in changing)
            s = "s" if len(changing) > 1 else ""
            warnings.warn(
                f"The default{s} of leybourne.run will change from {current} to "
                f"{future}, the default{s} of leybourne(x), after statsmodels "
                f"0.18 is released. Pass {future} to use the future default{s} "
                f"now, or {current} to keep the current one{s} and silence this "
                "warning.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            if isinstance(arlags, _ChangingDefault):
                arlags = arlags.current
            if isinstance(method, _ChangingDefault):
                method = method.current
        regression = string_like(
            regression, "regression", options=("c", "ct"), lower=False
        )
        method = string_like(method, "method", options=("mle", "ols"), lower=False)
        varest = string_like(
            varest, "varest", options=("var94", "var99"), lower=False
        )
        rescale = bool_like(rescale, "rescale", optional=True, strict=True)
        # if method is not given, the warning above is about method="ols"
        if rescale is None and method == "mle" and not default_method:
            warnings.warn(
                "The statistic of leybourne with method='mle' depends on the units "
                "and the level of x, since the ARIMA model is fit to x itself. The "
                "default of rescale will change to True after statsmodels 0.18 is "
                "released, and the statistic then does not depend on them. Set "
                "rescale=True to switch now, or rescale=False to keep the current "
                "result and silence this warning.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        x = array_like(x, "x", dtype=None, maxdim=2, ndim=2, shape=(None, 1))
        # determine AR order if not specified
        if arlags is None:
            arlags = self._autolag(x)
        elif not is_int_like(arlags) or arlags < 0 or arlags > int(len(x) / 2):
            raise ValueError(
                f"LM: arlags must be an integer in range [0..{int(len(x) / 2)!s}]"
            )
        else:
            arlags = int(arlags)
        # estimate the reduced ARIMA(p, 1, 1) model
        if method == "mle":
            if regression == "ct":
                reg = "t"
            else:
                reg = None

            from statsmodels.tsa.arima.model import ARIMA

            endog, scale = x, 1.0
            if rescale:
                # the scale is 1 if the differences are constant
                scale = np.std(np.diff(x, axis=0)) or 1.0
                endog = (x - x[0]) / scale
            arima = ARIMA(
                endog, order=(arlags, 1, 1), trend=reg, enforce_invertibility=False
            )
            # BFGS, with the score by complex-step differentiation. The
            # default L-BFGS-B fit, with a forward-difference score, can stop
            # at a saddle point of the likelihood or before it converges
            arfit = _fit_arima(arima)
            resids = arfit.resid * scale
            arcoeffs = []
            if arlags > 0:
                arcoeffs = arfit.arparams
            theta = arfit.maparams[0]
            # The fit does not enforce invertibility, and the likelihood has
            # the same maximum at theta and at 1 / theta (with the variance
            # scaled by theta ** 2), with the same innovations, so the fit
            # can end at either root. var99 uses the invertible one.
            if abs(theta) > 1:
                theta = 1 / theta
        else:
            arcoeffs, theta, resids = self._tsls_arima(x, arlags, model=regression)
        # variance estimator from (1999) LM paper
        var99 = abs(theta * np.sum(resids**2) / len(resids))
        # create the filtered series:
        #   z(t) = x(t) - arcoeffs[0]*x(t-1) - ... - arcoeffs[p-1]*x(t-p)
        z = np.full(len(x) - arlags, np.inf)
        for i in range(len(z)):
            z[i] = x[i + arlags, 0]
            for j in range(len(arcoeffs)):
                z[i] -= arcoeffs[j] * x[i + arlags - j - 1, 0]
        # regress the filtered series against a constant and
        # trend term (if requested)
        if regression == "c":
            resids = z - z.mean()
        else:
            resids = OLS(z, add_constant(np.arange(1, len(z) + 1))).fit().resid
        # variance estimator from (1994) LM paper
        var94 = np.sum(resids**2) / len(resids)
        # compute test statistic with specified variance estimator
        eta = np.sum(resids.cumsum() ** 2) / (len(resids) ** 2)
        if varest == "var99":
            lmstat = eta / var99
        else:
            lmstat = eta / var94
        # calculate pval
        lmpval, cvdict = self.__leybourne_crit(lmstat, regression)
        return lmstat, lmpval, arlags, cvdict

    def __call__(
        self,
        x,
        arlags=None,
        regression="c",
        method="ols",
        varest="var94",
        *,
        rescale=None,
    ):
        return self.run(
            x,
            arlags=arlags,
            regression=regression,
            method=method,
            varest=varest,
            rescale=rescale,
        )


leybourne = LeybourneMcCabeStationarity()
leybourne.__doc__ = leybourne.run.__doc__
