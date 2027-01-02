__all__ = [
    "ZeroInflatedGeneralizedPoisson",
    "ZeroInflatedNegativeBinomialP",
    "ZeroInflatedPoisson",
]


import warnings

import numpy as np

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.base.elastic_net import _match_alpha
import statsmodels.base.model as base
import statsmodels.base.wrapper as wrap
from statsmodels.discrete.discrete_model import (
    CountModel,
    CountResults,
    DiscreteModel,
    GeneralizedPoisson,
    L1CountResults,
    Logit,
    NegativeBinomialP,
    Poisson,
    Probit,
    _AlphaBoundaryResultsMixin,
    _discrete_results_docs,
    _DiscreteResultsWrapper,
    _log_alpha_start_params,
    _start_at_poisson_limit,
    _validate_l1_method,
)
from statsmodels.distributions import zigenpoisson, zinegbin, zipoisson
from statsmodels.genmod.generalized_linear_model import _one_column_as_1d
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._validation import array_like
from statsmodels.tools.data import _to_pandas
from statsmodels.tools.docstring_helpers import Appender
from statsmodels.tools.numdiff import (
    _loglike_epsilon,
    approx_fprime,
    approx_hess,
)
from statsmodels.tools.sm_exceptions import ConvergenceWarning

_doc_zi_params = """
    exog_infl : array_like or None, optional
        Explanatory variables for the binary inflation model, i.e., for
        mixing probability model. If None, then a constant is used.
    offset : array_like, optional
        Offset is added to the linear prediction with coefficient equal to 1.
    exposure : array_like, optional
        Log(exposure) is added to the linear prediction with coefficient
        equal to 1.
    inflation : {'logit', 'probit'}, optional
        The model for zero inflation, either Logit (default) or Probit.
    """

_doc_params_order = """
    Notes
    -----
    The parameter vector ``params`` (and ``start_params`` in ``fit``) is
    ordered with the inflation-model parameters first, followed by the
    main count-model parameters. For the Generalized Poisson and Negative
    Binomial variants the dispersion parameter ``alpha`` is appended last.

    The exact names and order are available from the ``exog_names``
    attribute once the model is instantiated. For example, when both
    ``exog_infl`` and ``exog`` contain a constant and one regressor,
    ``exog_names`` is ``['inflate_const', 'inflate_x1', 'const', 'x1']``
    for Poisson, and ``['inflate_const', 'inflate_x1', 'const', 'x1',
    'alpha']`` for Generalized Poisson and Negative Binomial. The
    likelihood, score and Hessian methods split ``params`` at
    ``k_inflate`` accordingly.
    """


class GenericZeroInflated(CountModel):
    __doc__ = f"""
    Generic Zero-Inflated Model

    {base._model_params_doc}
    {_doc_zi_params + base._missing_param_doc}
    {_doc_params_order}

    Attributes
    ----------
    endog : ndarray
        A reference to the endogenous response variable
    exog : ndarray
        A reference to the exogenous design.
    exog_infl : ndarray
        A reference to the zero-inflated exogenous design.
    """

    # inputs with one row for each observation, see Model._row_inputs
    _row_inputs = ("exog_infl", "offset", "exposure")

    # fit optimizes over log(alpha), the last parameter, if True, and returns
    # the zero-inflated Poisson estimate with alpha = 0 if that is better
    _fit_log_alpha = False

    def __init__(
        self,
        endog,
        exog,
        exog_infl=None,
        offset=None,
        inflation="logit",
        exposure=None,
        missing="none",
        **kwargs
    ):
        from statsmodels.base.data import _match_extra_rows

        exog_infl = _match_extra_rows(
            type(self).__name__, endog, {"exog_infl": exog_infl}, kwargs
        )["exog_infl"]
        exog_infl = _to_pandas(exog_infl)
        missing_idx = kwargs.get("missing_idx")
        nobs_all = len(endog if missing_idx is None else missing_idx)
        # An exog_infl without the dropped rows is used as it is
        handle_missing = (
            missing not in (None, "none")
            and exog_infl is not None
            and len(exog_infl) == nobs_all
        )
        if handle_missing:
            kwargs["exog_infl"] = np.asarray(exog_infl)
        super().__init__(
            endog, exog, offset=offset, exposure=exposure, missing=missing, **kwargs
        )
        if handle_missing and self.data.missing_row_idx:
            # Select from the original exog_infl to keep its column names
            keep = np.delete(np.arange(nobs_all), self.data.missing_row_idx)
            exog_infl = getattr(exog_infl, "iloc", kwargs["exog_infl"])[keep]

        if exog_infl is None:
            self._no_exog_infl = True
            self.exog_infl = np.ones((self.exog.shape[0], 1), dtype=np.float64)
        else:
            self._no_exog_infl = False
            self.exog_infl = exog_infl
        self.k_exog = self.exog.shape[1]
        self.infl = inflation
        if inflation == "logit":
            self.model_infl = Logit(np.zeros(len(self.exog_infl)), self.exog_infl)
            self._hessian_inflate = self._hessian_logit
        elif inflation == "probit":
            self.model_infl = Probit(np.zeros(len(self.exog_infl)), self.exog_infl)
            self._hessian_inflate = self._hessian_probit
        else:
            raise ValueError(f"inflation == {inflation}, which is not handled")

        # exog_infl is array_like, the model has converted it to a 2-dim array
        self.exog_infl = self.model_infl.exog
        self.k_inflate = self.exog_infl.shape[1]

        self.inflation = inflation
        self.k_extra = self.k_inflate

        if len(self.exog) != len(self.exog_infl):
            raise ValueError(
                "exog and exog_infl have different number of observations"
            )

        infl_names = [f"inflate_{i}" for i in self.model_infl.data.param_names]
        self.exog_names[:] = infl_names + list(self.exog_names)
        self.exog_infl = np.asarray(self.exog_infl, dtype=np.float64)

        # exog_infl is already in the list if Model.__init__ handled its missing rows
        if "exog_infl" not in self._init_keys:
            self._init_keys.append("exog_infl")
        self._init_keys.append("inflation")
        self._null_drop_keys = ["exog_infl"]

    def _get_exogs(self):
        """list of exogs, for internal use in post-estimation"""
        return (self.exog, self.exog_infl)

    def loglike(self, params):
        """
        Log-likelihood of Generic Zero-Inflated model.

        Parameters
        ----------
        params : array_like
            The parameters of the model.

        Returns
        -------
        loglike : float
            The log-likelihood function of the model evaluated at `params`.
            See notes.

        Notes
        -----
        .. math:: \\ln L=\\sum_{y_{i}=0}\\ln(w_{i}+(1-w_{i})*P_{main\\_model})+
            \\sum_{y_{i}>0}(\\ln(1-w_{i})+L_{main\\_model})
            where P - pdf of main model, L - loglike function of main model.
        """
        return np.sum(self.loglikeobs(params))

    def loglikeobs(self, params):
        """
        Log-likelihood for observations of Generic Zero-Inflated model.

        Parameters
        ----------
        params : array_like
            The parameters of the model.

        Returns
        -------
        loglike : ndarray
            The log likelihood for each observation of the model evaluated
            at `params`. See Notes for definition.

        Notes
        -----
        .. math:: \\ln L=\\ln(w_{i}+(1-w_{i})*P_{main\\_model})+
            \\ln(1-w_{i})+L_{main\\_model}
            where P - pdf of main model, L - loglike function of main model.

        for observations :math:`i=1,...,n`
        """
        params_infl = params[: self.k_inflate]
        params_main = params[self.k_inflate :]

        y = self.endog
        w = self.model_infl.predict(params_infl)

        w = np.clip(w, np.finfo(float).eps, 1 - np.finfo(float).eps)
        llf_main = self.model_main.loglikeobs(params_main)
        zero_idx = np.nonzero(y == 0)[0]
        nonzero_idx = np.nonzero(y)[0]

        llf = np.zeros_like(y, dtype=np.float64)
        llf[zero_idx] = np.log(
            w[zero_idx] + (1 - w[zero_idx]) * np.exp(llf_main[zero_idx])
        )
        llf[nonzero_idx] = np.log(1 - w[nonzero_idx]) + llf_main[nonzero_idx]

        return llf

    @Appender(DiscreteModel.fit.__doc__)
    def fit(
        self,
        start_params=None,
        method="bfgs",
        maxiter=35,
        full_output=1,
        disp=1,
        callback=None,
        cov_type="nonrobust",
        cov_kwds=None,
        use_t=None,
        **kwargs
    ):
        default_start = None
        if start_params is None:
            offset = getattr(self, "offset", 0) + getattr(self, "exposure", 0)
            if np.size(offset) == 1 and offset == 0:
                offset = None
            start_params = default_start = self._get_start_params()
        if callback is None:
            # work around perfect separation callback #3895

            def callback(*x):
                return x

        # newton and ncg step in alpha, the other methods in log(alpha)
        use_lnalpha = self._fit_log_alpha and method not in ["newton", "ncg"]
        skip_hessian = kwargs.get("skip_hessian", False)
        if use_lnalpha and _start_at_poisson_limit(start_params, maxiter):
            use_lnalpha = False
        if use_lnalpha:
            # the covariance is computed with respect to alpha after the fit
            start_params = _log_alpha_start_params(start_params)
            kwargs["skip_hessian"] = True

        limit = None
        if self._fit_log_alpha and maxiter != 0:
            # the zero-inflated Poisson model is the limit at alpha = 0, the
            # default start values are its estimate and alpha, maxiter=0
            # gives the results at start_params
            start_limit = None if default_start is None else default_start[:-1]
            limit = self._poisson_limit(start_limit)

        # if the limit can be the maximum, the warnings of the optimizer are
        # issued only if its estimate is kept
        with warnings.catch_warnings(record=limit is not None) as caught:
            if limit is not None:
                warnings.simplefilter("always")
            if use_lnalpha:
                self.model_main._transparams = True
            try:
                mlefit = super().fit(
                    start_params=start_params,
                    maxiter=maxiter,
                    disp=disp,
                    method=method,
                    full_output=full_output,
                    callback=callback,
                    **kwargs
                )
            finally:
                if use_lnalpha:
                    # params hold alpha outside of the optimization, also if
                    # it raised
                    self.model_main._transparams = False
            if use_lnalpha:
                self._log_alpha_to_alpha(mlefit, skip_hessian)
        if limit is not None:
            self._select_poisson_limit(mlefit, limit, skip_hessian, caught)

        zipfit = self.result_class(self, mlefit._results)
        result = self.result_class_wrapper(zipfit)

        if cov_kwds is None:
            cov_kwds = {}
        result._get_robustcov_results(
            cov_type=cov_type, use_self=True, use_t=use_t, **cov_kwds
        )
        return result

    @Appender(DiscreteModel.fit_regularized.__doc__)
    def fit_regularized(
        self,
        start_params=None,
        method="l1",
        maxiter="defined_by_method",
        full_output=1,
        disp=1,
        callback=None,
        alpha=0,
        trim_mode="auto",
        auto_trim_tol=0.01,
        size_trim_tol=1e-4,
        qc_tol=0.03,
        **kwargs
    ):

        _validate_l1_method(method)
        alpha = _match_alpha(
            alpha, self.exog_names, f"{type(self).__name__}.fit_regularized"
        )

        if np.size(alpha) == 1 and alpha != 0:
            # do not penalize the dispersion parameter if alpha is a scalar.
            # k_exog and k_extra include it
            k_dispersion = self.k_extra - self.k_inflate
            k_params = self.k_exog + self.k_inflate
            alpha = alpha * np.ones(k_params)
            alpha[k_params - k_dispersion :] = 0
        # the parameters of the inflation model are first
        alpha_p = alpha[self.k_inflate :] if np.size(alpha) > 1 else alpha
        if start_params is None:
            offset = getattr(self, "offset", 0) + getattr(self, "exposure", 0)
            if np.size(offset) == 1 and offset == 0:
                offset = None
            start_params = self.model_main.fit_regularized(
                start_params=start_params,
                method=method,
                maxiter=maxiter,
                full_output=full_output,
                disp=0,
                alpha=alpha_p,
                trim_mode=trim_mode,
                auto_trim_tol=auto_trim_tol,
                size_trim_tol=size_trim_tol,
                qc_tol=qc_tol,
                **kwargs
            ).params
            start_params = np.append(np.ones(self.k_inflate), start_params)
        cntfit = super(CountModel, self).fit_regularized(
            start_params=start_params,
            method=method,
            maxiter=maxiter,
            full_output=full_output,
            disp=disp,
            callback=callback,
            alpha=alpha,
            trim_mode=trim_mode,
            auto_trim_tol=auto_trim_tol,
            size_trim_tol=size_trim_tol,
            qc_tol=qc_tol,
            **kwargs
        )

        discretefit = self.result_class_reg(self, cntfit)
        return self.result_class_reg_wrapper(discretefit)

    def score_obs(self, params):
        """
        Generic Zero-Inflated model score (gradient) vector of the log-likelihood.

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        score : ndarray, 1-D
            The score vector of the model, i.e., the first derivative of the
            log-likelihood function, evaluated at `params`
        """
        params_infl = params[: self.k_inflate]
        params_main = params[self.k_inflate :]

        y = self.endog
        w = self.model_infl.predict(params_infl)
        w = np.clip(w, np.finfo(float).eps, 1 - np.finfo(float).eps)
        score_main = self.model_main.score_obs(params_main)
        llf_main = self.model_main.loglikeobs(params_main)
        llf = self.loglikeobs(params)
        zero_idx = np.nonzero(y == 0)[0]
        nonzero_idx = np.nonzero(y)[0]

        # Unused, commented out
        # mu = self.model_main.predict(params_main)

        # TODO: need to allow for complex to use CS numerical derivatives

        dldp = np.zeros((self.exog.shape[0], self.k_exog), dtype=np.float64)
        dldw = np.zeros_like(self.exog_infl, dtype=np.float64)

        dldp[zero_idx, :] = (
            score_main[zero_idx].T * (1 - (w[zero_idx]) / np.exp(llf[zero_idx]))
        ).T
        dldp[nonzero_idx, :] = score_main[nonzero_idx]

        if self.inflation == "logit":
            dldw[zero_idx, :] = (
                self.exog_infl[zero_idx].T
                * w[zero_idx]
                * (1 - w[zero_idx])
                * (1 - np.exp(llf_main[zero_idx]))
                / np.exp(llf[zero_idx])
            ).T
            dldw[nonzero_idx, :] = -(self.exog_infl[nonzero_idx].T * w[nonzero_idx]).T
        else:
            # probit, other values of inflation are rejected in __init__
            epsilon = _loglike_epsilon(
                params, 2, self.loglike, self.exog, self.exog_infl
            )
            return approx_fprime(params, self.loglikeobs, epsilon=epsilon)
        return np.hstack((dldw, dldp))

    def score(self, params):
        """
        Generic Zero-Inflated model score (gradient) vector of the log-likelihood.

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        score : ndarray, 1-D
            The score vector of the model, i.e., the first derivative of the
            log-likelihood function, evaluated at `params`
        """
        return self.score_obs(params).sum(0)

    def _hessian_main(self, params):
        pass

    def _hessian_logit(self, params):
        params_infl = params[:self.k_inflate]
        params_main = params[self.k_inflate:]

        y = self.endog
        w = self.model_infl.predict(params_infl)
        w = np.clip(w, np.finfo(float).eps, 1 - np.finfo(float).eps)
        score_main = self.model_main.score_obs(params_main)
        llf_main = self.model_main.loglikeobs(params_main)
        llf = self.loglikeobs(params)
        zero_idx = np.nonzero(y == 0)[0]
        nonzero_idx = np.nonzero(y)[0]

        hess_arr = np.zeros((self.k_inflate, self.k_exog + self.k_inflate))

        pmf = np.exp(llf)

        # d2l/dw2
        for i in range(self.k_inflate):
            for j in range(i, -1, -1):
                a = (
                    self.exog_infl[zero_idx, i]
                    * self.exog_infl[zero_idx, j]
                    * (
                        w[zero_idx]
                        * (1 - w[zero_idx])
                        * (
                            (1 - np.exp(llf_main[zero_idx]))
                            * (1 - 2 * w[zero_idx])
                            * np.exp(llf[zero_idx])
                            - (w[zero_idx] - w[zero_idx] ** 2)
                            * (1 - np.exp(llf_main[zero_idx])) ** 2
                        )
                        / pmf[zero_idx] ** 2
                    )
                ).sum()
                b = (
                    self.exog_infl[nonzero_idx, i]
                    * self.exog_infl[nonzero_idx, j]
                    * w[nonzero_idx]
                    * (1 - w[nonzero_idx])
                ).sum()
                hess_arr[i, j] = a - b

        # d2l/dpdw
        pmf_main = np.exp(llf_main)
        for i in range(self.k_inflate):
            for j in range(self.k_exog):
                hess_arr[i, j + self.k_inflate] = -(
                    score_main[zero_idx, j]
                    * w[zero_idx]
                    * (1 - w[zero_idx])
                    * self.exog_infl[zero_idx, i]
                    * pmf_main[zero_idx]
                    / pmf[zero_idx] ** 2
                ).sum()

        return hess_arr

    def _hessian_probit(self, params):
        pass

    def hessian(self, params):
        """
        Generic Zero-Inflated model Hessian matrix of the log-likelihood.

        Parameters
        ----------
        params : array_like
            The parameters of the model

        Returns
        -------
        hess : ndarray, (k_vars, k_vars)
            The Hessian, second derivative of the log-likelihood function,
            evaluated at `params`
        """
        hess_arr_main = self._hessian_main(params)
        hess_arr_infl = self._hessian_inflate(params)

        if hess_arr_main is None or hess_arr_infl is None:
            epsilon = _loglike_epsilon(
                params, 4, self.loglike, self.exog, self.exog_infl
            )
            return approx_hess(params, self.loglike, epsilon=epsilon)

        dim = self.k_exog + self.k_inflate

        hess_arr = np.zeros((dim, dim))

        k_infl = self.k_inflate
        hess_arr[:k_infl, :k_infl] = hess_arr_infl[:, :k_infl]
        # cross block goes into the lower triangle, which is mirrored below
        hess_arr[k_infl:, :k_infl] = hess_arr_infl[:, k_infl:].T
        hess_arr[k_infl:, k_infl:] = hess_arr_main

        tri_idx = np.triu_indices(self.k_exog + self.k_inflate, k=1)
        hess_arr[tri_idx] = hess_arr.T[tri_idx]

        return hess_arr

    def predict(self, params, exog=None, exog_infl=None, exposure=None,
                offset=None, which="mean", y_values=None):
        """
        Predict expected response or other statistic given exogenous variables.

        Parameters
        ----------
        params : array_like
            The parameters of the model.
        exog : array_like, optional
            Explanatory variables for the main count model.
            If ``exog`` is None, then the data from the model will be used.
        exog_infl : array_like, optional
            Explanatory variables for the zero-inflation model.
            ``exog_infl`` has to be provided if ``exog`` was provided unless
            ``exog_infl`` in the model is only a constant.

            .. versionchanged:: 0.16.0

               A ValueError is raised if ``exog_infl`` is required but not
               provided. The ``exog_infl`` of the model was used, which gave
               wrong predictions or raised.
        offset : array_like, optional
            Offset is added to the linear predictor of the mean function with
            coefficient equal to 1.
            Default is zero if exog is not None, and the model offset if exog
            is None.
        exposure : array_like, optional
            Log(exposure) is added to the linear predictor with coefficient
            equal to 1. If exposure is specified, then it will be logged by
            the method. The user does not need to log it first.
            Default is one if exog is not None, and it is the model exposure
            if exog is None.
        which : str, optional
            Statistic to predict. Default is 'mean'.

            - 'mean' : the conditional expectation of endog E(y | x). This
              takes inflated zeros into account.
            - 'linear' : the linear predictor of the mean function.
            - 'var' : returns the estimated variance of endog implied by the
              model.
            - 'mean-main' : mean of the main count model
            - 'prob-main' : probability of selecting the main model.
              The probability of zero inflation is ``1 - prob-main``.
            - 'mean-nonzero' : expected value conditional on having observation
              larger than zero, E(y | X, y>0)
            - 'prob-zero' : probability of observing a zero count. P(y=0 | x)
            - 'prob' : probabilities of each count from 0 to max(endog), or
              for y_values if those are provided. This is a multivariate
              return (2-dim when predicting for several observations).

        y_values : array_like, optional
            Values of the random variable endog at which pmf is evaluated.
            Only used if ``which="prob"``

        Returns
        -------
        ndarray
            The predicted values, whose interpretation depends on `which`.

        Notes
        -----
        .. versionchanged:: 0.16.0

           An ``offset`` or ``exposure`` with one column, such as a one-column
           DataFrame, is used as 1d. It gave an array with a column for each
           row of the offset or exposure, or raised.

        .. versionchanged:: 0.16.0

           "prob-zero" and "mean-nonzero" return one value for a 1d ``exog``,
           which is one observation. They returned a value for each column.
        """
        no_exog = False
        if exog is None:
            no_exog = True
            exog = self.exog
        exog = array_like(exog, "exog", dtype=np.floating)

        if exog_infl is None:
            if no_exog:
                exog_infl = self.exog_infl
            elif self._no_exog_infl:
                exog_infl = np.ones((len(exog), 1))
            else:
                raise ValueError(
                    "exog_infl is required if exog is given and the model has "
                    "an exog_infl"
                )
        else:
            exog_infl = array_like(exog_infl, "exog_infl", dtype=np.floating)
            if exog_infl.ndim == 1 and self.k_inflate == 1:
                exog_infl = exog_infl[:, None]

        if exposure is None:
            if no_exog:
                exposure = getattr(self, "exposure", 0)
            else:
                exposure = 0
        else:
            exposure = np.log(
                array_like(
                    _one_column_as_1d(exposure, "exposure"),
                    "exposure",
                    dtype=np.floating,
                    mindim=None,
                    allow_complex=False,
                )
            )

        if offset is None:
            if no_exog:
                offset = getattr(self, "offset", 0)
            else:
                offset = 0
        else:
            offset = array_like(
                _one_column_as_1d(offset, "offset"),
                "offset",
                dtype=np.floating,
                mindim=None,
                allow_complex=False,
            )

        params_infl = params[:self.k_inflate]
        params_main = params[self.k_inflate:]

        prob_main = 1 - self.model_infl.predict(params_infl, exog_infl)

        lin_pred = np.dot(exog, params_main[:self.exog.shape[1]]) + exposure + offset

        if which in ("mean-nonzero", "prob-zero"):
            prob_zero = self._predict_prob(
                params, exog, exog_infl, exposure, offset, y_values=np.zeros((1, 1))
            )[..., 0]

        if which == "mean":
            return prob_main * np.exp(lin_pred)
        elif which == "mean-main":
            return np.exp(lin_pred)
        elif which == "linear":
            return lin_pred
        elif which == "mean-nonzero":
            return prob_main * np.exp(lin_pred) / (1 - prob_zero)
        elif which == "prob-zero":
            return prob_zero
        elif which == "prob-main":
            return prob_main
        elif which == "var":
            mu = np.exp(lin_pred)
            return self._predict_var(params, mu, 1 - prob_main)
        elif which == "prob":
            return self._predict_prob(params, exog, exog_infl, exposure,
                                      offset, y_values=y_values)
        else:
            raise ValueError(f"which = {which} is not available")

    def _derivative_predict(self, params, exog=None, transform="dydx"):
        """NotImplemented"""
        raise NotImplementedError

    def _derivative_exog(self, params, exog=None, transform="dydx",
                         dummy_idx=None, count_idx=None):
        """NotImplemented"""
        raise NotImplementedError

    def _deriv_mean_dparams(self, params):
        """
        Derivative of the expected endog with respect to the parameters.

        Parameters
        ----------
        params : array_like
            parameter at which score is evaluated

        Returns
        -------
        ndarray
            The value of the derivative of the expected endog with respect
            to the parameter vector.
        """
        params_infl = params[:self.k_inflate]
        params_main = params[self.k_inflate:]

        w = self.model_infl.predict(params_infl)
        w = np.clip(w, np.finfo(float).eps, 1 - np.finfo(float).eps)
        mu = self.model_main.predict(params_main)

        score_infl = self.model_infl._deriv_mean_dparams(params_infl)
        score_main = self.model_main._deriv_mean_dparams(params_main)

        dmat_infl = - mu[:, None] * score_infl
        dmat_main = (1 - w[:, None]) * score_main

        dmat = np.column_stack((dmat_infl, dmat_main))
        return dmat

    def _deriv_score_obs_dendog(self, params):
        """
        Derivative of score_obs w.r.t. endog

        Parameters
        ----------
        params : array_like
            parameter at which score is evaluated

        Returns
        -------
        derivative : ndarray, 2-D
            The derivative of the score_obs with respect to endog.
        """
        raise NotImplementedError

        # The below currently does not work, discontinuity at zero
        # see https://github.com/statsmodels/statsmodels/pull/7951#issuecomment-996355875
        from statsmodels.tools.numdiff import _approx_fprime_scalar
        endog_original = self.endog

        def f(y):
            if y.ndim == 2 and y.shape[1] == 1:
                y = y[:, 0]
            self.endog = y
            self.model_main.endog = y
            sf = self.score_obs(params)
            self.endog = endog_original
            self.model_main.endog = endog_original
            return sf

        ds = _approx_fprime_scalar(self.endog[:, None], f, epsilon=1e-2)

        return ds


class ZeroInflatedPoisson(GenericZeroInflated):
    __doc__ = f"""
    Poisson Zero-Inflated Model

    {base._model_params_doc}
    {_doc_zi_params + base._missing_param_doc}
    {_doc_params_order}

    Attributes
    ----------
    endog : ndarray
        A reference to the endogenous response variable
    exog : ndarray
        A reference to the exogenous design.
    exog_infl : ndarray
        A reference to the zero-inflated exogenous design.
    """

    def __init__(
        self,
        endog,
        exog,
        exog_infl=None,
        offset=None,
        exposure=None,
        inflation="logit",
        missing="none",
        **kwargs
    ):
        super().__init__(
            endog,
            exog,
            offset=offset,
            inflation=inflation,
            exog_infl=exog_infl,
            exposure=exposure,
            missing=missing,
            **kwargs
        )
        self.model_main = Poisson(
            self.endog,
            self.exog,
            offset=getattr(self, "offset", None),
            exposure=self._exposure_main(),
        )
        self.distribution = zipoisson
        self.result_class = ZeroInflatedPoissonResults
        self.result_class_wrapper = ZeroInflatedPoissonResultsWrapper
        self.result_class_reg = L1ZeroInflatedPoissonResults
        self.result_class_reg_wrapper = L1ZeroInflatedPoissonResultsWrapper

    def _hessian_main(self, params):
        params_infl = params[: self.k_inflate]
        params_main = params[self.k_inflate :]

        y = self.endog
        w = self.model_infl.predict(params_infl)
        w = np.clip(w, np.finfo(float).eps, 1 - np.finfo(float).eps)
        # Unused, commented out
        # score = self.score(params)

        zero_idx = np.nonzero(y == 0)[0]
        nonzero_idx = np.nonzero(y)[0]

        mu = self.model_main.predict(params_main)

        hess_arr = np.zeros((self.k_exog, self.k_exog))

        coeff = 1 + w[zero_idx] * (np.exp(mu[zero_idx]) - 1)

        # d2l/dp2

        for i in range(self.k_exog):
            for j in range(i, -1, -1):
                hess_arr[i, j] = (
                    self.exog[zero_idx, i]
                    * self.exog[zero_idx, j]
                    * mu[zero_idx]
                    * (w[zero_idx] - 1)
                    * (
                        1 / coeff
                        - w[zero_idx] * mu[zero_idx] * np.exp(mu[zero_idx]) / coeff**2
                    )
                ).sum() - (
                    mu[nonzero_idx]
                    * self.exog[nonzero_idx, i]
                    * self.exog[nonzero_idx, j]
                ).sum()
        return hess_arr

    def _predict_prob(self, params, exog, exog_infl, exposure, offset,
                      y_values=None):
        params_infl = params[:self.k_inflate]
        params_main = params[self.k_inflate:]

        if y_values is None:
            y_values = np.atleast_2d(np.arange(0, np.max(self.endog)+1))

        if len(exog_infl.shape) < 2:
            transform = True
            w = np.atleast_2d(
                self.model_infl.predict(params_infl, exog_infl))[:, None]
        else:
            transform = False
            w = self.model_infl.predict(params_infl, exog_infl)[:, None]

        w = np.clip(w, np.finfo(float).eps, 1 - np.finfo(float).eps)
        # exposure is already logged, model_main.predict logs it again
        mu = self.model_main.predict(
            params_main, exog, exposure=np.exp(exposure), offset=offset
        )[:, None]
        result = self.distribution.pmf(y_values, mu, w)
        return result[0] if transform else result

    def _predict_var(self, params, mu, prob_infl):
        """
        Predict values for conditional variance V(endog | exog)

        Parameters
        ----------
        params : array_like
            The model parameters. This is only used to extract extra params
            like dispersion parameter.
        mu : array_like
            Array of mean predictions for main model.
        prob_infl : array_like
            Array of predicted probabilities of zero-inflation `w`.

        Returns
        -------
        ndarray
            Predicted conditional variance.
        """
        w = prob_infl
        var_ = (1 - w) * mu * (1 + w * mu)
        return var_

    def _get_start_params(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            start_params = self.model_main.fit(disp=0, method="nm").params
        start_params = np.append(np.ones(self.k_inflate) * 0.1, start_params)
        return start_params

    def get_distribution(
        self, params, exog=None, exog_infl=None, exposure=None, offset=None
    ):
        """
        Get a frozen instance of distribution based on predicted parameters

        Parameters
        ----------
        params : array_like
            The parameters of the model.
        exog : array_like, optional
            Explanatory variables for the main count model.
            If ``exog`` is None, then the data from the model will be used.
        exog_infl : array_like, optional
            Explanatory variables for the zero-inflation model.
            ``exog_infl`` has to be provided if ``exog`` was provided unless
            ``exog_infl`` in the model is only a constant.
        offset : array_like, optional
            Offset is added to the linear predictor of the mean function with
            coefficient equal to 1.
            Default is zero if exog is not None, and the model offset if exog
            is None.
        exposure : array_like, optional
            Log(exposure) is added to the linear predictor of the mean
            function with coefficient equal to 1. If exposure is specified,
            then it will be logged by the method. The user does not need to
            log it first.
            Default is one if exog is not None, and it is the model exposure
            if exog is None.

        Returns
        -------
        scipy.stats.distributions.rv_frozen
            Frozen random variable instance representing the distribution
            implied by the model and the given parameters.
        """
        mu = self.predict(
            params,
            exog=exog,
            exog_infl=exog_infl,
            exposure=exposure,
            offset=offset,
            which="mean-main",
        )
        w = self.predict(
            params,
            exog=exog,
            exog_infl=exog_infl,
            exposure=exposure,
            offset=offset,
            which="prob-main",
        )

        # distr = self.distribution(mu[:, None], 1 - w[:, None])
        distr = self.distribution(mu, 1 - w)
        return distr


class ZeroInflatedGeneralizedPoisson(GenericZeroInflated):
    __doc__ = """
    Zero-Inflated Generalized Poisson Model

    {params}
    {extra_params}
    {param_order}

    Attributes
    ----------
    endog : ndarray
        A reference to the endogenous response variable
    exog : ndarray
        A reference to the exogenous design.
    exog_infl : ndarray
        A reference to the zero-inflated exogenous design.

    Notes
    -----
    .. versionchanged:: 0.16.0

       ``fit_regularized`` does not penalize the dispersion parameter if
       ``alpha`` is a scalar, as documented and like the other count models.
       Pass an array with one weight for each parameter to penalize it.
    """.format(
        params=base._model_params_doc,
        extra_params=_doc_zi_params
        + """p : int, optional
        Dispersion power parameter for the GeneralizedPoisson model. p=1
        for ZIGP-1 and p=2 for ZIGP-2. Default is p=2.
    """
        + base._missing_param_doc,
        param_order=_doc_params_order,
    )

    def __init__(
        self,
        endog,
        exog,
        exog_infl=None,
        offset=None,
        exposure=None,
        inflation="logit",
        p=2,
        missing="none",
        **kwargs
    ):
        super().__init__(
            endog,
            exog,
            offset=offset,
            inflation=inflation,
            exog_infl=exog_infl,
            exposure=exposure,
            missing=missing,
            **kwargs
        )
        self.model_main = GeneralizedPoisson(
            self.endog,
            self.exog,
            offset=getattr(self, "offset", None),
            exposure=self._exposure_main(),
            p=p,
        )
        self.distribution = zigenpoisson
        self.k_exog += 1
        self.k_extra += 1
        self.exog_names.append("alpha")
        self.result_class = ZeroInflatedGeneralizedPoissonResults
        self.result_class_wrapper = ZeroInflatedGeneralizedPoissonResultsWrapper
        self.result_class_reg = L1ZeroInflatedGeneralizedPoissonResults
        self.result_class_reg_wrapper = L1ZeroInflatedGeneralizedPoissonResultsWrapper

    def _get_init_kwds(self):
        kwds = super()._get_init_kwds()
        kwds["p"] = self.model_main.parameterization + 1
        return kwds

    def _predict_prob(self, params, exog, exog_infl, exposure, offset,
                      y_values=None):
        params_infl = params[:self.k_inflate]
        params_main = params[self.k_inflate:]

        p = self.model_main.parameterization + 1
        if y_values is None:
            y_values = np.atleast_2d(np.arange(0, np.max(self.endog)+1))

        if len(exog_infl.shape) < 2:
            transform = True
            w = np.atleast_2d(
                self.model_infl.predict(params_infl, exog_infl))[:, None]
        else:
            transform = False
            w = self.model_infl.predict(params_infl, exog_infl)[:, None]

        w[w == 1.] = np.nextafter(1, 0)
        # exposure is already logged, model_main.predict logs it again
        mu = self.model_main.predict(
            params_main, exog, exposure=np.exp(exposure), offset=offset
        )
        mu = mu[:, None]
        result = self.distribution.pmf(y_values, mu, params_main[-1], p, w)
        return result[0] if transform else result

    def _predict_var(self, params, mu, prob_infl):
        """
        Predict values for conditional variance V(endog | exog)

        Parameters
        ----------
        params : array_like
            The model parameters. This is only used to extract extra params
            like dispersion parameter.
        mu : array_like
            Array of mean predictions for main model.
        prob_infl : array_like
            Array of predicted probabilities of zero-inflation `w`.

        Returns
        -------
        ndarray
            Predicted conditional variance.
        """
        alpha = params[-1]
        w = prob_infl
        p = self.model_main.parameterization
        var_ = (1 - w) * mu * ((1 + alpha * mu**p) ** 2 + w * mu)
        return var_

    def _get_start_params(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            start_params = (
                ZeroInflatedPoisson(self.endog, self.exog, exog_infl=self.exog_infl)
                .fit(disp=0)
                .params
            )
        start_params = np.append(start_params, 0.1)
        return start_params

    @Appender(ZeroInflatedPoisson.get_distribution.__doc__)
    def get_distribution(self, params, exog=None, exog_infl=None,
                         exposure=None, offset=None):

        p = self.model_main.parameterization + 1
        mu = self.predict(params, exog=exog, exog_infl=exog_infl,
                          exposure=exposure, offset=offset, which="mean-main")
        w = self.predict(params, exog=exog, exog_infl=exog_infl,
                         exposure=exposure, offset=offset, which="prob-main")
        # distr = self.distribution(mu[:, None], params[-1], p, 1 - w[:, None])
        distr = self.distribution(mu, params[-1], p, 1 - w)
        return distr


class ZeroInflatedNegativeBinomialP(GenericZeroInflated):
    __doc__ = """
    Zero-Inflated Generalized Negative Binomial Model

    {params}
    {extra_params}
    {param_order}

    Attributes
    ----------
    endog : ndarray
        A reference to the endogenous response variable
    exog : ndarray
        A reference to the exogenous design.
    exog_infl : ndarray
        A reference to the zero-inflated exogenous design.

    Notes
    -----
    ``fit`` optimizes over log(alpha), unless ``method`` is "newton" or
    "ncg", which step in alpha. The alpha of ``start_params`` must then not
    be negative, and the optimizer starts at alpha = 0.05 if it is 0.

    With counts of the main model that are not overdispersed, the maximum of
    the log-likelihood over alpha >= 0 is at alpha = 0, the zero-inflated
    Poisson model. ``fit`` also fits the zero-inflated Poisson model with
    Newton's method. If that fit converges and the score with respect to
    alpha is not positive at its estimate with alpha = 0, ``fit`` returns
    that estimate, with every ``method``, whenever the log-likelihood at the
    estimate of the optimizer is nan or not higher. The covariance of the
    parameters is then that of the zero-inflated Poisson model, with alpha
    fixed at 0 and nan as its standard error, and
    ``mle_retvals`` holds only ``converged``, True, and ``warnflag``, 0.
    With ``maxiter=0`` no optimization runs, and ``fit`` returns the results
    at ``start_params``. At alpha = 0, ``get_distribution`` and
    ``predict(which="prob")`` give the zero-inflated Poisson distribution.

    .. versionchanged:: 0.16.0

       ``fit`` optimized over alpha with every method, and could step to a
       negative alpha, with a log-likelihood of nan, when the counts of the
       main model are not overdispersed.

    .. versionchanged:: 0.16.0

       At alpha = 0, the default and the robust covariances keep alpha fixed.
       They counted it as free, and the default covariance was nan if the
       Hessian was not negative definite, as with underdispersed counts.

    .. versionchanged:: 0.16.0

       ``fit`` returns the zero-inflated Poisson estimate with alpha = 0
       when it is the maximum. The fit stopped at a small alpha, below the
       maximum of the log-likelihood, or at a negative alpha with a
       log-likelihood of nan. At alpha = 0, ``get_distribution`` and
       ``predict(which="prob")`` returned nan.

    .. versionchanged:: 0.16.0

       ``fit_regularized`` does not penalize the dispersion parameter if
       ``alpha`` is a scalar, as documented and like the other count models.
       Pass an array with one weight for each parameter to penalize it.
    """.format(
        params=base._model_params_doc,
        extra_params=_doc_zi_params
        + """p : int, optional
        Dispersion power parameter for the NegativeBinomialP model. p=1
        for ZINB-1 and p=2 for ZINB-2. Default is p=2.
    """
        + base._missing_param_doc,
        param_order=_doc_params_order,
    )

    _fit_log_alpha = True
    _nonnegative_alpha = True

    def __init__(
        self,
        endog,
        exog,
        exog_infl=None,
        offset=None,
        exposure=None,
        inflation="logit",
        p=2,
        missing="none",
        **kwargs
    ):
        super().__init__(
            endog,
            exog,
            offset=offset,
            inflation=inflation,
            exog_infl=exog_infl,
            exposure=exposure,
            missing=missing,
            **kwargs
        )
        self.model_main = NegativeBinomialP(
            self.endog,
            self.exog,
            offset=getattr(self, "offset", None),
            exposure=self._exposure_main(),
            p=p,
        )
        self.distribution = zinegbin
        self._nonnegative_alpha = True
        self.k_exog += 1
        self.k_extra += 1
        self.exog_names.append("alpha")
        self.result_class = ZeroInflatedNegativeBinomialResults
        self.result_class_wrapper = ZeroInflatedNegativeBinomialResultsWrapper
        self.result_class_reg = L1ZeroInflatedNegativeBinomialResults
        self.result_class_reg_wrapper = L1ZeroInflatedNegativeBinomialResultsWrapper

    def _hessian_main(self, params):
        """Observed main-parameter curvature of the NB-P mixture.

        A zero observation has posterior count-component probability tau.
        Its curvature is tau*H + tau*(1-tau)*s*s.T. Nonzero observations
        belong to the count component with probability one.
        """
        params_main = params[self.k_inflate:]
        score = self.model_main.score_obs(params_main)
        hfbb, hfba, hfaa = self.model_main.hessian_factor(params_main)
        if self.model_main._transparams:
            # during the fit over log(alpha), score is with respect to
            # log(alpha) and the factors with respect to alpha
            alpha = np.exp(params[-1])
            hfba = alpha * hfba
            hfaa = alpha**2 * hfaa + score[:, -1]
        w = self.model_infl.predict(params[:self.k_inflate])
        w = np.clip(w, np.finfo(float).eps, 1 - np.finfo(float).eps)
        tau = np.ones_like(self.endog, dtype=float)
        zero = self.endog == 0
        pmf_main = np.exp(self.model_main.loglikeobs(params_main)[zero])
        numerator = (1 - w[zero]) * pmf_main
        tau[zero] = numerator / (w[zero] + numerator)

        exog = self.exog
        dim = exog.shape[1]
        hess = np.empty((dim + 1, dim + 1))
        hess[:-1, :-1] = (exog.T * (tau * hfbb)) @ exog
        hess[-1, :-1] = hess[:-1, -1] = (tau * hfba) @ exog
        hess[-1, -1] = (tau * hfaa).sum()
        hess += (score.T * (tau * (1 - tau))) @ score
        return hess

    def _get_init_kwds(self):
        kwds = super()._get_init_kwds()
        kwds["p"] = self.model_main.parameterization
        return kwds

    def _predict_prob(self, params, exog, exog_infl, exposure, offset, y_values=None):
        params_infl = params[: self.k_inflate]
        params_main = params[self.k_inflate :]

        p = self.model_main.parameterization
        if y_values is None:
            y_values = np.arange(0, np.max(self.endog) + 1)

        if len(exog_infl.shape) < 2:
            transform = True
            w = np.atleast_2d(self.model_infl.predict(params_infl, exog_infl))[:, None]
        else:
            transform = False
            w = self.model_infl.predict(params_infl, exog_infl)[:, None]

        w = np.clip(w, np.finfo(float).eps, 1 - np.finfo(float).eps)
        # exposure is already logged, model_main.predict logs it again
        mu = self.model_main.predict(
            params_main, exog, exposure=np.exp(exposure), offset=offset
        )[:, None]
        if params[-1] == 0:
            # the zero-inflated Poisson limit
            result = zipoisson.pmf(y_values, mu, w)
        else:
            result = self.distribution.pmf(y_values, mu, params_main[-1], p, w)
        return result[0] if transform else result

    def _predict_var(self, params, mu, prob_infl):
        """
        Predict values for conditional variance V(endog | exog)

        Parameters
        ----------
        params : array_like
            The model parameters. This is only used to extract extra params
            like dispersion parameter.
        mu : array_like
            Array of mean predictions for main model.
        prob_infl : array_like
            Array of predicted probabilities of zero-inflation `w`.

        Returns
        -------
        ndarray
            Predicted conditional variance.
        """
        alpha = params[-1]
        w = prob_infl
        p = self.model_main.parameterization
        var_ = (1 - w) * mu * (1 + alpha * mu**(p - 1) + w * mu)
        return var_

    def _get_start_params(self):
        # Start from the zero-inflated Poisson fit, which accounts for the
        # inflation in the mean and in the inflation coefficients, and set
        # alpha by moments given that fit: E(y**2) = w * (mu + mu**2 +
        # alpha * mu**p), with w the probability of the main model. A fit of
        # the NB model to all of the data takes the excess zeros as
        # overdispersion and starts alpha far too large.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=ConvergenceWarning)
            res = self._poisson_model().fit(disp=0)
        # the results without the wrapper predict arrays
        mu = res._results.predict(which="mean-main")
        w = res._results.predict(which="prob-main")
        p = self.model_main.parameterization
        alpha = np.sum(self.endog**2 - w * (mu + mu**2)) / np.sum(w * mu**p)
        return np.append(res.params, max(alpha, 0.001))

    def _poisson_model(self):
        """
        The model at alpha = 0, the zero-inflated Poisson model
        """
        kwds = self._get_init_kwds()
        del kwds["p"]
        return ZeroInflatedPoisson(self.endog, self.exog, **kwds)

    @Appender(ZeroInflatedPoisson.get_distribution.__doc__)
    def get_distribution(self, params, exog=None, exog_infl=None,
                         exposure=None, offset=None):

        p = self.model_main.parameterization
        mu = self.predict(params, exog=exog, exog_infl=exog_infl,
                          exposure=exposure, offset=offset, which="mean-main")
        w = self.predict(params, exog=exog, exog_infl=exog_infl,
                         exposure=exposure, offset=offset, which="prob-main")

        if params[-1] == 0:
            # the zero-inflated Poisson limit
            return zipoisson(mu, 1 - w)
        # distr = self.distribution(mu[:, None], params[-1], p, 1 - w[:, None])
        distr = self.distribution(mu, params[-1], p, 1 - w)
        return distr


class ZeroInflatedResults(CountResults):

    def get_prediction(self, exog=None, exog_infl=None, exposure=None,
                       offset=None, which="mean", average=False,
                       agg_weights=None, y_values=None,
                       transform=True, row_labels=None):
        """
        Compute prediction results for zero-inflated model.

        Parameters
        ----------
        exog : array_like, optional
            The values for which you want to predict. If None, then the
            model's exog together with the offset and exposure stored in
            the model are used, as in ``predict``. If exog is given, then
            the stored offset and exposure are not used unless they are
            passed explicitly.

            .. versionchanged:: 0.16.0

               Without exog, the stored offset and exposure are now used.
        exog_infl : array_like, optional
            Explanatory variables for the zero-inflation model.
        exposure : array_like, optional
            Log(exposure) is added to the linear predictor of the mean
            function with coefficient equal to 1.
        offset : array_like, optional
            Offset is added to the linear predictor of the mean function
            with coefficient equal to 1.
        which : str, optional
            Which statistic is to be predicted. Default is "mean".
            The available statistics and options depend on the model.
            See the model.predict docstring.
        average : bool, optional
            If average is True, then the mean prediction is computed, that
            is, predictions are computed for individual exog and then the
            average over observation is used.
            If average is False, then the results are the predictions for
            all observations, i.e., same length as ``exog``.

            .. versionchanged:: 0.16.0

               The average of a statistic with one value for each
               observation has shape (1,). It was a scalar.
        agg_weights : ndarray, optional
            Aggregation weights, only used if average is True.
            The weights are not normalized.
        y_values : array_like, optional
            Values of the random variable endog at which pmf is evaluated.
            Only used if ``which="prob"``.
        transform : bool, optional
            If the model was fit via a formula, do you want to pass
            exog through the formula. Default is True. E.g., if you fit
            a model y ~ log(x1) + log(x2), and transform is True, then
            you can pass a data structure that contains x1 and x2 in
            their original form. Otherwise, you'd need to log the data
            first.
        row_labels : list of str, optional
            If row_labels are provided, then they will replace the
            generated labels. They are not used if average is True.

            .. versionchanged:: 0.16.0

               row_labels are the index of ``summary_frame``. They were
               ignored.

        Returns
        -------
        PredictionResultsDelta
            The prediction results instance contains prediction and
            prediction variance and can on demand calculate confidence
            intervals and summary tables for the prediction of the mean
            and of new observations.
        """
        import statsmodels.base._prediction_inference as pred

        pred_kwds = {
            "exog_infl": exog_infl,
            "exposure": exposure,
            "offset": offset,
            "y_values": y_values,
            }

        res = pred.get_prediction_delta(self, exog=exog, which=which,
                                        average=average,
                                        agg_weights=agg_weights,
                                        transform=transform,
                                        row_labels=row_labels,
                                        pred_kwds=pred_kwds)
        return res

    def get_influence(self):
        """
        Influence and outlier measures

        See notes section for influence measures that do not apply for
        zero-inflated models.

        Returns
        -------
        MLEInfluence
            The instance has methods to calculate the main influence and
            outlier measures as attributes.

        See Also
        --------
        statsmodels.stats.outliers_influence.MLEInfluence

        Notes
        -----
        ZeroInflated models have functions that are not differentiable
        with respect to sample endog if endog=0. This means that generalized
        leverage cannot be computed in the usual definition.

        Currently, both the generalized leverage, in `hat_matrix_diag`
        attribute and studentized residuals are not available. In the influence
        plot generalized leverage is replaced by a hat matrix diagonal that
        only takes combined exog into account, computed in the same way as
        for OLS. This is a measure for exog outliers but does not take
        specific features of the model into account.
        """
        # same as super in DiscreteResults, only added for docstring
        from statsmodels.stats.outliers_influence import MLEInfluence
        return MLEInfluence(self)


class ZeroInflatedPoissonResults(ZeroInflatedResults):
    __doc__ = _discrete_results_docs % {
        "one_line_description": "A results class for Zero-Inflated Poisson",
        "extra_attr": ""
    }

    @cache_readonly
    def _dispersion_factor(self):
        mu = self.predict(which="linear")
        w = 1 - self.predict() / np.exp(self.predict(which="linear"))
        return (1 + w * np.exp(mu))

    def get_margeff(self, at="overall", method="dydx", atexog=None,
                    dummy=False, count=False):
        """
        Get marginal effects of the fitted model

        Not yet implemented for Zero-Inflated Models
        """
        raise NotImplementedError("not yet implemented for zero inflation")


class L1ZeroInflatedPoissonResults(L1CountResults, ZeroInflatedPoissonResults):
    pass


class ZeroInflatedPoissonResultsWrapper(_DiscreteResultsWrapper):
    pass


wrap.populate_wrapper(ZeroInflatedPoissonResultsWrapper, ZeroInflatedPoissonResults)


class L1ZeroInflatedPoissonResultsWrapper(_DiscreteResultsWrapper):
    pass


wrap.populate_wrapper(L1ZeroInflatedPoissonResultsWrapper, L1ZeroInflatedPoissonResults)


class ZeroInflatedGeneralizedPoissonResults(ZeroInflatedResults):
    __doc__ = _discrete_results_docs % {
        "one_line_description": "A results class for Zero-Inflated Generalized Poisson",
        "extra_attr": "",
    }

    @cache_readonly
    def _dispersion_factor(self):
        p = self.model.model_main.parameterization
        alpha = self.params[self.model.k_inflate :][-1]
        mu = np.exp(self.predict(which="linear"))
        w = 1 - self.predict() / mu
        return (1 + alpha * mu**p) ** 2 + w * mu

    def get_margeff(
        self, at="overall", method="dydx", atexog=None, dummy=False, count=False
    ):
        """
        Get marginal effects of the fitted model

        Not yet implemented for Zero-Inflated Models
        """
        raise NotImplementedError("not yet implemented for zero inflation")


class L1ZeroInflatedGeneralizedPoissonResults(
    L1CountResults, ZeroInflatedGeneralizedPoissonResults
):
    pass


class ZeroInflatedGeneralizedPoissonResultsWrapper(_DiscreteResultsWrapper):
    pass


wrap.populate_wrapper(
    ZeroInflatedGeneralizedPoissonResultsWrapper, ZeroInflatedGeneralizedPoissonResults
)


class L1ZeroInflatedGeneralizedPoissonResultsWrapper(_DiscreteResultsWrapper):
    pass


wrap.populate_wrapper(
    L1ZeroInflatedGeneralizedPoissonResultsWrapper,
    L1ZeroInflatedGeneralizedPoissonResults,
)


class ZeroInflatedNegativeBinomialResults(
    _AlphaBoundaryResultsMixin, ZeroInflatedResults
):
    __doc__ = _discrete_results_docs % {
        "one_line_description": "A results class for Zero-Inflated Generalized Negative Binomial",
        "extra_attr": "",
    }

    @cache_readonly
    def _dispersion_factor(self):
        p = self.model.model_main.parameterization
        alpha = self.params[self.model.k_inflate :][-1]
        mu = np.exp(self.predict(which="linear"))
        w = 1 - self.predict() / mu
        return 1 + alpha * mu ** (p - 1) + w * mu

    def get_margeff(
        self, at="overall", method="dydx", atexog=None, dummy=False, count=False
    ):
        """
        Get marginal effects of the fitted model

        Not yet implemented for Zero-Inflated Models
        """
        raise NotImplementedError("not yet implemented for zero inflation")


class L1ZeroInflatedNegativeBinomialResults(
    L1CountResults, ZeroInflatedNegativeBinomialResults
):
    pass


class ZeroInflatedNegativeBinomialResultsWrapper(_DiscreteResultsWrapper):
    pass


wrap.populate_wrapper(
    ZeroInflatedNegativeBinomialResultsWrapper, ZeroInflatedNegativeBinomialResults
)


class L1ZeroInflatedNegativeBinomialResultsWrapper(_DiscreteResultsWrapper):
    pass


wrap.populate_wrapper(
    L1ZeroInflatedNegativeBinomialResultsWrapper, L1ZeroInflatedNegativeBinomialResults
)


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "lm": "statsmodels.regression.linear_model",
    },
)
