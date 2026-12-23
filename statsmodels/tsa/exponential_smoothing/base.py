import warnings

import numpy as np
import pandas as pd

from statsmodels.base.data import PandasData
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools.numdiff import _get_epsilon, approx_fprime, approx_hess_cs
from statsmodels.tools.sm_exceptions import PrecisionWarning
from statsmodels.tsa.base.mlemodel import _MLEModelBase, _MLEResultsBase
from statsmodels.tsa.statespace.tools import (
    _COV_NOT_PSD_MESSAGE,
    _cov_params_not_psd,
    _safe_cond,
)


class StateSpaceMLEModel(_MLEModelBase):
    """
    Base model of the exponential smoothing models

    It shares the methods of `statsmodels.tsa.statespace.mlemodel.MLEModel`
    that do not need a Kalman filter.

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
        Keyword arguments used to construct the state space representation
        of the model and stored so that the model can be recreated.
    """

    def __init__(
        self, endog, exog=None, dates=None, freq=None, missing="none", **kwargs
    ):
        super().__init__(
            endog=endog, exog=exog, dates=dates, freq=freq, missing=missing, **kwargs
        )

        # Prepared the endog array: C-ordered, shape=(nobs x k_endog)
        self.endog, self.exog = self.prepare_data(self.data)
        self.use_pandas = isinstance(self.data, PandasData)

        # Dimensions
        self.nobs = self.endog.shape[0]

    @staticmethod
    def prepare_data(data):
        raise NotImplementedError

    @property
    def k_params(self):
        """The number of parameters in the model"""
        return len(self.param_names)

    def _wrap_data(self, data, start_idx, end_idx, names=None, index=None):
        # TODO: check if this is reasonable for statespace
        # squeezing data: data may be:
        # - m x n: m dates, n simulations -> squeeze does nothing
        # - m x 1: m dates, 1 simulation -> squeeze removes last dimension
        # - 1 x n: don't squeeze, already fine
        # - 1 x 1: squeeze only second axis
        if data.ndim > 1 and data.shape[1] == 1:
            data = np.squeeze(data, axis=1)
        if self.use_pandas:
            _, _, _, index = self._get_prediction_index(start_idx, end_idx, index)
            if data.ndim < 2:
                data = pd.Series(data, index=index, name=names)
            else:
                data = pd.DataFrame(data, index=index, columns=names)
        return data

    def _score_finite_difference(self, params, approx_centered=False,
                                 **kwargs):
        kwargs["transformed"] = True
        return approx_fprime(params, self.loglike, kwargs=kwargs,
                             centered=approx_centered)

    def _hessian_finite_difference(self, params, approx_centered=False,
                                   **kwargs):
        params = np.array(params, ndmin=1)

        warnings.warn("Calculation of the Hessian using finite differences"
                      " is usually subject to substantial approximation"
                      " errors.",
                      PrecisionWarning,
                      stacklevel=3,
                      )

        if not approx_centered:
            epsilon = _get_epsilon(params, 3, None, len(params))
        else:
            epsilon = _get_epsilon(params, 4, None, len(params)) / 2
        hessian = approx_fprime(params, self._score_finite_difference,
                                epsilon=epsilon, kwargs=kwargs,
                                centered=approx_centered)

        # MLEModel divides by nobs - loglikelihood_burn of its Kalman filter
        return hessian / (self.nobs_effective)

    def _hessian_complex_step(self, params, **kwargs):
        """Hessian matrix computed by second-order complex-step differentiation on the `loglike` function"""
        # the default epsilon can be too small
        epsilon = _get_epsilon(params, 3., None, len(params))
        kwargs["transformed"] = True
        kwargs["complex_step"] = True
        hessian = approx_hess_cs(
            params, self.loglike, epsilon=epsilon, kwargs=kwargs)

        # MLEModel divides by nobs - loglikelihood_burn of its Kalman filter
        return hessian / (self.nobs_effective)


class StateSpaceMLEResults(_MLEResultsBase):
    r"""
    Class to hold results from fitting a state space model

    Parameters
    ----------
    model : Model instance
        The fitted model instance
    params : ndarray
        Fitted parameters
    scale : float, optional
        An optional scale parameter for the model. Default is 1.0.

    Attributes
    ----------
    model : Model instance
        A reference to the model that was fit.
    nobs : int
        The number of observations used to fit the model.
    params : ndarray
        The parameters of the model.
    """

    def __init__(self, model, params, scale=1.0):
        self.endog = model.data.orig_endog
        super().__init__(model, params, scale=scale)

        # Dimensions
        self.nobs = self.model.nobs
        self.k_params = self.model.k_params

        self._rank = None

    @cache_readonly
    def nobs_effective(self):
        """The number of observations used to fit the model, after adjustments"""
        raise NotImplementedError

    @cache_readonly
    def df_resid(self):
        """The residual degrees of freedom"""
        return self.nobs_effective - self.df_model

    @cache_readonly
    def fittedvalues(self):
        """The predicted values of the model"""
        # TODO
        raise NotImplementedError

    @cache_readonly
    def llf(self):
        """The value of the log-likelihood function evaluated at `params`"""
        raise NotImplementedError

    @cache_readonly
    def resid(self):
        """The model residuals"""
        raise NotImplementedError

    def _get_prediction_start_index(self, anchor):
        """Returns a valid numeric start index for predictions/simulations"""
        if anchor is None or anchor == "start":
            iloc = 0
        elif anchor == "end":
            iloc = self.nobs
        else:
            iloc, _, _ = self.model._get_index_loc(anchor)
            if isinstance(iloc, slice):
                iloc = iloc.start
            iloc += 1  # anchor is one before start of prediction/simulation

        if iloc > self.nobs:
            raise ValueError("Cannot anchor simulation outside of the sample.")
        return iloc

    def test_serial_correlation(self, method, lags=None):
        """
        Ljung-Box test for no serial correlation of standardized residuals

        Null hypothesis is no serial correlation.

        Parameters
        ----------
        method : {'ljungbox', 'boxpierce', None}
            The statistical test for serial correlation. If None, an attempt is
            made to select an appropriate test.
        lags : int or array_like of int, optional
            If lags is an integer then this is taken to be the largest lag
            that is included, the test result is reported for all smaller lag
            length.
            If lags is a list or array, then all lags are included up to the
            largest lag in the list, however only the tests for the lags in the
            list are reported.
            If lags is None, then the default maxlag is min(10, nobs//5) for
            non-seasonal time series and min (2*m, nobs//5) for seasonal time
            series.

            .. versionchanged:: 0.16.0

               The default for non-seasonal models is min(10, nobs//5). It
               was min(2, nobs//5), as if they had a season of length 1.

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
        # The base class takes df_adjust as the second positional argument
        return super().test_serial_correlation(method, lags=lags)

    def summary(
        self,
        alpha=0.05,
        start=None,
        title=None,
        model_name=None,
        display_params=True,
    ):
        """
        Summarize the Model

        Parameters
        ----------
        alpha : float, optional
            Significance level for the confidence intervals. Default is 0.05.
        start : int, optional
            Integer of the start observation. Default is 0.
        title : str, optional
            The title used for the summary table.
        model_name : str or list of str, optional
            The name of the model used. Default is to use model class name.
            The names after the first in a list are shown on separate lines,
            prefixed by "+".
        display_params : bool, optional
            Whether or not to display the parameters table. Default is True.

        Returns
        -------
        summary : Summary instance
            This holds the summary table and text, which can be printed or
            converted to various output formats.

        See Also
        --------
        statsmodels.iolib.summary.Summary
        """
        from statsmodels.iolib.summary import Summary

        # Model specification results
        model = self.model
        if title is None:
            title = "Statespace Model Results"

        if start is None:
            start = 0
        if self.model._index_dates:
            ix = self.model._index
            d = ix[start]
            sample = [f"{d.month:02d}-{d.day:02d}-{d.year:02d}"]
            d = ix[-1]
            sample += ["- " + f"{d.month:02d}-{d.day:02d}-{d.year:02d}"]
        else:
            sample = [str(start), " - " + str(self.nobs)]

        # Standardize the model name as a list of str
        if model_name is None:
            model_name = model.__class__.__name__

        # Diagnostic tests results
        try:
            het = self.test_heteroskedasticity(method="breakvar")
        except Exception:  # FIXME: catch something specific
            het = np.array([[np.nan] * 2])
        try:
            lb = self.test_serial_correlation(method="ljungbox")
        except Exception:  # FIXME: catch something specific
            lb = np.array([[np.nan] * 2]).reshape(1, 2, 1)
        try:
            jb = self.test_normality(method="jarquebera")
        except Exception:  # FIXME: catch something specific
            jb = np.array([[np.nan] * 4])

        # Create the tables
        if not isinstance(model_name, list):
            model_name = [model_name]

        top_left = [("Dep. Variable:", None), ("Model:", [model_name[0]])]
        top_left.extend(
            ("", ["+ " + model_name[i]]) for i in range(1, len(model_name))
        )
        top_left += [
            ("Date:", None),
            ("Time:", None),
            ("Sample:", [sample[0]]),
            ("", [sample[1]]),
        ]

        top_right = [
            ("No. Observations:", [self.nobs]),
            ("Log Likelihood", [f"{self.llf:#5.3f}"]),
        ]
        if hasattr(self, "rsquared"):
            top_right.append(("R-squared:", [f"{self.rsquared:#8.3f}"]))
        top_right += [
            ("AIC", [f"{self.aic:#5.3f}"]),
            ("BIC", [f"{self.bic:#5.3f}"]),
            ("HQIC", [f"{self.hqic:#5.3f}"]),
        ]

        if hasattr(self, "filter_results"):
            if (
                    self.filter_results is not None
                    and self.filter_results.filter_concentrated
            ):
                top_right.append(("Scale", [f"{self.scale:#5.3f}"]))
        else:
            top_right.append(("Scale", [f"{self.scale:#5.3f}"]))

        if hasattr(self, "cov_type"):
            top_left.append(("Covariance Type:", [self.cov_type]))

        def format_str(array):
            return [", ".join([f"{i:.2f}" for i in array])]

        diagn_left = [
            ("Ljung-Box (Q):", format_str(lb[:, 0, -1])),
            ("Prob(Q):", format_str(lb[:, 1, -1])),
            ("Heteroskedasticity (H):", format_str(het[:, 0])),
            ("Prob(H) (two-sided):", format_str(het[:, 1])),
        ]

        diagn_right = [
            ("Jarque-Bera (JB):", format_str(jb[:, 0])),
            ("Prob(JB):", format_str(jb[:, 1])),
            ("Skew:", format_str(jb[:, 2])),
            ("Kurtosis:", format_str(jb[:, 3])),
        ]

        summary = Summary()
        summary.add_table_2cols(
            self, gleft=top_left, gright=top_right, title=title
        )
        if len(self.params) > 0 and display_params:
            summary.add_table_params(
                self, alpha=alpha, xname=self.param_names, use_t=False
            )
        summary.add_table_2cols(
            self, gleft=diagn_left, gright=diagn_right, title=""
        )

        # Add warnings/notes, added to text format only
        etext = []
        if hasattr(self, "cov_type") and "description" in self.cov_kwds:
            etext.append(self.cov_kwds["description"])
        if self._rank < (len(self.params) - len(self.fixed_params)):
            cov_params = self.cov_params()
            if len(self.fixed_params) > 0:
                mask = np.ix_(self._free_params_index, self._free_params_index)
                cov_params = cov_params[mask]
            etext.append(
                "Covariance matrix is singular or near-singular,"
                f" with condition number {_safe_cond(cov_params):6.3g}. Standard errors may be"
                " unstable."
            )
        if _cov_params_not_psd(self):
            etext.append(_COV_NOT_PSD_MESSAGE)

        if etext:
            etext = [
                f"[{i + 1}] {text}" for i, text in enumerate(etext)
            ]
            etext.insert(0, "Warnings:")
            summary.add_extra_txt(etext)

        return summary
