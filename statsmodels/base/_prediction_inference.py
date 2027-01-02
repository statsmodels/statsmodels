"""
Created on Fri Dec 19 11:29:18 2014

Author: Josef Perktold
License: BSD-3

"""

import numpy as np
import pandas as pd
from scipy import stats

from statsmodels.base.model import (
    _conf_int_alpha,
    _exog_is_one_column,
    _exog_row_labels,
)
from statsmodels.tools._validation import (
    array_like,
    float_like,
    match_by_labels,
    string_like,
)
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


# this is similar to ContrastResults after t_test, partially copied, adjusted
class PredictionResultsBase:
    """Base class for get_prediction results"""

    def __init__(
        self,
        predicted,
        var_pred,
        func=None,
        deriv=None,
        df=None,
        dist=None,
        row_labels=None,
        **kwds,
    ):
        self.predicted = predicted
        self.var_pred = var_pred
        self.func = func
        self.deriv = deriv
        self.df = df
        self.row_labels = row_labels
        self.__dict__.update(kwds)

        if dist is None or dist == "norm":
            self.dist = stats.norm
            self.dist_args = ()
        elif dist == "t":
            self.dist = stats.t
            self.dist_args = (self.df,)
        else:
            self.dist = dist
            self.dist_args = ()

    @property
    def se(self):
        return np.sqrt(self.var_pred)

    @property
    def tvalues(self):
        return self.predicted / self.se

    def t_test(self, value=0, alternative="two-sided"):
        """z- or t-test for hypothesis that mean is equal to value

        Parameters
        ----------
        value : array_like, optional
            Value under the null hypothesis.
        alternative : {"two-sided", "larger", "smaller"}, optional
            The alternative hypothesis. The default is "two-sided".

        Returns
        -------
        stat : ndarray
            The test statistic.
        pvalue : ndarray
            The p-value of the hypothesis test, the distribution is given by
            the attribute of the instance, specified in `__init__`. Default
            if not specified is the normal distribution.
        """
        alternative = string_like(
            alternative,
            "alternative",
            options=("two-sided", "larger", "smaller"),
            lower=False,
            deprecated={
                "2-sided": "two-sided",
                "2s": "two-sided",
                "l": "larger",
                "s": "smaller",
            },
            removed_after="0.17",
        )
        # assumes symmetric distribution
        stat = (self.predicted - value) / self.se

        if alternative == "two-sided":
            pvalue = self.dist.sf(np.abs(stat), *self.dist_args) * 2
        elif alternative == "larger":
            pvalue = self.dist.sf(stat, *self.dist_args)
        elif alternative == "smaller":
            pvalue = self.dist.cdf(stat, *self.dist_args)
        return stat, pvalue

    def _conf_int_generic(self, center, se, alpha, dist_args=None):
        """internal function to avoid code duplication"""
        if dist_args is None:
            dist_args = ()
        alpha = _conf_int_alpha(alpha, se)

        q = self.dist.ppf(1 - alpha / 2.0, *dist_args)
        lower = center - q * se
        upper = center + q * se
        return np.stack((np.atleast_1d(lower), np.atleast_1d(upper)), axis=-1)

    def conf_int(self, *, alpha=0.05, **kwds):
        """Confidence interval for the predicted value

        For the results of ``get_prediction``, the t distribution is used if
        ``use_t`` is True, with ``df_resid_inference`` degrees of freedom if
        the results have it (``n_groups - 1`` with ``cov_type="cluster"``,
        for example) and ``df_resid`` otherwise. The normal distribution is
        used if ``use_t`` is False and for results based on the delta method
        (for example with ``average=True``).

        .. versionchanged:: 0.16.0

           The t distribution uses ``df_resid_inference`` instead of
           ``df_resid`` if the results have it.

        Parameters
        ----------
        alpha : float, optional
            The significance level for the confidence interval.
            ie., The default `alpha` = .05 returns a 95% confidence interval.

            .. deprecated:: 0.16.0

               0, 1 and an array with one level for each prediction are
               deprecated and will raise in 0.18.
        kwds : extra keyword arguments
            Ignored in base class, only for compatibility, consistent signature
            with subclasses.

        Returns
        -------
        ci : ndarray
            Array of shape (n, 2) with the lower and the upper limit of the
            confidence interval of each of the n predictions in the columns.
            If the predictions have shape (n, m), for example the
            probabilities of m values, then the shape is (n, m, 2).

            .. versionchanged:: 0.16.0

               The shape was (n, 2 * m) for predictions of shape (n, m).
        """

        ci = self._conf_int_generic(
            self.predicted, self.se, alpha, dist_args=self.dist_args
        )
        return ci

    def summary_frame(self, alpha=0.05):
        """Summary frame

        Parameters
        ----------
        alpha : float, optional
            The significance level for the confidence interval.
            ie., The default `alpha` = .05 returns a 95% confidence interval.

            .. deprecated:: 0.16.0

               0, 1 and an array with one level for each prediction are
               deprecated and will raise in 0.18.

        Returns
        -------
        DataFrame
            A DataFrame with columns 'predicted', 'se', 'ci_lower', 'ci_upper'.
            If the predictions have shape (n, m), for example the
            probabilities of m values, then it has n * m rows and a MultiIndex
            with the row and the value, or its position if it is not known.
            The averages over the rows of the probabilities of given values
            (``average=True`` and ``y_values``) have the values as index, and
            so do the probabilities of several values for a single row.

            .. versionchanged:: 0.16.0

               Predictions of shape (n, m) are supported. They raised.

            .. versionchanged:: 0.16.0

               The index of average probabilities and of the probabilities for
               a single row is `y_values`. It was the position of the value,
               and a single row of a DataFrame raised.
        """
        ci = self.conf_int(alpha=alpha)
        to_include = {}
        to_include["predicted"] = np.ravel(self.predicted)
        to_include["se"] = np.ravel(self.se)
        to_include["ci_lower"] = np.ravel(ci[..., 0])
        to_include["ci_upper"] = np.ravel(ci[..., 1])

        self.table = to_include
        index = self.row_labels
        if np.ndim(self.predicted) == 2:
            nobs, k_values = self.predicted.shape
            values = getattr(self, "column_labels", None)
            index = pd.MultiIndex.from_product(
                (
                    range(nobs) if index is None else index,
                    range(k_values) if values is None else values,
                )
            )
        res = pd.DataFrame(to_include, index=index, columns=to_include.keys())
        return res


def _order_limits(ci, deriv):
    """Interchange the transformed limits where the transformation decreases"""
    decreasing = np.asarray(deriv) < 0
    return np.where(decreasing[:, None], ci[:, ::-1], ci)


def _check_limit_interval(ci, alpha):
    """
    Raise if the limits for alpha 0 are not the limits of the predicted value

    The limits of the linear predictor are infinite. They are not mapped to an
    interval by links that are not defined on the real line, for example the
    inverse power or the square root link.
    """
    if np.ndim(alpha) == 0 and alpha == 0 and not np.all(ci[:, 0] < ci[:, 1]):
        raise ValueError("alpha must be in the range (0, 1), got 0.0")


class PredictionResultsMonotonic(PredictionResultsBase):
    """
    Prediction results of a monotonic transformation of a linear predictor

    The confidence intervals can be computed by transforming the endpoints
    of the confidence interval of the linear predictor, or by the delta
    method.

    Parameters
    ----------
    predicted : ndarray
        The predicted values.
    var_pred : ndarray
        The variance of the predicted values, based on the delta method.
    linpred : ndarray, optional
        The linear predictor.
    linpred_se : ndarray, optional
        The standard error of the linear predictor.
    func : callable, optional
        The monotonic function that maps the linear predictor to the
        predicted values, for example the inverse of a link function.
    deriv : callable, optional
        The derivative of `func`.
    df : int, optional
        The degrees of freedom of the t distribution.
    dist : {"norm", "t"}, optional
        The distribution of the test statistics and confidence intervals. The
        default is the normal distribution.
    row_labels : list of str, optional
        Labels of the predictions.
    """

    def __init__(
        self,
        predicted,
        var_pred,
        linpred=None,
        linpred_se=None,
        func=None,
        deriv=None,
        df=None,
        dist=None,
        row_labels=None,
    ):
        # TODO: is var_resid used? drop from arguments?
        self.predicted = predicted
        self.var_pred = var_pred
        self.linpred = linpred
        self.linpred_se = linpred_se
        self.func = func
        self.deriv = deriv
        self.df = df
        self.row_labels = row_labels

        if dist is None or dist == "norm":
            self.dist = stats.norm
            self.dist_args = ()
        elif dist == "t":
            self.dist = stats.t
            self.dist_args = (self.df,)
        else:
            self.dist = dist
            self.dist_args = ()

    def _conf_int_generic(self, center, se, alpha, dist_args=None):
        """internal function to avoid code duplication"""
        if dist_args is None:
            dist_args = ()
        alpha = _conf_int_alpha(alpha, se)

        q = self.dist.ppf(1 - alpha / 2.0, *dist_args)
        lower = center - q * se
        upper = center + q * se
        ci = np.column_stack((lower, upper))
        # if we want to stack at a new last axis, for lower.ndim > 1
        # np.concatenate((lower[..., None], upper[..., None]), axis=-1)
        return ci

    def conf_int(self, method="endpoint", alpha=0.05, **kwds):
        """Confidence interval for the predicted value

        This is currently only available for t and z tests.

        For the results of ``get_prediction``, the t distribution is used if
        ``use_t`` is True, with ``df_resid_inference`` degrees of freedom if
        the results have it (``n_groups - 1`` with ``cov_type="cluster"``,
        for example) and ``df_resid`` otherwise. The normal distribution is
        used if ``use_t`` is False.

        .. versionchanged:: 0.16.0

           The t distribution uses ``df_resid_inference`` instead of
           ``df_resid`` if the results have it.

        .. versionchanged:: 0.16.0

           The limits are in increasing order if the prediction decreases with
           the linear predictor, as with the inverse power link. Before, the
           lower and the upper limit were interchanged.

        Parameters
        ----------
        method : {"endpoint", "delta"}, optional
            Method for confidence interval.
            If method is "endpoint", then the confidence interval of the
            linear predictor is transformed by the prediction function.
            If method is "delta", then the delta-method is used. The confidence
            interval in this case might reach outside the range of the
            prediction, for example probabilities larger than one or smaller
            than zero.
        alpha : float, optional
            The significance level for the confidence interval.
            ie., The default `alpha` = .05 returns a 95% confidence interval.

            .. deprecated:: 0.16.0

               0, 1 and an array with one level for each prediction are
               deprecated and will raise in 0.18.
        kwds : extra keyword arguments
            Currently ignored, only for compatibility, consistent signature.

        Returns
        -------
        ci : ndarray
            Array of shape (n, 2) with the lower and the upper limit of the
            confidence interval of each of the n predictions in the columns.
        """
        method = string_like(
            method, "method", options=("endpoint", "delta"), lower=False
        )
        tmp = np.linspace(0.1, 1, 6)
        # TODO: drop check?
        is_linear = (self.func(tmp) == tmp).all()
        if method == "endpoint" and not is_linear:
            ci_linear = self._conf_int_generic(
                self.linpred, self.linpred_se, alpha, dist_args=self.dist_args
            )
            ci = self.func(ci_linear)
            if self.deriv is not None:
                ci = _order_limits(ci, self.deriv(self.linpred))
            _check_limit_interval(ci, alpha)
        elif method == "delta" or is_linear:
            ci = self._conf_int_generic(
                self.predicted, self.se, alpha, dist_args=self.dist_args
            )

        return ci


class PredictionResultsDelta(PredictionResultsBase):
    """Prediction results based on delta method"""

    def __init__(self, results_delta, **kwds):

        predicted = np.atleast_1d(results_delta.predicted())
        # predicted drops axes of length 1 that var can keep
        var_pred = np.reshape(results_delta.var(), predicted.shape)

        super().__init__(predicted, var_pred, **kwds)


class PredictionResultsMean(PredictionResultsBase):
    """Prediction results for GLM

    This results class is used for backwards compatibility for
    `get_prediction` with GLM. The new PredictionResults classes dropped the
    `_mean` post fix in the attribute names.
    """

    def __init__(
        self,
        predicted_mean,
        var_pred_mean,
        var_resid=None,
        df=None,
        dist=None,
        row_labels=None,
        linpred=None,
        link=None,
    ):
        # TODO: is var_resid used? drop from arguments?
        self.predicted = predicted_mean
        self.var_pred = var_pred_mean
        self.df = df
        self.var_resid = var_resid
        self.row_labels = row_labels
        self.linpred = linpred
        self.link = link

        if dist is None or dist == "norm":
            self.dist = stats.norm
            self.dist_args = ()
        elif dist == "t":
            self.dist = stats.t
            self.dist_args = (self.df,)
        else:
            self.dist = dist
            self.dist_args = ()

    @property
    def predicted_mean(self):
        # alias for backwards compatibility
        return self.predicted

    @property
    def var_pred_mean(self):
        # alias for backwards compatibility
        return self.var_pred

    @property
    def se_mean(self):
        # alias for backwards compatibility
        return self.se

    def conf_int(self, method="endpoint", alpha=0.05, **kwds):
        """Confidence interval for the predicted value

        This is currently only available for t and z tests.

        For the results of ``get_prediction``, the t distribution is used if
        ``use_t`` is True, with ``df_resid_inference`` degrees of freedom if
        the results have it (``n_groups - 1`` with ``cov_type="cluster"``,
        for example) and ``df_resid`` otherwise. The normal distribution is
        used if ``use_t`` is False.

        .. versionchanged:: 0.16.0

           The t distribution uses ``df_resid_inference`` instead of
           ``df_resid`` if the results have it.

        .. versionchanged:: 0.16.0

           The limits are in increasing order if the prediction decreases with
           the linear predictor, as with the inverse power link. Before, the
           lower and the upper limit were interchanged.

        Parameters
        ----------
        method : {"endpoint", "delta"}, optional
            Method for confidence interval.
            If method is "endpoint", then the confidence interval of the
            linear predictor is transformed by the prediction function.
            If method is "delta", then the delta-method is used. The confidence
            interval in this case might reach outside the range of the
            prediction, for example probabilities larger than one or smaller
            than zero. "delta" is always used if a prediction depends on more
            than one linear predictor, as the probabilities of ``NominalGEE``.
        alpha : float, optional
            The significance level for the confidence interval.
            ie., The default `alpha` = .05 returns a 95% confidence interval.

            .. deprecated:: 0.16.0

               An array with one level for each prediction is deprecated and
               will raise a TypeError in 0.18.
        kwds : extra keyword arguments
            Currently ignored, only for compatibility, consistent signature.

        Returns
        -------
        ci : ndarray
            Array of shape (n, 2) with the lower and the upper limit of the
            confidence interval of each of the n predictions in the columns.
        """
        method = string_like(
            method, "method", options=("endpoint", "delta"), lower=False
        )
        if np.ndim(alpha) == 0:
            alpha = float_like(alpha, "alpha")
            if not 0 < alpha < 1:
                raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")
        else:
            alpha = _conf_int_alpha(alpha, self.se)

        if self.link is None:
            # there is no endpoint transformation
            method, is_linear = "delta", False
        else:
            tmp = np.linspace(0.1, 1, 6)
            is_linear = (self.link.inverse(tmp) == tmp).all()
        if method == "endpoint" and not is_linear:
            ci_linear = self.linpred.conf_int(alpha=alpha, obs=False)
            ci = _order_limits(
                self.link.inverse(ci_linear),
                self.link.inverse_deriv(self.linpred.predicted),
            )
        elif method == "delta" or is_linear:
            se = self.se_mean
            q = self.dist.ppf(1 - alpha / 2.0, *self.dist_args)
            lower = self.predicted_mean - q * se
            upper = self.predicted_mean + q * se
            ci = np.column_stack((lower, upper))
            # if we want to stack at a new last axis, for lower.ndim > 1
            # np.concatenate((lower[..., None], upper[..., None]), axis=-1)

        return ci

    def summary_frame(self, alpha=0.05):
        """Summary frame

        Parameters
        ----------
        alpha : float, optional
            The significance level for the confidence interval.
            ie., The default `alpha` = .05 returns a 95% confidence interval.

            .. deprecated:: 0.16.0

               An array with one level for each prediction is deprecated and
               will raise a TypeError in 0.18.

        Returns
        -------
        DataFrame
            A DataFrame with columns 'mean', 'mean_se', 'mean_ci_lower',
            'mean_ci_upper'.
        """
        # TODO: finish and cleanup
        ci_mean = self.conf_int(alpha=alpha)
        to_include = {}
        to_include["mean"] = self.predicted_mean
        to_include["mean_se"] = self.se_mean
        to_include["mean_ci_lower"] = ci_mean[:, 0]
        to_include["mean_ci_upper"] = ci_mean[:, 1]

        self.table = to_include
        # pandas dict does not handle 2d_array
        # data = np.column_stack(list(to_include.values()))
        # names = ....
        res = pd.DataFrame(to_include, index=self.row_labels, columns=to_include.keys())
        return res


def _get_exog_predict(self, exog=None, transform=True, row_labels=None):
    """Prepare or transform exog for prediction

    Parameters
    ----------
    exog : array_like, optional
        The values for which you want to predict.
    transform : bool, optional
        If the model was fit via a formula, do you want to pass
        exog through the formula. Default is True. E.g., if you fit
        a model y ~ log(x1) + log(x2), and transform is True, then
        you can pass a data structure that contains x1 and x2 in
        their original form. Otherwise, you'd need to log the data
        first.
    row_labels : list of str, optional
        If row_labels are provided, then they will replace the generated
        labels.

    Returns
    -------
    exog : ndarray
        Prediction exog
    row_labels : list of str or None
        Labels or pandas index for rows of prediction
    """

    # prepare exog and row_labels, based on base Results.predict
    if not (transform and hasattr(self.model, "formula")):
        # the formula matches the columns by name
        from statsmodels.base.model import _match_predict_exog

        exog = _match_predict_exog(
            self.model, exog, f"{type(self).__name__}.get_prediction"
        )
    if transform and hasattr(self.model, "formula") and exog is not None:
        from statsmodels.formula._manager import FormulaManager

        mgr = FormulaManager()
        if isinstance(exog, pd.Series):
            exog = pd.DataFrame(exog)
        exog = mgr.get_matrices(self.model.data.model_spec, exog)

    if exog is not None:
        if row_labels is None:
            row_labels = _exog_row_labels(
                exog, one_row=not _exog_is_one_column(self.model)
            )

        exog = array_like(exog, "exog", dtype=np.floating)
        if exog.ndim == 1 and _exog_is_one_column(self.model):
            exog = exog[:, None]
        exog = np.atleast_2d(exog)  # needed in count model shape[1]
    else:
        exog = self.model.exog

        if row_labels is None:
            row_labels = getattr(self.model.data, "row_labels", None)
    return exog, row_labels


def _match_pred_kwds(self, pred_kwds, exog):
    # offset and exposure are matched to the rows of exog as given, or of the
    # model without exog, except for models created from a formula
    if not pred_kwds or hasattr(self.model, "formula"):
        return pred_kwds
    from statsmodels.base.model import _match_predict_rows, _predict_row_labels

    return _match_predict_rows(
        pred_kwds,
        _predict_row_labels(self.model, exog),
        f"{type(self).__name__}.get_prediction",
    )


def get_prediction_glm(
    self,
    exog=None,
    transform=True,
    row_labels=None,
    linpred=None,
    link=None,
    pred_kwds=None,
):
    """
    Compute prediction results for GLM compatible models.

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
    transform : bool, optional
        If the model was fit via a formula, do you want to pass
        exog through the formula. Default is True. E.g., if you fit
        a model y ~ log(x1) + log(x2), and transform is True, then
        you can pass a data structure that contains x1 and x2 in
        their original form. Otherwise, you'd need to log the data
        first.
    row_labels : list of str, optional
        If row_labels are provided, then they will replace the generated
        labels.
    linpred : linear prediction instance, optional
        Instance of linear prediction results used for confidence intervals
        based on endpoint transformation.
    link : instance of link function, optional
        If no link function is provided, then the `model.family.link` is used.
    pred_kwds : dict, optional
        Some models can take additional keyword arguments, such as offset or
        additional exog in multi-part models. See the predict method of the
        model for the details.

    Returns
    -------
    prediction_results : PredictionResultsMean
        The prediction results instance contains prediction and prediction
        variance and can on demand calculate confidence intervals and summary
        tables for the prediction of the mean and of new observations.
    """

    # prepare exog and row_labels, based on base Results.predict
    # without exog, predict must use the model's offset and exposure
    use_model_exog = exog is None
    exog_given = exog
    exog, row_labels = _get_exog_predict(
        self,
        exog=exog,
        transform=transform,
        row_labels=row_labels,
    )

    if pred_kwds is None:
        pred_kwds = {}
    pred_kwds = _match_pred_kwds(self, pred_kwds, exog_given)

    predicted_mean = self.model.predict(
        self.params, None if use_model_exog else exog, **pred_kwds
    )

    covb = self.cov_params()

    if getattr(self.model, "_use_endpoint", True):
        link_deriv = self.model.family.link.inverse_deriv(linpred.predicted_mean)
        var_pred_mean = link_deriv**2 * (exog * np.dot(covb, exog.T).T).sum(1)
    else:
        # the mean of a row depends on the linear predictors of several rows, and
        # there is no endpoint transformation
        lin_pred = self.model.predict(
            self.params,
            None if use_model_exog else exog,
            **{**pred_kwds, "which": "linear"},
        )
        deriv = self.model.mean_deriv(exog, lin_pred)
        var_pred_mean = (deriv * np.dot(covb, deriv.T).T).sum(1)
        link = None
    var_resid = self.scale  # self.mse_resid / weights

    # TODO: check that we have correct scale, Refactor scale #???
    # special case for now:
    if self.cov_type == "fixed scale":
        var_resid = self.cov_kwds["scale"]

    dist = ["norm", "t"][self.use_t]
    # same df as conf_int, e.g. n_groups - 1 with cluster robust cov_type
    df = getattr(self, "df_resid_inference", self.df_resid)
    if linpred is None and link is not None:
        linpred = self.get_prediction_linear(
            exog=exog, transform=transform, row_labels=row_labels, pred_kwds=pred_kwds
        )

    return PredictionResultsMean(
        predicted_mean,
        var_pred_mean,
        var_resid,
        df=df,
        dist=dist,
        row_labels=row_labels,
        linpred=linpred,
        link=link,
    )


def get_prediction_linear(
    self, exog=None, transform=True, row_labels=None, pred_kwds=None, index=None
):
    """
    Compute prediction results for linear prediction.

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
    transform : bool, optional
        If the model was fit via a formula, do you want to pass
        exog through the formula. Default is True. E.g., if you fit
        a model y ~ log(x1) + log(x2), and transform is True, then
        you can pass a data structure that contains x1 and x2 in
        their original form. Otherwise, you'd need to log the data
        first.
    row_labels : list of str, optional
        If row_labels are provided, then they will replace the generated
        labels.
    pred_kwds : dict, optional
        Some models can take additional keyword arguments, such as offset or
        additional exog in multi-part models.
        See the predict method of the model for the details.
    index : array_like of int, optional
        Is used to select rows and columns of cov_params, if the prediction
        function only depends on a subset of parameters. If None, the first
        ``exog.shape[1]`` parameters are selected when there are more
        parameters than columns of exog, and all parameters otherwise. Hurdle
        models select the parameters of the count model.

        .. versionchanged:: 0.16.0

           `index` is used. Before, it was replaced by the default.

    Returns
    -------
    prediction_results : PredictionResultsBase
        The prediction results instance contains prediction and prediction
        variance and can on demand calculate confidence intervals and summary
        tables for the prediction.
    """

    # prepare exog and row_labels, based on base Results.predict
    # without exog, predict must use the model's offset and exposure
    use_model_exog = exog is None
    exog_given = exog
    exog, row_labels = _get_exog_predict(
        self,
        exog=exog,
        transform=transform,
        row_labels=row_labels,
    )

    if pred_kwds is None:
        pred_kwds = {}
    pred_kwds = _match_pred_kwds(self, pred_kwds, exog_given)

    k1 = exog.shape[1]
    if index is None and len(self.params) > k1:
        # TODO: we allow endpoint transformation only for the first link
        # the linear predictor of a hurdle model is the one of the count
        # model, whose parameters follow those of the zero model
        index = getattr(self.model, "_k_zero", 0) + np.arange(k1)
    # get linear prediction and standard errors
    covb = self.cov_params(column=index)
    var_pred = (exog * np.dot(covb, exog.T).T).sum(1)
    pred_kwds_linear = pred_kwds.copy()
    pred_kwds_linear["which"] = "linear"
    predicted = self.model.predict(
        self.params, None if use_model_exog else exog, **pred_kwds_linear
    )

    dist = ["norm", "t"][self.use_t]
    # same df as conf_int, e.g. n_groups - 1 with cluster robust cov_type
    df = getattr(self, "df_resid_inference", self.df_resid)
    res = PredictionResultsBase(
        predicted, var_pred, df=df, dist=dist, row_labels=row_labels
    )
    return res


def get_prediction_monotonic(
    self,
    exog=None,
    transform=True,
    row_labels=None,
    link=None,
    pred_kwds=None,
    index=None,
):
    """
    Compute prediction results when endpoint transformation is valid.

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
    transform : bool, optional
        If the model was fit via a formula, do you want to pass
        exog through the formula. Default is True. E.g., if you fit
        a model y ~ log(x1) + log(x2), and transform is True, then
        you can pass a data structure that contains x1 and x2 in
        their original form. Otherwise, you'd need to log the data
        first.
    row_labels : list of str, optional
        If row_labels are provided, then they will replace the generated
        labels.
    link : instance of link function, optional
        If no link function is provided, then the `model.family.link` is
        used.
    pred_kwds : dict, optional
        Some models can take additional keyword arguments, such as offset or
        additional exog in multi-part models.
        See the predict method of the model for the details.
    index : slice or array-index, optional
        Is used to select rows and columns of cov_params, if the prediction
        function only depends on a subset of parameters.

    Returns
    -------
    prediction_results : PredictionResultsMonotonic
        The prediction results instance contains prediction and prediction
        variance and can on demand calculate confidence intervals and summary
        tables for the prediction.
    """

    # prepare exog and row_labels, based on base Results.predict
    # without exog, predict must use the model's offset and exposure
    use_model_exog = exog is None
    exog_given = exog
    exog, row_labels = _get_exog_predict(
        self,
        exog=exog,
        transform=transform,
        row_labels=row_labels,
    )

    if pred_kwds is None:
        pred_kwds = {}
    pred_kwds = _match_pred_kwds(self, pred_kwds, exog_given)

    if link is None:
        link = self.model.family.link

    func_deriv = link.inverse_deriv

    # get linear prediction and standard errors
    covb = self.cov_params(column=index)
    linpred_var = (exog * np.dot(covb, exog.T).T).sum(1)
    pred_kwds_linear = pred_kwds.copy()
    pred_kwds_linear["which"] = "linear"
    predict_exog = None if use_model_exog else exog
    linpred = self.model.predict(self.params, predict_exog, **pred_kwds_linear)

    predicted = self.model.predict(self.params, predict_exog, **pred_kwds)
    link_deriv = func_deriv(linpred)
    var_pred = link_deriv**2 * linpred_var

    dist = ["norm", "t"][self.use_t]
    # same df as conf_int, e.g. n_groups - 1 with cluster robust cov_type
    df = getattr(self, "df_resid_inference", self.df_resid)
    res = PredictionResultsMonotonic(
        predicted,
        var_pred,
        df=df,
        dist=dist,
        row_labels=row_labels,
        linpred=linpred,
        linpred_se=np.sqrt(linpred_var),
        func=link.inverse,
        deriv=func_deriv,
    )
    return res


def get_prediction_delta(
    self,
    exog=None,
    which="mean",
    average=False,
    agg_weights=None,
    transform=True,
    row_labels=None,
    pred_kwds=None,
):
    """
    Compute prediction results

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
    which : str, optional
        The statistic that is prediction. Which statistics are available
        depends on the model.predict method.
    average : bool, optional
        If average is True, then the mean prediction is computed, that is,
        predictions are computed for individual exog and then them mean over
        observation is used.
        If average is False, then the results are the predictions for all
        observations, i.e., same length as ``exog``.

        .. versionchanged:: 0.16.0

           The average of a statistic with one value for each
           observation has shape (1,). It was a scalar.
    agg_weights : array_like, optional
        Aggregation weights, only used if average is True.
        The weights are not normalized. The index of a Series is matched to
        the index of the rows of the prediction.

        .. versionchanged:: 0.16.0

           A list or a Series can be used, only an ndarray was accepted.
    transform : bool, optional
        If the model was fit via a formula, do you want to pass
        exog through the formula. Default is True. E.g., if you fit
        a model y ~ log(x1) + log(x2), and transform is True, then
        you can pass a data structure that contains x1 and x2 in
        their original form. Otherwise, you'd need to log the data
        first.
    row_labels : list of str, optional
        The labels of the predictions, which are the index of
        ``summary_frame``. They are not used if average is True.
    pred_kwds : dict, optional
        Some models can take additional keyword arguments, such as offset or
        additional exog in multi-part models.
        See the predict method of the model for the details.

    Returns
    -------
    prediction_results : PredictionResultsDelta
        The prediction results instance contains prediction and prediction
        variance and can on demand calculate confidence intervals and summary
        tables for the prediction of the mean and of new observations.
    """

    # prepare exog, based on base Results.predict
    # without exog, predict must use the model's offset and exposure
    use_model_exog = exog is None
    exog_given = exog
    exog, row_labels = _get_exog_predict(
        self, exog=exog, transform=transform, row_labels=row_labels
    )
    pred_kwds = _match_pred_kwds(self, pred_kwds, exog_given)
    if average and isinstance(agg_weights, pd.Series):
        from statsmodels.base.model import _predict_row_labels

        # a Series raised before, so there is no position based result to keep
        agg_weights = match_by_labels(
            agg_weights,
            names=["agg_weights"],
            func=f"{type(self).__name__}.get_prediction",
            reference=_predict_row_labels(self.model, exog_given),
            reference_name="the rows of exog",
            always=True,
        ).arrays[0]
    agg_weights = np.asarray(1.0 if agg_weights is None else agg_weights)

    def f_pred(p):
        """Prediction function as function of params"""
        pred = self.model.predict(
            p, None if use_model_exog else exog, which=which, **pred_kwds
        )
        if average:
            # using `.T` which should work if aggweights is 1-dim
            pred = (pred.T * agg_weights.T).mean(-1).T
        return pred

    nlpm = self._get_wald_nonlinear(f_pred)
    # TODO: currently returns NonlinearDeltaCov
    y_values = pred_kwds.get("y_values")
    column_labels = None if y_values is None else np.ravel(y_values)
    if average:
        # the average is not a prediction for each row
        row_labels = None
    res = PredictionResultsDelta(
        nlpm,
        row_labels=row_labels,
        column_labels=column_labels,
    )
    if (
        y_values is not None
        and which in ("prob", "prob-base")
        and (average or (column_labels.size > 1 and res.predicted.ndim == 1))
    ):
        # one probability for each of the y_values, which other statistics
        # ignore, the axis of the rows is dropped if exog has one row
        res.row_labels = column_labels
    return res


def get_prediction(
    self,
    exog=None,
    transform=True,
    which="mean",
    row_labels=None,
    average=False,
    agg_weights=None,
    pred_kwds=None,
):
    """
    Compute prediction results for the statistic given by `which`.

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
    transform : bool, optional
        If the model was fit via a formula, do you want to pass
        exog through the formula. Default is True. E.g., if you fit
        a model y ~ log(x1) + log(x2), and transform is True, then
        you can pass a data structure that contains x1 and x2 in
        their original form. Otherwise, you'd need to log the data
        first.
    which : str, optional
        Which statistic is to be predicted. Default is "mean".
        The available statistics and options depend on the model.
        See the model.predict docstring.
    row_labels : list of str, optional
        If row_labels are provided, then they will replace the generated
        labels.
    average : bool, optional
        If average is True, then the mean prediction is computed, that is,
        predictions are computed for individual exog and then the average
        over observation is used.
        If average is False, then the results are the predictions for all
        observations, i.e., same length as ``exog``.

        .. versionchanged:: 0.16.0

           The average of a statistic with one value for each
           observation has shape (1,). It was a scalar.
    agg_weights : array_like, optional
        Aggregation weights, only used if average is True.
        The weights are not normalized.
        The index of a Series is matched to the index of the rows of
        the prediction.

        .. versionchanged:: 0.16.0

           A list or a Series can be used, only an ndarray was
           accepted.
    pred_kwds : dict, optional
        Some models can take additional keyword arguments, such as offset,
        exposure or additional exog in multi-part models like zero inflated
        models.
        See the predict method of the model for the details.

    Returns
    -------
    prediction_results : PredictionResultsBase
        The prediction results instance contains prediction and prediction
        variance and can on demand calculate confidence intervals and
        summary dataframe for the prediction.

    Notes
    -----
    Status: new in 0.14, experimental

    The confidence intervals use the t distribution if ``use_t`` is True, with
    ``df_resid_inference`` degrees of freedom if the results have it
    (``n_groups - 1`` with ``cov_type="cluster"``, for example) and
    ``df_resid`` otherwise. They use the normal distribution if ``use_t`` is
    False, if ``average`` is True and if ``which`` is not "mean" or "linear".

    .. versionchanged:: 0.16.0

       The t distribution uses ``df_resid_inference`` instead of ``df_resid``
       if the results have it.

    .. versionchanged:: 0.16.0

       ``transform`` and ``row_labels`` are used for every ``which``. They were
       ignored if ``which`` was not "mean" or "linear", and ``summary_frame``
       did not have the row labels of ``exog``.

    .. versionchanged:: 0.16.0

       ``average`` and ``agg_weights`` are used with ``which="linear"``. They
       were ignored.
    """
    use_endpoint = getattr(self.model, "_use_endpoint", True)
    # the mean of truncated and hurdle models is not the inverse link of one
    # linear predictor
    mean_by_delta = getattr(self.model, "_mean_by_delta", False)

    if which == "linear" and not average:
        res = get_prediction_linear(
            self,
            exog=exog,
            transform=transform,
            row_labels=row_labels,
            pred_kwds=pred_kwds,
        )

    elif (which == "mean") and mean_by_delta and (average is False):
        _, row_labels = _get_exog_predict(
            self, exog=exog, transform=transform, row_labels=row_labels
        )
        mean = get_prediction_delta(
            self,
            exog=exog,
            which=which,
            transform=transform,
            row_labels=row_labels,
            pred_kwds=pred_kwds,
        )
        res = PredictionResultsBase(
            mean.predicted,
            mean.var_pred,
            df=getattr(self, "df_resid_inference", self.df_resid),
            dist=["norm", "t"][self.use_t],
            row_labels=mean.row_labels,
        )

    elif (which == "mean") and (use_endpoint is True) and (average is False):
        # endpoint transformation
        if exog is None:
            k1 = self.model.exog.shape[1]
        else:
            # the columns of exog, which do not need the exog of the model
            # that remove_data deletes
            # offset and exposure are matched to exog before it becomes an
            # array
            pred_kwds = _match_pred_kwds(self, pred_kwds, exog)
            exog, row_labels = _get_exog_predict(
                self, exog=exog, transform=transform, row_labels=row_labels
            )
            transform = False
            k1 = exog.shape[1]
        if len(self.params) > k1:
            # TODO: we allow endpoint transformation only for the first link
            index = np.arange(k1)
        else:
            index = None

        pred_kwds["which"] = which
        # TODO: add link or ilink to all link based models (except zi
        link = getattr(self.model, "link", None)
        if link is None:
            # GLM
            if hasattr(self.model, "family"):
                link = getattr(self.model.family, "link", None)
        if link is None:
            # defaulting to log link for count models
            import warnings

            warnings.warn(
                "using default log-link in get_prediction",
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            from statsmodels.genmod.families import links

            link = links.Log()
        res = get_prediction_monotonic(
            self,
            exog=exog,
            transform=transform,
            row_labels=row_labels,
            link=link,
            pred_kwds=pred_kwds,
            index=index,
        )

    elif (which == "mean") and (average is False):
        # delta method, the endpoint transformation is not valid
        mean = get_prediction_glm(
            self,
            exog=exog,
            transform=transform,
            row_labels=row_labels,
            pred_kwds=pred_kwds,
        )
        res = PredictionResultsBase(
            mean.predicted,
            mean.var_pred,
            df=mean.df,
            dist=["norm", "t"][self.use_t],
            row_labels=mean.row_labels,
        )

    else:
        # which is not mean or linear, or we need averaging
        res = get_prediction_delta(
            self,
            exog=exog,
            which=which,
            average=average,
            agg_weights=agg_weights,
            transform=transform,
            row_labels=row_labels,
            pred_kwds=pred_kwds,
        )

    return res


def params_transform_univariate(
    params, cov_params, link=None, transform=None, row_labels=None
):
    """
    Results for univariate, nonlinear, monotonically transformed parameters

    This provides transformed values, standard errors and confidence interval
    for transformations of parameters, for example in calculating rates with
    `exp(params)` in the case of Poisson or other models with exponential
    mean function.

    Parameters
    ----------
    params : array_like
        Estimated model parameters.
    cov_params : ndarray
        Covariance matrix of the parameter estimates.
    link : instance of link function, optional
        The link function whose inverse transforms the parameters, for
        example ``links.Log()`` for ``exp(params)``. If neither `link` nor
        `transform` is provided, the log link is used.
    transform : instance of link function, optional
        Alias for `link`. Not used if `link` is provided.

        .. versionchanged:: 0.16.0

           `transform` is used if `link` is None. Before, it was ignored,
           and `transform` without `link` raised AttributeError.
    row_labels : list of str, optional
        If row_labels are provided, then they will replace the generated
        labels. If None and `params` has an index, such as a pandas Series,
        then its index is used.

    Returns
    -------
    PredictionResultsMean
        The transformed parameters ``link.inverse(params)``, their standard
        errors by the delta method, and confidence intervals that transform
        the endpoints of the confidence intervals of `params` based on the
        normal distribution.
    """

    from statsmodels.genmod.families import links

    if link is None:
        # transform is an alias of link
        link = links.Log() if transform is None else transform

    if row_labels is None and hasattr(params, "index"):
        row_labels = params.index

    params = np.asarray(params)

    predicted_mean = link.inverse(params)
    link_deriv = link.inverse_deriv(params)
    var_pred_mean = link_deriv**2 * np.diag(cov_params)
    # TODO: do we want covariance also, or just var/se

    dist = stats.norm

    # TODO: need ci for linear prediction, method of `lin_pred
    linpred = PredictionResultsMean(
        params,
        np.diag(cov_params),
        dist=dist,
        row_labels=row_labels,
        link=links.Identity(),
    )

    res = PredictionResultsMean(
        predicted_mean,
        var_pred_mean,
        dist=dist,
        row_labels=row_labels,
        linpred=linpred,
        link=link,
    )

    return res
