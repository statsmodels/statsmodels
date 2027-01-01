"""
Created on Fri Dec 19 11:29:18 2014

Author: Josef Perktold
License: BSD-3

"""

import warnings

import numpy as np
import pandas as pd
from scipy import stats

from statsmodels.formula._manager import FormulaManager
from statsmodels.tools._validation import array_like, float_like
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


# this is similar to ContrastResults after t_test, copied and adjusted
class PredictionResults:
    """
    Results class for predictions

    Parameters
    ----------
    predicted_mean : ndarray
        The array containing the prediction means.
    var_pred_mean : ndarray
        The array of the variance of the prediction means.
    var_resid : float or ndarray
        The array of residual variances.
    df : int, optional
        The degree of freedom used if dist is 't'.
    dist : {"norm", "t"} or object, optional
        Either a string for the normal or t distribution or another object
        that exposes a `ppf` method, such as a scipy distribution. The
        default, None, is the normal distribution.
    row_labels : array_like, optional
        Row labels used in summary frame.

    """

    def __init__(self, predicted_mean, var_pred_mean, var_resid,
                 df=None, dist=None, row_labels=None):
        self.predicted = predicted_mean
        self.var_pred = var_pred_mean
        self.df = df
        self.var_resid = var_resid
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

    @property
    def se_obs(self):
        """
        Standard error of the prediction of a new observation.

        The square root of ``var_pred_mean + var_resid``.
        """
        return np.sqrt(self.var_pred_mean + self.var_resid)

    @property
    def se_mean(self):
        """Standard error of the predicted mean, the square root of var_pred_mean."""
        return self.se

    @property
    def predicted_mean(self):
        """The predicted mean."""
        # alias for backwards compatibility
        return self.predicted

    @property
    def var_pred_mean(self):
        """The variance of the predicted mean."""
        # alias for backwards compatibility
        return self.var_pred

    @property
    def se(self):
        """Standard error of the predicted mean, an alias of se_mean."""
        # alias for backwards compatibility
        return np.sqrt(self.var_pred_mean)

    def conf_int(self, obs=False, alpha=0.05):
        """
        Confidence or prediction interval for the predicted values

        Parameters
        ----------
        obs : bool, optional
            If False (default), return the confidence interval for the mean
            prediction, using the standard error of the mean (``se_mean``).
            If True, return the prediction interval for a new observation,
            using the standard error of the observation (``se_obs``), which
            also accounts for the residual variance. Both intervals use
            ``df_resid_inference`` degrees of freedom when the results have it,
            for example ``n_groups - 1`` with ``cov_type="cluster"`` and
            ``use_t=True``. For the prediction interval this is conservative,
            because the residual variance part of ``se_obs`` is estimated with
            more degrees of freedom.
        alpha : float, optional
            The significance level for the confidence interval.
            ie., The default `alpha` = .05 returns a 95% confidence interval.

            .. deprecated:: 0.16.0

               A 1-d array of levels, one for each prediction or several for
               one prediction, gives a ``FutureWarning`` and will raise a
               ``TypeError`` in statsmodels 0.18.

        Returns
        -------
        ci : ndarray, (nobs, 2)
            The lower and upper bound of the interval for each observation.
            Column 0 contains the lower bound, column 1 the upper bound.

        """
        se = self.se_obs if obs else self.se_mean
        # An array of levels gave one row for each level
        levels = np.asarray(alpha) if hasattr(alpha, "__array__") else None
        if (
            levels is not None
            and levels.ndim == 1
            and levels.size > 1
            and levels.dtype.kind == "f"
            and np.all((levels > 0) & (levels < 1))
            and np.ndim(self.predicted_mean) <= 1
            and np.size(self.predicted_mean) in (1, levels.size)
        ):
            warnings.warn(
                "An array as alpha is deprecated and will raise a TypeError in "
                "statsmodels 0.18. Each row of the result uses one of its "
                "values. Call conf_int with each value as a float instead.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            alpha = levels
        else:
            alpha = float_like(alpha, "alpha")
        if not np.all((0 < alpha) & (alpha < 1)):
            raise ValueError(f"alpha must be in the range (0, 1), got {alpha}")

        q = self.dist.ppf(1 - alpha / 2., *self.dist_args)
        lower = self.predicted_mean - q * se
        upper = self.predicted_mean + q * se
        return np.column_stack((lower, upper))

    def summary_frame(self, alpha=0.05):
        """
        Summary frame of the predictions and their intervals.

        Parameters
        ----------
        alpha : float, optional
            The significance level of the intervals. The default, 0.05,
            gives 95% intervals.

        Returns
        -------
        DataFrame
            The columns are the predicted mean ("mean"), its standard error
            ("mean_se"), the confidence interval of the mean
            ("mean_ci_lower", "mean_ci_upper") and the prediction interval of
            a new observation ("obs_ci_lower", "obs_ci_upper"). The index is
            ``row_labels`` if given.
        """
        ci_obs = self.conf_int(alpha=alpha, obs=True)  # need to split
        ci_mean = self.conf_int(alpha=alpha, obs=False)
        to_include = {}
        to_include["mean"] = self.predicted_mean
        to_include["mean_se"] = self.se_mean
        to_include["mean_ci_lower"] = ci_mean[:, 0]
        to_include["mean_ci_upper"] = ci_mean[:, 1]
        to_include["obs_ci_lower"] = ci_obs[:, 0]
        to_include["obs_ci_upper"] = ci_obs[:, 1]

        self.table = to_include
        # pandas dict does not handle 2d_array
        # data = np.column_stack(list(to_include.values()))
        # names = ....
        res = pd.DataFrame(to_include, index=self.row_labels,
                           columns=to_include.keys())
        return res


def get_prediction(self, exog=None, transform=True, weights=None,
                   row_labels=None, pred_kwds=None):
    """
    Compute prediction results

    Parameters
    ----------
    exog : array_like, optional
        The values for which you want to predict. If the model was not fit
        using a formula, the columns of a DataFrame are matched to the
        columns of the exog of the model, see :ref:`labelled_inputs`; with
        the option ``future.match_labels`` off they are used by position.
        If None, then the model's exog together with the offset and exposure
        stored in the model are used, as in ``predict``. If exog is given,
        then the stored offset and exposure are not used unless they are
        passed explicitly in ``pred_kwds``.

        .. versionchanged:: 0.16.0

           Without exog, the stored offset and exposure are now used.

        .. versionchanged:: 0.16.0

           A Series that is one row of exog, with the names of the
           explanatory variables as its index, gives one prediction, labelled
           by the name of the Series or by position. Before, the prediction
           was labelled with the index of the Series, so that
           ``summary_frame`` had one row per explanatory variable.
    transform : bool, optional
        If the model was fit via a formula, do you want to pass
        exog through the formula. Default is True. E.g., if you fit
        a model y ~ log(x1) + log(x2), and transform is True, then
        you can pass a data structure that contains x1 and x2 in
        their original form. Otherwise, you'd need to log the data
        first.
    weights : array_like, optional
        Weights interpreted as in WLS, used for the variance of the predicted
        residual, ``scale / weights``: a scalar or one weight per row of
        `exog`. If exog is None, the default is the weights of the model:
        ``weights`` for WLS, ``1 / sigma`` for GLS with a scalar or 1-d
        `sigma` and ``1 / diag(sigma)`` for GLS with a 2-d `sigma`.

        .. deprecated:: 0.16.0

           A 1-d array whose length is neither 1, the number of rows nor the
           number of columns of a two-dimensional exog with more than one row
           gives a ``FutureWarning`` and will raise a ``ValueError`` in
           statsmodels 0.18. It does not enter the predicted mean or its
           standard error, and the prediction interval cannot be computed.

        .. deprecated:: 0.16.0

           A Series is paired
           with the rows of the prediction by position, with a
           ``LabelMatchingWarning`` where matching by label would change the
           result. After statsmodels 0.18 is released, it is matched by label,
           as now with the option ``future.match_labels``, see
           :ref:`labelled_inputs`.
    row_labels : array_like, optional
        A list of row labels to use.  If not provided, the index of `exog`
        is used if it has one, and the row labels of the model's data if
        exog is None.
    pred_kwds : dict, optional
        Some models can take additional keyword arguments, see the predict
        method of the model for details.

    Returns
    -------
    PredictionResults
        The prediction results instance contains prediction and prediction
        variance and can on demand calculate confidence intervals and summary
        tables for the prediction of the mean and of new observations.

    Notes
    -----
    The intervals of the prediction results use the t distribution if
    ``use_t`` is True and the normal distribution otherwise. With the t
    distribution, the degrees of freedom are ``df_resid_inference`` if the
    results have it (``n_groups - 1`` with ``cov_type="cluster"``, for
    example) and ``df_resid`` otherwise.

    .. versionchanged:: 0.16.0

       The t distribution uses ``df_resid_inference`` instead of ``df_resid``
       if the results have it.

    .. versionchanged:: 0.16.0

       For GLS without exog, the variance of the predicted residual is
       ``scale * sigma`` (the diagonal of a 2-d `sigma`). Before, it was
       ``scale`` for every observation, ignoring `sigma`.
    """
    # prepare exog and row_labels, based on base Results.predict
    # without exog, predict must use the model's offset and exposure
    use_model_exog = exog is None
    exog_given = exog
    if not (transform and hasattr(self.model, "formula")):
        # the formula matches the columns by name
        from statsmodels.base.model import _match_predict_exog

        exog = _match_predict_exog(
            self.model, exog, f"{type(self).__name__}.get_prediction"
        )
    if transform and hasattr(self.model, "formula") and exog is not None:
        if isinstance(exog, pd.Series):
            # GH-6509
            exog = pd.DataFrame(exog)
        exog = FormulaManager().get_matrices(self.model.data.model_spec, exog)

    if exog is not None:
        if row_labels is None:
            from statsmodels.base.model import _exog_row_labels

            # Params informs whether a 1-d exog is a row or column vector
            row_labels = _exog_row_labels(exog, one_row=self.params.shape[0] > 1)

        exog = array_like(exog, "exog", dtype=np.floating)
        if exog.ndim == 1:
            # Params informs whether a row or column vector
            if self.params.shape[0] > 1:
                exog = exog[None, :]
            else:
                exog = exog[:, None]
        exog = np.atleast_2d(exog)  # needed in count model shape[1]
    else:
        exog = self.model.exog
        if weights is None:
            obs_var_weights = getattr(self.model, "_obs_var_weights", None)
            if obs_var_weights is not None:
                # regression models: WLS weights or 1 / sigma of GLS
                weights = obs_var_weights()
            else:
                # GLMResults.get_prediction shares this helper, and GLM only
                # defines ``weights`` (the IRLS working weights) after an
                # IRLS fit.
                weights = getattr(self.model, "weights", None)

        if row_labels is None:
            row_labels = self.model.data.row_labels

    if weights is not None:
        from statsmodels.base.data import _match_extra_rows
        from statsmodels.base.model import _predict_row_labels

        weights = _match_extra_rows(
            f"{type(self).__name__}.get_prediction",
            _predict_row_labels(self.model, exog_given),
            {"weights": weights},
            reference_name="the rows of exog",
        )["weights"]
        weights = np.asarray(weights)
        if (weights.size > 1 and
                (weights.ndim != 1 or weights.shape[0] != exog.shape[0])):
            # Another length worked except for the prediction interval. With
            # one row of exog it gave an interval for each weight.
            if (
                weights.ndim != 1
                or exog.shape[0] == 1
                or weights.shape[0] == exog.shape[1]
            ):
                raise ValueError("weights has wrong shape")
            warnings.warn(
                "weights without one value for each row of exog is deprecated "
                "and will raise a ValueError in statsmodels 0.18. It is not used "
                "for the predicted mean and its standard error, and the "
                "prediction interval cannot be computed. Pass one weight for "
                "each row of exog.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

    if pred_kwds is None:
        pred_kwds = {}
    if not hasattr(self.model, "formula"):
        # offset and exposure are matched to the rows of the prediction
        from statsmodels.base.model import _match_predict_rows, _predict_row_labels

        pred_kwds = _match_predict_rows(
            pred_kwds,
            _predict_row_labels(self.model, exog_given),
            f"{type(self).__name__}.get_prediction",
        )
    predicted_mean = self.model.predict(
        self.params, None if use_model_exog else exog, **pred_kwds)

    covb = self.cov_params()
    var_pred_mean = (exog * np.dot(covb, exog.T).T).sum(1)
    var_resid = self.scale  # self.mse_resid / weights

    # TODO: check that we have correct scale, Refactor scale #???
    # special case for now:
    if self.cov_type == "fixed scale":
        var_resid = self.cov_kwds["scale"]

    if weights is not None:
        var_resid /= weights

    dist = ["norm", "t"][self.use_t]
    # same df as conf_int, e.g. n_groups - 1 with cluster robust cov_type;
    # conservative for the prediction interval of a new observation
    df = getattr(self, "df_resid_inference", self.df_resid)
    return PredictionResults(predicted_mean, var_pred_mean, var_resid,
                             df=df, dist=dist,
                             row_labels=row_labels)
