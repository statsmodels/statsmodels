"""
Generalized Additive Models

Author: Luca Puggini
Author: Josef Perktold

created on 08/07/2015
"""

from statsmodels.compat.scipy import BASINHOPPING_RNG

from collections.abc import Iterable
import copy  # check if needed when dropping python 2.7
from functools import partial
import warnings

import numpy as np
import pandas as pd
from scipy import optimize

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.base._penalized import PenalizedMixin
from statsmodels.base.data import _match_extra_rows
from statsmodels.base.optimizer import _basinhopping_rng
import statsmodels.base.wrapper as wrap
from statsmodels.discrete.discrete_model import Logit
from statsmodels.formula._manager import FormulaManager
from statsmodels.gam.gam_cross_validation.cross_validators import KFold
from statsmodels.gam.gam_cross_validation.gam_cross_validation import (
    MultivariateGAMCVPath,
)
from statsmodels.gam.gam_penalties import MultivariateGamPenalty
from statsmodels.genmod.generalized_linear_model import (
    GLM,
    GLMResults,
    GLMResultsWrapper,
    _check_convergence,
)
import statsmodels.regression.linear_model as lm
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._validation import array_like
from statsmodels.tools._validation.validation import _to_float
from statsmodels.tools.data import _is_using_pandas
from statsmodels.tools.linalg import matrix_sqrt

# import statsmodels.regression._tools as reg_tools  # TODO: use this for pirls
from statsmodels.tools.sm_exceptions import (
    PerfectSeparationWarning,
    SpecificationWarning,
    ValueWarning,
    _stacklevel_outside_statsmodels,
)


def _transform_predict_exog(model, exog, model_spec):
    """
    Transform exog for predict using the formula's model_spec

    Parameters
    ----------
    model : Model instance
        The model instance whose ``data`` (and, optionally, ``model_spec``)
        attribute is used to transform ``exog``.
    exog : array_like
        The values for which you want to predict.
    model_spec : ModelSpec instance
        The model_spec used to transform ``exog``.

    Returns
    -------
    exog : ndarray
        The transformed explanatory variables.
    exog_index : array_like or None
        The index of the transformed ``exog`` if it is a pandas object,
        otherwise None.

    Notes
    -----
    This is copied from base.model.Results.predict and converted to a
    standalone function with additional options.
    """

    is_pandas = _is_using_pandas(exog, None)

    exog_index = exog.index if is_pandas else None

    if model_spec is not None and (exog is not None):
        from statsmodels.formula._manager import FormulaManager

        mgr = FormulaManager()
        model_columns = mgr.get_column_names(model_spec)

        # If exog is already a design matrix built from a model specification,
        # then it must not be transformed a second time. This happens, for
        # example, when a new exog is created with
        # ``dmatrix(exog.design_info, new_data, return_type="dataframe")``.
        exog_spec = mgr.get_model_spec(exog, optional=True)
        if exog_spec is not None:
            already_transformed = mgr.get_column_names(exog_spec) == model_columns
            if not already_transformed:
                # The formula of the model can be used if the columns of this
                # design matrix have the variables of the formula
                try:
                    mgr.get_matrices(model_spec, exog, pandas=True)
                except Exception as err:
                    raise ValueError(
                        "exog was created using a different model "
                        "specification than the one used to fit the model. Pass "
                        "the original data or an exog created with the fitted "
                        "model's specification."
                    ) from err
                warnings.warn(
                    "A design matrix of a different model specification is "
                    "deprecated and will raise a ValueError in statsmodels "
                    "0.18. The formula of the model is applied to its columns. "
                    "Pass the original data.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
        elif isinstance(exog, pd.DataFrame):
            # Design matrices created by some tools do not keep the model
            # specification attached. Matching column names are then used as
            # an indicator that exog is already a design matrix.
            already_transformed = list(exog.columns) == model_columns
        else:
            already_transformed = False

        if not already_transformed:
            if isinstance(exog, pd.Series):
                # we are guessing whether it should be column or row
                if (
                    hasattr(exog, "name")
                    and isinstance(exog.name, str)
                    and exog.name in mgr.get_description(model_spec)
                ):
                    # assume we need one column
                    exog = pd.DataFrame(exog)
                else:
                    # assume we need a row
                    exog = pd.DataFrame(exog).T
            orig_exog_len = len(exog)
            is_dict = isinstance(exog, dict)

            exog = mgr.get_matrices(model_spec, exog, pandas=True)
            if orig_exog_len > len(exog) and not is_dict:
                if exog_index is None:
                    warnings.warn(
                        "nan values have been dropped",
                        ValueWarning,
                        stacklevel=_stacklevel_outside_statsmodels(),
                    )
                else:
                    exog = exog.reindex(exog_index)
            exog_index = exog.index

    exog = array_like(exog, "exog", dtype=np.floating)
    return exog, exog_index


class GLMGamResults(GLMResults):
    """
    Results class for generalized additive models, GAM

    This inherits from GLMResults.

    All methods related to the loglikelihood function return the penalized
    values.

    Attributes
    ----------
    edf : ndarray
        list of effective degrees of freedom for each column of the design
        matrix.

        .. versionchanged:: 0.16.0

           A Series with pandas data. It was an array.
    hat_matrix_diag : ndarray
        diagonal of hat matrix

        .. versionchanged:: 0.16.0

           A Series with pandas data. It was an array.
    gcv : float
        generalized cross-validation criterion computed as
        ``gcv = n * deviance / (n - hat_matrix_trace)**2``, where ``n`` is
        the number of observations, the sum of the frequency weights if
        there are any, ``deviance`` is the deviance of the fit, without the
        penalty, and ``hat_matrix_trace`` is the total effective degrees of
        freedom, ``edf.sum()``. For the Gaussian family the deviance is the
        weighted sum of squared residuals ``SSR``, and this is the usual
        ``n * SSR / (n - hat_matrix_trace)**2``. For the other families it
        is the generalized cross-validation criterion of the deviance, which
        does not use the scale. For families with a fixed scale, such as
        Poisson and binomial, ``aic`` is an alternative, the unbiased risk
        criterion: there it is ``deviance + 2 * hat_matrix_trace`` up to a
        constant that does not depend on the penalization.

        .. versionchanged:: 0.16.0

           Before, ``gcv`` was ``scale / (1 - hat_matrix_trace / nobs)**2``,
           and ``nobs`` did not count frequency weights. For the Gaussian
           family this is ``n / (n - hat_matrix_trace)`` times the usual
           criterion, which penalizes the effective degrees of freedom more,
           so ``GLMGam.select_penweight`` with ``criterion="gcv"`` selects
           less smoothing (more effective degrees of freedom) than before, or
           the same. For families with a fixed scale of 1, such as Poisson
           and binomial, it depended only on the effective degrees of
           freedom, not on the residuals, and was smallest for the most
           smoothing, which ``criterion="gcv"`` selected. For the other
           families it used the scale estimated from the Pearson chi-squared
           statistic instead of the deviance.
    cv : float
        cross-validation criterion computed as
        ``cv = ((resid_pearson / (1 - hat_matrix_diag))**2).sum() / nobs``.
        With frequency weights ``f``, it is that of the data with each
        observation repeated ``f`` times,
        ``(f * (resid_pearson / (1 - hat_matrix_diag / f))**2).sum() / f.sum()``.

        .. versionchanged:: 0.16.0

           Before, with ``freq_weights``, each observation was counted once,
           with the leverage of all its copies, and the sum was divided by
           the sum of the frequency weights.

    Notes
    -----
    status: experimental

    The covariance of the parameters of a fit with ``method="pirls"`` is based
    on the expected hessian. ``edf``, ``hat_matrix_diag``,
    ``get_hat_matrix_diag`` and ``get_influence`` use the expected hessian
    too, also with ``observed=True``. The two hessians differ only for
    non-canonical link functions.

    .. versionchanged:: 0.16.0

       After PIRLS, the hat matrix combined the observed hessian with the
       covariance from the expected hessian, so that ``edf``, ``df_model``,
       ``scale``, ``bse`` and the criteria for the choice of the penalization
       were wrong for non-canonical link functions.

    Warning: some inherited methods might not correctly take account of the
    penalization.
    """

    # the value for results pickled by statsmodels 0.15, which lack it
    _observed_cov = True

    def __init__(self, model, params, normalized_cov_params, scale, **kwds):

        # this is a messy way to compute edf and update scale
        # need several attributes to compute edf
        self.model = model
        self.params = params
        self.normalized_cov_params = normalized_cov_params
        self.scale = scale
        # whether normalized_cov_params comes from the observed hessian, the
        # weights of the hat matrix have to come from the same hessian
        self._observed_cov = kwds.pop("observed_cov", True)
        edf = float(self.edf.sum())
        self.df_model = edf - 1  # assume constant
        # frequency weights count observations
        self.df_resid = float(self.model.wnobs - edf)

        # we are setting the model df for the case when super is using it
        # df in model will be incorrect state when alpha/pen_weight changes
        self.model.df_model = self.df_model
        self.model.df_resid = self.df_resid
        mu = self.fittedvalues
        self.scale = scale = self.model.estimate_scale(mu)
        super().__init__(model, params, normalized_cov_params, scale, **kwds)

    def _tranform_predict_exog(self, exog=None, exog_smooth=None, transform=True):
        """
        Transform original explanatory variables for prediction

        Parameters
        ----------
        exog : array_like, optional
            The values for the linear explanatory variables.
        exog_smooth : array_like, optional
            values for the variables in the smooth terms
        transform : bool, optional
            If transform is False, then ``exog`` is returned unchanged and
            ``x`` is ignored. It is assumed that exog contains the full
            design matrix for the predict observations.
            If transform is True, then the basis representation of the smooth
            term will be constructed from the provided ``x``.

        Returns
        -------
        exog_transformed : ndarray
            design matrix for the prediction
        """
        if exog_smooth is not None:
            exog_smooth = _match_extra_rows(
                None, exog, {"exog_smooth": exog_smooth}, reference_name="exog.index"
            )["exog_smooth"]
            exog_smooth = array_like(exog_smooth, "exog_smooth", dtype=np.floating)
        if isinstance(exog, (list, np.ndarray)):
            values = np.asarray(exog)
            if values.dtype == object:
                is_na = np.frompyfunc(lambda value: value is pd.NA, 1, 1)(values)
                is_na = np.asarray(is_na, dtype=bool)
                if is_na.any():
                    warnings.warn(
                        "pd.NA in an object exog is deprecated and will raise a "
                        "TypeError in statsmodels 0.18. It is treated as NaN. "
                        "Use NaN or a float array.",
                        FutureWarning,
                        stacklevel=_stacklevel_outside_statsmodels(),
                    )
                    exog = np.where(is_na, np.nan, values)
        exog_index = None
        if transform is False:
            # the following allows that either or both exog are not None
            if exog_smooth is None:
                # exog could be None or array
                ex = exog
            elif exog is None:
                ex = exog_smooth
            else:
                ex = np.column_stack((_to_float(exog), exog_smooth))
        else:
            # transform exog_linear if needed
            if exog is not None and hasattr(self.model, "model_spec_linear"):
                exog, exog_index = _transform_predict_exog(
                    self.model, exog, self.model.model_spec_linear
                )

            # create smooth basis
            if exog_smooth is not None:
                ex_smooth = self.model.smoother.transform(exog_smooth)
                if exog is None:
                    ex = ex_smooth
                else:
                    ex = np.column_stack((_to_float(exog), ex_smooth))
            else:
                ex = exog

        return ex, exog_index

    def predict(self, exog=None, exog_smooth=None, transform=True, **kwargs):
        """
        Compute prediction

        Parameters
        ----------
        exog : array_like, optional
            The values for the linear explanatory variables. This can be the
            original data used by the formula, or a design matrix created
            from the fitted model's ``design_info`` or ``model_spec``, for
            example with ``FormulaManager().get_matrices(model_spec, data)``.
            A prebuilt design matrix is used as is and the formula is not
            applied again. It must be created from the fitted design info.
            Only the column names are compared, so a matrix built with a
            different transform that produces the same names, for example
            its own ``center(x1)``, is accepted silently.

            .. versionchanged:: 0.16.0

               A design matrix created from the fitted model's design info is
               no longer passed through the formula a second time.

            .. deprecated:: 0.16.0

               A design matrix of a different specification that has the
               variables of the formula as columns, and ``pd.NA`` in an object
               array, are deprecated and will raise in 0.18.
        exog_smooth : array_like, optional
            Values for the smooth terms, one column per variable. With one
            smooth variable, a 1-D array gives one value per observation.

            .. versionchanged:: 0.16.0

               With multiple smooth variables and ``transform=True``, a 1-D
               array can now supply one observation in the fitted order.

            .. deprecated:: 0.16.0

               A Series or DataFrame is paired
               with `exog` by position, with a
               ``LabelMatchingWarning`` where matching by label would change the
               result. After statsmodels 0.18 is released, it is matched by label,
               as it is now with the option ``future.match_labels``.
        transform : bool, optional
            If transform is True, then the basis representation of the smooth
            term will be constructed from the provided ``exog_smooth``.
        **kwargs
            Some models can take additional arguments or keywords, see the
            predict method of the model for the details.

        Returns
        -------
        prediction : ndarray or pandas.Series
            predicted values, a Series if the model was created with
            ``from_formula`` and ``exog`` is given

        Raises
        ------
        ValueError
            If ``exog`` carries the design info or model specification of a
            different design than the one used to fit the model.

        Notes
        -----
        When predicting out of sample, provide the new values for variables in
        smooth terms through `exog_smooth`. If the model also has linear
        terms, provide their new values through `exog`. For example::

            results.predict(exog=X_linear_test, exog_smooth=X_smooth_test)

        Examples
        --------
        >>> import numpy as np
        >>> import statsmodels.api as sm
        >>> from statsmodels.gam.api import GLMGam, BSplines

        >>> rng = np.random.default_rng(0)
        >>> x_linear = sm.add_constant(rng.uniform(-1, 1, size=200))
        >>> x_smooth = np.linspace(-1, 1, 200)
        >>> y = x_smooth + x_smooth ** 2 + rng.normal(scale=0.1, size=200)

        >>> bs = BSplines(x_smooth, df=[10], degree=[3])
        >>> gam_bs = GLMGam(y, exog=x_linear, smoother=bs, alpha=0.1)
        >>> res_bs = gam_bs.fit()

        Predict for new, out-of-sample values of the linear and smooth
        terms:

        >>> exog_linear_test = sm.add_constant([0.1, -0.2])
        >>> exog_smooth_test = [0.3, -0.4]
        >>> res_bs.predict(exog=exog_linear_test, exog_smooth=exog_smooth_test)
        array([ 0.39325773, -0.23569393])
        """
        ex, exog_index = self._tranform_predict_exog(
            exog=exog, exog_smooth=exog_smooth, transform=transform
        )
        predict_results = super().predict(ex, transform=False, **kwargs)
        if exog_index is not None and not hasattr(predict_results, "predicted_values"):
            return pd.Series(predict_results, index=exog_index)
        else:
            return predict_results

    def get_prediction(self, exog=None, exog_smooth=None, transform=True, **kwargs):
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

            ``exog`` can be the original data or a design matrix created from
            the fitted model's ``design_info`` or ``model_spec``. A prebuilt
            design matrix must be created from the fitted design info. Only
            the column names are compared, so a matrix built with a different
            transform that produces the same names, for example its own
            ``center(x1)``, is accepted silently.

            .. versionchanged:: 0.16.0

               Without exog, the stored offset and exposure are now used.
               A design matrix created from the fitted model's design info is
               no longer passed through the formula a second time.
        exog_smooth : array_like, optional
            Values for the smooth terms, one column per variable. With one
            smooth variable, a 1-D array gives one value per observation.

            .. versionchanged:: 0.16.0

               With multiple smooth variables and ``transform=True``, a 1-D
               array can now supply one observation in the fitted order.

            .. deprecated:: 0.16.0

               A Series or DataFrame is paired
               with `exog` by position, with a
               ``LabelMatchingWarning`` where matching by label would change the
               result. After statsmodels 0.18 is released, it is matched by label,
               as it is now with the option ``future.match_labels``.
        transform : bool, optional
            If transform is True, then the basis representation of the smooth
            term will be constructed from the provided ``exog_smooth``.
        **kwargs
            Some models can take additional arguments or keywords, see the
            predict method of the model for the details.

        Returns
        -------
        prediction_results : generalized_linear_model.PredictionResults
            The prediction results instance contains prediction and prediction
            variance and can on demand calculate confidence intervals and
            summary tables for the prediction of the mean and of new
            observations.

        Raises
        ------
        ValueError
            If ``exog`` carries the design info or model specification of a
            different design than the one used to fit the model.
        """
        ex, exog_index = self._tranform_predict_exog(
            exog=exog, exog_smooth=exog_smooth, transform=transform
        )
        return super().get_prediction(ex, transform=False, **kwargs)

    def partial_values(self, smooth_index, include_constant=True):
        """
        Contribution of a smooth term to the linear prediction

        Parameters
        ----------
        smooth_index : int
            index of the smooth term within list of smooth terms
        include_constant : bool, optional
            If true, then the estimated intercept is added to the prediction
            and its standard errors. This avoids that the confidence interval
            has zero width at the imposed identification constraint, e.g.
            either at a reference point or at the mean.

        Returns
        -------
        predicted : ndarray
            predicted value of linear term.
            This is not the expected response if the link function is not
            linear.
        se_pred : ndarray
            standard error of linear prediction

        Notes
        -----
        This will be replaced by a predict method.
        """
        variable = smooth_index
        smoother = self.model.smoother
        mask = smoother.mask[variable]

        start_idx = self.model.k_exog_linear
        idx = start_idx + np.nonzero(mask)[0]

        # smoother has only smooth parts, not exog_linear
        exog_part = smoother.basis[:, mask]

        const_idx = self.model.data.const_idx
        if include_constant and const_idx is not None:
            idx = np.concatenate(([const_idx], idx))
            exog_part = self.model.exog[:, idx]

        linpred = np.dot(exog_part, self.params[idx])
        # select the submatrix corresponding to a single variable
        partial_cov_params = self.cov_params(column=idx)

        covb = partial_cov_params
        var = (exog_part * np.dot(covb, exog_part.T).T).sum(1)
        se = np.sqrt(var)

        return linpred, se

    def plot_partial(
        self, smooth_index, plot_se=True, cpr=False, include_constant=True, ax=None
    ):
        """
        Plot the contribution of a smooth term to the linear prediction

        Parameters
        ----------
        smooth_index : int
            index of the smooth term within list of smooth terms
        plot_se : bool, optional
            If plot_se is true, then the confidence interval for the linear
            prediction will be added to the plot.
        cpr : bool, optional
            If cpr (component plus residual) is true, then a scatter plot of
            the partial working residuals will be added to the plot.
        include_constant : bool, optional
            If true, then the estimated intercept is added to the prediction
            and its standard errors. This avoids that the confidence interval
            has zero width at the imposed identification constraint, e.g.
            either at a reference point or at the mean.
        ax : AxesSubplot, optional
            An axes on which to draw the graph. If None, new figure and
            axes objects are created.

        Returns
        -------
        Figure
            If `ax` is None, the created figure. Otherwise, the Figure to which
            `ax` is connected.
        """
        from statsmodels.graphics.utils import _import_mpl, create_mpl_ax

        _import_mpl()

        variable = smooth_index
        y_est, se = self.partial_values(variable, include_constant=include_constant)
        smoother = self.model.smoother
        x = smoother.smoothers[variable].x
        sort_index = np.argsort(x)
        x = x[sort_index]
        y_est = y_est[sort_index]
        se = se[sort_index]

        fig, ax = create_mpl_ax(ax)

        if cpr:
            residual = self.resid_working[sort_index]
            cpr_ = y_est + residual
            ax.scatter(x, cpr_, s=4)

        ax.plot(x, y_est, c="blue", lw=2)
        if plot_se:
            ax.plot(x, y_est + 1.96 * se, "-", c="blue")
            ax.plot(x, y_est - 1.96 * se, "-", c="blue")

        ax.set_xlabel(smoother.smoothers[variable].variable_name)

        return fig

    def test_significance(self, smooth_index):
        """
        Hypothesis test that a smooth component is zero

        This calls `wald_test` to compute the hypothesis test, but uses
        effective degrees of freedom.

        Parameters
        ----------
        smooth_index : int
            index of the smooth term within list of smooth terms

        Returns
        -------
        wald_test : ContrastResults instance
            the results instance created by `wald_test`
        """

        variable = smooth_index
        smoother = self.model.smoother
        start_idx = self.model.k_exog_linear

        k_params = len(self.params)
        # a bit messy, we need first index plus length of smooth term
        mask = smoother.mask[variable]
        k_constraints = mask.sum()
        idx = start_idx + np.nonzero(mask)[0][0]
        constraints = np.eye(k_constraints, k_params, idx)
        df_constraints = self.edf[idx : idx + k_constraints].sum()

        return self.wald_test(constraints, df_constraints=df_constraints)

    def _hat_weights(self, observed, scale=None, warn=True):
        observed = observed and self._observed_cov
        return super()._hat_weights(observed, scale=scale, warn=warn)

    def _inverse_information(self, wexog):
        # the information matrix includes the penalty, as in the hat matrix
        return self.normalized_cov_params * self.scale

    def get_hat_matrix_diag(self, observed=True, _axis=1, _warn=True):
        """
        Compute the diagonal of the hat matrix

        Parameters
        ----------
        observed : bool, optional
            If true, then observed hessian is used in the hat matrix
            computation. If false, then the expected hessian is used.
            In the case of a canonical link function both are the same.
            This is only relevant for models that implement both observed
            and expected Hessian, which is currently only GLM. Other
            models only use the observed Hessian. After a fit with
            ``method="pirls"`` the expected hessian is used in both cases.

            .. versionchanged:: 0.16.0

               Weights of the observed hessian that are zero up to rounding
               are set to zero. If some weights are negative, which some
               non-canonical links, for example the log link of the
               Gaussian family, give for observations far from the mean, the
               expected hessian is used with a ``SpecificationWarning``, as
               in ``GLMResults.get_hat_matrix_diag``. This also applies to
               ``edf``, which is computed when the model is fit, and to
               ``hat_matrix_diag``, for which ``GLMGam.fit`` issues the
               warning once. Before, these were nan.
        _axis : int, optional
            This is mainly for internal use. By default it returns the usual
            diagonal of the hat matrix. If _axis is zero, then the result
            corresponds to the effective degrees of freedom, ``edf`` for each
            column of exog.
        _warn : bool, optional
            This is for internal use. If false, then no warning is issued
            when the expected hessian replaces the observed hessian.

        Returns
        -------
        hat_matrix_diag : ndarray
            The diagonal of the hat matrix computed from the observed
            or expected hessian.
        """
        weights, _ = self._hat_weights(observed, scale=self.scale, warn=_warn)
        wexog = np.sqrt(weights)[:, None] * self.model.exog

        # we can use inverse hessian directly instead of computing it from
        # WLS/IRLS as in GLM

        # TODO: does `normalized_cov_params * scale` work in all cases?
        # this avoids recomputing hessian, check when used for other models.
        hess_inv = self.normalized_cov_params * self.scale
        # this is in GLM equivalent to the more generic and direct
        # hess_inv = np.linalg.inv(-self.model.hessian(self.params))
        hd = (wexog * hess_inv.dot(wexog.T).T).sum(axis=_axis)
        return hd

    # GLMGam.fit warns if the expected information replaces the observed one
    @cache_readonly
    def edf(self):
        return self.get_hat_matrix_diag(_axis=0, _warn=False)

    @cache_readonly
    def hat_matrix_trace(self):
        return self.hat_matrix_diag.sum()

    @cache_readonly
    def hat_matrix_diag(self):
        return self.get_hat_matrix_diag(observed=True, _warn=False)

    @cache_readonly
    def gcv(self):
        # n * deviance / (n - edf)**2, n * SSR / (n - edf)**2 for the Gaussian
        # family; frequency weights count observations
        nobs = self.model.wnobs
        return np.divide(nobs * self.deviance, (nobs - self.hat_matrix_trace) ** 2)

    @cache_readonly
    def cv(self):
        # hat_matrix_diag is the leverage of all freq_weights copies of an
        # observation, leaving one out uses the leverage of one copy
        freq = self.model.freq_weights
        leverage = self.hat_matrix_diag / freq
        cv_ = (freq * (self.resid_pearson / (1.0 - leverage)) ** 2).sum()
        cv_ /= self.model.wnobs
        return cv_


class GLMGamResultsWrapper(GLMResultsWrapper):
    _attrs = {
        "edf": "columns",
        "hat_matrix_diag": "rows",
    }
    _wrap_attrs = wrap.union_dicts(GLMResultsWrapper._wrap_attrs, _attrs)


wrap.populate_wrapper(GLMGamResultsWrapper, GLMGamResults)


def _match_smoother(func, endog, smoother):
    """
    Match the rows of the data of a smoother to the index of endog

    Parameters
    ----------
    func : str
        The name of the model, for the messages.
    endog : array_like
        The endog given to the model.
    smoother : AdditiveGamSmoother
        The smoother, whose data can be a pandas object.

    Returns
    -------
    AdditiveGamSmoother
        A copy of `smoother` with its rows in the order of `endog` if they
        are matched to another order, else `smoother`.
    """
    labels = getattr(smoother, "_row_labels", None)
    if labels is None or len(labels) != len(endog):
        return smoother
    position = np.arange(len(labels))
    rows = _match_extra_rows(
        func, endog, {"smoother": pd.Series(position, index=labels)}
    )["smoother"]
    rows = np.asarray(rows)
    return smoother if np.array_equal(rows, position) else smoother._take_rows(rows)


class GLMGam(PenalizedMixin, GLM):
    """
    Generalized Additive Models (GAM)

    This inherits from `GLM`.

    Warning: Not all inherited methods might take correctly account of the
    penalization. Not all options including offset and exposure have been
    verified yet.

    Parameters
    ----------
    endog : array_like
        The response variable.
    exog : array_like, optional
        These explanatory variables are treated as linear. The model in
        this case is a partial linear model. If None, the model does not
        include a linear part.
    smoother : instance of additive smoother class
        Examples of smoother instances include Bsplines or CyclicCubicSplines.

        .. deprecated:: 0.16.0

           The smoother of a Series or DataFrame is paired
           with endog by position, with a
           ``LabelMatchingWarning`` where matching by label would change the
           result. After statsmodels 0.18 is released, it is matched by label,
           as it is now with the option ``future.match_labels``.
    alpha : float or sequence of float, optional
        Penalization weights for smooth terms. The length of the sequence
        needs to be the same as the number of smooth terms in the
        ``smoother``. A float is used for all smooth terms.
    family : family class instance, optional
        See GLM.
    offset : array_like, optional
        See GLM.
    exposure : array_like, optional
        See GLM.
    missing : str, optional
        Missing value handling is not supported in this class, and the
        value must be 'none'.
    **kwargs
        Extra keywords are used in call to the super classes.

    Notes
    -----
    Status: experimental. This has full unit test coverage for the core
    results with Gaussian and Poisson (without offset and exposure). Other
    options and additional results might not be correctly supported yet.
    (User specified var or freq weights are most likely not correct for all
    results.)
    """

    _results_class = GLMGamResults
    _results_class_wrapper = GLMGamResultsWrapper

    def __init__(
        self,
        endog,
        exog=None,
        smoother=None,
        alpha=0,
        family=None,
        offset=None,
        exposure=None,
        missing="none",
        **kwargs,
    ):

        # TODO: check usage of hasconst
        hasconst = kwargs.get("hasconst", None)
        xnames_linear = None
        mgr = FormulaManager()
        model_spec = mgr.get_model_spec(exog, optional=True)
        if model_spec:
            self.model_spec_linear = model_spec
            xnames_linear = list(self.model_spec_linear.column_names)

        is_pandas = _is_using_pandas(exog, None)

        # TODO: handle data is experimental, see #5469
        # This is a bit wasteful because we need to `handle_data twice`
        self.data_linear = self._handle_data(endog, exog, missing, hasconst)
        if xnames_linear is None:
            xnames_linear = self.data_linear.xnames
        if exog is not None:
            exog_linear = self.data_linear.exog
            k_exog_linear = exog_linear.shape[1]
        else:
            exog_linear = None
            k_exog_linear = 0
        self.k_exog_linear = k_exog_linear
        # We need exog_linear for k-fold cross validation
        # TODO: alternative is to take columns from combined exog
        self.exog_linear = exog_linear

        self.smoother = smoother = _match_smoother(type(self).__name__, endog, smoother)
        self.k_smooths = smoother.k_variables
        self.alpha = self._check_alpha(alpha)
        penal = MultivariateGamPenalty(
            smoother, alpha=self.alpha, start_idx=k_exog_linear
        )
        kwargs.pop("penal", None)
        if exog_linear is not None:
            exog = np.column_stack((exog_linear, smoother.basis))
        else:
            exog = smoother.basis

        if xnames_linear is None:
            xnames_linear = []
        xnames = xnames_linear + self.smoother.col_names

        if is_pandas and exog_linear is not None:
            # we a dataframe so we can get a PandasData instance for wrapping
            exog = pd.DataFrame(exog, index=self.data_linear.row_labels, columns=xnames)

        super().__init__(
            endog,
            exog=exog,
            family=family,
            offset=offset,
            exposure=exposure,
            penal=penal,
            missing=missing,
            **kwargs,
        )

        if not is_pandas:
            # set exog nanmes if not given by pandas DataFrame
            self.exog_names[:] = xnames

        # TODO: the generic data handling might attach the model_spec from the
        #       linear part, but this is incorrect for the full model and
        #       causes problems in wald_test_terms

        if hasattr(self.data, "model_spec"):
            del self.data.model_spec

    def _check_alpha(self, alpha):
        """
        Check and convert alpha to required list format

        Parameters
        ----------
        alpha : scalar, list or array_like
            penalization weight

        Returns
        -------
        alpha : list
            penalization weight, list with length equal to the number of
            smooth terms
        """
        if not isinstance(alpha, Iterable):
            alpha = [alpha] * len(self.smoother.smoothers)
        elif not isinstance(alpha, list):
            # we want alpha to be a list
            alpha = list(alpha)
        return alpha

    def fit_constrained(self, constraints, start_params=None, **fit_kwds):
        """Constrained fitting is unavailable for GLMGam.

        Parameters
        ----------
        constraints : str, list of str or tuple
            Linear equality constraints as accepted by GLM.
        start_params : array_like, optional
            Starting values in the original parameter space.
        **fit_kwds
            Options for the constrained fit.

        Raises
        ------
        NotImplementedError
            Always raised, including with zero smoothing weights. The
            inherited GLM method cannot reconstruct the GAM with a
            transformed design or transform the spline penalty.

        Notes
        -----
        .. versionchanged:: 0.16.0
           Raise a descriptive error when constrained fitting is requested.
        """
        raise NotImplementedError("fit_constrained is not supported for GLMGam")

    def fit_regularized(
        self,
        method="elastic_net",
        alpha=0.0,
        start_params=None,
        refit=False,
        opt_method="bfgs",
        **kwargs,
    ):
        r"""
        Return a fit with a ridge or L1 penalty added to the smoothing penalty

        Only the ridge fit, ``method="elastic_net"`` with ``L1_wt=0``, and
        the L1 fit with ``method="l1_slsqp"`` are available.

        Parameters
        ----------
        method : {"elastic_net", "l1_slsqp"}, optional
            "elastic_net" with ``L1_wt=0`` is the ridge fit, and "l1_slsqp"
            is the L1 fit. "elastic_net" with ``L1_wt`` greater than 0, the
            default, is not available.
        alpha : float or array_like, optional
            The weight of the ridge or L1 penalty. If a scalar, the same
            weight applies to all parameters, including the coefficients of
            the smooth terms. If a vector, it must have the same length as
            `params`. The default is 0, which gives the estimates of ``fit``.
        start_params : array_like, optional
            Starting values for `params`.
        refit : bool, optional
            ``refit=True`` is not available with ``method="l1_slsqp"``. The
            ridge fit ignores `refit`.
        opt_method : str, optional
            The method of ``scipy.optimize.minimize`` used for the ridge fit.
        **kwargs
            Options of the fit, ``L1_wt`` and, for "l1_slsqp", the options of
            the solver. See
            :meth:`statsmodels.genmod.generalized_linear_model.GLM.fit_regularized`.

        Returns
        -------
        RegularizedResultsWrapper
            The penalized estimates in a ``RegularizedResults`` instance.

        Raises
        ------
        NotImplementedError
            For "elastic_net" with ``L1_wt`` greater than 0 and for
            ``refit=True`` with "l1_slsqp". These fits need models with a
            subset of the columns of ``exog``, which cannot be built for a
            GAM.

        Notes
        -----
        The function that is minimized combines the smoothing penalty of the
        model with the ridge or the L1 penalty:

        .. math::

            -(loglike - penalty)/n + alpha*((1-L1\_wt)*|params|_2^2/2
            + L1\_wt*|params|_1)

        where ``loglike`` is the log-likelihood of GLM with a scale of 1,
        ``penalty`` is the smoothing penalty that ``fit`` uses, the quadratic
        form of `params` in the penalty matrix of the smooth terms (for each
        term, its smoothing weight times ``cov_der2`` of its smoother), and
        ``n`` is the sum of ``freq_weights``. ``L1_wt`` is 0 for the ridge
        fit and 1 for "l1_slsqp".

        .. versionchanged:: 0.16.0

           "elastic_net" with ``L1_wt`` greater than 0 and ``refit=True``
           with "l1_slsqp" raise ``NotImplementedError``. Before, they raised
           ``AttributeError``.
        """
        # The same choice of the algorithm as in GLM.fit_regularized
        coord_descent = method == "elastic_net" and kwargs.get("L1_wt", 1) != 0
        if coord_descent or (method == "l1_slsqp" and refit):
            raise NotImplementedError(
                "fit_regularized of GLMGam supports only the ridge fit, "
                'method="elastic_net" with L1_wt=0, and method="l1_slsqp" '
                "without refit. The other fits need models with a subset of "
                "the columns of exog, which cannot be built for a GAM."
            )
        return super().fit_regularized(
            method=method,
            alpha=alpha,
            start_params=start_params,
            refit=refit,
            opt_method=opt_method,
            **kwargs,
        )

    def fit(
        self,
        start_params=None,
        maxiter=1000,
        method="pirls",
        tol=1e-8,
        scale=None,
        cov_type="nonrobust",
        cov_kwds=None,
        use_t=None,
        full_output=True,
        disp=False,
        max_start_irls=3,
        **kwargs,
    ):
        """
        Estimate parameters and create instance of GLMGamResults class

        Most parameters are the same as for GLM and are only used to
        create the results instance.

        Parameters
        ----------
        start_params : array_like, optional
            Initial guess of the solution for the loglikelihood
            maximization. If None, then the default for ``method="pirls"``
            uses the family-specific starting mu, otherwise it is passed
            through to the underlying optimizer.
        maxiter : int, optional
            Maximum number of iterations. Default is 1000.
        method : str, optional
            The special optimization method is "pirls" which uses a
            penalized version of IRLS. This is the default. Other methods
            are gradient optimizers as used in
            base.model.LikelihoodModel.fit that are called on the
            penalized log-likelihood.
        tol : float, optional
            Convergence tolerance for "pirls". Default is 1e-8.
        scale : str or float, optional
            `scale` can be 'X2', 'dev', or a float. See GLM.fit for details.
        cov_type : str, optional
            The type of parameter estimate covariance matrix to compute.
        cov_kwds : dict-like, optional
            Extra arguments for calculating the covariance of the parameter
            estimates.
        use_t : bool, optional
            If True, the Student t-distribution is used for inference.
        full_output : bool, optional
            Set to True to have all available output in the Results
            object's mle_retvals attribute. Not used if method is "pirls".
        disp : bool, optional
            Set to True to print convergence messages. Not used if method
            is "pirls".
        max_start_irls : int, optional
            The number of PIRLS iterations used to obtain starting values
            for gradient optimization. Only relevant if `method` is set to
            something other than "pirls".
        **kwargs
            Additional keyword arguments used in the call to the
            underlying optimizer.

        Returns
        -------
        res : instance of wrapped GLMGamResults

        Notes
        -----
        .. versionchanged:: 0.16.0

           PIRLS, and with it ``select_penweight``, weights the observations
           of a Binomial model with counts, ``endog`` with the columns
           successes and failures, by the number of trials. Before, the
           penalization was too strong relative to the data, ``bse``, ``edf``
           and ``scale`` were wrong, and so were the estimates if the number
           of trials differed between the observations.

        .. versionchanged:: 0.16.0

           PIRLS now checks the latest change in deviance rather than the
           previous change. This can affect the number of iterations, the
           convergence flag and the fitted estimates.

           The hat matrix and ``edf`` of a fit with PIRLS use the expected
           hessian, on which the covariance of the parameters is based.
           Before, they combined it with the observed hessian, which gave
           wrong values for non-canonical link functions, see
           ``GLMGamResults``. With the other methods, if some weights of the
           observed hessian are negative, then the expected hessian is used
           and a ``SpecificationWarning`` is issued. Before, ``edf``,
           ``df_model`` and ``scale`` were nan with any method.

           Perfect separation or prediction, where the fitted mean equals
           ``endog``, gives a ``PerfectSeparationWarning`` and the results,
           as in GLM. Before, PIRLS, which also gives the start values of
           the other methods, raised ``PerfectSeparationError``.
        """
        # TODO: temporary hack to remove attribute
        # formula also might be attached which in inherited from_formula
        # causes problems in predict
        if hasattr(self, "formula"):
            self.formula_linear = self.formula
            del self.formula

        # TODO: alpha not allowed yet, but is in `_fit_pirls`
        # alpha = self._check_alpha()

        if method.lower() in ["pirls", "irls"]:
            res = self._fit_pirls(
                self.alpha,
                start_params=start_params,
                maxiter=maxiter,
                tol=tol,
                scale=scale,
                cov_type=cov_type,
                cov_kwds=cov_kwds,
                use_t=use_t,
                **kwargs,
            )
        else:
            if max_start_irls > 0 and (start_params is None):
                res = self._fit_pirls(
                    self.alpha,
                    start_params=start_params,
                    maxiter=max_start_irls,
                    tol=tol,
                    scale=scale,
                    cov_type=cov_type,
                    cov_kwds=cov_kwds,
                    use_t=use_t,
                    **kwargs,
                )
                start_params = res.params
                del res
            res = super().fit(
                start_params=start_params,
                maxiter=maxiter,
                method=method,
                tol=tol,
                scale=scale,
                cov_type=cov_type,
                cov_kwds=cov_kwds,
                use_t=use_t,
                full_output=full_output,
                disp=disp,
                max_start_irls=0,
                **kwargs,
            )
        # edf, and with it df_model, df_resid and the scale estimate, does not
        # warn when it uses the expected information, so warn once here
        if res._hat_weights(True, warn=False)[1]:
            warnings.warn(
                "Some weights of the observed information are negative, which "
                "the link function gives for observations far from the mean. "
                "The expected information is used instead for the hat matrix "
                "and the effective degrees of freedom, edf, and so for "
                "df_model, df_resid and the scale estimate.",
                SpecificationWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        return res

    # pag 165 4.3 # pag 136 PIRLS
    def _fit_pirls(
        self,
        alpha,
        start_params=None,
        maxiter=100,
        tol=1e-8,
        scale=None,
        cov_type="nonrobust",
        cov_kwds=None,
        use_t=None,
    ):
        """
        Fit model with penalized reweighted least squares

        Parameters
        ----------
        alpha : list of float
            Penalization weights for smooth terms, one per smooth term.
        start_params : array_like, optional
            Initial guess of the solution. If None, then the family
            specific ``starting_mu`` is used to initialize the fit.
        maxiter : int, optional
            Maximum number of PIRLS iterations. Default is 100.
        tol : float, optional
            Convergence tolerance. Default is 1e-8.
        scale : str or float, optional
            `scale` can be 'X2', 'dev', or a float. See GLM.fit for
            details.
        cov_type : str, optional
            The type of parameter estimate covariance matrix to compute.
        cov_kwds : dict-like, optional
            Extra arguments for calculating the covariance of the
            parameter estimates.
        use_t : bool, optional
            If True, the Student t-distribution is used for inference.

        Returns
        -------
        res : instance of GLMGamResultsWrapper
            The wrapped results of the PIRLS fit.
        """
        # TODO: this currently modifies several attributes
        # self.scale, self.scaletype, self.mu, self.weights
        # self.data_weights,
        # several of those might not be necessary, e.g., mu and weights

        # alpha = alpha * len(y) * self.scale / 100
        # TODO: we need to rescale alpha
        endog = self.endog
        wlsexog = self.exog  # smoother.basis
        spl_s = self.penal.penalty_matrix(alpha=alpha)

        nobs, n_columns = wlsexog.shape

        # prior weights of GLM, freq_weights * var_weights, and the number of
        # trials of a binomial model
        self.data_weights = self.iweights * self.n_trials

        self.scaletype = scale
        # TODO: check default scale types
        # self.scaletype = 'dev'
        # during iteration
        self.scale = 1

        if start_params is None:
            mu = self.family.starting_mu(endog)
            lin_pred = self.family.predict(mu)
        else:
            lin_pred = np.dot(wlsexog, start_params) + self._offset_exposure
            mu = self.family.fitted(lin_pred)
        dev = self.family.deviance(endog, mu)

        history = dict(params=[None, start_params], deviance=[np.inf, dev])
        converged = False
        criterion = history["deviance"]
        # This special case is used to get the likelihood for a specific
        # params vector.
        if maxiter == 0:
            mu = self.family.fitted(lin_pred)
            self.scale = self.estimate_scale(mu)
            wls_results = lm.RegressionResults(self, start_params, None)
            iteration = 0

        for iteration in range(maxiter):

            # TODO: is this equivalent to point 1 of page 136:
            # w = 1 / (V(mu) * g'(mu))  ?
            self.weights = self.data_weights * self.family.weights(mu)

            # TODO: is this equivalent to point 1 of page 136:
            # z = g(mu)(y - mu) + X beta  ?
            wlsendog = (
                lin_pred
                + self.family.link.deriv(mu) * (endog - mu)
                - self._offset_exposure
            )

            # this defines the augmented matrix point 2a on page 136
            wls_results = penalized_wls(wlsendog, wlsexog, spl_s, self.weights)
            lin_pred = np.dot(wlsexog, wls_results.params).ravel()
            lin_pred += self._offset_exposure
            mu = self.family.fitted(lin_pred)

            # We do not need to update scale in GLM/LEF models
            # We might need it in dispersion models.
            # self.scale = self.estimate_scale(mu)
            history = self._update_history(wls_results, mu, history)

            if endog.squeeze().ndim == 1 and np.allclose(mu - endog, 0):
                msg = (
                    "Perfect separation or prediction detected, "
                    "parameter may not be identified"
                )
                warnings.warn(
                    msg,
                    category=PerfectSeparationWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )

            # TODO need atol, rtol
            # History starts with infinity and the initial deviance.
            converged = _check_convergence(criterion, iteration + 1, tol, 0)
            if converged:
                break
        self.mu = mu
        self.scale = self.estimate_scale(mu)
        glm_results = GLMGamResults(
            self,
            wls_results.params,
            wls_results.normalized_cov_params,
            self.scale,
            cov_type=cov_type,
            cov_kwds=cov_kwds,
            use_t=use_t,
            observed_cov=False,
        )

        glm_results.method = "PIRLS"
        history["iteration"] = iteration + 1
        glm_results.fit_history = history
        glm_results.converged = converged

        return GLMGamResultsWrapper(glm_results)

    def _grid_log_alpha(self, fun, log_alpha_scale):
        """
        Find the log(alpha) with the smallest value of fun on a grid

        The grid first moves all smooths together and then one smooth after
        the other, with the best values of the others.
        """
        directions = [np.ones(self.k_smooths)]
        if self.k_smooths > 1:
            directions.extend(np.eye(self.k_smooths))

        best, value = log_alpha_scale, np.inf
        for direction in directions:
            # the smooths of this direction start from their scale alpha
            base = np.where(direction, log_alpha_scale, best)
            for step in np.linspace(-12, 16, 15):
                log_alpha = base + step * direction
                value_ = fun(log_alpha)
                if value_ < value:
                    best, value = log_alpha, value_
        return best

    def select_penweight(
        self,
        criterion="aic",
        start_params=None,
        start_model_params=None,
        method="basinhopping",
        **fit_kwds,
    ):
        """
        Find alpha by minimizing results criterion

        The objective for the minimization can be results attributes like
        ``gcv``, ``aic`` or ``bic`` where the latter are based on effective
        degrees of freedom.

        Warning: In many case the optimization might converge to a local
        optimum or near optimum. Different start_params or using a global
        optimizer is recommended, default is basinhopping.

        Parameters
        ----------
        criterion : str, optional
            name of results attribute to be minimized.
            Default is 'aic', other options are 'gcv', 'cv' or 'bic'. For
            families with a fixed scale, such as Poisson and binomial, 'aic'
            is the unbiased risk criterion, ``deviance + 2 * edf`` up to a
            constant, and 'gcv' is the generalized cross-validation
            criterion of the deviance, see ``GLMGamResults``.
        start_params : float or array_like, optional
            starting values of alpha, a float is used for every smooth. The
            minimization is with respect to ``log(alpha)``. If not given, the
            search starts from the best alpha of a grid, see Notes.
        start_model_params : array_like, optional
            starting parameter for the ``model._fit_pirls``.
        method : {"basinhopping", "nm", "minimize"}, optional
            'basinhopping' and 'nm' directly use the underlying scipy.optimize
            functions `basinhopping` and `fmin`. 'minimize' provides access
            to the high level interface, `scipy.optimize.minimize`, with its
            default method, which is BFGS unless ``bounds`` or
            ``constraints`` are given in ``fit_kwds``. The method of
            `minimize` cannot be chosen: a ``method`` keyword is this
            argument and cannot be passed in ``fit_kwds``.
        **fit_kwds
            additional keyword arguments will be used in the call to the
            scipy optimizer. Which keywords are supported depends on the
            scipy optimization function. For "basinhopping", the random
            displacements use the global ``RandomState`` of NumPy unless `rng`
            or `seed` is given.

        Returns
        -------
        alpha : ndarray
            penalization parameter found by minimizing the criterion.
            Note that this can be only a local (near) optimum. For
            "basinhopping", it is the alpha with the smallest criterion of all
            fits in `history`, which can differ from the optimizer's result
            ``fit_res.x``, see Notes. Each alpha is at most ``exp(20)`` times
            the scale alpha.
        fit_res : tuple or OptimizeResult
            results returned by the scipy optimization routine, a tuple for
            "nm" and an OptimizeResult otherwise. The parameters in the
            optimization problem are `log(alpha)`
        history : dict
            history of calls to pirls and contains alpha, the fit
            criterion and the parameters to which pirls converged to for the
            given alpha, in the order of the fits. The fits of the grid are
            first if `start_params` is not given.

        Notes
        -----
        In the test cases Nelder-Mead and bfgs often converge to local optima,
        see also https://github.com/statsmodels/statsmodels/issues/5381.

        This does not use any analytical derivatives for the criterion
        minimization.

        `scipy.optimize.basinhopping` keeps the result of a local minimization
        only if the minimizer reports success, and Nelder-Mead stops after
        100 iterations by default here. A local minimization that reaches a
        smaller criterion but stops at the iteration limit is not part of
        ``fit_res``, so the alpha with the smallest criterion of all fits is
        returned instead.

        The scale alpha of a smooth is the alpha at which alpha times its
        penalty matrix has the same mean diagonal as ``X'WX``, both on the
        columns of the smooth with a nonzero penalty, with the weights W at the
        starting values of the iterations. A smooth whose penalty matrix is
        zero has a scale alpha of 1.

        The criterion can have several minima and flat parts, and a search
        that starts on a flat part does not leave it. Without `start_params`,
        the criterion is first evaluated on a grid of 15 values between
        ``exp(-12)`` and ``exp(16)`` times the scale alpha: with the same
        factor for every smooth, and then for one smooth after the other with
        the best values of the others. The search starts from the best alpha
        of the grid. This needs 15 fits for one smooth and ``15 * (k + 1)``
        fits for k smooths. With `start_params`, there is no grid.

        Each alpha is limited to ``exp(20)`` times the scale alpha. There the
        penalty is much larger than ``X'WX`` and the smooth is fully
        penalized, and much larger alpha make the penalized fit lose
        precision, which can give a wrong criterion.

        .. versionchanged:: 0.16.0

           With "basinhopping", the alpha with the smallest criterion of all
           fits is returned. Before, the optimizer's result was returned even
           if an earlier fit had a smaller criterion. Without `start_params`,
           the search starts from the best alpha of a grid, and each alpha is
           limited to ``exp(20)`` times the scale alpha. Before, the search
           started from alpha equal to 1, and alpha was not limited.
           The criterion ``gcv`` of the results is the generalized
           cross-validation criterion of the deviance, see
           ``GLMGamResults``. Before, for the Gaussian family it penalized
           the effective degrees of freedom more, and ``criterion="gcv"``
           selected more smoothing, or the same. For families with a fixed
           scale, such as Poisson and binomial, it selected the most
           smoothing whatever the data.

        .. versionchanged:: 0.16.0

           With a link that is not in ``family.safe_links``, each fit of the
           search starts from the default starting values, not from the
           parameters of the previous alpha. Before, the search could stop
           with a ``MissingDataError``, or return an alpha whose criterion
           was computed from a fit with a negative mean, for example with the
           default link of the Gamma family.

        Status: experimental, It is possible that defaults change if there
        is a better way to find a global optimum. API (e.g., type of return)
        might also change.
        """
        # copy attributes that are changed, so we can reset them; a model
        # that was not fit has no scale
        has_scale = hasattr(self, "scale")
        scale_keep = getattr(self, "scale", None)
        scaletype_keep = self.scaletype
        alpha_keep = copy.copy(self.alpha)

        # scale alpha: alpha times the penalty matrix of a smooth has the same
        # mean diagonal as X'WX, on its columns with a nonzero penalty, at the
        # starting mu of pirls
        mu = self.family.starting_mu(self.endog)
        weights = self.iweights * self.n_trials * self.family.weights(mu)
        xwx_diag = np.einsum("ij,i,ij->j", self.exog, weights, self.exog)
        log_alpha_scale = np.zeros(self.k_smooths)
        for i, smoother in enumerate(self.smoother.smoothers):
            s_diag = np.diag(smoother.cov_der2)
            penalized = s_diag > 0
            if penalized.any():
                xwx_i = xwx_diag[self.penal.mask[i]][penalized]
                log_alpha_scale[i] = np.log(xwx_i.mean() / s_diag[penalized].mean())
        log_alpha_max = log_alpha_scale + 20

        history = {}
        history["alpha"] = []
        history["params"] = [start_model_params]
        history["criterion"] = []
        safe_link = isinstance(self.family.link, tuple(self.family.safe_links))

        def fun(p):
            a = np.exp(np.minimum(p, log_alpha_max))
            start = history["params"][-1]
            if history["alpha"] and not safe_link:
                # The mean at the params of the previous alpha can be invalid,
                # for example negative with an inverse link, and then the
                # iterations diverge. Use the default starting values.
                start = None
            res_ = self._fit_pirls(start_params=start, alpha=a)
            history["alpha"].append(a)
            history["params"].append(np.asarray(res_.params))
            value = getattr(res_, criterion)
            history["criterion"].append(value)
            return value

        if method == "nm":
            kwds = dict(full_output=True, maxiter=1000, maxfun=2000)
            kwds.update(fit_kwds)
        elif method == "basinhopping":
            kwds = dict(
                minimizer_kwargs={
                    "method": "Nelder-Mead",
                    "options": {"maxiter": 100, "maxfev": 500},
                },
                niter=10,
            )
            kwds.update(fit_kwds)
            kwds[BASINHOPPING_RNG] = _basinhopping_rng(
                kwds.pop("seed", None), kwds.pop("rng", None)
            )
        elif method == "minimize":
            kwds = fit_kwds
        else:
            raise ValueError("method not recognized")

        if start_params is None:
            start = self._grid_log_alpha(fun, log_alpha_scale)
        else:
            start = np.log(1e-20 + np.asarray(start_params))
            start = np.broadcast_to(start, (self.k_smooths,))

        if method == "nm":
            fit_res = optimize.fmin(fun, start, **kwds)
            opt = fit_res[0]
        elif method == "basinhopping":
            fit_res = optimize.basinhopping(fun, start, **kwds)
            opt = fit_res.x
            # basinhopping drops local minimizations that do not report
            # success, which can have the smallest criterion
            i_best = np.argmin(history["criterion"])
            if history["criterion"][i_best] < fit_res.fun:
                opt = np.log(history["alpha"][i_best])
        else:
            fit_res = optimize.minimize(fun, start, **kwds)
            opt = fit_res.x

        del history["params"][0]  # remove the model start_params

        alpha = np.exp(np.minimum(opt, log_alpha_max))

        # reset attributes that have or might have changed
        if has_scale:
            self.scale = scale_keep
        else:
            del self.scale
        self.scaletype = scaletype_keep
        self.alpha = alpha_keep

        return alpha, fit_res, history

    def select_penweight_kfold(
        self,
        alphas=None,
        cv_iterator=None,
        cost=None,
        k_folds=5,
        k_grid=11,
        rng=None,
    ):
        """
        Find alphas by k-fold cross-validation

        Warning: This estimates ``k_folds`` models for each point in the
            grid of alphas.

        Parameters
        ----------
        alphas : list of array_like, optional
            Grid of alpha values to search over, one array per smooth
            term. If None, a default grid is constructed, see Notes.
        cv_iterator : instance, optional
            instance of a cross-validation iterator, by default this is a
            KFold instance
        cost : callable, optional
            The cost function to evaluate the prediction error for the left out
            sample. This should take two arrays, the observed and the predicted
            values, and return one float. The default is the Euclidean norm of
            their difference divided by the number of observations.
        k_folds : int, optional
            number of folds if default Kfold iterator is used.
            This is ignored if ``cv_iterator`` is not None.
        k_grid : int, optional
            number of points in the default grid of alpha values for each
            smooth term. This is ignored if ``alphas`` is not None.
        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            If `rng` is None, a new ``Generator`` is created using fresh
            entropy from the operating system. If `rng` is an int or array
            of ints, a new ``Generator`` is created, seeded with `rng`. If
            `rng` is already a ``Generator`` or ``RandomState`` instance,
            that instance is used.

        Returns
        -------
        alpha_cv : tuple of float
            Best alpha in grid according to cross-validation, one for each
            smooth term
        res_cv : instance of MultivariateGAMCVPath
            The instance was used for cross-validation and holds the results

        Notes
        -----
        The default alphas are defined as
        ``alphas = [np.logspace(0, 7, k_grid) for _ in range(k_smooths)]``

        The models of the folds have the ``family``, ``var_weights``,
        ``freq_weights``, ``offset`` and ``exposure`` of this model, the last
        four restricted to the observations of the training sample. For a
        Binomial model with counts, ``cost`` compares proportions. `cost` is
        not weighted.

        .. versionchanged:: 0.16.0

           The models of the folds use the family, weights, offset and
           exposure of this model. Before, they were Gaussian models without
           weights, offset and exposure, so that the selected penalization of
           other models was that of a different model. The folds are also the
           same for all values of alpha.
        """

        if cost is None:

            def cost(x1, x2):
                return np.linalg.norm(x1 - x2) / len(x1)

        if alphas is None:
            alphas = [np.logspace(0, 7, k_grid) for _ in range(self.k_smooths)]

        if cv_iterator is None:
            cv_iterator = KFold(k_folds=k_folds, shuffle=True, rng=rng)

        gam_cv = MultivariateGAMCVPath(
            smoother=self.smoother,
            alphas=alphas,
            gam=partial(GLMGam, family=self.family),
            cost=cost,
            endog=self.endog,
            exog=self.exog_linear,
            cv_iterator=cv_iterator,
        )
        # endog of a Binomial model with counts is the proportion, the number
        # of trials becomes part of the var_weights
        data_kwds = {
            "var_weights": self.var_weights * self.n_trials,
            "freq_weights": self.freq_weights,
        }
        if self._has_offset or self._has_exposure:
            data_kwds["offset"] = self._offset_exposure
        gam_cv._data_kwds = data_kwds
        gam_cv_res = gam_cv.fit()

        return gam_cv_res.alpha_cv, gam_cv_res


class LogitGam(PenalizedMixin, Logit):
    """
    Generalized Additive model for discrete Logit

    This subclasses discrete_model Logit.

    Parameters
    ----------
    endog : array_like
        The response variable.
    smoother : instance of additive smoother class
        Examples of smoother instances include Bsplines or
        CyclicCubicSplines.

        .. deprecated:: 0.16.0

           The smoother of a Series or DataFrame is paired
           with endog by position, with a
           ``LabelMatchingWarning`` where matching by label would change the
           result. After statsmodels 0.18 is released, it is matched by label,
           as it is now with the option ``future.match_labels``.
    alpha : float or sequence of float
        Penalization weights for smooth terms. The length of the sequence
        needs to be the same as the number of smooth terms in the
        ``smoother``.
    *args
        Extra positional arguments used in call to the super classes.
    **kwargs
        Extra keywords used in call to the super classes.

    Notes
    -----
    Warning: not all inherited methods might take correctly account of the
    penalization, and this class has not been verified yet.
    """

    def __init__(self, endog, smoother, alpha, *args, **kwargs):
        if not isinstance(alpha, Iterable):
            alpha = np.array([alpha] * len(smoother.smoothers))

        self.smoother = smoother = _match_smoother(type(self).__name__, endog, smoother)
        self.alpha = alpha
        penal = MultivariateGamPenalty(smoother, alpha=alpha)

        super().__init__(endog, smoother.basis, *args, penal=penal, **kwargs)

    def fit_constrained(self, constraints, start_params=None, **fit_kwds):
        """Constrained fitting is unavailable for LogitGam.

        Parameters
        ----------
        constraints : str, list of str or tuple
            Linear equality constraints as accepted by Logit.
        start_params : array_like, optional
            Starting values in the original parameter space.
        **fit_kwds
            Options for the constrained fit.

        Raises
        ------
        NotImplementedError
            Always raised, including with zero smoothing weights. The
            inherited Logit method cannot reconstruct the GAM with a
            transformed design or transform the spline penalty.

        Notes
        -----
        .. versionchanged:: 0.16.0
           Raise a descriptive error when constrained fitting is requested.
        """
        raise NotImplementedError("fit_constrained is not supported for LogitGam")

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
        **kwargs,
    ):
        r"""
        Fit the model with an L1 penalty added to the smoothing penalty

        Parameters
        ----------
        start_params : array_like, optional
            Initial guess of the solution. The default is an array of zeros.
        method : {"l1", "l1_cvxopt_cp"}, optional
            The solver. "l1_cvxopt_cp" requires cvxopt.
        maxiter : int or "defined_by_method", optional
            Maximum number of iterations. "defined_by_method" uses 1000 for
            "l1" and 70 for "l1_cvxopt_cp".
        full_output : bool, optional
            Set to True to have all available output in the Results object's
            mle_retvals attribute.
        disp : bool, optional
            Set to True to print convergence messages.
        callback : callable, optional
            With ``method="l1"``, called as ``callback(xk)`` after each
            iteration, where ``xk`` are the current parameters.
        alpha : float or array_like, optional
            The non-negative weight of the L1 penalty. If a scalar, the same
            weight applies to all parameters, which are all coefficients of
            the smooth terms. If an array, it must have the same length as
            `params`. The default is 0, which gives the estimates of ``fit``.
        trim_mode : {"auto", "size", "off"}, optional
            If not "off", set to zero the parameters that would have been
            zero if the solver reached the minimum. See
            :meth:`statsmodels.discrete.discrete_model.Logit.fit_regularized`.
        auto_trim_tol : float, optional
            Tolerance used when `trim_mode` is "auto".
        size_trim_tol : float, optional
            Tolerance used when `trim_mode` is "size".
        qc_tol : float, optional
            Issue a ConvergenceWarning and do not allow the auto trim when
            the optimality conditions are violated by this much.
        **kwargs
            Options of the solver, see
            :meth:`statsmodels.discrete.discrete_model.Logit.fit_regularized`.

        Returns
        -------
        L1BinaryResultsWrapper
            The results of the penalized fit.

        Notes
        -----
        The function that is minimized combines the smoothing penalty of the
        model with the L1 penalty:

        .. math::

            -loglike + penalty + \sum_k alpha_k |params_k|

        where ``loglike`` is the log-likelihood of Logit and ``penalty`` is
        the smoothing penalty that ``fit`` uses, the quadratic form of
        `params` in the penalty matrix of the smooth terms (for each term,
        its smoothing weight times ``cov_der2`` of its smoother). The L1
        penalty shrinks each coefficient of the spline bases, and it does
        not select whole smooth terms.
        """
        return super().fit_regularized(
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
            **kwargs,
        )


def penalized_wls(endog, exog, penalty_matrix, weights):
    """
    Weighted least squares with quadratic penalty

    Parameters
    ----------
    endog : ndarray
        response or endogenous variable
    exog : ndarray
        design matrix, matrix of exogenous or explanatory variables
    penalty_matrix : ndarray, 2-Dim square
        penalty matrix for quadratic penalization. Note, the penalty_matrix
        is multiplied by two to match non-pirls fitting methods.
    weights : ndarray
        weights for WLS

    Returns
    -------
    results : Results instance of WLS
    """
    y, x, s = endog, exog, penalty_matrix
    # TODO: I do not understand why I need 2 * s
    aug_y, aug_x, aug_weights = make_augmented_matrix(y, x, 2 * s, weights)
    wls_results = lm.WLS(aug_y, aug_x, aug_weights).fit()
    # TODO: use MinimalWLS during iterations, less overhead
    # However, MinimalWLS does not return normalized_cov_params
    #   which we need at the end of the iterations
    # call would be
    # wls_results = reg_tools._MinimalWLS(aug_y, aug_x, aug_weights).fit()
    wls_results.params = wls_results.params.ravel()

    return wls_results


def make_augmented_matrix(endog, exog, penalty_matrix, weights):
    """
    Augment endog, exog and weights with stochastic restriction matrix

    Parameters
    ----------
    endog : ndarray
        response or endogenous variable
    exog : ndarray
        design matrix, matrix of exogenous or explanatory variables
    penalty_matrix : ndarray, 2-Dim square
        penalty matrix for quadratic penalization
    weights : ndarray
        weights for WLS

    Returns
    -------
    endog_aug : ndarray
        augmented response variable
    exog_aug : ndarray
        augmented design matrix
    weights_aug : ndarray
        augmented weights for WLS
    """
    (
        y,
        x,
        s,
    ) = (
        endog,
        exog,
        penalty_matrix,
    )
    nobs = x.shape[0]

    rs = matrix_sqrt(s)
    x1 = np.vstack([x, rs])  # augmented x
    n_samp1es_x1 = x1.shape[0]

    y1 = np.array([0.0] * n_samp1es_x1)  # augmented y
    y1[:nobs] = y

    id1 = np.array([1.0] * rs.shape[0])
    w1 = np.concatenate([weights, id1])

    return y1, x1, w1


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "PerfectSeparationError": (
            "statsmodels.tools.sm_exceptions:PerfectSeparationError"
        ),
    },
)
