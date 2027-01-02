"""
Influence and Outlier Measures

Created on Sun Jan 29 11:16:09 2012

Author: Josef Perktold
License: BSD-3
"""

from statsmodels.compat.python import lzip

import warnings

import numpy as np

from statsmodels.graphics._regressionplots_doc import _plot_influence_doc
from statsmodels.regression.linear_model import OLS, WLS
from statsmodels.stats.multitest import multipletests
from statsmodels.tools._decorators import _returns_python_scalars, cache_readonly
from statsmodels.tools._lstsq import default_rcond
from statsmodels.tools._validation import array_like, int_like, is_int_like
from statsmodels.tools.docstring_helpers import Appender
from statsmodels.tools.sm_exceptions import (
    SingularMatrixWarning,
    SpecificationWarning,
    _stacklevel_outside_statsmodels,
)
from statsmodels.tools.tools import maybe_unwrap_results

# outliers test convenience wrapper


def outlier_test(
    model_results, method="bonf", alpha=0.05, labels=None, order=False, cutoff=None
):
    """
    Outlier Tests for RegressionResults instances

    .. versionchanged:: 0.16.0

       WLS results are supported. They raised an AttributeError because
       they had no ``get_influence`` method.

    Parameters
    ----------
    model_results : RegressionResults
        Linear model results, for example of OLS or WLS. The results instance
        must have a ``get_influence`` method that returns an ``OLSInfluence``
        instance, as OLS and WLS results do. GLS results do not have it.
    method : str, optional
        - `bonferroni` : one-step correction
        - `sidak` : one-step correction
        - `holm-sidak` :
        - `holm` :
        - `simes-hochberg` :
        - `hommel` :
        - `fdr_bh` : Benjamini/Hochberg
        - `fdr_by` : Benjamini/Yekutieli
        See `statsmodels.stats.multitest.multipletests` for details.
    alpha : float, optional
        familywise error rate
    labels : None or array_like, optional
        If `labels` is not None, then it will be used as index to the
        returned pandas DataFrame. See also Returns below
    order : bool, optional
        Whether or not to order the results by the absolute value of the
        studentized residuals. If labels are provided they will also be sorted.
    cutoff : None or float in [0, 1], optional
        If cutoff is not None, then the return only includes observations with
        multiple testing corrected p-values strictly below the cutoff. The
        returned array or dataframe can be empty if there are no outlier
        candidates at the specified cutoff.

    Returns
    -------
    table : ndarray or DataFrame
        Returns either an ndarray or a DataFrame if labels is not None.
        Will attempt to get labels from model_results if available. The
        columns are the Studentized residuals, the unadjusted p-value,
        and the corrected p-value according to method.

    Notes
    -----
    The unadjusted p-value is stats.t.sf(abs(resid), df) where
    df = df_resid - 1.
    """
    from scipy import stats  # lazy import

    if labels is None:
        labels = getattr(model_results.model.data, "row_labels", None)
    infl = getattr(model_results, "get_influence", None)
    if infl is None:
        results = maybe_unwrap_results(model_results)
        raise AttributeError(
            f"model_results object {results.__class__.__name__} does not have a "
            "get_influence "
            "method."
        )
    resid = infl().resid_studentized_external
    if order:
        idx = np.abs(resid).argsort()[::-1]
        resid = resid[idx]
        if labels is not None:
            labels = np.asarray(labels)[idx]
    df = model_results.df_resid - 1
    unadj_p = stats.t.sf(np.abs(resid), df) * 2
    adj_p = multipletests(unadj_p, alpha=alpha, method=method)

    data = np.c_[resid, unadj_p, adj_p[1]]
    if cutoff is not None:
        mask = data[:, -1] < cutoff
        data = data[mask]
    else:
        mask = slice(None)

    if labels is not None:
        from pandas import DataFrame

        return DataFrame(
            data,
            columns=["student_resid", "unadj_p", method + "(p)"],
            index=np.asarray(labels)[mask],
        )
    return data


# influence measures


def reset_ramsey(res, degree=5):
    """
    Ramsey's RESET specification test for linear models

    This is a general specification test, for additional non-linear effects
    in a model.

    Parameters
    ----------
    res : RegressionResults instance
        Results instance from an OLS regression.
    degree : int, optional
        Maximum power to include in the RESET test.  Powers 0 and 1 are
        excluded, so that degree tests powers 2, ..., degree of the fitted
        values.

    Returns
    -------
    ContrastResults
        The results of the F-test that the coefficients of the powers of the
        fitted values are zero, with attributes ``fvalue``, ``pvalue``,
        ``df_num`` and ``df_denom``.

    Notes
    -----
    The test fits an auxiliary OLS regression where the design matrix, exog,
    is augmented by powers 2 to degree of the fitted values. Then it performs
    an F-test whether these additional terms are significant.

    If the p-value of the f-test is below a threshold, e.g., 0.1, then this
    indicates that there might be additional non-linear effects in the model
    and that the linear model is mis-specified.

    References
    ----------
    https://en.wikipedia.org/wiki/Ramsey_RESET_test
    """
    degree = int_like(degree, "degree", optional=False)
    if degree < 2:
        # the test covers powers 2..degree, so anything below 2 has no terms
        # and used to leak a bare numpy error from the empty vander matrix
        raise ValueError(f"degree must be an integer >= 2, got {degree}")
    order = degree + 1
    k_vars = res.model.exog.shape[1]
    # vander without constant and x, and drop constant
    norm_values = np.asarray(res.fittedvalues)
    norm_values = norm_values / np.sqrt((norm_values**2).mean())
    y_fitted_vander = np.vander(norm_values, order)[:, :-2]
    exog = np.column_stack((res.model.exog, y_fitted_vander))
    exog /= np.sqrt((exog**2).mean(0))
    endog = res.model.endog / (res.model.endog**2).mean()
    res_aux = OLS(endog, exog).fit()
    # r_matrix = np.eye(degree, exog.shape[1], k_vars)
    r_matrix = np.eye(degree - 1, exog.shape[1], k_vars)
    # df1 = degree - 1
    # df2 = exog.shape[0] - degree - res.df_model  (without constant)
    return res_aux.f_test(r_matrix)  # , r_matrix, res_aux


@_returns_python_scalars
def variance_inflation_factor(exog, exog_idx, *, standardize=True):
    """
    Variance inflation factor, VIF, for one exogenous variable

    The variance inflation factor is a measure for the increase of the
    variance of the parameter estimates if an additional variable, given by
    exog_idx is added to the linear regression. It is a measure for
    multicollinearity of the design matrix, exog.

    One recommendation is that if VIF is greater than 5, then the explanatory
    variable given by exog_idx is highly collinear with the other explanatory
    variables, and the parameter estimates will have large standard errors
    because of this.

    Parameters
    ----------
    exog : array_like
        design matrix with all explanatory variables, as for example used in
        regression
    exog_idx : int
        index of the exogenous variable in the columns of exog

        .. deprecated:: 0.16.0

            A list or tuple with one index gives a ``FutureWarning``. It will
            raise a ``TypeError`` in statsmodels 0.18.
    standardize : bool, optional
        If True, standardizes the design matrix columns to mean 0 and standard
        deviation 1 before computing VIF. This ensures numerical stability
        for non-linear transformations or micro-scale data. Default is True.

    Returns
    -------
    float
        variance inflation factor

    Notes
    -----
    This function does not save the auxiliary regression.

    .. versionchanged:: 0.16.0

       Complex ``exog`` with a nonzero imaginary part is deprecated and gives a
       ``FutureWarning``. It will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    See Also
    --------
    statsmodels.stats.multicollinearity.vif
        Variance inflation factors of all columns, which is much faster than
        calling this function for each column.

    References
    ----------
    https://en.wikipedia.org/wiki/Variance_inflation_factor
    """
    exog = array_like(exog, "exog")
    k_vars = exog.shape[1]

    if (
        isinstance(exog_idx, (list, tuple))
        and len(exog_idx) == 1
        and is_int_like(exog_idx[0], strict=True)
        and 0 <= exog_idx[0] < k_vars
    ):
        warnings.warn(
            "An exog_idx with one element is deprecated and will raise a TypeError "
            "in statsmodels 0.18. The element is used. Pass an int.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        exog_idx = exog_idx[0]
    exog_idx = int_like(exog_idx, "exog_idx")
    if not 0 <= exog_idx < k_vars:
        raise ValueError(
            f"exog_idx must be in the range [0, {k_vars}), got {exog_idx}"
        )

    if standardize:
        stds = np.std(exog, axis=0)
        means = np.mean(exog, axis=0)
        safe_mask = stds > 1e-10
        working = exog.copy()
        working[:, safe_mask] = (exog[:, safe_mask] - means[safe_mask]) / stds[
            safe_mask
        ]
    else:
        working = exog

    cond_num = np.linalg.cond(working)
    if cond_num > 1e4:
        warnings.warn(
            f"The design matrix is poorly conditioned (condition number={cond_num:.2e}). "
            "VIF calculations may be numerically unstable.",
            UserWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    x_i = working[:, exog_idx]
    mask = np.arange(k_vars) != exog_idx
    x_noti = working[:, mask]

    r_sq = OLS(x_i, x_noti).fit().rsquared
    r_sq = np.clip(r_sq, 0.0, 1.0 - 1e-15)
    vif = 1.0 / (1.0 - r_sq)

    return vif


class _BaseInfluenceMixin:
    """Common methods between OLSInfluence and MLE/GLMInfluence"""

    @Appender(_plot_influence_doc.format(extra_params_doc=""))
    def plot_influence(
        self,
        external=None,
        alpha=0.05,
        criterion="cooks",
        size=48,
        plot_alpha=0.75,
        ax=None,
        **kwargs,
    ):

        if external is None:
            # Use the externally studentized residuals if the leave one
            # observation out results that they need are already computed.
            # MLEInfluence and GLMInfluence do not have them.
            external = (
                hasattr(self, "_cache")
                and "_res_looo" in self._cache
                and hasattr(self, "resid_studentized_external")
            )
        from statsmodels.graphics.regressionplots import _influence_plot

        if self.hat_matrix_diag is not None:
            res = _influence_plot(
                self.results,
                self,
                external=external,
                alpha=alpha,
                criterion=criterion,
                size=size,
                plot_alpha=plot_alpha,
                ax=ax,
                **kwargs,
            )
        else:
            warnings.warn(
                "Plot uses pearson residuals and exog hat matrix.",
                SpecificationWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            res = _influence_plot(
                self.results,
                self,
                external=external,
                alpha=alpha,
                criterion=criterion,
                size=size,
                leverage=self.hat_matrix_exog_diag,
                resid=self.resid,
                plot_alpha=plot_alpha,
                ax=ax,
                **kwargs,
            )
        return res

    def _plot_index(self, y, ylabel, threshold=None, title=None, ax=None, **kwds):
        from statsmodels.graphics import utils

        fig, ax = utils.create_mpl_ax(ax)
        if title is None:
            title = "Index Plot"
        nobs = len(self.endog)
        index = np.arange(nobs)
        ax.scatter(index, y, **kwds)

        if threshold == "all":
            large_points = np.ones(nobs, np.bool_)
        else:
            large_points = np.abs(y) > threshold
        psize = 3 * np.ones(nobs)
        # add point labels
        labels = self.results.model.data.row_labels
        if labels is None:
            labels = np.arange(nobs)
        ax = utils.annotate_axes(
            np.where(large_points)[0],
            labels,
            lzip(index, y),
            lzip(-psize, psize),
            "large",
            ax,
        )

        font = {"fontsize": 16, "color": "black"}
        ax.set_ylabel(ylabel, **font)
        ax.set_xlabel("Observation", **font)
        ax.set_title(title, **font)
        return fig

    def plot_index(
        self, y_var="cooks", threshold=None, title=None, ax=None, idx=None, **kwds
    ):
        """
        Index plot for influence attributes

        Parameters
        ----------
        y_var : str, optional
            Name of attribute or shortcut for predefined attributes that will
            be plotted on the y-axis.
        threshold : None or float, optional
            Threshold for adding annotation with observation labels.
            Observations for which the absolute value of the y_var is larger
            than the threshold will be annotated. Set to a negative number to
            label all observations or to a large number to have no annotation.
        title : str, optional
            If provided, the title will replace the default "Index Plot" title.
        ax : matplotlib axis instance, optional
            The plot will be added to the `ax` if provided, otherwise a new
            figure is created.
        idx : int, optional
            Some attributes require an additional index to select the y-var.
            In dfbetas this refers to the column index.
        **kwds
            Keywords will be used in the call to matplotlib scatter function.
        """
        criterion = y_var  # alias
        if threshold is None:
            # TODO: criterion specific defaults
            threshold = "all"

        if criterion == "dfbeta":
            y = self.dfbetas[:, idx]
            ylabel = "DFBETA for " + self.results.model.exog_names[idx]
        elif criterion.startswith("cook"):
            y = self.cooks_distance[0]
            ylabel = "Cook's distance"
        elif criterion.startswith(("hat", "lever")):
            y = self.hat_matrix_diag
            ylabel = "Leverage (diagonal of hat matrix)"
        elif criterion.startswith("resid_stu"):
            y = self.resid_studentized
            ylabel = "Internally Studentized Residuals"
        else:
            # assume we have the name of an attribute
            y = getattr(self, y_var)
            if idx is not None:
                y = y[idx]
            ylabel = y_var

        fig = self._plot_index(
            y, ylabel, threshold=threshold, title=title, ax=ax, **kwds
        )
        return fig


class MLEInfluence(_BaseInfluenceMixin):
    """
    Global Influence and outlier measures (experimental)

    Parameters
    ----------
    results : instance of results class
        This only works for model and results classes that have the necessary
        helper methods.
    resid : ndarray, optional
        Residuals to use instead of the default ``resid_pearson`` computed
        from the results instance.
    endog : ndarray, optional
        Endogenous (response) variable to use instead of
        ``results.model.endog``.
    exog : ndarray, optional
        Exogenous (design) variable to use instead of ``results.model.exog``.
    hat_matrix_diag : array_like, optional
        Diagonal of the generalized leverage, one value for each observation,
        to use instead of the value computed internally.
    cov_params : ndarray, optional
        Covariance matrix of the parameter estimates to use instead of
        ``results.cov_params()``.
    scale : float, optional
        Scale parameter to use instead of ``results.scale``.

    Attributes
    ----------
    hat_matrix_diag : ndarray or None
        This is the generalized leverage (``hii``) computed as the local
        derivative of fittedvalues (predicted mean) with respect to the
        observed response for each observation.
        Not available for ZeroInflated models because of nondifferentiability,
        and for models that do not implement the derivative of the score
        with respect to the response, for example NegativeBinomial.
    d_params : ndarray
        Change in parameters computed with one Newton step using the
        full Hessian corrected by division by (1 - hii).
        If hat_matrix_diag is not available, then the division by (1 - hii) is
        not included.
    dfbetas : ndarray
        change in parameters divided by the standard error of parameters
        from the full model results, ``bse``.
    cooks_distance : tuple
        quadratic form for change in parameters weighted by
        ``cov_params`` from the full model divided by the number of variables.
        It includes p-values based on the F-distribution which are only
        approximate outside of linear Gaussian models.
    resid_studentized : ndarray
        In the general MLE case resid_studentized are
        computed from the score residuals scaled by hessian factor and
        leverage. This does not use ``cov_params``.
    d_fittedvalues : ndarray
        local change of expected mean given the change in the
        parameters as computed in ``d_params``.
    d_fittedvalues_scaled : ndarray
        same as d_fittedvalues but scaled by the standard
        errors of a predicted mean of the response.
    params_one : ndarray
        is the one step parameter estimate computed as ``params``
        from the full sample minus ``d_params``.

    Notes
    -----
    MLEInfluence uses generic definitions based on maximum likelihood models.

    MLEInfluence produces the same results as GLMInfluence for canonical
    links (verified for GLM Binomial, Poisson and Gaussian). There will be
    some differences for non-canonical links or if a robust cov_type is used.
    For example, the generalized leverage differs from the definition of the
    GLM hat matrix in the case of Probit, which corresponds to family
    Binomial with a non-canonical link.

    The extension to non-standard models, e.g., multi-link model like
    BetaModel and the ZeroInflated models is still experimental and might still
    change.
    Additionally, ZeroInflated and some threshold models have a
    nondifferentiability in the generalized leverage. How this case is treated
    might also change.

    Warning: This does currently not work for constrained or penalized models,
    e.g., models estimated with fit_constrained or fit_regularized.

    This has not yet been tested for correctness when offset or exposure
    are used, although they should be supported by the code.

    Status: experimental.
    This class will need changes to support different kinds of models, e.g.
    extra parameters in discrete.NegativeBinomial or two-part models like
    ZeroInflatedPoisson.
    """

    def __init__(
        self,
        results,
        resid=None,
        endog=None,
        exog=None,
        hat_matrix_diag=None,
        cov_params=None,
        scale=None,
    ):
        # this __init__ attaches attributes that we don't really need
        self.results = results = maybe_unwrap_results(results)
        self.nobs, self.k_vars = results.model.exog.shape
        self.k_params = np.size(results.params)
        self.endog = endog if endog is not None else results.model.endog
        self.exog = exog if exog is not None else results.model.exog
        self.scale = scale if scale is not None else results.scale
        if resid is not None:
            self.resid = resid
        else:
            self.resid = getattr(results, "resid_pearson", None)
            if self.resid is not None:  # and scale != 1:
                # GLM and similar does not divide resid_pearson by scale
                self.resid = self.resid / np.sqrt(self.scale)

        self.cov_params = cov_params if cov_params is not None else results.cov_params()
        self.model_class = results.model.__class__

        self.hessian = self.results.model.hessian(self.results.params)
        self.score_obs = self.results.model.score_obs(self.results.params)
        if hat_matrix_diag is not None:
            self._hat_matrix_diag = array_like(
                hat_matrix_diag, "hat_matrix_diag", ndim=1
            )

    @cache_readonly
    def hat_matrix_diag(self):
        """
        Diagonal of the generalized leverage

        This is the analogue of the hat matrix diagonal for general MLE.
        """
        if hasattr(self, "_hat_matrix_diag"):
            return self._hat_matrix_diag

        deriv = getattr(self.results.model, "_deriv_score_obs_dendog", None)
        try:
            dsdy = None if deriv is None else deriv(self.results.params)
        except NotImplementedError:
            dsdy = None

        if dsdy is None:
            warnings.warn(
                "hat matrix is not available, missing derivatives",
                UserWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            return None

        dmu_dp = self.results.model._deriv_mean_dparams(self.results.params)

        # dmu_dp = 1 /
        #      self.results.model.family.link.deriv(self.results.fittedvalues)
        h = (dmu_dp * np.linalg.solve(-self.hessian, dsdy.T).T).sum(1)
        return h

    @cache_readonly
    def hat_matrix_exog_diag(self):
        """Diagonal of the hat_matrix using only exog as in OLS"""
        get_exogs = getattr(self.results.model, "_get_exogs", None)
        if get_exogs is not None:
            # the second exog is None if the extra parameter is a scalar, as in
            # NegativeBinomialP
            exog = np.column_stack([ex for ex in get_exogs() if ex is not None])
        else:
            exog = self.exog
        # The exog of zero-inflated models can share a column, e.g. a
        # constant in both parts. pinv's default cutoff of 1e-15 does not
        # scale with nobs and can keep the zero singular value.
        rcond = default_rcond(*exog.shape)
        return (exog * np.linalg.pinv(exog, rcond=rcond).T).sum(1)

    @cache_readonly
    def d_params(self):
        """
        Approximate change in parameter estimates when dropping observation

        This uses one-step approximation of the parameter change to deleting
        one observation.
        """
        so_noti = self.score_obs.sum(0) - self.score_obs
        beta_i = np.linalg.solve(self.hessian, so_noti.T).T
        if self.hat_matrix_diag is not None:
            beta_i /= (1 - self.hat_matrix_diag)[:, None]

        return beta_i

    @cache_readonly
    def dfbetas(self):
        """
        Scaled change in parameter estimates

        The one-step change of parameters in d_params is rescaled by dividing
        by the standard error of the parameter estimate given by results.bse.
        """

        beta_i = self.d_params / self.results.bse
        return beta_i

    @cache_readonly
    def params_one(self):
        """
        Parameter estimate based on one-step approximation

        This is the one step parameter estimate computed as
        ``params`` from the full sample minus ``d_params``.
        """
        return self.results.params - self.d_params

    @cache_readonly
    def cooks_distance(self):
        """
        Cook's distance and p-values

        Based on one step approximation d_params and on results.cov_params.
        Cook's distance divides by the number of explanatory variables.

        p-values are based on the F-distribution which are only approximate
        outside of linear Gaussian models.

        Warning: The definition of p-values might change if we switch to using
        chi-square distribution instead of F-distribution, or if we make it
        dependent on the fit keyword use_t.
        """
        cooks_d2 = (
            self.d_params * np.linalg.solve(self.cov_params, self.d_params.T).T
        ).sum(1)
        cooks_d2 /= self.k_params
        from scipy import stats

        # alpha = 0.1
        # print stats.f.isf(1-alpha, n_params, res.df_modelwc)
        # TODO use chi2   # use_f option
        pvals = stats.f.sf(cooks_d2, self.k_params, self.results.df_resid)

        return cooks_d2, pvals

    @cache_readonly
    def resid_studentized(self):
        """
        Studentized default residuals

        This uses the residual in `resid` attribute, which is by default
        resid_pearson, and is studentized using the generalized leverage.

        self.resid / np.sqrt(1 - self.hat_matrix_diag)

        Studentized residuals are not available if hat_matrix_diag is None.
        They are nan for an observation with a leverage of 1.

        .. versionchanged:: 0.16.0

           With a leverage of 1, they were rounding error or infinite.
        """
        one_minus_hii = 1 - self.hat_matrix_diag
        # the residual and 1 - hii are both only rounding error, as in d_params
        one_minus_hii = np.where(one_minus_hii > 1e-8, one_minus_hii, np.nan)
        return self.resid / np.sqrt(one_minus_hii)

    def resid_score_factor(self):
        """
        Score residual divided by sqrt of hessian factor

        experimental, agrees with GLMInfluence for Binomial and Gaussian.
        This corresponds to considering the linear predictors as parameters
        of the model.

        Note: This might have nan values if second derivative, hessian_factor,
        is positive, i.e., loglikelihood is not globally concave w.r.t. linear
        predictor. (This occurred in an example for GeneralizedPoisson)
        """
        from statsmodels.genmod.generalized_linear_model import GLM

        sf = self.results.model.score_factor(self.results.params)
        hf = self.results.model.hessian_factor(self.results.params)
        if isinstance(sf, tuple):
            sf = sf[0]
        if isinstance(hf, tuple):
            hf = hf[0]
        if not isinstance(self.results.model, GLM):
            # hessian_factor in GLM has wrong sign, is already positive
            hf = -hf

        return sf / np.sqrt(hf) / np.sqrt(1 - self.hat_matrix_diag)

    def resid_score(self, joint=True, index=None, studentize=False):
        """
        Score observations scaled by inverse hessian

        Score residual in resid_score are defined in analogy to a score test
        statistic for each observation.

        Parameters
        ----------
        joint : bool, optional
            If joint is true, then a quadratic form similar to score_test is
            returned for each observation.
            If joint is false, then standardized score_obs are returned. The
            returned array is two-dimensional
        index : array_like of int, optional
            Optional positions of the columns of score_obs, the parameters,
            to select a subset. By default, all columns of score_obs will be
            used.
        studentize : bool, optional
            If studentize is true, the scaled residuals are also
            studentized using the generalized leverage.

        Returns
        -------
        ndarray
            The residuals, 1-D if `joint` is True and 2-D with one column
            for each selected parameter otherwise.

        Notes
        -----
        Status: experimental

        Because of the one step approximation of d_params, score residuals
        are identical to cooks_distance, except for

        - cooks_distance is normalized by the number of parameters
        - cooks_distance uses cov_params, resid_score is based on Hessian.
          This will make them differ in the case of robust cov_params.

        """
        # currently no caching
        score_obs = self.results.model.score_obs(self.results.params)
        hess = self.results.model.hessian(self.results.params)
        if index is not None:
            index = array_like(index, "index", dtype=None, ndim=1)
            score_obs = score_obs[:, index]
            hess = hess[index[:, None], index]

        if joint:
            resid = (score_obs.T * np.linalg.solve(-hess, score_obs.T)).sum(0)
        else:
            resid = score_obs / np.sqrt(np.diag(-hess))

        if studentize:
            if joint:
                resid /= np.sqrt(1 - self.hat_matrix_diag)
            else:
                # 2-dim resid
                resid /= np.sqrt(1 - self.hat_matrix_diag[:, None])

        return resid

    @cache_readonly
    def _get_prediction(self):
        # TODO: do we cache this or does it need to be a method
        # we only need unchanging parts, alpha for confint could change
        return self.results.get_prediction()

    @cache_readonly
    def d_fittedvalues(self):
        """
        Change in expected response, fittedvalues

        Local change of expected mean given the change in the parameters as
        computed in d_params.

        This uses the one-step approximation of the parameter change to
        deleting one observation ``d_params``.
        """
        # results.params might be a pandas.Series
        params = np.asarray(self.results.params)
        deriv = self.results.model._deriv_mean_dparams(params)
        return (deriv * self.d_params).sum(1)

    @property
    def d_fittedvalues_scaled(self):
        """
        Change in fittedvalues scaled by standard errors

        This uses one-step approximation of the parameter change to deleting
        one observation ``d_params``, and divides by the standard errors
        for the predicted mean provided by results.get_prediction.
        """
        # Note: this and the previous methods are for the response
        # and not for a weighted response, i.e., not the self.exog, self.endog
        # this will be relevant for WLS comparing fitted endog versus wendog
        return self.d_fittedvalues / self._get_prediction.se

    def summary_frame(self):
        """
        Creates a DataFrame with influence results

        Returns
        -------
        frame : pandas DataFrame
            A DataFrame with selected results for each observation.
            The index will be the same as provided to the model.

        Notes
        -----
        The resultant DataFrame contains six variables in addition to the
        ``dfbetas``. These are:

        * cooks_d : Cook's Distance defined in ``cooks_distance``
        * standard_resid : Standardized residuals defined in
          `resid_studentized`
        * hat_diag : The diagonal of the projection, or hat, matrix defined in
          `hat_matrix_diag`. Not included if None.
        * dffits_internal : DFFITS statistics using internally Studentized
          residuals defined in `d_fittedvalues_scaled`
        """
        from pandas import DataFrame

        # row and column labels
        data = self.results.model.data
        row_labels = data.row_labels
        beta_labels = ["dfb_" + i for i in data.xnames]

        # grab the results
        if self.hat_matrix_diag is not None:
            summary_data = DataFrame(
                {
                    "cooks_d": self.cooks_distance[0],
                    "standard_resid": self.resid_studentized,
                    "hat_diag": self.hat_matrix_diag,
                    "dffits_internal": self.d_fittedvalues_scaled,
                },
                index=row_labels,
            )
        else:
            summary_data = DataFrame(
                {
                    "cooks_d": self.cooks_distance[0],
                    # standard_resid=self.resid_studentized,
                    # hat_diag=self.hat_matrix_diag,
                    "dffits_internal": self.d_fittedvalues_scaled,
                },
                index=row_labels,
            )

        # NOTE: if we do not give columns, order of above will be arbitrary
        dfbeta = DataFrame(self.dfbetas, columns=beta_labels, index=row_labels)

        return dfbeta.join(summary_data)


class OLSInfluence(_BaseInfluenceMixin):
    """
    Class to calculate outlier and influence measures for OLS and WLS results

    .. versionchanged:: 0.16.0

       The weights of WLS results are used. Previously the weights were
       ignored, so that the hat matrix diagonal, the studentized residuals,
       Cook's distance, dffits, dfbeta, dfbetas and the covariance ratio
       were incorrect for WLS results.

    Parameters
    ----------
    results : RegressionResults
        Results of an OLS or WLS regression.

    Notes
    -----
    One part of the results can be calculated without any auxiliary regression
    (some of which have the `_internal` postfix in the name). Other statistics
    require leave-one-observation-out (LOOO) auxiliary regression, and will be
    slower (mainly results with `_external` postfix in the name).
    For the auxiliary LOOO regression, only the required results are stored.

    If the model is OLS or WLS and exog has full rank, then the LOOO results
    are computed from the closed form updates, e.g. Belsley, Kuh and Welsch
    (1980), without auxiliary regressions, and are fast also for large data
    sets.

    For other models, such as subclasses of OLS or WLS, or if exog does not
    have full rank, using the LOOO measures is currently only recommended if
    the data set is not too large. One possible approach for LOOO measures
    would be to identify possible problem observations with the _internal
    measures, and then run the leave-one-observation-out only with
    observations that are possible outliers. (However, this is not yet
    available in an automated way.)

    For WLS, the hat matrix, the studentized residuals, Cook's distance,
    dffits and the LOOO measures are those of OLS on the whitened data,
    ``sqrt(w) * endog`` and ``sqrt(w) * exog``, so a LOOO regression is a WLS
    without observation i. ``resid_press`` and
    ``influence`` stay on the scale of endog, and so does ``ess_press``, which
    is the unweighted sum of squares of the PRESS residuals.

    The weights of WLS are treated as precision weights, i.e. as inverse
    variances of the errors, and not as frequency weights. As in
    ``WLS.mse_resid``, the estimate of the error variance and the residual
    degrees of freedom use the number of rows of the data and not the sum of the
    weights.

    ``WLS.df_resid`` counts observations with a weight of zero, whereas R drops
    those cases. The hat matrix diagonal and the dfbeta of the other
    observations are the same as in R. For observations with a zero weight, the
    hat matrix diagonal, Cook's distance, dfbeta and the studentized residuals
    are zero, but ``cov_ratio`` is not one. Measures that depend on the
    estimate of the error variance and the residual degrees of freedom differ
    from R. If there are ``n_pos`` observations with positive weights and ``k``
    is the number of parameters, then Cook's distance is larger than in R by
    the factor
    ``(nobs - k) / (n_pos - k)`` and the internally studentized residuals are
    larger by the square root of that factor. The other measures, i.e. the
    externally studentized residuals, dffits, dfbetas and ``cov_ratio``, differ
    by similar amounts. They are the same as in R if the WLS model is estimated
    with only the observations that have positive weights.

    Only OLS and WLS are supported. Results of other models, for example GLS
    with a non-trivial ``sigma`` or GLSAR, are not whitened and the measures
    are incorrect, without an error or warning. GLS without ``sigma`` is the
    same as OLS.

    An observation with a leverage of 1, for example one with its own dummy
    variable, has a residual of zero. Its studentized and PRESS residuals,
    Cook's distance and DFFITS are not defined and are nan.

    .. versionchanged:: 0.16.0

       The measures of an observation with a leverage of 1 were computed from
       rounding error and could have any value.
    """

    def __init__(self, results):
        # check which model is allowed
        self.results = maybe_unwrap_results(results)
        self.nobs, self.k_vars = results.model.exog.shape
        self.endog = results.model.endog
        self.exog = results.model.exog
        self.resid = results.resid
        self.model_class = results.model.__class__
        model = self.results.model
        if isinstance(model, WLS):
            # WLS, and OLS as its unit weight case, is OLS on the whitened
            # data, see the class notes.
            self._wendog = model.wendog
            self._wexog = model.wexog
            self._wresid = np.asarray(self.results.wresid)
            self._looo_class = OLS
        else:
            self._wendog = model.endog
            self._wexog = model.exog
            self._wresid = np.asarray(self.results.resid)
            self._looo_class = self.model_class

        # self.sigma_est = np.sqrt(results.mse_resid)
        self.scale = results.mse_resid

        self.aux_regression_exog = {}
        self.aux_regression_endog = {}
        # Populated by `summary_table`; declared here so it exists (as
        # None) even before `summary_table` has been called.
        self.table_data = None

    @cache_readonly
    def hat_matrix_diag(self):
        """Diagonal of the hat_matrix for OLS"""
        # TODO: temporarily calculated here, this should go to model class
        return (self._wexog * self.results.model.pinv_wexog.T).sum(1)

    @cache_readonly
    def _one_minus_hii(self):
        """1 - hat_matrix_diag, nan if the leverage is 1"""
        one_minus_hii = 1 - self.hat_matrix_diag
        # the residual and 1 - hii are both only rounding error
        eps = np.sqrt(np.finfo(float).eps)
        return np.where(one_minus_hii > eps, one_minus_hii, np.nan)

    @cache_readonly
    def resid_press(self):
        """PRESS residuals"""
        return self.resid / self._one_minus_hii

    @cache_readonly
    def influence(self):
        """
        Influence measure

        matches the influence measure that gretl reports
        u * h / (1 - h)
        where u are the residuals and h is the diagonal of the hat_matrix
        """
        hii = self.hat_matrix_diag
        return self.resid * hii / self._one_minus_hii

    @cache_readonly
    def hat_diag_factor(self):
        """
        Factor of diagonal of hat_matrix used in influence

        this might be useful for internal reuse
        h / (1 - h)
        """
        hii = self.hat_matrix_diag
        return hii / self._one_minus_hii

    @cache_readonly
    def ess_press(self):
        """Error sum of squares of PRESS residuals"""
        return np.dot(self.resid_press, self.resid_press)

    @cache_readonly
    def resid_studentized(self):
        """
        Studentized residuals using variance from OLS

        alias for resid_studentized_internal for compatibility with
        MLEInfluence. This uses sigma from original estimate and does
        not require leave one out loop
        """
        return self.resid_studentized_internal

    @cache_readonly
    def resid_studentized_internal(self):
        """
        Studentized residuals using variance from OLS

        this uses sigma from original estimate
        does not require leave one out loop
        """
        return self.get_resid_studentized_external(sigma=None)
        # return self.results.resid / self.sigma_est

    @cache_readonly
    def resid_studentized_external(self):
        """
        Studentized residuals using LOOO variance

        this uses sigma from leave-one-out estimates

        requires leave one out loop for observations
        """
        sigma_looo = np.sqrt(self.sigma2_not_obsi)
        return self.get_resid_studentized_external(sigma=sigma_looo)

    def get_resid_studentized_external(self, sigma=None):
        """
        Calculate studentized residuals

        Parameters
        ----------
        sigma : float or ndarray, optional
            estimate of the standard deviation of the residuals, either one
            value or one value for each observation. If None, then the
            estimate from the regression results is used.

        Returns
        -------
        stzd_resid : ndarray
            studentized residuals

        Notes
        -----
        studentized residuals are defined as ::

           resid / sigma / np.sqrt(1 - hii)

        where resid are the residuals from the regression, sigma is an
        estimate of the standard deviation of the residuals, and hii is the
        diagonal of the hat_matrix.
        """
        if sigma is None:
            sigma2_est = self.scale
            # can be replace by different estimators of sigma
            sigma = np.sqrt(sigma2_est)

        return self._wresid / sigma / np.sqrt(self._one_minus_hii)

    # same computation as GLMInfluence
    @cache_readonly
    def cooks_distance(self):
        """
        Cook's distance

        Uses original results, no nobs loop

        References
        ----------
        Eubank, R. L. (1999). Nonparametric regression and spline
            smoothing. CRC press.
        Cook's distance. (n.d.). In Wikipedia. July 2019, from
            https://en.wikipedia.org/wiki/Cook%27s_distance
        """
        hii = self.hat_matrix_diag
        # Eubank p.93, 94
        cooks_d2 = self.resid_studentized**2 / self.k_vars
        cooks_d2 *= hii / (1 - hii)

        from scipy import stats

        # alpha = 0.1
        # print stats.f.isf(1-alpha, n_params, res.df_modelwc)
        pvals = stats.f.sf(cooks_d2, self.k_vars, self.results.df_resid)

        return cooks_d2, pvals

    @cache_readonly
    def dffits_internal(self):
        """
        dffits measure for influence of an observation

        based on resid_studentized_internal
        uses original results, no nobs loop
        """
        # TODO: do I want to use different sigma estimate in
        #      resid_studentized_external
        # -> move definition of sigma_error to the __init__
        hii = self.hat_matrix_diag
        dffits_ = self.resid_studentized_internal * np.sqrt(hii / (1 - hii))
        dffits_threshold = 2 * np.sqrt(self.k_vars * 1.0 / self.nobs)
        return dffits_, dffits_threshold

    @cache_readonly
    def dffits(self):
        """
        dffits measure for influence of an observation

        Returns
        -------
        dffits : ndarray
            The dffits measure for each observation, which is a measure of the
            influence of a single data point on the predicted value of a model.
        dffits_threshold : float
            The threshold to determine if the influence of an observation is large.
            The threshold is 2 * sqrt(k / n).

        Notes
        -----
        Based on resid_studentized_external, uses results from
        leave-one-observation-out loop.

        It is recommended that observations with dffits larger than a
        threshold of 2 sqrt{k / n} where k is the number of parameters, should
        be investigated.

        Based on `Wikipedia <https://en.wikipedia.org/wiki/DFFITS>`_
        """
        # TODO: do I want to use different sigma estimate in
        #      resid_studentized_external
        # -> move definition of sigma_error to the __init__
        hii = self.hat_matrix_diag
        dffits_ = self.resid_studentized_external * np.sqrt(hii / (1 - hii))
        dffits_threshold = 2 * np.sqrt(self.k_vars * 1.0 / self.nobs)
        return dffits_, dffits_threshold

    @cache_readonly
    def dfbetas(self):
        """
        dfbetas

        uses results from leave-one-observation-out loop
        """
        dfbetas = self.results.params - self.params_not_obsi  # [None,:]
        dfbetas /= np.sqrt(self.sigma2_not_obsi[:, None])
        dfbetas /= np.sqrt(np.diag(self.results.normalized_cov_params))
        return dfbetas

    @cache_readonly
    def dfbeta(self):
        """
        dfbeta

        uses results from leave-one-observation-out loop
        """
        dfbeta = self.results.params - self.params_not_obsi
        return dfbeta

    @cache_readonly
    def sigma2_not_obsi(self):
        """
        error variance for all LOOO regressions

        This is 'mse_resid' from each auxiliary regression.

        uses results from leave-one-observation-out loop
        """
        return np.asarray(self._res_looo["mse_resid"])

    @property
    def params_not_obsi(self):
        """
        parameter estimates for all LOOO regressions

        uses results from leave-one-observation-out loop
        """
        return np.asarray(self._res_looo["params"])

    @property
    def det_cov_params_not_obsi(self):
        """
        determinant of cov_params of all LOOO regressions

        uses results from leave-one-observation-out loop
        """
        return np.asarray(self._res_looo["det_cov_params"])

    @cache_readonly
    def cov_ratio(self):
        """
        covariance ratio between LOOO and original

        This uses determinant of the estimate of the parameter covariance
        from leave-one-out estimates.
        requires leave one out loop for observations
        """
        # do not use inplace division / because then we change original
        cov_ratio = self.det_cov_params_not_obsi / np.linalg.det(
            self.results.cov_params()
        )
        return cov_ratio

    @cache_readonly
    def resid_var(self):
        """
        estimate of variance of the residuals

        ::

           sigma2 = sigma2_OLS * (1 - hii)

        where hii is the diagonal of the hat matrix
        """
        return self.scale * (1 - self.hat_matrix_diag)

    @cache_readonly
    def resid_std(self):
        """
        estimate of standard deviation of the residuals

        See Also
        --------
        resid_var
        """
        return np.sqrt(self.resid_var)

    @cache_readonly
    def _res_looo(self):
        """
        collect required results from the LOOO loop

        all results will be attached.
        currently only 'params', 'mse_resid', 'det_cov_params' are stored

        For OLS and WLS with a full rank exog, the results are computed with the
        closed form leave-one-observation-out updates and no auxiliary
        regressions are estimated, except for observations with a hat
        matrix diagonal of (numerically) one. For other models, endog is
        regressed on exog dropping one observation at a time.

        Only attributes of the auxiliary OLS instances are stored.
        """
        endog = self._wendog
        exog = self._wexog

        params = np.zeros(exog.shape, dtype=float)
        mse_resid = np.zeros(endog.shape, dtype=float)
        det_cov_params = np.zeros(endog.shape, dtype=float)

        if self.model_class in (OLS, WLS) and self.results.model.rank == self.k_vars:
            # Closed form, see e.g. Belsley, Kuh and Welsch (1980), ch. 2.
            # Dropping observation i with hat diagonal h_i and residual e_i
            # changes the parameters by (X'X)^{-1} x_i e_i / (1 - h_i)
            # and the residual sum of squares by e_i**2 / (1 - h_i).
            # Column i of pinv(X) is (X'X)^{-1} x_i.
            hii = self.hat_matrix_diag
            # If h_i is one, then dropping observation i reduces the rank of
            # exog and the auxiliary regression is still needed.
            mask = 1 - hii > np.sqrt(np.finfo(float).eps)
            resid = self._wresid[mask]
            one_minus_h = 1 - hii[mask]
            resid_press = resid / one_minus_h
            dfbeta = self.results.model.pinv_wexog.T[mask] * resid_press[:, None]
            params[mask] = self.results.params - dfbeta
            ssr = np.dot(self._wresid, self._wresid)
            df_resid = self.nobs - 1 - self.k_vars
            mse_resid[mask] = (ssr - resid * resid_press) / df_resid
            # det(X_(i)'X_(i)) = det(X'X) (1 - h_i)
            det_cov_params[mask] = (
                mse_resid[mask] ** self.k_vars
                * np.linalg.det(self.results.normalized_cov_params)
                / one_minus_h
            )
            loop_idx = np.nonzero(~mask)[0]
            # The remaining auxiliary regressions have a rank deficient exog
            # by construction, so the warning is expected.
            ignore_singular = True
        else:
            loop_idx = range(self.nobs)
            ignore_singular = False

        for outidx in loop_idx:
            inidx = np.arange(self.nobs) != outidx
            with warnings.catch_warnings():
                if ignore_singular:
                    warnings.simplefilter("ignore", SingularMatrixWarning)
                res_i = self._looo_class(endog[inidx], exog[inidx]).fit()
                params[outidx] = res_i.params
                mse_resid[outidx] = res_i.mse_resid
                det_cov_params[outidx] = np.linalg.det(res_i.cov_params())

        return {
            "params": params,
            "mse_resid": mse_resid,
            "det_cov_params": det_cov_params,
        }

    def summary_frame(self):
        """
        Creates a DataFrame with all available influence results

        Returns
        -------
        frame : DataFrame
            A DataFrame with all results.

        Notes
        -----
        The resultant DataFrame contains six variables in addition to the
        DFBETAS. These are:

        * cooks_d : Cook's Distance defined in `Influence.cooks_distance`
        * standard_resid : Standardized residuals defined in
          `Influence.resid_studentized_internal`
        * hat_diag : The diagonal of the projection, or hat, matrix defined in
          `Influence.hat_matrix_diag`
        * dffits_internal : DFFITS statistics using internally Studentized
          residuals defined in `Influence.dffits_internal`
        * dffits : DFFITS statistics using externally Studentized residuals
          defined in `Influence.dffits`
        * student_resid : Externally Studentized residuals defined in
          `Influence.resid_studentized_external`
        """
        from pandas import DataFrame

        # row and column labels
        data = self.results.model.data
        row_labels = data.row_labels
        beta_labels = ["dfb_" + i for i in data.xnames]

        # grab the results
        summary_data = DataFrame(
            {
                "cooks_d": self.cooks_distance[0],
                "standard_resid": self.resid_studentized_internal,
                "hat_diag": self.hat_matrix_diag,
                "dffits_internal": self.dffits_internal[0],
                "student_resid": self.resid_studentized_external,
                "dffits": self.dffits[0],
            },
            index=row_labels,
        )
        # NOTE: if we do not give columns, order of above will be arbitrary
        dfbeta = DataFrame(self.dfbetas, columns=beta_labels, index=row_labels)

        return dfbeta.join(summary_data)

    def summary_table(self, float_fmt="%6.3f"):
        """
        Create a summary table with all influence and outlier measures

        This does currently not distinguish between statistics that can be
        calculated from the original regression results and for which a
        leave-one-observation-out loop is needed.

        Parameters
        ----------
        float_fmt : str, optional
            Format string for float values in the table.

        Returns
        -------
        res : SimpleTable
           SimpleTable instance with the results, can be printed

        Notes
        -----
        This also attaches table_data to the instance.
        """
        # print self.dfbetas

        #        table_raw = [ np.arange(self.nobs),
        #                      self.endog,
        #                      self.fittedvalues,
        #                      self.cooks_distance(),
        #                      self.resid_studentized_internal,
        #                      self.hat_matrix_diag,
        #                      self.dffits_internal,
        #                      self.resid_studentized_external,
        #                      self.dffits,
        #                      self.dfbetas
        #                      ]
        table_raw = [
            ("obs", np.arange(self.nobs)),
            ("endog", self.endog),
            ("fitted\nvalue", self.results.fittedvalues),
            ("Cook's\nd", self.cooks_distance[0]),
            ("student.\nresidual", self.resid_studentized_internal),
            ("hat diag", self.hat_matrix_diag),
            ("dffits \ninternal", self.dffits_internal[0]),
            ("ext.stud.\nresidual", self.resid_studentized_external),
            ("dffits", self.dffits[0]),
        ]
        colnames, data = lzip(*table_raw)  # unzip
        data = np.column_stack(data)
        self.table_data = data
        from copy import deepcopy

        from statsmodels.iolib.table import SimpleTable, default_html_fmt
        from statsmodels.iolib.tableformatting import fmt_base

        fmt = deepcopy(fmt_base)
        fmt_html = deepcopy(default_html_fmt)
        fmt["data_fmts"] = ["%4d"] + [float_fmt] * (data.shape[1] - 1)
        # fmt_html['data_fmts'] = fmt['data_fmts']
        return SimpleTable(data, headers=colnames, txt_fmt=fmt, html_fmt=fmt_html)


def summary_table(res, alpha=0.05):
    """
    Generate summary table of outlier and influence similar to SAS

    .. versionchanged:: 0.16.0

       The weights of WLS results are used. The standard error of the
       predicted mean and its confidence interval did not include the
       weights, and the standard error of the residual was that of the
       whitened residual, while the residual is not whitened. The standard
       error of the predicted mean now uses ``cov_params()``, as the
       prediction interval did, so it is also robust if the results use a
       robust covariance type. The confidence interval of the predicted mean
       and the prediction interval are those of ``res.get_prediction()``:
       they use the t distribution if ``res.use_t`` is True and the normal
       distribution otherwise. Before, they always used the t distribution
       with ``df_resid`` degrees of freedom, also for results with a robust
       covariance type, whose ``use_t`` is False by default.

    Parameters
    ----------
    res : RegressionResults
       Results from an OLS or WLS regression.
    alpha : float, optional
       significance level for confidence interval

    Returns
    -------
    st : SimpleTable
       table with results that can be printed
    data : ndarray
       calculated measures and statistics for the table
    ss2 : list of str
       column_names for table (Note: rows of table are observations)
    """

    infl = OLSInfluence(res)

    # standard error for predicted mean, sqrt of the diagonal of X cov X', and
    # the intervals of get_prediction, which use the t distribution if
    # res.use_t and the normal distribution otherwise
    pred = res.get_prediction()
    predict_mean_se = pred.se_mean
    predict_mean_ci = pred.conf_int(alpha=alpha)
    predict_ci = pred.conf_int(obs=True, alpha=alpha)

    # standard deviation of the residual res.resid, mse (1 - h) / w for WLS
    # with the diagonal h of the hat matrix of the whitened exog
    resid_se = np.sqrt(
        res.mse_resid * (1 - infl.hat_matrix_diag) / res.model.weights
    )

    table_sm = np.column_stack(
        [
            np.arange(res.nobs) + 1,
            res.model.endog,
            res.fittedvalues,
            predict_mean_se,
            predict_mean_ci[:, 0],
            predict_mean_ci[:, 1],
            predict_ci[:, 0],
            predict_ci[:, 1],
            res.resid,
            resid_se,
            infl.resid_studentized_internal,
            infl.cooks_distance[0],
        ]
    )

    # colnames, data = lzip(*table_raw) # unzip
    data = table_sm
    level = f"{100 * (1 - alpha):g}%"
    ss2 = [
        "Obs",
        "Dep Var\nPopulation",
        "Predicted\nValue",
        "Std Error\nMean Predict",
        f"Mean ci\n{level} low",
        f"Mean ci\n{level} upp",
        f"Predict ci\n{level} low",
        f"Predict ci\n{level} upp",
        "Residual",
        "Std Error\nResidual",
        "Student\nResidual",
        "Cook's\nD",
    ]
    colnames = ss2
    # self.table_data = data
    # data = np.column_stack(data)
    from copy import deepcopy

    from statsmodels.iolib.table import SimpleTable, default_html_fmt
    from statsmodels.iolib.tableformatting import fmt_base

    fmt = deepcopy(fmt_base)
    fmt_html = deepcopy(default_html_fmt)
    fmt["data_fmts"] = ["%4d"] + ["%6.3f"] * (data.shape[1] - 1)
    # fmt_html['data_fmts'] = fmt['data_fmts']
    st = SimpleTable(data, headers=colnames, txt_fmt=fmt, html_fmt=fmt_html)

    return st, data, ss2


class GLMInfluence(MLEInfluence):
    """
    Influence and outlier measures (experimental)

    This uses partly formulas specific to GLM, specifically cooks_distance
    is based on the hessian, i.e., observed or expected information matrix and
    not on cov_params, in contrast to MLEInfluence.
    Standardization for changes in parameters, in fittedvalues and in
    the linear predictor are based on cov_params.

    Parameters
    ----------
    results : instance of results class
        This only works for model and results classes that have the necessary
        helper methods.
    resid : ndarray, optional
        Residuals to use instead of the default ``resid_pearson`` computed
        from the results instance.
    endog : ndarray, optional
        Endogenous (response) variable to use instead of
        ``results.model.endog``.
    exog : ndarray, optional
        Exogenous (design) variable to use instead of ``results.model.exog``.
    hat_matrix_diag : array_like, optional
        Diagonal of the generalized leverage, one value for each observation,
        to use instead of the value computed internally.
    cov_params : ndarray, optional
        Covariance matrix of the parameter estimates to use instead of
        ``results.cov_params()``.
    scale : float, optional
        Scale parameter to use instead of ``results.scale``.

    Attributes
    ----------
    dfbetas : ndarray
        change in parameters divided by the standard error of parameters from
        the full model results, ``bse``.
    d_fittedvalues_scaled : ndarray
        same as d_fittedvalues but scaled by the standard errors of a
        predicted mean of the response.
    d_linpred : ndarray
        local change in linear prediction.
    d_linpred_scaled : ndarray
        local change in linear prediction scaled by the standard errors for
        the prediction based on cov_params.

    Notes
    -----
    This has not yet been tested for correctness when offset or exposure
    are used, although they should be supported by the code.

    Some GLM specific measures like d_deviance are still missing.

    With ``freq_weights``, an observation is deleted together with all its
    replications.

    ``d_params``, ``cooks_distance`` and the measures that are based on them
    are NaN for an observation with a leverage of 1, for example one with its
    own dummy variable. The model is not identified without it.

    .. versionchanged:: 0.16.0

       ``d_params``, ``cooks_distance`` and the measures that are based on them
       use the scores of the observations. They were based on the Pearson
       residuals, which gave wrong values with ``freq_weights``, with the
       observed information of a non-canonical link, and without the weighted
       `exog` that ``GLMResults.get_influence`` provides. ``d_params`` did not
       include the penalty of ``GLMGam``. The sign of
       ``d_params`` was wrong if the link function is decreasing, like the
       default link of the Gamma family.
    """

    @cache_readonly
    def _cov_information(self):
        """Inverse of the information matrix that the hat matrix is based on"""
        wexog = self.exog
        if wexog is self.results.model.exog:
            # created without the weighted exog of get_influence
            weights, _ = self.results._hat_weights(True, warn=False)
            wexog = np.sqrt(weights)[:, None] * wexog
        return self.results._inverse_information(wexog)

    @cache_readonly
    def _score_loo(self):
        """Score of each observation divided by ``1 - hat_matrix_diag``"""
        model = self.results.model
        # not score_obs, which includes the penalty in GLMGam
        score_factor = model.score_factor(self.results.params, scale=self.scale)
        # With a leverage of 1, both the score and 1 - hii are only rounding
        # error. The threshold is the same as in GEEInfluence.
        one_minus_hii = 1 - self.hat_matrix_diag
        one_minus_hii = np.where(one_minus_hii > 1e-8, one_minus_hii, np.nan)
        return (score_factor / one_minus_hii)[:, None] * model.exog

    @cache_readonly
    def hat_matrix_diag(self):
        """
        Diagonal of the hat_matrix for GLM

        This returns the diagonal of the hat matrix that was provided as
        argument to GLMInfluence or computes it using the results method
        `get_hat_matrix`.
        """
        if hasattr(self, "_hat_matrix_diag"):
            return self._hat_matrix_diag
        else:
            return self.results.get_hat_matrix_diag()

    @cache_readonly
    def d_params(self):
        """
        Change in parameter estimates

        This uses one-step approximation of the parameter change to deleting
        one observation, the score of the observation multiplied by the inverse
        of the information matrix and divided by ``1 - hat_matrix_diag``.
        """
        return self._score_loo @ self._cov_information

    # same computation as OLS
    @cache_readonly
    def resid_studentized(self):
        """
        Internally studentized pearson residuals

        residuals / sqrt( scale * (1 - hii))

        where residuals are those provided to GLMInfluence which are
        pearson residuals by default, and
        hii is the diagonal of the hat matrix.
        """
        # redundant with scaled resid_pearson, keep for docstring for now
        return super().resid_studentized

    # same computation as OLS
    @cache_readonly
    def cooks_distance(self):
        """
        Cook's distance

        Based on the one-step approximation ``d_params`` and the information
        matrix that is used for the hat matrix.

        Cook's distance divides by the number of explanatory variables.

        Computed using formulas for GLM and does not use results.cov_params.
        It includes p-values based on the F-distribution which are only
        approximate outside of linear Gaussian models.
        """
        # d_params' X'WX d_params / k_vars, where X'WX d_params is _score_loo
        cooks_d2 = (self.d_params * self._score_loo).sum(1) / self.k_vars

        from scipy import stats

        # alpha = 0.1
        # print stats.f.isf(1-alpha, n_params, res.df_modelwc)
        pvals = stats.f.sf(cooks_d2, self.k_vars, self.results.df_resid)

        return cooks_d2, pvals

    @property
    def d_linpred(self):
        """
        Change in linear prediction

        This uses one-step approximation of the parameter change to deleting
        one observation ``d_params``.
        """
        # use original model exog not transformed influence exog
        exog = self.results.model.exog
        return (exog * self.d_params).sum(1)

    @property
    def d_linpred_scaled(self):
        """
        Change in linpred scaled by standard errors

        This uses one-step approximation of the parameter change to deleting
        one observation ``d_params``, and divides by the standard errors
        for linpred provided by results.get_prediction.
        """
        # Note: this and the previous methods are for the response
        # and not for a weighted response, i.e., not the self.exog, self.endog
        # this will be relevant for WLS comparing fitted endog versus wendog
        return self.d_linpred / self._get_prediction.linpred.se


class GEEInfluence:
    """
    Cluster deletion diagnostics for GEE.

    The influence of each group, or cluster, on the parameter estimates,
    using the one-step approximation of Preisser and Qaqish (1996) to the
    change in the parameters when the group is deleted.

    .. versionadded:: 0.16.0

    Parameters
    ----------
    results : GEEResults
        The results of a fitted GEE model.

    Attributes
    ----------
    results : GEEResults
        The results instance.
    k_params : int
        The number of parameters.
    group_labels : ndarray
        The label of each group, in the order of the rows of the
        diagnostics.

    See Also
    --------
    statsmodels.genmod.generalized_estimating_equations.GEEResults.get_influence
        Create an instance from GEE results.

    Notes
    -----
    The leverage matrix of group ``i`` is
    ``H_i = D_i B^{-1} D_i' V_i^{-1} W_i`` with
    ``B = sum_j D_j' V_j^{-1} W_j D_j``, and the one-step change from
    deleting it is ``B^{-1} D_i' V_i^{-1} W_i (I - H_i)^{-1} r_i``. The
    dependence parameters and scale are held fixed, so the change is exact
    for a linear model with independence.

    A group whose ``H_i`` has an eigenvalue of 1 (above ``1 - 1e-8``), such
    as one with its own dummy variable, gets NaN.

    ``dfbetas`` and ``cooks_distance`` use the naive covariance, as
    Preisser and Qaqish (1996) recommend.

    References
    ----------
    .. [1] Preisser, J. S. and Qaqish, B. F. (1996). Deletion diagnostics
       for generalised estimating equations. Biometrika, 83, 551-562.
    """

    def __init__(self, results):
        self.results = results = maybe_unwrap_results(results)
        if results.model.constraint is not None:
            raise NotImplementedError(
                "Influence diagnostics are not available for constrained models"
            )
        self.k_params = len(results.params)
        self.group_labels = results.model.group_labels

    @cache_readonly
    def _cluster_influence(self):
        params = np.asarray(self.results.params)
        return self.results.model._cluster_influence(params)

    @cache_readonly
    def leverage(self):
        """Leverage of each group, the trace of ``H_i``."""
        return self._cluster_influence[0]

    @cache_readonly
    def d_params(self):
        """``params`` minus the one-step estimate without each group."""
        return self._cluster_influence[1]

    @cache_readonly
    def params_one(self):
        """One-step parameter estimates without each group."""
        return np.asarray(self.results.params) - self.d_params

    @cache_readonly
    def dfbetas(self):
        """``d_params`` divided by the naive standard errors."""
        return self.d_params / np.sqrt(np.diag(self.results.cov_naive))

    @cache_readonly
    def cooks_distance(self):
        """Cook's distance of each group, using the naive covariance."""
        d = self.d_params
        return (d * np.linalg.solve(self.results.cov_naive, d.T).T).sum(1) / (
            self.k_params
        )

    def summary_frame(self):
        """
        Create a DataFrame with the influence of each group

        Returns
        -------
        DataFrame
            The ``dfbetas`` in columns ``dfb_<name>``, ``cooks_d`` and
            ``leverage``, indexed by the group labels.
        """
        from pandas import DataFrame

        names = ["dfb_" + name for name in self.results.model.exog_names]
        frame = DataFrame(self.dfbetas, columns=names, index=self.group_labels)
        frame["cooks_d"] = self.cooks_distance
        frame["leverage"] = self.leverage
        return frame
