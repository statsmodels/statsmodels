"""
Created on Sat Aug 22 20:24:42 2015

Author: Josef Perktold
License: BSD-3
"""


from itertools import pairwise
import warnings

import numpy as np
import pandas as pd
from pandas.api.types import CategoricalDtype, is_numeric_dtype
from scipy import optimize, stats

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.base.model import (
    GenericLikelihoodModel,
    GenericLikelihoodModelResults,
    Model,
)
import statsmodels.base.wrapper as wrap
from statsmodels.discrete.discrete_margins import (
    DiscreteMargins,
    _get_count_effects,
    _get_dummy_effects,
)
from statsmodels.formula.formulatools import advance_eval_env
from statsmodels.iolib.summary import summary_params_frame

# for results wrapper:
import statsmodels.regression.linear_model as lm
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._validation import (
    PandasWrapper,
    array_like,
    float_like,
    string_like,
)
from statsmodels.tools.docstring_helpers import Appender
from statsmodels.tools.sm_exceptions import (
    SpecificationWarning,
    _stacklevel_outside_statsmodels,
)


class OrderedModel(GenericLikelihoodModel):
    """
    Ordinal Model based on logistic or normal distribution

    The parameterization corresponds to the proportional odds model in the
    logistic case.
    The model assumes that the endogenous variable is ordered but that the
    labels have no numeric interpretation besides the ordering.

    The model is based on a latent linear variable, where we observe only a
    discretization.

    y_latent = X beta + u

    The observed variable is defined by the interval

    y = {0 if y_latent <= cut_0
         1 if cut_0 < y_latent <= cut_1
         ...
         K if cut_K < y_latent

    The probability of observing y=k conditional on the explanatory variables
    X is given by

    prob(y = k | x) = Prob(cut_k < y_latent <= cut_k+1)
                    = Prob(cut_k - x beta < u <= cut_k+1 - x beta
                    = F(cut_k+1 - x beta) - F(cut_k - x beta)

    Where F is the cumulative distribution of u which is either the normal
    or the logistic distribution, but can be set to any other continuous
    distribution. We use standardized distributions to avoid identifiability
    problems.

    Parameters
    ----------
    endog : array_like
        Endogenous or dependent ordered categorical variable with k levels.
        Labels or values of endog will internally transformed to consecutive
        integers, 0, 1, 2, ...
        Series with ordered Categorical as dtype should be preferred as it
        gives the order relation between the levels.
        If endog is not a pandas Categorical, then categories are
        sorted in lexicographic order (by numpy.unique).
    exog : array_like or None
        Exogenous, explanatory variables. This should not include an intercept.
        A DataFrame is also accepted. If None, the model has no explanatory
        variables and only the thresholds are estimated.
        See Notes about constant when using formulas.
    offset : array_like, optional
        Offset is added to the linear prediction with coefficient equal to 1.
        1-d with one value for each observation.

        .. deprecated:: 0.16.0

           A Series or DataFrame is paired
           with endog by position, with a
           ``LabelMatchingWarning`` where matching by label would change the
           result. After statsmodels 0.18 is released, it is matched by label,
           as now with the option ``future.match_labels``, see
           :ref:`labelled_inputs`.
    distr : {"probit", "logit"} or distribution instance, optional
        The default is currently 'probit' which uses the normal distribution
        and corresponds to an ordered Probit model. The distribution is
        assumed to have the main methods of scipy.stats distributions, mainly
        cdf, pdf and ppf. The inverse cdf, ppf, is only use to calculate
        starting values. A frozen scipy.stats distribution, for example
        ``scipy.stats.t(4)``, can be used to fix shape parameters.

        .. versionchanged:: 0.16.0

           Frozen scipy.stats distributions and distributions without a
           ``name`` attribute are accepted.
    **kwds
        Extra keyword arguments passed to the model, for example
        ``missing``.

    Notes
    -----
    Status: experimental, core results are verified, still subclasses
    `GenericLikelihoodModel` which will change in future versions.

    The parameterization of OrderedModel requires that there is no constant in
    the model, neither explicit nor implicit. The constant is equivalent to
    shifting all thresholds and is therefore not separately identified.

    Patsy's formula specification does not allow a design matrix without
    explicit or implicit constant if there are categorical variables (or maybe
    splines) among explanatory variables. As workaround, statsmodels removes an
    explicit intercept.

    Consequently, there are two valid cases to get a design matrix without
    intercept when using formulas:

    - specify a model without explicit and implicit intercept which is possible
      if there are only numerical variables in the model.
    - specify a model with an explicit intercept which statsmodels will remove.

    Models with an implicit intercept will be overparameterized, the parameter
    estimates will not be fully identified, cov_params will not be invertible
    and standard errors might contain nans. The computed results will be
    dominated by numerical imprecision coming mainly from convergence tolerance
    and numerical derivatives.

    The model will raise a ValueError if a remaining constant is detected.

    .. versionchanged:: 0.16.0

       A ``SpecificationWarning`` is raised if the columns of ``exog`` are
       linearly dependent, that is, if the design matrix is numerically rank
       deficient.

    .. versionchanged:: 0.16.0

       The standard errors, also of the marginal effects, are corrected for
       regressors with large values, for example income in dollars. The
       numerical derivatives used steps that did not depend on the units of
       exog.

    ``bootstrap`` of the results raises a ValueError if a bootstrap sample does
    not contain all levels of endog, because the thresholds of the levels that
    are not in the sample are not identified.

    .. versionchanged:: 0.16.0

       ``bootstrap`` raises a ValueError for a bootstrap sample that does not
       contain all levels of endog. Before, it raised an unrelated error or
       returned estimates with fewer elements than ``params``.
    """

    _formula_max_endog = np.inf
    # inputs with one row for each observation, see Model._row_inputs
    _row_inputs = ("offset",)

    def __init__(self, endog, exog, offset=None, distr="probit", **kwds):
        from statsmodels.base.data import _match_extra_rows

        offset = _match_extra_rows(
            type(self).__name__, endog, {"offset": offset}, kwds
        )["offset"]

        if distr == "probit":
            self.distr = stats.norm
        elif distr == "logit":
            self.distr = stats.logistic
        else:
            self.distr = distr

        if offset is not None:
            offset = np.asarray(offset)
            if offset.ndim > 0:
                # an offset with a single column, for example a DataFrame,
                # is converted to 1-dim
                offset = array_like(offset, "offset", ndim=1)

        endog, labels, is_pandas = self._check_inputs(endog, exog)

        # offset is passed to the data handling so that rows with missing
        # values are also dropped from it
        super().__init__(endog, exog, offset=offset, **kwds)
        k_levels = None  # initialize
        if is_pandas:
            # the data handling converts the codes to double; they are indices
            self.endog = self.endog.astype(np.intp)
        if not is_pandas:
            if self.endog.ndim == 1:
                unique, index = np.unique(self.endog, return_inverse=True)
                self.endog = index
                # the labels keep the dtype of the data, for example integer
                # levels, which the data handling converts to double
                labels = unique.astype(np.asarray(self.data.orig_endog).dtype)
                # isna also handles string labels
                if pd.isna(labels).any():
                    msg = (
                        "NaN in dependent variable detected. "
                        "Missing values need to be removed."
                    )
                    raise ValueError(msg)
            elif self.endog.ndim == 2:
                if not hasattr(self, "model_spec"):
                    raise ValueError("2-dim endog not supported")
                # this branch is currently only in support of from_formula
                # we need to initialize k_levels correctly for df_resid
                k_levels = self.endog.shape[1]
                labels = []
                # Note: Doing the following here would break from_formula
                # self.endog = self.endog.argmax(1)

        if self.k_constant > 0:
            raise ValueError("There should not be a constant in the model")

        self._initialize_labels(labels, k_levels=k_levels)

        # GenericLikelihoodModel initializes df_model to rank(exog) - 1, and
        # to nan without exog.
        if self.df_model + 1 < self.k_vars:
            warnings.warn(
                "The design matrix is numerically rank deficient. Individual "
                "coefficients and standard errors may be unreliable.",
                SpecificationWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        # adjust df
        self.k_extra = self.k_levels - 1
        self.df_model = self.k_vars
        self.df_resid = self.nobs - (self.k_vars + self.k_extra)

        self.results_class = OrderedResults
        # needed to recreate the model, for example in bootstrap
        self._init_keys.append("distr")
        # bootstrap copies the labels to the models of the bootstrap samples,
        # so that fit detects a sample that does not contain all levels
        self.cloneattr = ["labels"]

    def _check_inputs(self, endog, exog):
        """
        Handle endog that is pandas Categorical

        Checks if self.distrib is legal and provides Pandas ordered Categorical
        support for endog.

        Parameters
        ----------
        endog : array_like
            Endogenous, dependent variable, 1-D.
        exog : array_like
            Exogenous, explanatory variables.
            Currently not used.

        Returns
        -------
        endog : array_like or pandas Series
            If the original endog is a pandas ordered Categorical Series,
            then the returned endog are the ``codes``, i.e., integer
            representation of ordered categorical variable. If it is a
            Series that is not numeric, for example of strings, then the
            returned endog are the codes of its sorted unique values.
        labels : None or list
            If original endog is pandas ordered Categorical Series, then the
            categories are returned, and for a Series that is not numeric
            its sorted unique values. Otherwise ``labels`` is None.
        is_pandas : bool
            This is True if original endog is a pandas ordered Categorical
            Series or a Series that is not numeric and False otherwise.
        """

        # frozen distributions keep the scipy.stats distribution in dist
        distr = getattr(self.distr, "dist", self.distr)
        if not isinstance(distr, stats.rv_continuous):
            name = getattr(distr, "name", type(distr).__name__)
            msg = f"{name} is not a scipy.stats distribution."
            warnings.warn(
                msg, RuntimeWarning, stacklevel=_stacklevel_outside_statsmodels()
            )

        labels = None
        is_pandas = False
        if isinstance(endog, pd.Series):
            if isinstance(endog.dtypes, CategoricalDtype):
                if not endog.dtype.ordered:
                    warnings.warn(
                        "the endog has ordered == False, "
                        "risk of capturing a wrong order for the "
                        "categories. ordered == True preferred.",
                        SpecificationWarning,
                        stacklevel=_stacklevel_outside_statsmodels(),
                    )

                endog_name = endog.name
                labels = endog.values.categories
                endog = endog.cat.codes
                if endog.min() == -1:  # means there is a missing value
                    raise ValueError(
                        "missing values in categorical endog are not supported"
                    )
                endog.name = endog_name
                is_pandas = True
            elif not is_numeric_dtype(endog.dtype):
                # labels that are not numbers, for example strings, are sorted
                # by numpy.unique as for other endog; the index is kept
                if endog.isna().any():
                    raise ValueError(
                        "NaN in dependent variable detected. "
                        "Missing values need to be removed."
                    )
                labels, codes = np.unique(endog.to_numpy(), return_inverse=True)
                endog = PandasWrapper(endog).wrap(codes)
                is_pandas = True

        return endog, labels, is_pandas

    def _initialize_labels(self, labels, k_levels=None):
        """
        Set up category labels, level count, and threshold names

        Parameters
        ----------
        labels : sequence
            The category labels of the ordered endogenous variable.
        k_levels : int, optional
            The number of levels/categories. If None, it is inferred from
            the length of `labels`.
        """
        self.labels = labels
        if k_levels is None:
            self.k_levels = len(labels)
        else:
            self.k_levels = k_levels

        if self.exog is not None:
            self.nobs, self.k_vars = self.exog.shape
        else:  # no exog in model
            self.nobs, self.k_vars = self.endog.shape[0], 0

        threshold_names = [str(x) + "/" + str(y) for x, y in pairwise(labels)]

        # from GenericLikelihoodModel.fit
        if self.exog is not None:
            # avoid extending several times
            if len(self.exog_names) > self.k_vars:
                raise RuntimeError("something wrong with exog_names, too long")
            self.exog_names.extend(threshold_names)
        else:
            self.data.xnames = threshold_names

    @classmethod
    def from_formula(cls, formula, data, subset=None, drop_cols=None, *args, **kwargs):

        # we want an explicit Intercept in the model that we can remove
        # Removing constant with "0 +" or "- 1" does not work for categ. exog

        endog_name = formula.split("~")[0].strip()
        original_endog = data[endog_name]
        advance_eval_env(kwargs)
        model = super().from_formula(
            formula, data, *args, drop_cols=["Intercept"], **kwargs
        )

        if model.endog.ndim == 2:
            if not (
                isinstance(original_endog.dtype, CategoricalDtype)
                and original_endog.dtype.ordered
            ):
                msg = (
                    "Only ordered pandas Categorical are supported as "
                    "endog in formulas"
                )
                raise ValueError(msg)

            labels = original_endog.values.categories
            model._initialize_labels(labels)
            model.endog = model.endog.argmax(1)
            model.data.ynames = endog_name

        return model

    from_formula.__func__.__doc__ = Model.from_formula.__doc__

    def cdf(self, x):
        """
        Cdf evaluated at x

        Parameters
        ----------
        x : array_like
            Points at which cdf is evaluated. In the model `x` is the latent
            variable plus threshold constants.

        Returns
        -------
        ndarray
            Value of the cumulative distribution function of the underlying
            latent variable evaluated at x.
        """
        return self.distr.cdf(x)

    def pdf(self, x):
        """
        Pdf evaluated at x

        Parameters
        ----------
        x : array_like
            Points at which cdf is evaluated. In the model `x` is the latent
            variable plus threshold constants.

        Returns
        -------
        ndarray
            Value of the probability density function of the underlying
            latent variable evaluated at x.
        """
        return self.distr.pdf(x)

    def prob(self, low, upp):
        """
        Interval probability

        Probability that value is in interval (low, upp], computed as

            prob = cdf(upp) - cdf(low)

        Parameters
        ----------
        low : array_like
            Lower bound for interval
        upp : array_like
            Upper bound for interval

        Returns
        -------
        float or ndarray
            Probability that value falls in interval (low, upp]
        """
        return np.maximum(self.cdf(upp) - self.cdf(low), 0)

    def transform_threshold_params(self, params):
        """
        Transformation of the parameters in the optimization

        Parameters
        ----------
        params : array_like
            Contains (exog_coef, transformed_thresholds) where exog_coef are
            the coefficient for the explanatory variables in the linear term,
            transformed threshold or cutoff points. The first, lowest threshold
            is unchanged, all other thresholds are in terms of exponentiated
            increments.

        Returns
        -------
        thresh : ndarray
            Thresh are the thresholds or cutoff constants for the intervals,
            with ``-inf`` and ``inf`` added as the first and last element,
            k_levels + 1 values in total.
        """
        th_params = params[-(self.k_levels - 1) :]
        thresh = np.concatenate((th_params[:1], np.exp(th_params[1:]))).cumsum()
        thresh = np.concatenate(([-np.inf], thresh, [np.inf]))
        return thresh

    def transform_reverse_threshold_params(self, params):
        """
        Obtain transformed thresholds from original thresholds or cutoffs

        Parameters
        ----------
        params : array_like
            Threshold values, cutoff constants for choice intervals, which
            need to be monotonically increasing. The last element, the upper
            bound ``inf`` of the last interval, is ignored, so that
            ``transform_threshold_params(params)[1:]`` can be used.

        Returns
        -------
        thresh_params : ndarray
            Transformed threshold parameter.
            The first, lowest threshold is unchanged, all other thresholds are
            in terms of exponentiated increments.
            Transformed parameters can be any real number without restrictions.
        """
        thresh_params = np.concatenate((params[:1], np.log(np.diff(params[:-1]))))
        return thresh_params

    def predict(self, params, exog=None, offset=None, which="prob"):
        """
        Predicted probabilities for each level of the ordinal endog

        Parameters
        ----------
        params : array_like
            Parameters for the Model, (exog_coef, transformed_thresholds).
        exog : array_like, optional
            Design / exogenous data. If exog is None, model exog is used.
        offset : array_like, optional
            Offset is added to the linear prediction with coefficient
            equal to 1. If offset is not provided and exog
            is None, uses the model's offset if present.  If not, uses
            0 as the default value.
        which : {"prob", "linpred", "cum", "cumprob"}, optional
            Determines which statistic is predicted.

            - prob : predicted probabilities to be in each choice. 2-dim.
            - linpred : 1-dim linear prediction of the latent variable
              ``x b + offset``
            - cum or cumprob : predicted cumulative probability to be in
              choice k or lower

        Returns
        -------
        predicted values : ndarray
            If which is "prob", then 2-dim predicted probabilities with
            observations in rows and one column for each category or level of
            the categorical dependent variable.
            If which is "cumprob", then "prob" are cumulatively added to get the
            cdf at k, i.e., probability of observing choice k or lower.
            If which is "linpred", then the conditional prediction of the
            latent variable is returned. In this case, the return is
            one-dimensional.
        """
        # note, exog and offset handling is in linpred
        which = string_like(
            which, "which", options=("prob", "linpred", "cum", "cumprob"),
            lower=False,
        )

        thresh = self.transform_threshold_params(params)
        xb = self._linpred(params, exog=exog, offset=offset)
        if which == "linpred":
            return xb
        xb = xb[:, None]
        low = thresh[:-1] - xb
        upp = thresh[1:] - xb
        if which == "prob":
            prob = self.prob(low, upp)
            return prob
        else:  # which in ("cum", "cumprob")
            cumprob = self.cdf(upp)
            return cumprob

    def _linpred(self, params, exog=None, offset=None):
        """
        Linear prediction of latent variable `x b + offset`

        Parameters
        ----------
        params : ndarray
            Parameters for the model, (exog_coef, transformed_thresholds)
        exog : array_like, optional
            Design / exogenous data. If exog is None, model exog is used.
        offset : array_like, optional
            Offset is added to the linear prediction with coefficient
            equal to 1. If offset is not provided and exog
            is None, uses the model's offset if present.  If not, uses
            0 as the default value.

        Returns
        -------
        linear : ndarray
            1-dim linear prediction given by exog times linear params plus
            offset. This is the prediction for the underlying latent variable.
            If exog and offset are None, then the predicted values are zero.
        """
        if exog is None:
            exog = self.exog
            if offset is None:
                offset = self.offset
        elif offset is None:
            offset = 0

        if offset is not None:
            # an offset with a single column is converted to 1-dim
            offset = array_like(offset, "offset", ndim=1)

        if exog is not None:
            _exog = array_like(exog, "exog", dtype=np.floating, mindim=None)
            _params = np.asarray(params)
            linpred = _exog.dot(_params[: -(self.k_levels - 1)])
        else:  # means self.exog is also None
            linpred = np.zeros(self.nobs)
        if offset is not None:
            linpred += offset
        return linpred

    def _pdf_thresholds(self, params, exog):
        # The density at the thresholds minus the linear prediction, with
        # shape (nobs, k_levels + 1). It is zero at the infinite bounds of
        # the lowest and the largest level. The marginal effects are not
        # available with an offset, so that there is none.
        params = np.asarray(params)
        if np.iscomplexobj(params):
            # scipy.stats distributions such as logistic drop the imaginary
            # part of the density, which would give a wrong complex step
            # derivative. margeff_cov_params uses finite differences instead.
            raise TypeError("complex params are not supported")
        thresh = self.transform_threshold_params(params)[1:-1]
        linpred = np.dot(exog, params[: self.k_vars])
        dens = self.pdf(thresh - linpred[:, None])
        zeros = np.zeros((dens.shape[0], 1))
        return np.column_stack((zeros, dens, zeros))

    def _derivative_exog(
        self, params, exog=None, transform="dydx", dummy_idx=None, count_idx=None
    ):
        """
        Derivative of the probabilities of the levels with respect to exog.

        Used by `get_margeff` of the results for the marginal effects.

        Parameters
        ----------
        params : ndarray
            Parameters for the model, (exog_coef, transformed_thresholds).
        exog : ndarray, optional
            The explanatory variables. If None, the exog of the model.
        transform : {"dydx", "eyex", "dyex", "eydx"}, optional
            The transformation of the marginal effects, see `get_margeff`.
        dummy_idx : ndarray, optional
            The columns of exog whose effects are the changes of the
            probabilities when the variable changes from 0 to 1.
        count_idx : ndarray, optional
            The columns of exog whose effects are half the changes of the
            probabilities when the variable changes from its value minus
            one to its value plus one.

        Returns
        -------
        ndarray
            The marginal effects with shape (nobs, k_vars * k_levels), the
            effects of the explanatory variables on each level in turn, as
            for MNLogit.

        Notes
        -----
        The probability of level j is ``F(t_j - x b) - F(t_{j-1} - x b)``,
        so that its derivative with respect to x is
        ``(f(t_{j-1} - x b) - f(t_j - x b)) b``, where f is the density of
        the distribution.
        """
        if exog is None:
            exog = self.exog
        exog = np.asarray(exog)
        dens = self._pdf_thresholds(params, exog)
        # (nobs, k_levels), the derivative with respect to x b
        dprob = dens[:, :-1] - dens[:, 1:]
        coef = np.asarray(params)[: self.k_vars]
        margeff = dprob[:, None, :] * coef[None, :, None]
        if "ex" in transform:
            margeff *= exog[:, :, None]
        if "ey" in transform:
            margeff /= self.predict(params, exog)[:, None, :]

        if count_idx is not None:
            margeff = _get_count_effects(
                margeff, exog, count_idx, transform, self, params
            )
        if dummy_idx is not None:
            margeff = _get_dummy_effects(
                margeff, exog, dummy_idx, transform, self, params
            )
        return margeff.reshape(exog.shape[0], -1, order="F")

    def _derivative_predict(self, params, exog=None, transform="dydx"):
        """
        Derivative of the probabilities of the levels with respect to params.

        Used for the standard errors of the marginal effects of dummy and
        count variables.

        Parameters
        ----------
        params : ndarray
            Parameters for the model, (exog_coef, transformed_thresholds).
        exog : ndarray, optional
            The explanatory variables. If None, the exog of the model.
        transform : {"dydx", "eydx"}, optional
            With "eydx", the derivative of the log probabilities.

        Returns
        -------
        ndarray
            The derivatives with shape (nobs, k_levels, k_params).
        """
        if exog is None:
            exog = self.exog
        exog = np.asarray(exog)
        params = np.asarray(params)
        dens = self._pdf_thresholds(params, exog)
        # the derivative with respect to exog_coef
        dprob = dens[:, :-1] - dens[:, 1:]
        dexog = dprob[:, :, None] * exog[:, None, :]

        # The thresholds are t_m = p_0 + sum_{i=1}^m exp(p_i) for the
        # transformed thresholds p, so that dt_m / dp_0 = 1 and
        # dt_m / dp_i = exp(p_i) for 1 <= i <= m.
        th_params = params[self.k_vars :]
        k_thresh = len(th_params)
        dthresh = np.tril(np.ones((k_thresh, k_thresh)))
        dthresh[:, 1:] *= np.exp(th_params[1:])
        # the derivative of F(t_m - x b) with respect to p, with zeros for
        # the infinite bounds, then of P(y = j) = F(t_j - x b) - F(t_{j-1} - x b)
        dcdf = dens[:, :, None] * np.vstack(
            (np.zeros(k_thresh), dthresh, np.zeros(k_thresh))
        )
        dthresh_params = dcdf[:, 1:] - dcdf[:, :-1]

        dmat = np.concatenate((dexog, dthresh_params), axis=2)
        if "ey" in transform:
            dmat /= self.predict(params, exog)[:, :, None]
        return dmat

    def _bounds(self, params):
        """
        Integration bounds for the observation specific interval

        This defines the lower and upper bounds for the intervals of the
        choices of all observations.

        The bounds for observation are given by

            a_{k_i-1} - linpred_i, a_k_i - linpred_i

        where
        - k_i is the choice in observation i.
        - a_{k_i-1} and a_k_i are thresholds (cutoffs) for choice k_i
        - linpred_i is the linear prediction for observation i

        Parameters
        ----------
        params : ndarray
            Parameters for the model, (exog_coef, transformed_thresholds)

        Returns
        -------
        low : ndarray
            Lower bounds for choice intervals of each observation,
            1-dim with length nobs
        upp : ndarray
            Upper bounds for choice intervals of each observation,
            1-dim with length nobs.
        """
        thresh = self.transform_threshold_params(params)

        thresh_i_low = thresh[self.endog]
        thresh_i_upp = thresh[self.endog + 1]
        xb = self._linpred(params)
        low = thresh_i_low - xb
        upp = thresh_i_upp - xb
        return low, upp

    @Appender(GenericLikelihoodModel.loglike.__doc__)
    def loglike(self, params):

        return self.loglikeobs(params).sum()

    def loglikeobs(self, params):
        """
        Log-likelihood of OrderedModel for all observations

        Parameters
        ----------
        params : array_like
            The parameters of the model.

        Returns
        -------
        loglike_obs : ndarray
            The log likelihood for each observation of the model evaluated
            at ``params``.
        """
        low, upp = self._bounds(params)
        prob = self.prob(low, upp)
        return np.log(prob + 1e-20)

    def score_obs_(self, params):
        """
        Score, first derivative of loglike for each observation

        This currently only implements the derivative with respect to the
        exog parameters, but not with respect to threshold parameters.

        Parameters
        ----------
        params : array_like
            Parameters for the model, (exog_coef, transformed_thresholds)

        Returns
        -------
        ndarray
            The score for each observation with respect to the exog
            parameters, 2-dim with shape (nobs, k_vars).
        """
        low, upp = self._bounds(params)

        prob = self.prob(low, upp)
        pdf_upp = self.pdf(upp)
        pdf_low = self.pdf(low)

        # TODO the following doesn't work yet because of the incremental exp
        # parameterization. The following was written based on Greene for the
        # simple non-incremental parameterization.
        # k = self.k_levels - 1
        # idx = self.endog
        # score_factor = np.zeros((self.nobs, k + 1 + 2)) #+2 avoids idx bounds
        #
        # rows = np.arange(self.nobs)
        # shift = 1
        # score_factor[rows, shift + idx-1] = -pdf_low
        # score_factor[rows, shift + idx] = pdf_upp
        # score_factor[:, 0] = pdf_upp - pdf_low
        score_factor = (pdf_upp - pdf_low)[:, None]
        score_factor /= prob[:, None]

        so = np.column_stack((-score_factor[:, :1] * self.exog, score_factor[:, 1:]))
        return so

    @property
    def start_params(self):
        """
        Start parameters for the optimization corresponding to null model

        The threshold are computed from the observed frequencies and
        transformed to the exponential increments parameterization.
        The parameters for explanatory variables are set to zero.

        Returns
        -------
        ndarray
            Starting values for the parameters, (exog_coef, threshold).
        """
        # start params based on model without exog
        freq = np.bincount(self.endog) / len(self.endog)
        start_ppf = self.distr.ppf(np.clip(freq.cumsum(), 0, 1))
        start_threshold = self.transform_reverse_threshold_params(start_ppf)
        start_params = np.concatenate((np.zeros(self.k_vars), start_threshold))
        return start_params

    def fit(
        self,
        start_params=None,
        method="nm",
        maxiter=500,
        full_output=1,
        disp=1,
        callback=None,
        retall=0,
        **kwargs,
    ):
        """
        Fit the model by maximum likelihood

        Parameters
        ----------
        start_params : array_like, optional
            Initial guess of the parameters, (exog_coef,
            transformed_thresholds). The default is `start_params`, zero
            coefficients and the thresholds of the model without explanatory
            variables.
        method : str, optional
            The solver from `scipy.optimize`, see `LikelihoodModel.fit` for
            the available methods. The default is "nm", Nelder-Mead.
        maxiter : int, optional
            The maximum number of iterations to perform.
        full_output : bool, optional
            Set to True to have all available output in the Results object's
            mle_retvals attribute.
        disp : bool, optional
            Set to True to print convergence messages.
        callback : callable, optional
            Called after each iteration as ``callback(xk)``, where ``xk`` is
            the current parameter vector.
        retall : bool, optional
            Set to True to return the solution at each iteration in
            ``mle_retvals["allvecs"]`` of the results.
        **kwargs
            Additional keyword arguments passed to
            `GenericLikelihoodModel.fit`, for example ``cov_type``,
            ``cov_kwds`` and options of the solver.

        Returns
        -------
        OrderedResults
            The results instance.
        """

        if len(self.labels) != self.k_levels:
            # only in the model of a bootstrap sample, which has the labels
            # of the original model
            raise ValueError(
                f"A bootstrap sample has {self.k_levels} of the "
                f"{len(self.labels)} levels of endog. The thresholds of the "
                "levels that are not in the sample are not identified."
            )
        fit_method = super().fit
        mlefit = fit_method(
            start_params=start_params,
            method=method,
            maxiter=maxiter,
            full_output=full_output,
            disp=disp,
            callback=callback,
            retall=retall,
            **kwargs,
        )
        # use the proper result class
        ordmlefit = OrderedResults(self, mlefit)

        # TODO: temporary, needs better fix, modelwc adds 1 by default
        ordmlefit.hasconst = 0

        result = OrderedResultsWrapper(ordmlefit)

        return result


class OrderedResults(GenericLikelihoodModelResults):
    """
    Results class for OrderedModel

    This class inherits from GenericLikelihoodModelResults and not all
    inherited methods might be appropriate in this case.

    Parameters
    ----------
    model : OrderedModel
        The estimated model.
    mlefit : LikelihoodModelResults
        The results of the maximum likelihood estimation.
    """

    def _get_endog_name(self, yname, yname_list, all=False):
        """
        The name of endog and the names of its levels.

        All levels are returned whatever `all` is. Unlike MNLogit, no level
        is dropped, and `all` only keeps the signature of
        MultinomialResults._get_endog_name, which DiscreteMargins calls.
        """
        if yname is None:
            yname = self.model.endog_names
        if yname_list is None:
            yname_list = [f"{yname}={label}" for label in self.model.labels]
        return yname, yname_list

    def get_margeff(
        self, at="overall", method="dydx", atexog=None, dummy=False, count=False
    ):
        """
        Get marginal effects of the fitted model

        The marginal effects are the effects of the explanatory variables on
        the probability of each level of endog, as for MNLogit.

        .. versionadded:: 0.16.0

        Parameters
        ----------
        at : {"overall", "mean", "median", "zero", "all"}, optional
            Options are:

            - 'overall', The average of the marginal effects at each
              observation.
            - 'mean', The marginal effects at the mean of each regressor.
            - 'median', The marginal effects at the median of each regressor.
            - 'zero', The marginal effects at zero for each regressor.
            - 'all', The marginal effects at each observation. If `at` is all
              only margeff will be available from the returned object.

            Note that if `atexog` is specified, then marginal effects for all
            variables not specified by `atexog` are calculated using the `at`
            option.
        method : {"dydx", "eyex", "dyex", "eydx"}, optional
            Options are:

            - 'dydx' - dy/dx - No transformation is made and marginal effects
              are returned.  This is the default.
            - 'eyex' - estimate elasticities of variables in `exog` --
              d(lny)/d(lnx)
            - 'dyex' - estimate semi-elasticity -- dy/d(lnx)
            - 'eydx' - estimate semi-elasticity -- d(lny)/dx

            Here y is the probability of a level. Note that transformations
            are done after each observation is calculated. 'dyex' and 'eyex'
            do not make sense for discrete variables.
        atexog : dict or array_like, optional
            Optionally, you can provide the exogenous variables over which to
            get the marginal effects. If this is a dictionary, then the key is
            the zero-indexed column number and the value of the dictionary is
            the value of that variable, a scalar or one value for each
            observation. If this is array_like, then it replaces the exog of
            the model, each row is an observation and a 1-dim array is a single
            observation. The other variables are set according to `at`.
            Default is None for all explanatory variables.
        dummy : bool, optional
            If False, treats binary variables (if present) as continuous.  This
            is the default.  Else if True, treats binary variables as
            changing from 0 to 1.  Note that any variable that is either 0 or 1
            is treated as binary.  Each binary variable is treated separately
            for now.
        count : bool, optional
            If False, treats count variables (if present) as continuous.  This
            is the default.  Else if True, the marginal effect is half the
            change in the probabilities when the variable changes from its
            value minus one to its value plus one.

        Returns
        -------
        DiscreteMargins
            The marginal effects, their standard errors, confidence intervals
            and summary. ``margeff`` has shape ``(k_vars, k_levels)``, with
            the levels in the order of ``model.labels``, and the shape
            ``(nobs, k_vars, k_levels)`` if `at` is "all". See
            `statsmodels.discrete.discrete_margins.DiscreteMargins`.

        Raises
        ------
        NotImplementedError
            If the model has an offset.
        ValueError
            If the model has no explanatory variables, if `at` or `method`
            are not one of the options, and if `dummy` or `count` is True
            with `at` "median" or "zero", or with `method` "eyex" or "dyex".

        Notes
        -----
        The probability of level j is ``F(t_j - x b) - F(t_{j-1} - x b)``,
        where F is the distribution of the model and t are the thresholds.
        Its derivative with respect to x is
        ``(f(t_{j-1} - x b) - f(t_j - x b)) b``, where f is the density.
        The effects on the probabilities of all levels sum to zero for
        `method` "dydx" and "dyex".

        The standard errors use the delta method with ``cov_params`` of the
        results. The derivative of the effects of continuous variables with
        respect to the parameters is computed by finite differences.
        """
        if self.model.offset is not None:
            raise NotImplementedError("Margins with offset are not available.")
        if self.model.k_vars == 0:
            raise ValueError(
                "Marginal effects are not available for a model without "
                "explanatory variables."
            )
        return DiscreteMargins(self, (at, method, atexog, dummy, count))

    def threshold_table(self, alpha=0.05):
        """
        Table of the thresholds (cut points) and their standard errors

        The parameters of the model, and with them the rows of `summary`, are
        the first threshold and the logarithms of the increments between
        successive thresholds. This table has the thresholds themselves.

        .. versionadded:: 0.16.0

        Parameters
        ----------
        alpha : float, optional
            The significance level of the confidence intervals. The default
            0.05 gives 95% confidence intervals.

        Returns
        -------
        DataFrame
            One row for each threshold, indexed by the names of the threshold
            parameters, for example "low/mid". The columns are "coef", the
            threshold, "std err", "z" and "P>|z|" of the test that the
            threshold is zero, and "Conf. Int. Low" and "Conf. Int. Upp.".
            With `use_t` the columns "z" and "P>|z|" are "t" and "P>|t|".

        Raises
        ------
        ValueError
            If `alpha` is not between 0 and 1.

        Notes
        -----
        The standard errors use the delta method with `cov_params` of the
        results, so that a robust covariance is also used here. The
        confidence intervals are symmetric around the thresholds.

        Examples
        --------
        >>> import statsmodels.api as sm
        >>> from statsmodels.miscmodels.ordinal_model import OrderedModel
        >>> data = sm.datasets.anes96.load_pandas().data
        >>> model = OrderedModel(
        ...     data["PID"], data[["selfLR", "age", "educ"]], distr="logit"
        ... )
        >>> results = model.fit(method="bfgs", disp=False)
        >>> table = results.threshold_table()
        >>> print(table[["coef", "std err"]].round(2))
                 coef  std err
        0.0/1.0  3.48     0.35
        1.0/2.0  4.70     0.36
        2.0/3.0  5.38     0.37
        3.0/4.0  5.63     0.37
        4.0/5.0  6.27     0.39
        5.0/6.0  7.43     0.41
        """
        alpha = float_like(alpha, "alpha")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be between 0 and 1")

        k_vars = self.model.k_vars
        params = np.asarray(self.params)
        thresh = self.model.transform_threshold_params(params)[1:-1]
        # The thresholds are t_m = p_0 + sum_{i=1}^m exp(p_i) for the
        # transformed thresholds p
        jac = np.tril(np.ones((len(thresh), len(thresh))))
        jac[:, 1:] *= np.exp(params[k_vars + 1 :])
        cov = np.asarray(self.cov_params())[k_vars:, k_vars:]
        bse = np.sqrt(np.diag(jac @ cov @ jac.T))

        # the same distribution as for the parameters in summary
        if self.use_t:
            df_resid = getattr(self, "df_resid_inference", self.df_resid)
            dist = stats.t(df_resid)
        else:
            dist = stats.norm
        tvalues = thresh / bse
        pvalues = 2 * dist.sf(np.abs(tvalues))
        q = dist.ppf(1 - alpha / 2)
        conf_int = np.column_stack((thresh - q * bse, thresh + q * bse))
        return summary_params_frame(
            (self, thresh, bse, tvalues, pvalues, conf_int),
            xname=self.model.exog_names[k_vars:],
            alpha=alpha,
            use_t=self.use_t,
        )

    def pred_table(self):
        """
        Prediction table

        Returns
        -------
        DataFrame
            Counts of the observations by observed category (rows) and
            predicted category (columns), with the totals in the last row
            and column ("All"). The predicted category is the one with the
            largest predicted probability. The categories are labeled
            0, 1, ..., k_levels - 1.
        """
        # todo: add category labels
        categories = np.arange(self.model.k_levels)
        observed = pd.Categorical(self.model.endog, categories=categories, ordered=True)
        predicted = pd.Categorical(
            self.predict().argmax(1), categories=categories, ordered=True
        )
        table = pd.crosstab(
            predicted, observed.astype(int), margins=True, dropna=False
        ).T.fillna(0)
        return table

    @cache_readonly
    def llnull(self):
        """
        Value of the loglikelihood of model without explanatory variables

        .. versionchanged:: 0.16.0

           With an offset, the null model keeps the offset and its thresholds
           are estimated. Before, the loglikelihood was evaluated at the
           thresholds of the observed frequencies, which maximize it only
           without an offset.
        """
        params_null = self.model.start_params
        if self.model.offset is None:
            return self.model.loglike(params_null)

        # With an offset, the thresholds of the observed frequencies are only
        # start values, the null model has to be estimated
        k_vars = self.model.k_vars

        def nloglike(threshold_params):
            params = np.concatenate((np.zeros(k_vars), threshold_params))
            return -self.model.loglike(params)

        res = optimize.minimize(nloglike, params_null[k_vars:], method="BFGS")
        return -res.fun

    # next 3 are copied from discrete
    @cache_readonly
    def prsquared(self):
        """
        McFadden's pseudo-R-squared. `1 - (llf / llnull)`
        """
        return 1 - np.divide(self.llf, self.llnull)

    @cache_readonly
    def llr(self):
        """
        Likelihood ratio chi-squared statistic; `-2*(llnull - llf)`
        """
        return -2 * (self.llnull - self.llf)

    @cache_readonly
    def llr_pvalue(self):
        """
        The chi-squared probability of getting a log-likelihood ratio
        statistic greater than llr.  llr has a chi-squared distribution
        with degrees of freedom `df_model`.
        """
        # number of restrictions is number of exog
        return stats.distributions.chi2.sf(self.llr, self.model.k_vars)

    @cache_readonly
    def resid_prob(self):
        """
        Probability residual

        Probability-scale residual is ``P(Y < y) − P(Y > y)`` where ``y`` is
        the observed choice and ``Y`` is a random variable corresponding to
        the predicted distribution.

        Calculations based on work by:

        Shepherd BE, Li C, Liu Q (2016) Probability-scale residuals for
        continuous, discrete, and censored data.
        The Canadian Journal of Statistics. 44:463-476.

        Li C and Shepherd BE (2012) A new residual for ordinal outcomes.
        Biometrika. 99: 473-480

        """
        from statsmodels.stats.diagnostic_gen import prob_larger_ordinal_choice

        endog = self.model.endog
        fitted = self.predict()
        r = prob_larger_ordinal_choice(fitted)[1]
        resid_prob = r[np.arange(endog.shape[0]), endog]
        return resid_prob


class OrderedResultsWrapper(lm.RegressionResultsWrapper):
    _attrs = {
        "resid_prob": "rows",
    }
    _wrap_attrs = wrap.union_dicts(lm.RegressionResultsWrapper._wrap_attrs, _attrs)


wrap.populate_wrapper(OrderedResultsWrapper, OrderedResults)


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "LikelihoodModel": "statsmodels.base.model:LikelihoodModel",
    },
)
