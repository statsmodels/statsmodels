"""
Conditional logistic, Poisson, and multinomial logit regression
"""

import collections
import itertools
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit, gammaln, logsumexp

import statsmodels.base.model as base
import statsmodels.base.wrapper as wrap
from statsmodels.discrete.discrete_model import (
    MultinomialResults,
    MultinomialResultsWrapper,
)
from statsmodels.formula.formulatools import advance_eval_env
import statsmodels.regression.linear_model as lm
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._validation import array_like, string_like
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import (
    ModelWarning,
    _stacklevel_outside_statsmodels,
)


def _check_cov_type(kwargs):
    """
    Raise if a robust covariance type is requested.

    The conditional likelihood is computed by group and there is no
    observation level score, so only the nonrobust covariance is available.
    """
    cov_type = kwargs.get("cov_type", "nonrobust")
    if cov_type is None or (
        isinstance(cov_type, str)
        and cov_type != "nonrobust"
        and cov_type.lower() == "nonrobust"
    ):
        warnings.warn(
            f"cov_type={cov_type!r} is deprecated and will raise a "
            "NotImplementedError in statsmodels 0.18. The nonrobust covariance "
            "is used. Pass cov_type='nonrobust' or leave it out.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        kwargs["cov_type"] = cov_type = "nonrobust"
    if cov_type != "nonrobust":
        raise NotImplementedError(
            f"cov_type={cov_type!r} is not available for conditional models, "
            "only cov_type='nonrobust' is supported."
        )


class _ConditionalModel(base.LikelihoodModel):

    # inputs with one row for each observation, see Model._row_inputs
    _row_inputs = ("groups", "offset")

    _drop_reason = "having no within-group variance"

    def _drop_group(self, y):
        # A group in which endog is constant does not contribute to the
        # conditional likelihood
        return np.std(y) == 0

    def __init__(self, endog, exog, missing="none", **kwargs):

        if "groups" not in kwargs:
            raise ValueError("'groups' is a required argument")
        from statsmodels.base.data import _match_extra_rows

        names = [name for name in ("groups", "offset") if name in kwargs]
        kwargs.update(
            _match_extra_rows(
                type(self).__name__, endog, {k: kwargs[k] for k in names}, kwargs
            )
        )
        groups = array_like(kwargs["groups"], "groups", ndim=1, dtype=None)
        kwargs["groups"] = groups
        if kwargs.get("offset") is None:
            # An offset that is None is the same as no offset
            kwargs.pop("offset", None)
        else:
            kwargs["offset"] = array_like(kwargs["offset"], "offset", ndim=1)

        # With a formula, the rows with missing values are dropped later
        if kwargs.get("missing_idx") is None:
            if groups.size != np.size(endog):
                msg = "'endog' and 'groups' should have the same dimensions"
                raise ValueError(msg)

            if np.shape(exog)[0] != np.size(endog):
                msg = (
                    "The leading dimension of 'exog' should equal the length of "
                    "'endog'"
                )
                raise ValueError(msg)

        super().__init__(endog, exog, missing=missing, **kwargs)

        if self.data.const_idx is not None:
            msg = "Conditional models should not have an intercept in the design matrix"
            raise ValueError(msg)

        # The data, without the rows that have missing values if they were
        # dropped
        endog, exog, groups = self.endog, self.exog, self.groups
        self.k_params = exog.shape[1]

        # Get the row indices for each group
        row_ix = {}
        for i, g in enumerate(groups):
            if g not in row_ix:
                row_ix[g] = []
            row_ix[g].append(i)

        # Split the data into groups and remove the groups that do not
        # contribute to the conditional likelihood
        offset = getattr(self, "offset", None)
        self._endog_grp = []
        self._exog_grp = []
        self._groupsize = []
        if offset is not None:
            offset = np.asarray(offset)
            self._offset_grp = []
        self._offset = []
        self._sumy = []
        self.nobs = 0
        drops = [0, 0]
        for _, ix in row_ix.items():
            y = endog[ix].flat
            if self._drop_group(y):
                drops[0] += 1
                drops[1] += len(y)
                continue
            self.nobs += len(y)
            self._endog_grp.append(y)
            if offset is not None:
                self._offset_grp.append(offset[ix])
            self._groupsize.append(len(y))
            self._exog_grp.append(exog[ix, :])
            self._sumy.append(np.sum(y))

        if drops[0] > 0:
            msg = (
                f"Dropped {drops[0]} groups and {drops[1]} observations for "
                f"{self._drop_reason}"
            )
            warnings.warn(
                msg, ModelWarning, stacklevel=_stacklevel_outside_statsmodels()
            )

        # This can be pre-computed
        if offset is not None:
            self._endofs = []
            for k, ofs in enumerate(self._offset_grp):
                self._endofs.append(np.dot(self._endog_grp[k], ofs))

        # Number of groups
        self._n_groups = len(self._endog_grp)

        # Used by the elastic net when it refits a model
        self.df_model = self.k_params
        self.df_resid = self.nobs - self.df_model

        # These are the sufficient statistics
        self._xy = []
        self._n1 = []
        for g in range(self._n_groups):
            self._xy.append(np.dot(self._endog_grp[g], self._exog_grp[g]))
            self._n1.append(np.sum(self._endog_grp[g]))

    def hessian(self, params):
        """
        Returns numerical approximation to the Hessian.

        Parameters
        ----------
        params : array_like
            The model parameters.

        Returns
        -------
        ndarray
            The Hessian matrix, approximated numerically from the
            score function.
        """

        from statsmodels.tools.numdiff import _loglike_epsilon, approx_fprime

        params = array_like(params, "params", ndim=1)
        epsilon = _loglike_epsilon(params, 2, self.loglike, self.exog)
        hess = approx_fprime(params, self.score, epsilon=epsilon)
        hess = np.atleast_2d(hess)
        return hess

    def fit(
        self,
        start_params=None,
        method="BFGS",
        maxiter=100,
        full_output=True,
        disp=False,
        fargs=(),
        callback=None,
        retall=False,
        skip_hessian=False,
        **kwargs,
    ):
        """
        Fit the conditional model.

        Parameters
        ----------
        start_params : array_like, optional
            Initial guess of the solution for the loglikelihood
            maximization. The default is an array of zeros.
        method : str, optional
            The `method` determines which solver from `scipy.optimize`
            is used, see `LikelihoodModel.fit` for more information.
        maxiter : int, optional
            The maximum number of iterations to perform.
        full_output : bool, optional
            Set to True to have all available output in the Results
            object's mle_retvals attribute.
        disp : bool, optional
            Set to True to print convergence messages.
        fargs : tuple, optional
            Extra arguments passed to the likelihood function, its score and
            its Hessian. The conditional models do not take any, so this is
            only useful in a subclass that overrides these methods. The
            Hessian computed after the optimization, and so the covariance
            of the parameters, uses `fargs`. The results do not keep
            `fargs`, so ``llf`` evaluates the model without them.
        callback : callable, optional
            Called after each iteration, as callback(xk), where xk is
            the current parameter vector.
        retall : bool, optional
            Set to True to return list of solutions at each iteration.
        skip_hessian : bool, optional
            If False, the covariance matrix is calculated using the
            numerical Hessian after the optimization.  If True, the
            Hessian is not calculated and the returned results have
            no covariance matrix.
        **kwargs
            Additional keyword arguments used by the solver, see
            `LikelihoodModel.fit`. This includes ``warn_convergence``.
            Robust covariance estimators are not available, so ``cov_type``
            must be "nonrobust" if it is passed. The results always use
            the normal distribution, so ``use_t`` is ignored.

            .. versionchanged:: 0.16.0

               ``fargs``, ``callback``, ``retall`` and the additional
               keyword arguments are forwarded to the solver. They were
               previously ignored.

            .. deprecated:: 0.16.0

               ``cov_type=None`` and other spellings of "nonrobust", such as
               "NonRobust", are deprecated and will raise a
               NotImplementedError in 0.18.

            .. deprecated:: 0.16.0

               ``use_t=True`` is ignored. After statsmodels 0.18 is
               released, it will raise a NotImplementedError.

        Returns
        -------
        ConditionalResultsWrapper
            The fitted model results.
        """

        _check_cov_type(kwargs)
        if kwargs.get("use_t"):
            warnings.warn(
                "use_t=True is ignored by conditional models, the p-values and "
                "confidence intervals use the normal distribution. After "
                "statsmodels 0.18 is released, use_t=True will raise a "
                "NotImplementedError.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        rslt = super().fit(
            start_params=start_params,
            method=method,
            maxiter=maxiter,
            full_output=full_output,
            disp=disp,
            fargs=fargs,
            callback=callback,
            retall=retall,
            skip_hessian=skip_hessian,
            **kwargs,
        )

        if skip_hessian:
            cov_params = None
        else:
            cov_params = rslt.cov_params()

        crslt = ConditionalResults(self, rslt.params, cov_params, 1)
        crslt.mle_retvals = rslt.mle_retvals
        crslt.mle_settings = rslt.mle_settings
        crslt.method = method
        rslt = ConditionalResultsWrapper(crslt)
        return rslt

    def fit_regularized(
        self, method="elastic_net", alpha=0.0, start_params=None, refit=False, **kwargs
    ):
        """
        Return a regularized fit to the conditional model.

        Parameters
        ----------
        method : {'elastic_net'}, optional
            Only the `elastic_net` approach is currently implemented.
        alpha : scalar or array_like, optional
            The penalty weight.  If a scalar, the same penalty weight
            applies to all variables in the model.  If a vector, it
            must have the same length as `params`, and contains a
            penalty weight for each coefficient.
        start_params : array_like, optional
            Starting values for `params`.
        refit : bool, optional
            If True, the model is refit using only the variables that
            have non-zero coefficients in the regularized fit.  The
            refitted model is not regularized.
        **kwargs
            Additional keyword arguments for the elastic net fit, see
            `statsmodels.base.elastic_net.fit_elasticnet`. The defaults
            of these are ``maxiter=50``, ``L1_wt=1`` (the lasso),
            ``cnvrg_tol=1e-10`` and ``zero_tol=1e-10``.

        Returns
        -------
        RegularizedResultsWrapper or ConditionalResultsWrapper
            The results of the regularized fit. If `refit` is True, the
            results of the refitted model, as returned by `fit`.

        Notes
        -----
        The penalized objective function uses the number of observations
        of the groups that contribute to the conditional likelihood,
        ``nobs``, see `statsmodels.base.elastic_net.fit_elasticnet`.
        """

        from statsmodels.base.elastic_net import fit_elasticnet

        method = string_like(method, "method", options=("elastic_net",), lower=False)

        defaults = {"maxiter": 50, "L1_wt": 1, "cnvrg_tol": 1e-10, "zero_tol": 1e-10}
        defaults.update(kwargs)

        return fit_elasticnet(
            self,
            method=method,
            alpha=alpha,
            start_params=start_params,
            refit=refit,
            **defaults,
        )

    # Override to allow groups to be passed as a variable name.
    @classmethod
    def from_formula(cls, formula, data, subset=None, drop_cols=None, *args, **kwargs):
        """
        Create a conditional model from a formula and dataframe.

        Parameters
        ----------
        formula : str
            The formula specifying the model. It must not include an
            intercept, for example "y ~ 0 + x1 + x2".
        data : DataFrame
            The data for the model.
        subset : array_like, optional
            An array-like object of booleans, integers, or index values
            that indicate the subset of `data` to use in the model.

            .. versionchanged:: 0.16.0

               `subset` is used. It was ignored before. The column named
               by `groups` is taken from the same rows as the variables of
               the formula. An array given for `groups` has one value per
               selected row.
        drop_cols : array_like, optional
            Columns to drop from the design matrix. Cannot be used to drop
            terms involving categoricals.

            .. versionchanged:: 0.16.0

               The columns are dropped. `drop_cols` was ignored before.
        *args
            Additional positional arguments that are passed to the model.
        groups : str or array_like
            The codes that define the groups. If a str, this is the name
            of the column of `data` that contains the codes. This is a
            required keyword argument.
        **kwargs
            These are passed to the model, with one exception:
            ``eval_env``, the namespace in which variables of the formula
            that are not in `data` are looked up, see
            `statsmodels.base.model.Model.from_formula`.

        Returns
        -------
        ConditionalLogit, ConditionalPoisson or ConditionalMNLogit
            The model instance, of the class this method is called on.
        """

        try:
            groups = kwargs["groups"]
            del kwargs["groups"]
        except KeyError as err:
            raise ValueError("'groups' is a required argument") from err

        if subset is not None:
            # Take the column of groups from the rows of the formula
            data = data.loc[subset]

        if isinstance(groups, str):
            groups = data[groups]

        if "0+" not in formula.replace(" ", ""):
            warnings.warn(
                "Conditional models should not include an intercept",
                ModelWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        advance_eval_env(kwargs)
        model = super().from_formula(
            formula, data, None, drop_cols, *args, groups=groups, **kwargs
        )

        return model


class ConditionalLogit(_ConditionalModel):
    """
    Fit a conditional logistic regression model to grouped data.

    Every group is implicitly given an intercept, but the model is fit using
    a conditional likelihood in which the intercepts are not present.  Thus,
    intercept estimates are not given, but the other parameter estimates can
    be interpreted as being adjusted for any group-level confounders.

    Parameters
    ----------
    endog : array_like
        The response variable, must contain only 0 and 1.
    exog : array_like
        The array of covariates.  Do not include an intercept
        in this array.
    groups : array_like
        Codes defining the groups. This is a required keyword parameter.
    offset : array_like, optional
        A keyword parameter. The offset is added to the linear predictor,
        one value per observation.
    missing : {'none', 'drop', 'raise'}, optional
        If 'none', no nan checking is done. If 'drop', any observations
        with nans are dropped. If 'raise', an error is raised.

    Notes
    -----
    The conditional likelihood of a group sums over all subsets of its
    observations with the observed number of events. The sum is computed in
    logs by a recursion over the observations of the group, so that groups
    of any size can be used.

    .. versionchanged:: 0.16.0

       Groups of about 1000 or more observations raised a RecursionError.
    """

    def __init__(self, endog, exog, missing="none", **kwargs):

        super().__init__(endog, exog, missing=missing, **kwargs)

        if np.any(np.unique(self.endog) != np.r_[0, 1]):
            msg = "endog must be coded as 0, 1"
            raise ValueError(msg)

        self.K = self.exog.shape[1]
        # i.e., self.k_params, for compatibility with MNLogit

        offsets = getattr(self, "_offset_grp", None)
        self._pair_contrasts = [None] * self._n_groups
        for grp, size in enumerate(self._groupsize):
            if size == 2:
                success = int(self._endog_grp[grp][0] == 0)
                failure = 1 - success
                x = self._exog_grp[grp]
                offset_diff = 0.0
                if offsets is not None:
                    ofs = offsets[grp]
                    offset_diff = ofs[success] - ofs[failure]
                self._pair_contrasts[grp] = x[success] - x[failure], offset_diff

        # The likelihood of a group with one event is a softmax over its
        # observations. Batch these very common small groups by group size.
        single_groups = collections.defaultdict(list)
        self._unbatched_groups = []
        for g, size in enumerate(self._groupsize):
            if self._n1[g] == 1:
                single_groups[size].append(g)
            else:
                self._unbatched_groups.append(g)

        self._single_batches = []
        for size, groups in single_groups.items():
            # Bound each design/offset batch to about 512 KiB for float64.
            batch_size = 65536 // (size * (self.K + 1))
            if len(groups) == 1 or batch_size < 2:
                self._unbatched_groups.extend(groups)
                continue
            for start in range(0, len(groups), batch_size):
                indices = groups[start : start + batch_size]
                design, offsets_batch = [], []
                for g in indices:
                    reference = np.argmax(np.asarray(self._endog_grp[g]))
                    exog = self._exog_grp[g]
                    design.append(exog - exog[reference])
                    if offsets is not None:
                        offset = offsets[g]
                        offsets_batch.append(offset - offset[reference])
                    else:
                        offsets_batch.append(np.zeros(size))
                self._single_batches.append(
                    (np.asarray(design), np.asarray(offsets_batch))
                )
        self._unbatched_groups.sort()

    def loglike(self, params):
        """
        Log-likelihood of the conditional logistic model.

        Parameters
        ----------
        params : array_like
            The parameters of the model.

            .. deprecated:: 0.16.0

               An array with one parameter vector in each column, for a model
               without offset, is deprecated and will raise in 0.18.

        Returns
        -------
        float
            The log-likelihood value at `params`, summed over all
            groups.
        """

        if (
            np.ndim(params) == 2
            and np.shape(params)[0] == self.k_params
            and np.shape(params)[1] > 1
            and not hasattr(self, "offset")
        ):
            warnings.warn(
                "params with one vector in each column is deprecated and will "
                "raise a ValueError in statsmodels 0.18. The log-likelihood of "
                "each column is returned. Call loglike once for each vector.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            return np.array([self.loglike(col) for col in np.asarray(params).T])
        params = array_like(params, "params", ndim=1)
        ll = 0
        for design, offset in self._single_batches:
            linear = design @ params + offset
            ll -= logsumexp(linear, axis=1).sum()
        for g in self._unbatched_groups:
            ll += self.loglike_grp(g, params)

        return ll

    def score(self, params):
        """
        Score vector of the conditional logistic model.

        Parameters
        ----------
        params : array_like
            The parameters of the model.

        Returns
        -------
        ndarray
            The score vector at `params`, summed over all groups.
        """

        params = array_like(params, "params", ndim=1)
        score = 0
        for design, offset in self._single_batches:
            linear = design @ params + offset
            shifted = linear - np.max(linear, axis=1, keepdims=True)
            weights = np.exp(shifted)
            weights /= weights.sum(axis=1, keepdims=True)
            score -= np.einsum("ij,ijk->k", weights, design)
        for g in self._unbatched_groups:
            score += self.score_grp(g, params)

        return score

    def _group_log_weights(self, grp, params):
        x = self._exog_grp[grp]
        n_selected = int(self._n1[grp])
        sign = 1
        if n_selected > len(x) - n_selected:
            # Selecting failures with negated weights gives the same likelihood.
            sign = -1
            n_selected = len(x) - n_selected

        eta = sign * (x @ params)
        offsets = getattr(self, "_offset_grp", None)
        if offsets is not None:
            ofs = sign * offsets[grp]
            offset_center = self._log_weight_center(ofs, n_selected)
            eta = eta + (ofs - offset_center)

        eta = eta - self._log_weight_center(eta, n_selected)
        selected = np.asarray(self._endog_grp[grp]) == (sign == 1)
        return x, eta, n_selected, selected, sign

    @staticmethod
    def _log_weight_center(values, n_selected):
        # The largest value controls the singleton normalizer. With more than
        # one selection, keep ordinary weights near zero even with an outlier.
        if n_selected == 1:
            return values.max()
        return np.clip(0, values.min(), values.max())

    def _log_normalizer(self, eta, n_selected, x=None):
        if n_selected == 1:
            # eta is shifted to a maximum of 0, the weights do not overflow.
            # scipy's logsumexp is slow for the many small groups of matched
            # data.
            weights = np.exp(eta)
            total = weights.sum()
            mean = None if x is None else weights @ x / total
            return np.log(total), mean

        log_mass = np.full(n_selected + 1, -np.inf, dtype=eta.dtype)
        log_mass[0] = 0
        if x is not None:
            mean = np.zeros((n_selected + 1, self.k_params), dtype=eta.dtype)

        nobs = len(eta)
        for t, log_weight in enumerate(eta, 1):
            # Retain reachable counts that can still reach the final subset size.
            lower = max(1, n_selected - nobs + t)
            upper = min(t, n_selected)
            count = slice(lower, upper + 1)
            previous = slice(lower - 1, upper)
            skip = log_mass[count]
            take = log_mass[previous] + log_weight
            total = np.logaddexp(skip, take)
            if x is not None:
                # Propagate the conditional mean of the covariate sum.
                mean[count] = (
                    np.exp(skip - total)[:, None] * mean[count]
                    + np.exp(take - total)[:, None] * (mean[previous] + x[t - 1])
                )
            log_mass[count] = total

        return log_mass[n_selected], None if x is None else mean[n_selected]

    def loglike_grp(self, grp, params):
        pair = self._pair_contrasts[grp]
        if pair is not None:
            contrast, offset_diff = pair
            delta = contrast @ params + offset_diff
            return -np.logaddexp(0, -delta)

        _, eta, n_selected, selected, _ = self._group_log_weights(grp, params)
        log_z, _ = self._log_normalizer(eta, n_selected)
        return eta[selected].sum() - log_z

    def score_grp(self, grp, params):
        pair = self._pair_contrasts[grp]
        if pair is not None:
            contrast, offset_diff = pair
            delta = contrast @ params + offset_diff
            return expit(-delta) * contrast

        x, eta, n_selected, selected, sign = self._group_log_weights(grp, params)
        _, mean = self._log_normalizer(eta, n_selected, x=x)
        return sign * (x[selected].sum(axis=0) - mean)


class ConditionalPoisson(_ConditionalModel):
    """
    Fit a conditional Poisson regression model to grouped data.

    Every group is implicitly given an intercept, but the model is fit using
    a conditional likelihood in which the intercepts are not present.  Thus,
    intercept estimates are not given, but the other parameter estimates can
    be interpreted as being adjusted for any group-level confounders.

    Parameters
    ----------
    endog : array_like
        The response variable

        .. versionchanged:: 0.16.0

           Negative values raise a ValueError. The results were meaningless.
    exog : array_like
        The covariates
    groups : array_like
        Codes defining the groups. This is a required keyword parameter.
    offset : array_like, optional
        A keyword parameter. The offset is added to the linear predictor,
        one value per observation.
    missing : {'none', 'drop', 'raise'}, optional
        If 'none', no nan checking is done. If 'drop', any observations
        with nans are dropped. If 'raise', an error is raised.

    Notes
    -----
    Groups in which every count is zero do not contribute to the conditional
    likelihood and are dropped.

    .. versionchanged:: 0.16.0

       Groups in which every count is the same positive number are used.
       They contribute to the conditional likelihood, but were dropped
       before, which gave wrong estimates.

    .. versionchanged:: 0.16.0

       ``loglike`` and ``llf`` of the results include the logarithm of the
       multinomial coefficients, which do not depend on the parameters. They
       were too low by this constant before. The parameter estimates and
       standard errors do not change.
    """

    _drop_reason = "having only zero counts"

    def __init__(self, endog, exog, missing="none", **kwargs):
        super().__init__(endog, exog, missing=missing, **kwargs)
        # complex endog is deprecated and only warns until 0.18
        if np.isrealobj(self.endog) and np.any(self.endog < 0):
            raise ValueError("endog must be counts, it has negative values")
        # Given its total, the counts of a group are multinomial. This is the
        # logarithm of the multinomial coefficients, summed over the groups.
        self._log_coef = sum(
            gammaln(total + 1) - gammaln(np.asarray(y) + 1).sum()
            for total, y in zip(self._sumy, self._endog_grp, strict=True)
        )

    def _drop_group(self, y):
        # A group with a constant positive count contributes to the
        # conditional likelihood, only a group without counts does not
        return np.sum(y) == 0

    def loglike(self, params):
        """
        Log-likelihood of the conditional Poisson model.

        Parameters
        ----------
        params : array_like
            The parameters of the model.

        Returns
        -------
        float
            The log-likelihood value at `params`, summed over all
            groups.
        """

        ofs = None
        if hasattr(self, "offset"):
            ofs = self._offset_grp

        ll = self._log_coef

        for i in range(len(self._endog_grp)):

            xb = np.dot(self._exog_grp[i], params)
            if ofs is not None:
                xb += ofs[i]
            exb = np.exp(xb)
            y = self._endog_grp[i]
            ll += np.dot(y, xb)
            s = exb.sum()
            ll -= self._sumy[i] * np.log(s)

        return ll

    def score(self, params):
        """
        Score vector of the conditional Poisson model.

        Parameters
        ----------
        params : array_like
            The parameters of the model.

        Returns
        -------
        ndarray
            The score vector at `params`, summed over all groups.
        """

        ofs = None
        if hasattr(self, "offset"):
            ofs = self._offset_grp

        score = 0.0

        for i in range(len(self._endog_grp)):

            x = self._exog_grp[i]
            xb = np.dot(x, params)
            if ofs is not None:
                xb += ofs[i]
            exb = np.exp(xb)
            s = exb.sum()
            y = self._endog_grp[i]
            score += np.dot(y, x)
            score -= self._sumy[i] * np.dot(exb, x) / s

        return score


class ConditionalResults(base.LikelihoodModelResults):
    """
    Results of a conditional logit or conditional Poisson model.

    Parameters
    ----------
    model : ConditionalLogit or ConditionalPoisson
        The model instance used to estimate the parameters.
    params : ndarray
        The estimated parameters.
    normalized_cov_params : ndarray or None
        The covariance matrix of the estimated parameters, None if it was
        not computed.
    scale : float
        The scale of the covariance matrix, 1 for conditional models.

    Attributes
    ----------
    nobs : int
        The number of observations in the groups that contribute to the
        conditional likelihood.
    n_groups : int
        The number of groups that contribute to the conditional likelihood.
    method : str
        The name of the optimizer.
    mle_retvals : dict
        The values returned by the optimizer.
    mle_settings : dict
        The settings of the optimizer.
    """

    def __init__(self, model, params, normalized_cov_params, scale):

        super().__init__(
            model, params, normalized_cov_params=normalized_cov_params, scale=scale
        )
        self.nobs = model.nobs
        self.n_groups = model._n_groups
        self._group_stats = [
            f"{min(model._groupsize):d}",
            f"{max(model._groupsize):d}",
            f"{np.mean(model._groupsize):.1f}",
        ]

    def summary(self, yname=None, xname=None, title=None, alpha=0.05):
        """
        Summarize the fitted model.

        Parameters
        ----------
        yname : str, optional
            Default is `y`
        xname : list of str, optional
            Names for the exogenous variables, default is "var_xx".
            Must match the number of parameters in the model
        title : str, optional
            Title for the top table. If not None, then this replaces the
            default title
        alpha : float, optional
            Significance level for the confidence intervals

        Returns
        -------
        smry : Summary instance
            This holds the summary tables and text, which can be printed or
            converted to various output formats.

        See Also
        --------
        statsmodels.iolib.summary.Summary : class to hold summary
            results
        """

        top_left = [
            ("Dep. Variable:", None),
            ("Model:", None),
            ("Log-Likelihood:", None),
            ("Method:", [self.method]),
            ("Date:", None),
            ("Time:", None),
        ]

        top_right = [
            ("No. Observations:", None),
            ("No. groups:", [self.n_groups]),
            ("Min group size:", [self._group_stats[0]]),
            ("Max group size:", [self._group_stats[1]]),
            ("Mean group size:", [self._group_stats[2]]),
        ]

        if title is None:
            kind = "Poisson" if isinstance(self.model, ConditionalPoisson) else "Logit"
            title = f"Conditional {kind} Model Regression Results"

        # create summary tables
        from statsmodels.iolib.summary import Summary

        smry = Summary()
        smry.add_table_2cols(
            self,
            gleft=top_left,
            gright=top_right,  # [],
            yname=yname,
            title=title,
        )
        smry.add_table_params(
            self, yname=yname, xname=xname, alpha=alpha, use_t=self.use_t
        )

        return smry


class ConditionalMNLogit(_ConditionalModel):
    """
    Fit a conditional multinomial logit model to grouped data.

    Parameters
    ----------
    endog : array_like
        The dependent variable, must be integer-valued, coded
        0, 1, ..., c-1, where c is the number of response
        categories.

        .. versionchanged:: 0.16.0

           Codes that are not integers raise a ValueError. Their fractions were
           discarded.

        .. versionchanged:: 0.16.0

           A code from 0 to the largest value of endog without an observation
           in a group with more than one category raises a ValueError. The
           coefficients were not identified, for example with codes 1, 2, 3.
    exog : array_like
        The independent variables.
    groups : array_like
        Codes defining the groups. This is a required keyword parameter.
    missing : {'none', 'drop', 'raise'}, optional
        If 'none', no nan checking is done. If 'drop', any observations
        with nans are dropped. If 'raise', an error is raised.

    Notes
    -----
    Equivalent to femlogit in Stata.

    .. versionchanged:: 0.16.0

       ``aic``, ``bic`` and ``info_criteria`` of the results count the
       ``exog.shape[1] * (k_cat - 1)`` estimated parameters. They also counted
       ``k_cat - 1`` intercepts, which the conditional model does not have.
       ``k_params`` is the number of parameters; it was ``exog.shape[1]``.

    .. versionchanged:: 0.16.0

       With at least two columns in ``exog`` and three categories, ``bse`` of
       the results, and so ``tvalues``, ``pvalues``, ``conf_int`` and
       ``summary``, assigned the standard errors to the wrong parameters. The
       rows and columns of ``cov_params`` are now ordered by category and then
       by the columns of ``exog``, as in ``MNLogit``. They were ordered by the
       columns of ``exog`` first.

    .. versionchanged:: 0.16.0

       ``loglike`` was too low by a constant if a category occurs more than
       once in a group, and so was ``llf`` of the results, while ``aic`` and
       ``bic`` were too high. With two categories ``llf`` now equals the value
       of ``ConditionalLogit``. The parameter estimates and standard errors do
       not change.

    References
    ----------
    Gary Chamberlain (1980).  Analysis of covariance with qualitative
    data. The Review of Economic Studies.  Vol. 47, No. 1, pp. 225-238.
    """

    def __init__(self, endog, exog, missing="none", **kwargs):

        super().__init__(endog, exog, missing=missing, **kwargs)

        # endog must be integers
        codes = self.endog.astype(int)
        # complex endog is deprecated and only warns until 0.18
        if np.isrealobj(self.endog) and np.any(codes != self.endog):
            raise ValueError("endog must be coded as 0, 1, ..., k - 1")
        self.endog = codes

        self.k_cat = int(self.endog.max()) + 1
        self.df_model = (self.k_cat - 1) * self.exog.shape[1]
        self.df_resid = self.nobs - self.df_model
        # one parameter for each column of exog and category but the first
        self.k_params = self.df_model
        self._ynames_map = {j: str(j) for j in range(self.k_cat)}
        # the labels of the results, as in MNLogit
        self.data.category_names = pd.RangeIndex(self.k_cat)
        self.data.cov_names = pd.MultiIndex.from_product(
            ([str(j) for j in range(1, self.k_cat)], self.data.xnames),
            names=(self.endog_names, None),
        )
        self.J = self.k_cat  # Unfortunate name, needed for results
        self.K = self.exog.shape[1]  # for compatibility with MNLogit

        if self.endog.min() < 0:
            msg = "endog may not contain negative values"
            raise ValueError(msg)

        # The coefficients of a category that is not in a group of the
        # likelihood are not identified, and with codes such as 1, 2, 3 the
        # reference category is such a category
        if self._n_groups:
            observed = np.unique(np.concatenate(self._endog_grp).astype(int))
            if not np.array_equal(observed, np.arange(self.k_cat)):
                missing_codes = np.setdiff1d(np.arange(self.k_cat), observed)
                raise ValueError(
                    "endog must be coded as 0, 1, ..., k - 1 and every code "
                    "must be in a group with more than one category. There is "
                    f"no such observation of {missing_codes.tolist()}."
                )

        grx = collections.defaultdict(list)
        for k, v in enumerate(self.groups):
            grx[v].append(k)
        self._group_labels = list(grx.keys())
        self._group_labels.sort()
        self._grp_ix = [grx[k] for k in self._group_labels]
        # loglike sums over the permutations of endog in a group. Permutations
        # that only exchange equal categories are the same outcome, so each
        # outcome is counted n_1! n_2! ... times, for n_j members in category j.
        self._log_repeats = sum(
            gammaln(np.bincount(self.endog[ii]) + 1).sum() for ii in self._grp_ix
        )

    def fit(
        self,
        start_params=None,
        method="BFGS",
        maxiter=100,
        full_output=True,
        disp=False,
        fargs=(),
        callback=None,
        retall=False,
        skip_hessian=False,
        rng=None,
        **kwargs,
    ):
        """
        Fit the conditional multinomial logit model.

        Parameters
        ----------
        start_params : array_like, optional
            Initial guess of the solution for the loglikelihood
            maximization.  If None, random values are drawn using
            `rng`.
        method : str, optional
            The `method` determines which solver from `scipy.optimize`
            is used, see `LikelihoodModel.fit` for more information.
        maxiter : int, optional
            The maximum number of iterations to perform.
        full_output : bool, optional
            Set to True to have all available output in the Results
            object's mle_retvals attribute.
        disp : bool, optional
            Set to True to print convergence messages.
        fargs : tuple, optional
            Extra arguments passed to the likelihood function, its score and
            its Hessian. The conditional models do not take any, so this is
            only useful in a subclass that overrides these methods. The
            Hessian computed after the optimization, and so the covariance
            of the parameters, uses `fargs`. The results do not keep
            `fargs`, so ``llf`` and the statistics computed from it, such as
            ``aic`` and ``bic``, evaluate the model without them.
        callback : callable, optional
            Called after each iteration, as callback(xk), where xk is
            the current parameter vector.
        retall : bool, optional
            Set to True to return list of solutions at each iteration.
        skip_hessian : bool, optional
            If False, the covariance matrix is calculated using the
            numerical Hessian after the optimization.  If True, the
            Hessian is not calculated and the returned results have
            no covariance matrix.
        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            Used to draw random starting values for `start_params` when
            `start_params` is None. If `rng` is None, the legacy global
            (singleton) ``RandomState`` provided by ``numpy.random`` is
            used; this behavior is deprecated and will change to
            creating a new ``Generator`` using fresh entropy from the
            operating system in a future release. If `rng` is an int or
            array of ints, a new ``Generator`` is created, seeded with
            `rng`. If `rng` is already a ``Generator`` or ``RandomState``
            instance, that instance is used.

            .. deprecated:: 0.15

               After statsmodels 0.16 is released, the default
               (``rng=None``) method for producing random start_params
               will change to a new instance of a
               ``numpy.random.Generator``. To obtain deterministic
               starting values today, either pass a ``Generator`` or
               ``RandomState`` explicitly using `rng`, or call
               ``numpy.random.seed()`` beforehand.

        **kwargs
            Additional keyword arguments used by the solver, see
            `LikelihoodModel.fit`. This includes ``warn_convergence``.
            Robust covariance estimators are not available, so ``cov_type``
            must be "nonrobust" if it is passed.

            .. deprecated:: 0.16.0

               ``cov_type=None`` and other spellings of "nonrobust", such as
               "NonRobust", are deprecated and will raise a
               NotImplementedError in 0.18.

            .. versionchanged:: 0.16.0

               ``fargs``, ``callback``, ``retall`` and the additional
               keyword arguments are forwarded to the solver. They were
               previously ignored.

        Returns
        -------
        MultinomialResultsWrapper
            The fitted model results.
        """

        _check_cov_type(kwargs)

        if start_params is None:
            q = self.exog.shape[1]
            c = self.k_cat - 1
            if rng is not None:
                generator = check_random_state(rng)
                start_params = generator.normal(size=q * c)
            else:
                warnings.warn(
                    "When start_params is not specified, random values are "
                    "used. After statsmodels 0.16 is released, the default method "
                    "for producing random values will be a new instance of a "
                    "numpy.random.Generator. To control the generation of "
                    "start_param using random values, pass a Generator or "
                    "RandomState using the ``rng`` keyword argument. ",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                start_params = np.random.normal(size=q * c)

        # Do not call super(...).fit because it cannot handle the 2d-params.
        rslt = base.LikelihoodModel.fit(
            self,
            start_params=start_params,
            method=method,
            maxiter=maxiter,
            full_output=full_output,
            disp=disp,
            fargs=fargs,
            callback=callback,
            retall=retall,
            skip_hessian=skip_hessian,
            **kwargs,
        )

        rslt.params = rslt.params.reshape((self.exog.shape[1], -1))
        if rslt.normalized_cov_params is not None:
            # loglike uses the parameters by row, MultinomialResults by column
            ix = np.arange(rslt.params.size).reshape(rslt.params.shape).ravel("F")
            rslt.normalized_cov_params = rslt.normalized_cov_params[np.ix_(ix, ix)]
        rslt = _ConditionalMNLogitResults(self, rslt)

        # Not clear what the null likelihood should be, there is no intercept
        # so the null model is not clearly defined.  This is needed for summary
        # to work.
        rslt.set_null_options(llnull=np.nan)

        return MultinomialResultsWrapper(rslt)

    def loglike(self, params):
        """
        Log-likelihood of the conditional multinomial logit model.

        Parameters
        ----------
        params : ndarray
            The flattened parameter array, of length
            ``exog.shape[1] * (k_cat - 1)``.

        Returns
        -------
        float
            The log-likelihood value at `params`, summed over all
            groups.
        """

        q = self.exog.shape[1]
        c = self.k_cat - 1

        pmat = params.reshape((q, c))
        pmat = np.concatenate((np.zeros((q, 1)), pmat), axis=1)
        lpr = np.dot(self.exog, pmat)

        ll = 0.0

        # denom - immediately calculate the sums for the selected elements

        for ii in self._grp_ix:
            x = lpr[ii, :]
            jj = np.arange(x.shape[0], dtype=int)
            y = self.endog[ii]
            denom = np.sum(x[jj, list(itertools.permutations(y))], axis=1)
            ll += x[(jj, y)].sum() - logsumexp(denom)

        return ll + self._log_repeats

    def score(self, params):
        """
        Score vector of the conditional multinomial logit model.

        Parameters
        ----------
        params : ndarray
            The flattened parameter array, of length
            ``exog.shape[1] * (k_cat - 1)``.

        Returns
        -------
        ndarray
            The flattened score vector at `params`, summed over all
            groups.
        """

        q = self.exog.shape[1]
        c = self.k_cat - 1

        pmat = params.reshape((q, c))
        pmat = np.concatenate((np.zeros((q, 1)), pmat), axis=1)
        lpr = np.dot(self.exog, pmat)

        grad = np.zeros((q, c))
        for ii in self._grp_ix:
            x = lpr[ii, :]
            jj = np.arange(x.shape[0], dtype=int)
            y = self.endog[ii]
            denomg = np.zeros((q, c)).T

            # Extract itertools.permutations(y) to the list
            iter_ = np.array(list(itertools.permutations(y)))

            # Instead of iterative exponential value of sums of
            # selected elements and their product by selected
            # elements from self.exog, we calculate them at
            # once (exp_sum, exog_exp_multy).
            exp_sum = np.exp(np.sum(x[jj, iter_], axis=1))
            denom = np.sum(exp_sum)

            ind_exog = np.arange(iter_.shape[1], dtype=np.int32)
            hist = len(iter_)
            mask = iter_ != 0
            iexog = np.take(ind_exog, mask.nonzero()[1])
            iexog = iexog.reshape((hist, int(len(iexog) / hist)))
            ii_ = np.take(ii, iexog)
            exog_exp_multy = self.exog[ii_, :] * exp_sum[:, np.newaxis, np.newaxis]
            ind_iter = iter_[mask].reshape((hist, int(len(iter_[mask]) / hist))) - 1
            np.add.at(denomg, ind_iter, exog_exp_multy)
            denomg = denomg.T

            for i, r in enumerate(y):
                if r != 0:
                    grad[:, r - 1] += self.exog[ii[i], :]

            grad -= denomg / denom

        return grad.flatten()


class ConditionalResultsWrapper(lm.RegressionResultsWrapper):
    pass


wrap.populate_wrapper(ConditionalResultsWrapper, ConditionalResults)


class _ConditionalMNLogitResults(MultinomialResults):
    """
    Results of a conditional multinomial logit model.

    The model has no intercepts, so ``df_model`` is the number of estimated
    parameters, which ``aic``, ``bic`` and ``info_criteria`` count.
    """

    @cache_readonly
    def _k_params_ic(self):
        # MultinomialResults adds the J - 1 intercepts that df_model of MNLogit
        # excludes
        return self.df_model

    @property
    def im_ratio(self):
        """Not available, the model has no score of the observations"""
        raise NotImplementedError(
            "im_ratio is not available for conditional models, they do not have "
            "a score for each observation."
        )
