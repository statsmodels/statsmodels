"""
Beta regression for modeling rates and proportions

References
----------
Grün, Bettina, Ioannis Kosmidis, and Achim Zeileis. Extended beta regression
in R: Shaken, stirred, mixed, and partitioned. No. 2011-22. Working Papers in
Economics and Statistics, 2011.

Smithson, Michael, and Jay Verkuilen. "A better lemon squeezer?
Maximum-likelihood regression with beta-distributed dependent variables."
Psychological methods 11.1 (2006): 54.
"""

import warnings

import numpy as np
from scipy.special import gammaln as lgamma

from statsmodels.base.model import (
    GenericLikelihoodModel,
    GenericLikelihoodModelResults,
    _LLRMixin,
)
import statsmodels.base.wrapper as wrap
from statsmodels.formula._manager import FormulaManager
from statsmodels.formula.formulatools import advance_eval_env, get_matrices_eval_env
from statsmodels.genmod import families
import statsmodels.regression.linear_model as lm
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._validation import array_like
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

LOGIT_LINK = families.links.Logit()
LOG_LINK = families.links.Log()


class _EndogRangeError(ValueError, AssertionError):
    """
    Error for endog of BetaModel outside the open interval (0, 1)

    It is also an AssertionError, which was raised before, until
    statsmodels 0.18 is released.
    """


_init_example = """

    Beta regression with default of logit-link for exog and log-link
    for precision.

    >>> import numpy as np
    >>> import pandas as pd
    >>> import statsmodels.api as sm
    >>> from statsmodels.othermod.api import BetaModel
    >>> rng = np.random.default_rng(12345)
    >>> x = rng.uniform(size=100)
    >>> exog = sm.add_constant(x)
    >>> mu = 1 / (1 + np.exp(0.5 - x))
    >>> endog = rng.beta(10 * mu, 10 * (1 - mu))
    >>> mod = BetaModel(endog, exog)
    >>> rslt = mod.fit()
    >>> print(rslt.summary().tables[1])
    ==============================================================================
                     coef    std err          z      P>|z|      [0.025      0.975]
    ------------------------------------------------------------------------------
    const         -0.3293      0.117     -2.813      0.005      -0.559      -0.100
    x1             0.7553      0.223      3.385      0.001       0.318       1.193
    precision      2.3148      0.135     17.142      0.000       2.050       2.580
    ==============================================================================

    We can also specify a formula and a specific structure and use the
    identity-link for precision.

    >>> from statsmodels.genmod.families.links import Identity
    >>> dat = pd.DataFrame({"iyield": rng.uniform(0.05, 0.45, 32),
    ...                     "batch": np.tile(np.arange(1, 11), 4)[:32],
    ...                     "temp": rng.uniform(200, 450, 32)})
    >>> mod = BetaModel.from_formula('iyield ~ C(batch, Treatment(10)) + temp',
    ...                              dat, exog_precision_formula='~ temp',
    ...                              link_precision=Identity())

    In the case of proportion-data, we may think that the precision depends on
    the number of measurements. E.g for sequence data, on the number of
    sequence reads covering a site:

    >>> df = pd.DataFrame({"disease": rng.integers(0, 2, 100),
    ...                    "age": rng.uniform(20, 60, 100),
    ...                    "gender": rng.choice(["f", "m"], 100),
    ...                    "coverage": rng.integers(10, 30, 100),
    ...                    "methylation": rng.beta(3, 3, 100)})
    >>> formula = 'methylation ~ disease + age + gender + coverage'
    >>> mod = BetaModel.from_formula(formula, df,
    ...                              exog_precision_formula='~ coverage')
    >>> rslt = mod.fit()

"""


class BetaModel(GenericLikelihoodModel):
    __doc__ = f"""
    Beta Regression

    The Model is parameterized by mean and precision. Both can depend on
    explanatory variables through link functions.

    Parameters
    ----------
    endog : array_like
        1d array of endogenous response variable.
    exog : array_like
        A nobs x k array where `nobs` is the number of observations and `k`
        is the number of regressors. An intercept is not included by default
        and should be added by the user (models specified using a formula
        include an intercept by default). See `statsmodels.tools.add_constant`.
    exog_precision : array_like, optional
        2d array of variables for the precision. A 1d array is a single
        variable.

        .. versionchanged:: 0.16.0

           Lists and 1d arrays are accepted. Before, they raised an
           exception. A DataFrame with boolean columns, here and in
           ``predict``, is converted to double. Before, it raised an
           exception.
    link : a link instance, optional
        Any link in sm.families.links for mean, should have range in
        interval [0, 1]. Default is logit-link.
    link_precision : a link instance, optional
        Any link in sm.families.links for precision, should have
        range in positive line. Default is log-link.
    **kwds : extra keywords
        Keyword options that will be handled by super classes.
        Not all general keywords will be supported in this class.

    Notes
    -----
    Status: experimental, new in 0.13.
    Core results are verified, but api can change and some extra results
    specific to Beta regression are missing.

    .. versionchanged:: 0.16.0

       Rows with missing values are dropped with ``missing="drop"``, the
       default of ``from_formula``. Before, the default ``exog_precision``
       did not match the remaining rows, an ``exog_precision`` with two or
       more columns raised an exception, and a missing value in ``endog``
       failed the check of its range. A value of ``endog`` outside the open
       interval (0, 1) raises a ValueError with a message instead of a bare
       AssertionError.

    .. versionchanged:: 0.16.0

       The default start values work with the square root link of the
       precision. ``fit`` raised about nan values.

    .. deprecated:: 0.16.0

       Until statsmodels 0.18 is released, the ValueError for ``endog``
       outside the open interval (0, 1) is also an AssertionError and is
       preceded by a FutureWarning. After that, it will only be a
       ValueError. Catch ValueError instead of AssertionError.

    Examples
    --------
    {_init_example}

    See Also
    --------
    :ref:`links`

    """

    # inputs with one row for each observation, see Model._row_inputs
    _row_inputs = ("exog_precision",)

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "_k_mean" not in state:
            # Pickled by statsmodels 0.15. The names of the precision
            # parameters follow those of the mean, and are "precision" for
            # the default exog_precision and "precision-<name>" otherwise
            names = [str(name) for name in self.data.xnames]
            self._default_exog_precision = names[-1] == "precision"
            k_precision = 1
            if not self._default_exog_precision:
                k_precision = sum(n.startswith("precision-") for n in names)
            self._k_mean = len(names) - k_precision

    def __init__(
        self,
        endog,
        exog,
        exog_precision=None,
        link=LOGIT_LINK,
        link_precision=LOG_LINK,
        **kwds,
    ):
        from statsmodels.base.data import _match_extra_rows

        exog_precision = _match_extra_rows(
            type(self).__name__, endog, {"exog_precision": exog_precision}, kwds
        )["exog_precision"]
        # Only the default exog_precision, a column of ones, is known to be
        # a constant precision for new rows of exog
        self._default_exog_precision = exog_precision is None

        if exog_precision is None:
            extra_names = ["precision"]
        elif hasattr(exog_precision, "columns"):
            extra_names = [f"precision-{zc}" for zc in exog_precision.columns]
            # Boolean columns, such as dummies, would make an object or
            # boolean array. The frame is kept, so that the data handling
            # aligns its rows.
            exog_precision = exog_precision.astype(np.float64)
        else:
            exog_precision = array_like(exog_precision, "exog_precision", ndim=2)
            extra_names = [
                f"precision-{zc}" for zc in range(1, exog_precision.shape[1] + 1)
            ]

        kwds["extra_params_names"] = extra_names

        super().__init__(endog, exog, exog_precision=exog_precision, **kwds)
        # endog and the default exog_precision are checked and created after
        # the rows with missing values have been dropped
        if not np.all((0 < self.endog) & (self.endog < 1)):
            warnings.warn(
                "BetaModel raises a ValueError for endog outside the open "
                "interval (0, 1). Until statsmodels 0.18 is released, it is "
                "also an AssertionError, as raised before. After that, it will "
                "only be a ValueError. Catch ValueError instead of "
                "AssertionError.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            raise _EndogRangeError("endog must be in the open interval (0, 1)")
        if self.exog_precision is None:
            self.exog_precision = np.ones((len(self.endog), 1), dtype="f")
        self.link = link
        self.link_precision = link_precision
        # not needed, handled by super:
        # self.exog_precision = exog_precision
        # inherited df do not account for precision params
        self.nobs = self.endog.shape[0]
        self.k_extra = 1
        # number of mean parameters, kept for prediction after remove_data
        self._k_mean = self.exog.shape[1]
        self.df_model = self.nparams - 2
        self.df_resid = self.nobs - self.nparams
        assert len(self.exog_precision) == len(self.endog)
        self.hess_type = "oim"
        self._init_keys.extend(["link", "link_precision"])
        self._null_drop_keys = ["exog_precision"]
        del kwds["extra_params_names"]
        self._check_kwargs(kwds)
        self.results_class = BetaResults
        self.results_class_wrapper = BetaResultsWrapper

    @classmethod
    def from_formula(cls, formula, data, exog_precision_formula=None, *args, **kwargs):
        """
        Create a `BetaModel` from a formula and dataframe.

        Parameters
        ----------
        formula : str or generic Formula object
            The formula specifying the model for the mean.
        data : array_like
            The data for the model. See Notes.
        exog_precision_formula : str, optional
            The formula specifying the model for the precision. If None,
            then the precision model only has a constant term (see the
            `exog_precision` parameter of `BetaModel`). It is evaluated with
            the same data and ``eval_env`` as ``formula``.

            .. versionchanged:: 0.16.0

               Variables that are not in ``data`` are looked up in the
               namespace that ``eval_env`` selects. Before, they were not
               found.

            .. versionchanged:: 0.16.0

               Rows with missing values in the variables of
               ``exog_precision_formula`` are handled as those in
               ``formula``: they are dropped with ``missing="drop"``, the
               default, and raise with ``missing="raise"``. Before, an
               exception was raised because the formulas had different
               numbers of rows.
        *args
            Additional positional arguments passed to the model.
        **kwargs
            Additional keyword arguments passed to the model, except
            ``subset``, the rows of ``data`` to use, and ``eval_env``, the
            namespace in which variables of the formulas that are not in
            ``data`` are looked up, as in
            :meth:`statsmodels.base.model.Model.from_formula`.

        Returns
        -------
        model : BetaModel instance
        """
        if exog_precision_formula is not None:

            mgr = FormulaManager()
            subset = kwargs.get("subset")
            precision_data = data if subset is None else data.loc[subset]
            Z = mgr.get_matrices(
                exog_precision_formula,
                precision_data,
                eval_env=get_matrices_eval_env(kwargs.get("eval_env")),
                pandas=False,
                na_action=mgr.get_na_action(action="drop"),
            )
            missing_mask = mgr.missing_mask
            if np.any(missing_mask):
                # The rows that the formula dropped are put back as missing
                # values, so that the missing value handling of the model
                # treats them as missing values in the mean formula
                Z_full = np.full((len(missing_mask), Z.shape[1]), np.nan)
                Z_full[~missing_mask] = Z
                Z = Z_full
            kwargs["exog_precision"] = Z
        advance_eval_env(kwargs)
        return super().from_formula(formula, data, *args, **kwargs)

    def _get_exogs(self):
        return (self.exog, self.exog_precision)

    def _exog_precision_predict(self, exog, exog_precision):
        """
        exog_precision for prediction

        If exog is given without exog_precision and the model was created
        without exog_precision, then the precision is a constant and a
        column of ones is used for the rows of exog. If the model was
        created with exog_precision, even a constant column, then it is used
        with a FutureWarning if it has as many rows as exog. Otherwise a
        column of ones is used with a FutureWarning if it is a column of ones
        and exog has the columns of the mean, and a ValueError is raised if
        not.
        """
        if exog_precision is not None:
            # also boolean columns, such as dummies, of a DataFrame
            return array_like(
                exog_precision,
                "exog_precision",
                dtype=np.floating,
                mindim=None,
                allow_complex=False,
            )
        exog_prec = self.exog_precision
        if exog is None:
            return exog_prec
        if self._default_exog_precision:
            # one row for each row of exog, none for a single 1-dim row
            return np.ones(np.shape(exog)[:-1] + (1,))
        # a single 1-dim row of exog is one row
        nrows = np.atleast_2d(exog).shape[0]
        if nrows != exog_prec.shape[0]:
            # a single column of ones is an intercept, so that the precision is
            # the same for all observations. exog is not used for it, so only
            # an exog of the mean takes this path.
            values = np.asarray(exog)
            if (
                exog_prec.shape[1] == 1
                and np.all(exog_prec == 1)
                and values.dtype.kind in "biuf"
                and values.ndim in (1, 2)
                and values.shape[-1] == self._k_mean
            ):
                warnings.warn(
                    "exog is given without exog_precision and the model's "
                    "exog_precision, a column of ones, has another number of "
                    "rows. This is deprecated and will raise a ValueError in "
                    "statsmodels 0.18. A column of ones is used, one row for "
                    "each row of exog. Pass exog_precision for new data.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                return np.ones(np.shape(exog)[:-1] + (1,))
            raise ValueError(
                "exog_precision is required if exog is given and the model was "
                "created with exog_precision. The model's exog_precision has "
                f"{exog_prec.shape[0]} rows and exog has {nrows}."
            )
        warnings.warn(
            "exog is given without exog_precision, so the rows of the model's "
            "exog_precision are used for the rows of exog. Pass exog_precision "
            "for new data. After statsmodels 0.18 is released, this will raise "
            "a ValueError.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return exog_prec

    def predict(self, params, exog=None, exog_precision=None, which="mean"):
        """
        Predict values for mean or precision

        Parameters
        ----------
        params : array_like
            The model parameters.
        exog : array_like, optional
            Array of predictor variables for mean.
        exog_precision : array_like, optional
            Array of predictor variables for precision parameter.
        which : {"mean", "precision", "linear", "linear-precision", "var"}, optional
            Statistic to predict. Default is "mean".

            - "mean" : mean, conditional expectation E(endog | exog)
            - "precision" : predicted precision
            - "linear" : linear predictor for the mean function
            - "linear-precision" : linear predictor for the precision parameter
            - "var" : returns the estimated variance of endog implied by the
              model.

            .. deprecated:: 0.16.0

               The aliases "linpred" for "linear", and "linpred_precision"
               and "linear_precision" for "linear-precision", are deprecated
               and will be removed after statsmodels 0.18 is released.

        Returns
        -------
        ndarray
            The predicted values.

        Notes
        -----
        .. versionchanged:: 0.16.0

           A complex `exog_precision` is deprecated and gives a
           ``FutureWarning``. It will raise a ``TypeError`` after statsmodels
           0.18 is released.

           If `exog` is given and `exog_precision` is None, then a model
           created without `exog_precision`, whose precision is a
           constant, uses that constant for the rows of `exog`. Before, the
           rows of the model's default `exog_precision` were used, which
           raised unless `exog` had as many rows. An `exog_precision` given
           when the model was created is not treated as a constant, even if
           it is a constant column.

        .. versionchanged:: 0.16.0

           If `exog` is given without `exog_precision` and the model was
           created with `exog_precision`, then the precision, the variance
           and the distribution need `exog_precision`. If `exog` has as
           many rows as the model's `exog_precision`, then the model's
           `exog_precision` is used, as before, with a FutureWarning. After
           statsmodels 0.18 is released, this will raise a ValueError. If
           the number of rows differs, then a ValueError is raised. Before,
           the precision had the rows of the model's `exog_precision`, not
           those of `exog`, and for a single row of `exog` the variance and
           the distribution parameters were repeated for those rows.

        .. deprecated:: 0.16.0

           If the model's `exog_precision` is a column of ones, an `exog` with
           the columns of the model's `exog`, another number of rows and no
           `exog_precision` gives the precision
           of a column of ones, one value for each row of `exog`, with a
           ``FutureWarning``. It will raise a ``ValueError`` after statsmodels
           0.18 is released.
        """
        # deprecated old names and misspelling
        if which in ("linpred", "linpred_precision", "linear_precision"):
            new_which = "linear" if which == "linpred" else "linear-precision"
            warnings.warn(
                f'which="{which}" is deprecated and will be removed after '
                f'statsmodels 0.18 is released. Use which="{new_which}" instead.',
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            which = new_which

        k_mean = self._k_mean
        if which in ["mean", "linear"]:
            if exog is None:
                exog = self.exog
            else:
                exog = array_like(exog, "exog", dtype=np.floating, mindim=None)
            params_mean = params[:k_mean]
            # Zparams = params[k_mean:]
            linpred = np.dot(exog, params_mean)
            if which == "mean":
                mu = self.link.inverse(linpred)
                res = mu
            else:
                res = linpred

        elif which in ["precision", "linear-precision"]:
            exog_precision = self._exog_precision_predict(exog, exog_precision)
            params_prec = params[k_mean:]
            linpred_prec = np.dot(exog_precision, params_prec)

            if which == "precision":
                phi = self.link_precision.inverse(linpred_prec)
                res = phi
            else:
                res = linpred_prec

        elif which == "var":
            res = self._predict_var(params, exog=exog, exog_precision=exog_precision)

        else:
            raise ValueError(f"which = {which} is not available")

        return res

    def _predict_precision(self, params, exog_precision):
        """
        Predict values for precision function for given exog_precision

        Parameters
        ----------
        params : array_like
            The model parameters.
        exog_precision : array_like
            Array of predictor variables for precision.

        Returns
        -------
        ndarray
            Predicted precision.
        """
        k_mean = self._k_mean
        params_precision = params[k_mean:]
        linpred_prec = np.dot(exog_precision, params_precision)
        phi = self.link_precision.inverse(linpred_prec)

        return phi

    def _predict_var(self, params, exog=None, exog_precision=None):
        """
        Predict values for conditional variance V(endog | exog)

        Parameters
        ----------
        params : array_like
            The model parameters.
        exog : array_like, optional
            Array of predictor variables for mean.
        exog_precision : array_like, optional
            Array of predictor variables for precision.

        Returns
        -------
        ndarray
            Predicted conditional variance.
        """
        mean = self.predict(params, exog=exog)
        exog_precision = self._exog_precision_predict(exog, exog_precision)
        precision = self._predict_precision(params, exog_precision=exog_precision)

        var_endog = mean * (1 - mean) / (1 + precision)
        return var_endog

    def loglikeobs(self, params):
        """
        Loglikelihood for observations of the Beta regression model

        Parameters
        ----------
        params : array_like
            The parameters of the model, coefficients for linear predictors
            of the mean and of the precision function.

        Returns
        -------
        loglike : ndarray
            The log likelihood for each observation of the model evaluated
            at `params`.
        """
        return self._llobs(self.endog, self.exog, self.exog_precision, params)

    def _llobs(self, endog, exog, exog_precision, params):
        """
        Loglikelihood for observations with data arguments

        Parameters
        ----------
        endog : ndarray
            1d array of endogenous variable.
        exog : ndarray
            2d array of explanatory variables.
        exog_precision : ndarray
            2d array of explanatory variables for precision.
        params : ndarray
            The parameters of the model, coefficients for linear predictors
            of the mean and of the precision function.

        Returns
        -------
        loglike : ndarray
            The log likelihood for each observation of the model evaluated
            at `params`.
        """
        y, X, Z = endog, exog, exog_precision
        nz = Z.shape[1]

        params_mean = params[:-nz]
        params_prec = params[-nz:]
        linpred = np.dot(X, params_mean)
        linpred_prec = np.dot(Z, params_prec)

        mu = self.link.inverse(linpred)
        phi = self.link_precision.inverse(linpred_prec)

        eps_lb = 1e-200
        alpha = np.clip(mu * phi, eps_lb, np.inf)
        beta = np.clip((1 - mu) * phi, eps_lb, np.inf)

        ll = (
            lgamma(phi)
            - lgamma(alpha)
            - lgamma(beta)
            + (mu * phi - 1) * np.log(y)
            + (((1 - mu) * phi) - 1) * np.log(1 - y)
        )

        return ll

    def score(self, params):
        """
        Returns the score vector of the log-likelihood

        Parameters
        ----------
        params : array_like
            Parameter at which score is evaluated.

        Returns
        -------
        score : ndarray
            First derivative of loglikelihood function.

        References
        ----------
        .. [1] http://www.tandfonline.com/doi/pdf/10.1080/00949650903389993
        """
        sf1, sf2 = self.score_factor(params)

        d1 = np.dot(sf1, self.exog)
        d2 = np.dot(sf2, self.exog_precision)
        return np.concatenate((d1, d2))

    def _score_check(self, params):
        """
        Inherited score with finite differences

        Parameters
        ----------
        params : ndarray
            Parameter at which score is evaluated.

        Returns
        -------
        ndarray
            Score based on numerical derivatives.
        """
        return super().score(params)

    def score_factor(self, params, endog=None):
        """
        Derivative of loglikelihood function w.r.t. linear predictors

        This needs to be multiplied with the exog to obtain the score_obs.

        Parameters
        ----------
        params : array_like
            Parameter at which score is evaluated.
        endog : ndarray, optional
            Values to use instead of the model's endog. If None, then the
            model's endog is used.

        Returns
        -------
        sf1 : ndarray
            Score factor for the mean parameters.
        sf2 : ndarray
            Score factor for the precision parameters.

        Notes
        -----
        The score_obs can be obtained from the score factors ``sf1, sf2``
        using

            - d1 = sf1[:, None] * exog
            - d2 = sf2[:, None] * exog_precision

        """
        from scipy import special

        digamma = special.psi

        y = self.endog if endog is None else endog
        X, Z = self.exog, self.exog_precision
        nz = Z.shape[1]
        Xparams = params[:-nz]
        Zparams = params[-nz:]

        # NO LINKS
        mu = self.link.inverse(np.dot(X, Xparams))
        phi = self.link_precision.inverse(np.dot(Z, Zparams))

        eps_lb = 1e-200  # lower bound for evaluating digamma, avoids -inf
        alpha = np.clip(mu * phi, eps_lb, np.inf)
        beta = np.clip((1 - mu) * phi, eps_lb, np.inf)

        ystar = np.log(y / (1.0 - y))
        dig_beta = digamma(beta)
        mustar = digamma(alpha) - dig_beta
        yt = np.log(1 - y)
        mut = dig_beta - digamma(phi)

        t = 1.0 / self.link.deriv(mu)
        h = 1.0 / self.link_precision.deriv(phi)
        sf1 = phi * t * (ystar - mustar)
        sf2 = h * (mu * (ystar - mustar) + yt - mut)

        return (sf1, sf2)

    def score_hessian_factor(self, params, return_hessian=False, observed=True):
        """
        Derivatives of loglikelihood function w.r.t. linear predictors

        This calculates score and hessian factors at the same time, because
        there is a large overlap in calculations.

        Parameters
        ----------
        params : array_like
            Parameter at which score is evaluated.
        return_hessian : bool, optional
            If False, then only score_factors are returned
            If True, the both score and hessian factors are returned
        observed : bool, optional
            If True, then the observed Hessian is returned (default).
            If False, then the expected information matrix is returned.

        Returns
        -------
        (sf1, sf2) : tuple
            The score factors, as returned by ``score_factor``. Only
            returned if `return_hessian` is False.
        (sf1, sf2), (-jbb, -jbg, -jgg) : tuple of tuples
            The score factors and a tuple with 3 hessian factors,
            corresponding to the upper triangle of the Hessian matrix.
            Only returned if `return_hessian` is True. The hessian factors
            are the second derivatives of the loglikelihood of each
            observation with respect to the linear predictors of the mean
            and of the precision, that is the negative of the information
            factors ``jbb``, ``jbg`` and ``jgg``.
        """
        from scipy import special

        digamma = special.psi

        y, X, Z = self.endog, self.exog, self.exog_precision
        nz = Z.shape[1]
        Xparams = params[:-nz]
        Zparams = params[-nz:]

        # NO LINKS
        mu = self.link.inverse(np.dot(X, Xparams))
        phi = self.link_precision.inverse(np.dot(Z, Zparams))

        # We need to prevent mu = 0 and (1-mu) = 0 in digamma call
        eps_lb = 1e-200  # lower bound for evaluating digamma, avoids -inf
        alpha = np.clip(mu * phi, eps_lb, np.inf)
        beta = np.clip((1 - mu) * phi, eps_lb, np.inf)

        ystar = np.log(y / (1.0 - y))
        dig_beta = digamma(beta)
        mustar = digamma(alpha) - dig_beta
        yt = np.log(1 - y)
        mut = dig_beta - digamma(phi)

        t = 1.0 / self.link.deriv(mu)
        h = 1.0 / self.link_precision.deriv(phi)

        ymu_star = ystar - mustar
        sf1 = phi * t * ymu_star
        sf2 = h * (mu * ymu_star + yt - mut)

        if return_hessian:

            def trigamma(x):
                return special.polygamma(1, x)

            trig_beta = trigamma(beta)
            var_star = trigamma(alpha) + trig_beta
            var_t = trig_beta - trigamma(phi)

            c = -trig_beta
            s = self.link.deriv2(mu)
            q = self.link_precision.deriv2(phi)

            jbb = (phi * t) * var_star
            if observed:
                jbb += s * t**2 * ymu_star

            jbb *= t * phi

            jbg = phi * t * h * (mu * var_star + c)
            if observed:
                jbg -= ymu_star * t * h

            jgg = h**2 * (mu**2 * var_star + 2 * mu * c + var_t)
            if observed:
                jgg += (mu * ymu_star + yt - mut) * q * h**3  # **3 ?

            return (sf1, sf2), (-jbb, -jbg, -jgg)
        else:
            return (sf1, sf2)

    def score_obs(self, params):
        """
        Score, first derivative of the loglikelihood for each observation

        Parameters
        ----------
        params : array_like
            Parameter at which score is evaluated.

        Returns
        -------
        score_obs : ndarray, 2d
            The first derivative of the loglikelihood function evaluated at
            params for each observation.
        """
        sf1, sf2 = self.score_factor(params)

        # elementwise product for each row (observation)
        d1 = sf1[:, None] * self.exog
        d2 = sf2[:, None] * self.exog_precision
        return np.column_stack((d1, d2))

    def hessian(self, params, observed=None):
        """
        Hessian, second derivative of loglikelihood function

        Parameters
        ----------
        params : array_like
            Parameter at which Hessian is evaluated.
        observed : bool, optional
            If True, then the observed Hessian is returned.
            If False, then the expected information matrix is returned.
            If None, the default, then the choice is made by the model's
            ``hess_type`` attribute, which is "oim", i.e. observed, unless
            the last call of ``fit`` used ``cov_type="eim"``.

        Returns
        -------
        hessian : ndarray
            Hessian, i.e., observed information, or expected information matrix.
        """
        if observed is None:
            observed = self.hess_type != "eim"
        _, hf = self.score_hessian_factor(
            params, return_hessian=True, observed=observed
        )

        hf11, hf12, hf22 = hf

        # elementwise product for each row (observation)
        d11 = (self.exog.T * hf11).dot(self.exog)
        d12 = (self.exog.T * hf12).dot(self.exog_precision)
        d22 = (self.exog_precision.T * hf22).dot(self.exog_precision)
        return np.block([[d11, d12], [d12.T, d22]])

    def hessian_factor(self, params, observed=True):
        """
        Derivatives of loglikelihood function w.r.t. linear predictors

        Parameters
        ----------
        params : array_like
            Parameter at which Hessian is evaluated.
        observed : bool, optional
            If True, then the observed Hessian is returned (default).
            If False, then the expected information matrix is returned.

        Returns
        -------
        tuple
            The three hessian factors, corresponding to the upper triangle
            of the Hessian matrix, as returned by ``score_hessian_factor``.
        """
        _, hf = self.score_hessian_factor(
            params, return_hessian=True, observed=observed
        )
        return hf

    def _start_params(self, niter=2):
        """
        Find starting values

        Parameters
        ----------
        niter : int, optional
            Number of iterations of WLS approximation

        Returns
        -------
        sp : ndarray
            start parameters for the optimization

        Notes
        -----
        This calculates a few iteration of weighted least squares. This is not
        a full scoring algorithm.
        """
        # WLS of the mean equation uses the implied weights (inverse variance),
        # WLS for the precision equations uses weights that only take
        # account of the link transformation of the precision endog.
        from statsmodels.regression.linear_model import OLS, WLS

        def link_precision(prec):
            with np.errstate(invalid="ignore"):
                linked = self.link_precision(prec)
            if not np.all(np.isfinite(linked)):
                # The approximate precision of an observation with a large
                # residual is negative, outside the domain of the square root
                linked = self.link_precision(np.maximum(prec, 0))
            return linked

        res_m = OLS(self.link(self.endog), self.exog).fit()
        fitted = self.link.inverse(res_m.fittedvalues)
        resid = self.endog - fitted

        prec_i = fitted * (1 - fitted) / np.maximum(np.abs(resid), 1e-2) ** 2 - 1
        res_p = OLS(link_precision(prec_i), self.exog_precision).fit()
        prec_fitted = self.link_precision.inverse(res_p.fittedvalues)
        # sp = np.concatenate((res_m.params, res_p.params))

        for _ in range(niter):
            y_var_inv = (1 + prec_fitted) / (fitted * (1 - fitted))
            # y_var = fitted * (1 - fitted) / (1 + prec_fitted)

            ylink_var_inv = y_var_inv / self.link.deriv(fitted) ** 2
            res_m2 = WLS(self.link(self.endog), self.exog, weights=ylink_var_inv).fit()
            fitted = self.link.inverse(res_m2.fittedvalues)
            resid2 = self.endog - fitted

            prec_i2 = fitted * (1 - fitted) / np.maximum(np.abs(resid2), 1e-2) ** 2 - 1
            w_p = 1.0 / self.link_precision.deriv(prec_fitted) ** 2
            res_p2 = WLS(
                link_precision(prec_i2), self.exog_precision, weights=w_p
            ).fit()
            prec_fitted = self.link_precision.inverse(res_p2.fittedvalues)
            sp2 = np.concatenate((res_m2.params, res_p2.params))

        return sp2

    def fit(self, start_params=None, maxiter=1000, disp=False, method="bfgs", **kwds):
        """
        Fit the model by maximum likelihood

        Parameters
        ----------
        start_params : array_like, optional
            A vector of starting values for the regression
            coefficients.  If None, a default is chosen.
        maxiter : int, optional
            The maximum number of iterations
        disp : bool, optional
            Show convergence stats.
        method : str, optional
            The optimization method to use.
        **kwds
            Keyword arguments for the optimizer and for
            :meth:`statsmodels.base.model.GenericLikelihoodModel.fit`, for
            example ``cov_type``. ``cov_type="eim"`` computes the covariance
            of the parameters from the expected instead of the observed
            information matrix.

        Returns
        -------
        BetaResults
            Results instance with fitted parameters.

        Notes
        -----
        .. versionchanged:: 0.16.0

           A fit with ``cov_type="eim"`` no longer changes the covariance of
           the parameters in later fits of the same model. They use the
           observed information matrix unless they also use
           ``cov_type="eim"``. Before, a later fit with an explicit
           ``cov_type``, such as "nonrobust" or "HC0", used the expected
           information matrix.
        """

        if start_params is None:
            start_params = self._start_params()
        #           # http://www.ime.usp.br/~sferrari/beta.pdf suggests starting phi
        #           # on page 8

        # every fit sets hess_type, so that a fit with cov_type="eim" does not
        # change the Hessian of later fits
        self.hess_type = "oim"
        if "cov_type" in kwds:
            # this is a workaround because we cannot tell super to use eim
            if kwds["cov_type"].lower() == "eim":
                self.hess_type = "eim"
                del kwds["cov_type"]

        res = super().fit(
            start_params=start_params, maxiter=maxiter, method=method, disp=disp, **kwds
        )
        # GenericLikelihoodModel does not add the wrapper
        return BetaResultsWrapper(res)

    def _deriv_mean_dparams(self, params):
        """
        Derivative of the expected endog with respect to the parameters

        Parameters
        ----------
        params : ndarray
            Parameter at which score is evaluated.

        Returns
        -------
        ndarray
            The value of the derivative of the expected endog with respect
            to the parameter vector.

        Notes
        -----
        Not verified yet.
        """
        link = self.link
        lin_pred = self.predict(params, which="linear")
        idl = link.inverse_deriv(lin_pred)
        dmat = self.exog * idl[:, None]
        return np.column_stack((dmat, np.zeros(self.exog_precision.shape)))

    def _deriv_score_obs_dendog(self, params):
        """
        Derivative of score_obs w.r.t. endog

        Parameters
        ----------
        params : ndarray
            Parameter at which score is evaluated.

        Returns
        -------
        derivative : ndarray, 2d
            The derivative of the score_obs with respect to endog.
        """
        from statsmodels.tools.numdiff import _approx_fprime_cs_scalar

        def f(y):
            # y is a column, as the endog passed below
            sf = self.score_factor(params, endog=y[:, 0])
            return np.column_stack(sf)

        dsf = _approx_fprime_cs_scalar(self.endog[:, None], f)
        # deriv is 2d vector
        d1 = dsf[:, :1] * self.exog
        d2 = dsf[:, 1:2] * self.exog_precision

        return np.column_stack((d1, d2))

    def get_distribution_params(self, params, exog=None, exog_precision=None):
        """
        Return distribution parameters converted from model prediction

        Parameters
        ----------
        params : array_like
            The model parameters.
        exog : array_like, optional
            Array of predictor variables for mean.
        exog_precision : array_like, optional
            Array of predictor variables for precision. Required if `exog`
            is given and the model was created with `exog_precision`.

            .. versionchanged:: 0.16.0

               Without `exog_precision`, a new `exog` with as many rows as
               the model's `exog_precision` uses it with a FutureWarning,
               and an `exog` with another number of rows raises a
               ValueError. See ``predict``.

        Returns
        -------
        (alpha, beta) : tuple of ndarrays
            Parameters for the scipy distribution to evaluate predictive
            distribution.
        """
        mean = self.predict(params, exog=exog)
        precision = self.predict(
            params, exog=exog, exog_precision=exog_precision, which="precision"
        )
        return precision * mean, precision * (1 - mean)

    def get_distribution(self, params, exog=None, exog_precision=None):
        """
        Return an instance of the predictive distribution

        Parameters
        ----------
        params : array_like
            The model parameters.
        exog : array_like, optional
            Array of predictor variables for mean.
        exog_precision : array_like, optional
            Array of predictor variables for precision. Required if `exog`
            is given and the model was created with `exog_precision`.

            .. versionchanged:: 0.16.0

               Without `exog_precision`, a new `exog` with as many rows as
               the model's `exog_precision` uses it with a FutureWarning,
               and an `exog` with another number of rows raises a
               ValueError. See ``predict``.

        Returns
        -------
        scipy.stats.distributions.rv_frozen
            Frozen beta distribution based on the estimated parameters.

        See Also
        --------
        predict

        Notes
        -----
        This function delegates to the predict method to handle exog and
        exog_precision, which in turn makes any required transformations.

        Due to the behavior of ``scipy.stats.distributions objects``, the
        returned random number generator must be called with ``gen.rvs(n)``
        where ``n`` is the number of observations in the data set used
        to fit the model.  If any other value is used for ``n``, misleading
        results will be produced.
        """
        from scipy import stats

        args = self.get_distribution_params(
            params, exog=exog, exog_precision=exog_precision
        )
        distr = stats.beta(*args)
        return distr


class BetaResults(GenericLikelihoodModelResults, _LLRMixin):
    """
    Results class for Beta regression

    This class inherits from GenericLikelihoodModelResults and not all
    inherited methods might be appropriate in this case.
    """

    # GenericLikelihoodModel doesn't define fittedvalues, residuals and similar
    @cache_readonly
    def fittedvalues(self):
        """In-sample predicted mean, conditional expectation"""
        return self.model.predict(self.params)

    @cache_readonly
    def fitted_precision(self):
        """In-sample predicted precision"""
        return self.model.predict(self.params, which="precision")

    @cache_readonly
    def resid(self):
        """Response residual"""
        return self.model.endog - self.fittedvalues

    @cache_readonly
    def resid_pearson(self):
        """Pearson standardized residual"""
        std = np.sqrt(self.model.predict(self.params, which="var"))
        return self.resid / std

    @cache_readonly
    def prsquared(self):
        """
        Cox-Snell Likelihood-Ratio pseudo-R-squared

        Computed as ``1 - exp((llnull - llf) * (2 / nobs))``.
        """
        return self.pseudo_rsquared(kind="lr")

    def get_distribution_params(self, exog=None, exog_precision=None, transform=True):
        """
        Return distribution parameters converted from model prediction

        Parameters
        ----------
        exog : array_like, optional
            Array of predictor variables for mean.
        exog_precision : array_like, optional
            Array of predictor variables for precision. Required if `exog`
            is given and the model was created with `exog_precision`.

            .. versionchanged:: 0.16.0

               Without `exog_precision`, a new `exog` with as many rows as
               the model's `exog_precision` uses it with a FutureWarning,
               and an `exog` with another number of rows raises a
               ValueError. See ``predict``.
        transform : bool, optional
            If transform is True and formulas have been used, then predictor
            ``exog`` is passed through the formula processing. Default is True.

        Returns
        -------
        (alpha, beta) : tuple of ndarrays
            Parameters for the scipy distribution to evaluate predictive
            distribution.
        """
        mean = self.predict(exog=exog, transform=transform)
        precision = self.predict(
            exog=exog,
            exog_precision=exog_precision,
            which="precision",
            transform=transform,
        )
        return precision * mean, precision * (1 - mean)

    def get_distribution(self, exog=None, exog_precision=None, transform=True):
        """
        Return an instance of the predictive distribution

        Parameters
        ----------
        exog : array_like, optional
            Array of predictor variables for mean.
        exog_precision : array_like, optional
            Array of predictor variables for precision. Required if `exog`
            is given and the model was created with `exog_precision`.

            .. versionchanged:: 0.16.0

               Without `exog_precision`, a new `exog` with as many rows as
               the model's `exog_precision` uses it with a FutureWarning,
               and an `exog` with another number of rows raises a
               ValueError. See ``predict``.
        transform : bool, optional
            If transform is True and formulas have been used, then predictor
            ``exog`` is passed through the formula processing. Default is True.

        Returns
        -------
        scipy.stats.distributions.rv_frozen
            Frozen beta distribution based on the estimated parameters.

        See Also
        --------
        predict

        Notes
        -----
        This function delegates to the predict method to handle exog and
        exog_precision, which in turn makes any required transformations.

        Due to the behavior of ``scipy.stats.distributions objects``, the
        returned random number generator must be called with ``gen.rvs(n)``
        where ``n`` is the number of observations in the data set used
        to fit the model.  If any other value is used for ``n``, misleading
        results will be produced.
        """
        from scipy import stats

        args = self.get_distribution_params(
            exog=exog, exog_precision=exog_precision, transform=transform
        )
        args = (np.asarray(arg) for arg in args)
        distr = stats.beta(*args)
        return distr

    def get_influence(self):
        """
        Get an instance of MLEInfluence with influence and outlier measures

        Returns
        -------
        infl : MLEInfluence instance
            The instance has methods to calculate the main influence and
            outlier measures as attributes.

        See Also
        --------
        statsmodels.stats.outliers_influence.MLEInfluence

        Notes
        -----
        Support for multi-link and multi-exog models is still experimental
        in MLEInfluence. Interface and some definitions might still change.

        Other implementations of beta regression use the same generalized
        leverage, but scale and studentize influence and residual
        statistics with a linear approximation of the hat matrix.
        MLEInfluence uses the generalized leverage as hat_matrix_diag.
        Additionally, MLEInfluence uses pearson residuals for residual
        analysis.
        """
        from statsmodels.stats.outliers_influence import MLEInfluence

        return MLEInfluence(self)

    def bootstrap(self, *args, **kwargs):
        """
        Bootstrap is not available for Beta regression

        Parameters
        ----------
        *args
            Not used.
        **kwargs
            Not used.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError


class BetaResultsWrapper(lm.RegressionResultsWrapper):
    _attrs = {
        "fitted_precision": "rows",
        "resid_pearson": "rows",
    }
    _wrap_attrs = wrap.union_dicts(lm.RegressionResultsWrapper._wrap_attrs, _attrs)


wrap.populate_wrapper(BetaResultsWrapper, BetaResults)
