import numpy as np
import pandas as pd

from statsmodels.base.model import LikelihoodModelResults
from statsmodels.imputation.mice import (
    _barnard_rubin,
    _check_use_t,
    _MIInferenceMixin,
)
from statsmodels.tools._validation import array_like, is_int_like, match_by_labels
from statsmodels.tools.rng_qrng import check_random_state


class BayesGaussMI:
    """
    Bayesian Imputation using a Gaussian model

    The approach is Bayesian.  The goal is to sample from the joint
    distribution of the mean vector, covariance matrix, and missing
    data values given the observed data values.  Conjugate priors for
    the population mean and covariance matrix are used.  Gibbs
    sampling is used to update the mean vector, covariance matrix, and
    missing data values in turn.  After burn-in, the imputed complete
    data sets from the Gibbs chain can be used in multiple imputation
    analyses (MI).

    Parameters
    ----------
    data : array_like
        The 2-d array of data to be imputed.  Values in the array equal to
        NaN are imputed.  The data are copied, so `data` is not modified.

        .. versionchanged:: 0.16.0

           `data` is copied.  Before, the imputed values were written into
           `data` if it was a writeable ndarray, or a DataFrame without
           copy-on-write (pandas before 3.0).
    mean_prior : array_like, optional
        The covariance matrix of the Gaussian prior distribution for
        the mean vector, whose mean is zero.  If not provided, the
        identity matrix is used.
    cov_prior : array_like, optional
        The center matrix for the inverse Wishart prior distribution
        for the covariance matrix.  If not provided, the identity
        matrix is used.

        .. deprecated:: 0.16.0

           DataFrames `mean_prior` and `cov_prior` are paired with the
           columns of `data` by position, with a ``LabelMatchingWarning``
           where matching them by label would change the result. After
           statsmodels 0.18 is released, their index and columns are
           matched to the columns of a DataFrame `data` (or to each
           other), as they are now with the option ``future.match_labels``
           (see :ref:`labelled_inputs`).
    cov_prior_df : float, optional
        The degrees of freedom of the inverse Wishart prior
        distribution for the covariance matrix, a positive number.
        Defaults to 1.  The degrees of freedom of the posterior, the
        number of observations plus `cov_prior_df`, are rounded up to an
        integer.
    rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
        If `rng` is None, a new ``Generator`` is created using fresh
        entropy from the operating system. If `rng` is an int or array
        of ints, a new ``Generator`` is created, seeded with `rng`. If
        `rng` is already a ``Generator`` or ``RandomState`` instance,
        that instance is used.

    Attributes
    ----------
    data : ndarray or DataFrame
        The current imputed data set.  After the first update, it is a
        DataFrame with the columns of `data` if `data` is a DataFrame.
    mean : ndarray
        The current draw of the mean vector.
    cov : ndarray
        The current draw of the covariance matrix.

    Examples
    --------
    A basic example with OLS. Data is generated assuming 10% is missing at
    random.

    >>> import numpy as np
    >>> rng = np.random.default_rng(12345)
    >>> x = rng.standard_normal((1000, 2))
    >>> x.flat[rng.random(2000) < 0.1] = np.nan

    The imputer is used with ``MI``.

    >>> import statsmodels.api as sm
    >>> def model_args_fn(x):
    ...     # Return endog, exog from x
    ...    return x[:, 0], x[:, 1:]
    >>> imp = sm.BayesGaussMI(x, rng=rng)
    >>> mi = sm.MI(imp, sm.OLS, model_args_fn)
    """

    def __init__(self, data, mean_prior=None, cov_prior=None, cov_prior_df=1, rng=None):

        # The rows and columns of the priors are the variables of data
        mean_prior, cov_prior = match_by_labels(
            mean_prior,
            cov_prior,
            names=["mean_prior", "cov_prior"],
            func="BayesGaussMI",
            reference=data.columns if isinstance(data, pd.DataFrame) else None,
            reference_name="data.columns",
            axis=(0, 1),
        ).arrays

        self.exog_names = None
        if type(data) is pd.DataFrame:
            self.exog_names = data.columns

        # Copy, so that the imputations do not fill in the caller's data
        data = array_like(data, "data", ndim=2).copy()
        self.data = data
        self._data = data
        self.mask = np.isnan(data)
        self.nobs = self.mask.shape[0]
        self.nvar = self.mask.shape[1]
        self.rng = check_random_state(rng)

        # Identify all distinct missing data patterns, in the order of
        # their first appearance
        rowmap = {}
        for i, row in enumerate(self.mask):
            if not row.any():
                # No missing values
                continue
            rowmap.setdefault(row.tobytes(), []).append(i)
        self.patterns = [np.asarray(v) for v in rowmap.values()]

        # Simple starting values for mean and covariance
        p = self._data.shape[1]
        self.cov = np.eye(p)
        mean = []
        for i in range(p):
            v = self._data[:, i]
            v = v[np.isfinite(v)]
            if len(v) == 0:
                msg = f"Column {i:d} has no observed values"
                raise ValueError(msg)
            mean.append(v.mean())
        self.mean = np.asarray(mean)

        # Default covariance matrix of the (Gaussian) mean prior
        if mean_prior is None:
            mean_prior = np.eye(p)
        self.mean_prior = mean_prior

        # Default center matrix of the (inverse Wishart) covariance prior
        if cov_prior is None:
            cov_prior = np.eye(p)
        self.cov_prior = cov_prior

        # A NumPy integer such as int8 keeps its dtype when the number of
        # observations is added and overflows there
        if is_int_like(cov_prior_df, strict=True):
            cov_prior_df = int(cov_prior_df)
        # Degrees of freedom for the (inverse Wishart) covariance prior
        self.cov_prior_df = cov_prior_df

    def update(self):
        """Cycle through all Gibbs updates"""

        self.update_data()

        # Need to update data first
        self.update_mean()
        self.update_cov()

    def update_data(self):
        """Gibbs update of the missing data values"""

        for ix in self.patterns:

            i = ix[0]
            ix_miss = np.flatnonzero(self.mask[i, :])
            ix_obs = np.flatnonzero(~self.mask[i, :])

            mm = self.mean[ix_miss]
            mo = self.mean[ix_obs]

            voo = self.cov[ix_obs, :][:, ix_obs]
            vmm = self.cov[ix_miss, :][:, ix_miss]
            vmo = self.cov[ix_miss, :][:, ix_obs]

            r = self._data[ix, :][:, ix_obs] - mo
            cm = mm + np.dot(vmo, np.linalg.solve(voo, r.T)).T
            cv = vmm - np.dot(vmo, np.linalg.solve(voo, vmo.T))

            cs = np.linalg.cholesky(cv)
            u = self.rng.normal(size=(len(ix), len(ix_miss)))
            self._data[np.ix_(ix, ix_miss)] = cm + np.dot(u, cs.T)

        # Set the user-visible data set.
        if self.exog_names is not None:
            self.data = pd.DataFrame(self._data, columns=self.exog_names, copy=False)
        else:
            self.data = self._data

    def update_mean(self):
        """
        Gibbs update of the mean vector

        Do not call until update_data has been called once.
        """
        # https://stats.stackexchange.com/questions/28744/multivariate-normal-posterior

        # Posterior covariance matrix of the mean
        cm = np.linalg.solve(
            self.cov / self.nobs + self.mean_prior, self.mean_prior / self.nobs
        )
        cm = np.dot(self.cov, cm)

        # Posterior mean of the mean
        vm = np.linalg.solve(self.cov, self._data.sum(0))
        vm = np.dot(cm, vm)

        # Sample
        r = np.linalg.cholesky(cm)
        self.mean = vm + np.dot(r, self.rng.normal(0, 1, self.nvar))

    def update_cov(self):
        """
        Gibbs update of the covariance matrix

        Do not call until update_data has been called once.
        """
        # https://stats.stackexchange.com/questions/50844/estimating-the-covariance-posterior-distribution-of-a-multivariate-gaussian

        r = self._data - self.mean
        gr = np.dot(r.T, r)
        a = gr + self.cov_prior
        df = int(np.ceil(self.nobs + self.cov_prior_df))

        r = np.linalg.cholesky(np.linalg.inv(a))
        x = np.dot(self.rng.normal(size=(df, self.nvar)), r.T)
        ma = np.dot(x.T, x)
        self.cov = np.linalg.inv(ma)


class MI:
    """
    MI performs multiple imputation using a provided imputer object

    Parameters
    ----------
    imp : object
        An imputer class, such as BayesGaussMI.
    model : model class
        Any statsmodels model class.
    model_args_fn : callable, optional
        A function taking an imputed dataset as input and returning a
        sequence of the positional arguments of the model, for example
        ``(endog, exog)``.  If `formula` is given, the arguments follow
        the formula in the call of `from_formula`, for example
        ``(data,)``.  If not provided, no positional arguments are
        passed, and the data can be passed with `model_kwds_fn`.
    model_kwds_fn : callable, optional
        A function taking an imputed dataset as input and returning
        a dictionary of model keyword arguments.
    formula : str, optional
        If provided, the model is constructed using the `from_formula`
        class method, otherwise the `__init__` method is used.
    fit_args : callable, optional
        A function taking an imputed dataset as input and returning a
        sequence of positional arguments to be passed to the fit method.
    fit_kwds : callable, optional
        A function taking an imputed dataset as input and returning a
        dictionary of keyword arguments to be passed to the fit method.
    xfunc : callable, optional
        A function that is applied to the complete data matrix
        prior to fitting the model
    burn : int, optional
        Number of burn-in iterations, which are run when the MI instance
        is created.
    nrep : int, optional
        Number of imputed data sets to use in the analysis
    skip : int, optional
        Number of Gibbs iterations to skip between successive
        multiple imputation fits.

    Notes
    -----
    The imputer object must have an 'update' method, and a 'data'
    attribute that contains the current imputed dataset.

    xfunc can be used to introduce domain constraints, e.g., when
    imputing binary data the imputed continuous values can be rounded
    to 0/1.
    """

    def __init__(
        self,
        imp,
        model,
        model_args_fn=None,
        model_kwds_fn=None,
        formula=None,
        fit_args=None,
        fit_kwds=None,
        xfunc=None,
        burn=100,
        nrep=20,
        skip=10,
    ):

        # The imputer
        self.imp = imp

        # The number of imputed data sets to skip between each imputed
        # data set tha that is used in the analysis.
        self.skip = skip

        # The model class
        self.model = model
        self.formula = formula

        if model_args_fn is None:

            def f(x):
                return []

            model_args_fn = f
        self.model_args_fn = model_args_fn

        if model_kwds_fn is None:

            def f(x):
                return {}

            model_kwds_fn = f
        self.model_kwds_fn = model_kwds_fn

        if fit_args is None:

            def f(x):
                return []

            fit_args = f
        self.fit_args = fit_args

        if fit_kwds is None:

            def f(x):
                return {}

            fit_kwds = f
        self.fit_kwds = fit_kwds

        self.xfunc = xfunc
        self.nrep = nrep
        self.skip = skip

        # Burn-in
        for _ in range(burn):
            imp.update()

    def fit(self, results_cb=None, *, use_t=None):
        """
        Impute datasets, fit models, and pool results

        Parameters
        ----------
        results_cb : callable, optional
            If provided, each results instance r is passed through `results_cb`,
            then appended to the `results` attribute of the MIResults object.
            To save complete results, use `results_cb=lambda x: x`.  The default
            behavior is to save no results.
        use_t : bool, optional
            If True, the p-values and confidence intervals use the t
            distribution with the Barnard-Rubin degrees of freedom of each
            parameter, and the fraction of missing information includes a
            term for the degrees of freedom. The degrees of freedom of the
            analysis model with complete data are the ``df_resid`` of its
            last fit, or infinite if its results have no ``df_resid``
            (Rubin's large-sample degrees of freedom). If False, they use
            the normal distribution. The default uses the normal
            distribution and issues a ``FutureWarning``. See `MIResults`.

            .. versionadded:: 0.16.0

            .. deprecated:: 0.16.0

               After statsmodels 0.18 is released, the default will change
               to the t distribution. Pass ``use_t=True`` to use it now, or
               ``use_t=False`` to keep the normal distribution and silence
               the warning.

        Returns
        -------
        MIResults
            The results of the multiple imputation analysis, including
            the pooled parameter estimates and covariance matrix.
        """
        use_t = _check_use_t(use_t, "MI.fit")

        par, cov = [], []
        all_results = []

        for _ in range(self.nrep):

            for __ in range(self.skip + 1):
                self.imp.update()

            da = self.imp.data

            if self.xfunc is not None:
                da = self.xfunc(da)

            if self.formula is None:
                model = self.model(*self.model_args_fn(da), **self.model_kwds_fn(da))
            else:
                model = self.model.from_formula(
                    self.formula, *self.model_args_fn(da), **self.model_kwds_fn(da)
                )

            result = model.fit(*self.fit_args(da), **self.fit_kwds(da))

            if results_cb is not None:
                all_results.append(results_cb(result))

            par.append(np.asarray(result.params.copy()))
            cov.append(np.asarray(result.cov_params().copy()))

        params, cov_params, fmi = self._combine(par, cov)

        r = MIResults(self, model, params, cov_params)
        r.fmi = fmi
        r.lambda_ = fmi
        # The fits, for t_test, f_test and wald_test
        df_com = getattr(result, "df_resid", np.inf)
        r._mi_params = np.asarray(par)
        r._mi_cov = np.asarray(cov)
        r._df_com = df_com
        if use_t:
            df, r.fmi = _barnard_rubin(fmi, self.nrep, df_com)
            r.use_t = True
            r.df_resid = df_com
            r.df_resid_inference = df

        r.results = all_results

        return r

    def _combine(self, par, cov):
        # Helper function to apply "Rubin's combining rule"

        par = np.asarray(par)

        # Number of imputations
        m = par.shape[0]

        # Point estimate
        params = par.mean(0)

        # Within-imputation covariance
        wcov = sum(cov) / len(cov)

        # Between-imputation covariance
        bcov = np.cov(par.T)
        bcov = np.atleast_2d(bcov)

        # Overall covariance
        covp = wcov + (1 + 1 / float(m)) * bcov

        # Fraction of missing information
        fmi = (1 + 1 / float(m)) * np.diag(bcov) / np.diag(covp)

        return params, covp, fmi


class MIResults(_MIInferenceMixin, LikelihoodModelResults):
    r"""
    A results class for multiple imputation (MI)

    Parameters
    ----------
    mi : MI instance
        The MI object that produced the results
    model : instance of statsmodels model class
        This can be any instance from the multiple imputation runs.
        It is used to get class information, the specific parameter
        and data values are not used.
    params : ndarray
        The overall multiple imputation parameter estimates.
    normalized_cov_params : ndarray
        The overall variance covariance matrix of the estimates.

    Attributes
    ----------
    fmi : ndarray
        The fraction of missing information for each parameter.  See
        Notes.
    lambda_ : ndarray
        The proportion of the variance of each parameter estimate that is
        due to the missing data.  See Notes.

        .. versionadded:: 0.16.0
    use_t : bool
        Whether the p-values and confidence intervals use the t
        distribution.
    df_resid : float
        The degrees of freedom of the analysis model with complete data:
        the ``df_resid`` of its last fit, or inf if its results have no
        ``df_resid``.  Only set if `use_t` is True.

        .. versionadded:: 0.16.0
    df_resid_inference : ndarray
        The Barnard-Rubin degrees of freedom of each parameter, which the
        p-values and confidence intervals use.  Only set if `use_t` is
        True.

        .. versionadded:: 0.16.0
    results : list
        The results of the fits to the imputed data sets, passed through
        the `results_cb` argument of `MI.fit`.  Empty if `results_cb` is
        not provided.

    Notes
    -----
    The results of the :math:`m` imputed data sets are pooled with
    Rubin's rules.  The covariance matrix of the pooled estimates is
    :math:`T = W + (1 + 1/m) B`, where :math:`W` is the average of the
    covariance matrices of the fits and :math:`B` is the sample
    covariance matrix of their parameter estimates.  The proportion of the
    variance of a parameter estimate that is due to the missing data is
    :math:`\lambda = (1 + 1/m) B_{jj} / T_{jj}` (``lambda_``).

    If `use_t` is False, the p-values and confidence intervals use the
    normal distribution, and the fraction of missing information is
    :math:`\lambda`, which does not include a small-sample adjustment for
    the degrees of freedom.

    If `use_t` is True, they use the t distribution with the degrees of
    freedom of Barnard and Rubin (1999)

    .. math::

       \nu = \left(\frac{1}{\nu_{old}} + \frac{1}{\nu_{obs}}\right)^{-1},
       \quad \nu_{old} = \frac{m - 1}{\lambda^2},
       \quad \nu_{obs} = \frac{\nu_{com} + 1}{\nu_{com} + 3} \nu_{com}
       (1 - \lambda),

    where :math:`\nu_{com}` is the degrees of freedom of the analysis model
    with complete data (``df_resid``).  If it is infinite,
    :math:`\nu = \nu_{old}` is the large-sample degrees of freedom of
    Rubin (1987).  The fraction of missing information is then
    :math:`\lambda + 2 (1 - \lambda) / (\nu + 3)` (Rubin, 1987).

    By default, `t_test` and `wald_test` follow `use_t`: with the t and F
    distributions, they use degrees of freedom for multiple imputation, and
    with the normal and chi-square distributions, the pooled covariance
    matrix.  `f_test` always uses the F distribution.

    References
    ----------
    .. [1] Barnard, J. and Rubin, D. B. (1999). Small-sample degrees of
       freedom with multiple imputation. Biometrika, 86(4), 948-955.
    .. [2] Rubin, D. B. (1987). Multiple Imputation for Nonresponse in
       Surveys. New York: Wiley.
    """

    def __init__(self, mi, model, params, normalized_cov_params):

        super().__init__(model, params, normalized_cov_params)
        self.mi = mi
        self._model = model

    def _mi_names(self):
        return self.model.data.cov_names

    def summary(self, title=None, alpha=0.05):
        """
        Summarize the results of running multiple imputation

        Parameters
        ----------
        title : str, optional
            Title for the top table. If not None, then this replaces
            the default title
        alpha : float, optional
            Significance level for the confidence intervals.  Default is
            0.05.

        Returns
        -------
        Summary
            This holds the summary tables and text, which can be
            printed or converted to various output formats.
        """

        from statsmodels.iolib import summary2

        smry = summary2.Summary()
        float_format = "%8.3f"

        info = {}
        info["Method:"] = "MI"
        info["Model:"] = self.mi.model.__name__
        info["Dependent variable:"] = self._model.endog_names
        info["Sample size:"] = f"{self.mi.imp.data.shape[0]:d}"
        info["Num. imputations"] = f"{self.mi.nrep:d}"

        smry.add_dict(info, align="l", float_format=float_format)

        param = summary2.summary_params(self, alpha=alpha)
        param["FMI"] = self.fmi

        smry.add_df(param, float_format=float_format)
        smry.add_title(title=title, results=self)

        return smry
