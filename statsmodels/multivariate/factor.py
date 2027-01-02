import warnings

import numpy as np
from numpy.linalg import eigh, inv, matrix_rank, norm
import pandas as pd
from scipy.optimize import minimize

from statsmodels.base.model import Model
from statsmodels.graphics.utils import _import_mpl
from statsmodels.iolib import summary2
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._validation import array_like, int_like, string_like
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    EstimationWarning,
    SpecificationWarning,
    _stacklevel_outside_statsmodels,
)

from .factor_rotation import promax, rotate_factors

_opt_defaults = {"gtol": 1e-7}


def _column_signs(loadings):
    """
    The signs that make the sum of each column of loadings nonnegative

    Parameters
    ----------
    loadings : ndarray
        The factor loadings, one column per factor.

    Returns
    -------
    ndarray
        1.0 for each column with a nonnegative sum, -1.0 for the others.
        The sign of a factor is not identified, and multiplying the
        loadings by these signs fixes it.
    """
    return np.where(loadings.sum(0) < 0, -1.0, 1.0)


def _principal_axis(R, n_factor, c, maxiter, tol):
    """
    Iterated principal axis factoring

    Parameters
    ----------
    R : ndarray
        The correlation matrix.  Its diagonal is overwritten.
    n_factor : int
        The number of factors to extract.
    c : ndarray
        The initial communalities.
    maxiter : int
        Maximum number of iterations.
    tol : float
        The iterations stop when the norm of the change in the
        communalities is less than `tol`.

    Returns
    -------
    loadings : ndarray
        The loadings, one column for each factor with a positive eigenvalue,
        at most `n_factor`, in the order of decreasing eigenvalues.
    communality : ndarray
        The communalities, the sums of the squared loadings.
    eigenvals : ndarray
        The eigenvalues of the reduced correlation matrix at the last
        iteration, in decreasing order.
    """
    # Iterative communality estimation
    eigenvals = None
    for _ in range(maxiter):
        # Get eigenvalues/eigenvectors of R with diag replaced by
        # communality
        for j in range(len(R)):
            R[j, j] = c[j]
        L, V = eigh(R, UPLO="U")
        c_last = np.array(c)
        ind = np.argsort(L)
        ind = ind[::-1]
        L = L[ind]
        n_pos = (L > 0).sum()
        V = V[:, ind]
        eigenvals = np.array(L)

        # Select eigenvectors with positive eigenvalues
        n = np.min([n_pos, n_factor])
        sL = np.diag(np.sqrt(L[:n]))
        V = V[:, :n]

        # Calculate new loadings and communality
        A = V.dot(sL)
        c = np.power(A, 2).sum(axis=1)
        if norm(c_last - c) < tol:
            break

    return A, c, eigenvals


def _check_args_1(endog, n_factor, corr, nobs):
    """
    Validate the arguments provided to Factor before endog is processed

    Parameters
    ----------
    endog : array_like or None
        Variables in columns, observations in rows.
    n_factor : int
        The number of factors to extract.
    corr : array_like or None
        Directly specified correlation matrix.
    nobs : int or None
        The number of observations.

    Raises
    ------
    ValueError
        If neither `endog` nor `corr` is provided, or if `n_factor` is not
        positive.

    Warns
    -----
    SpecificationWarning
        If both `endog` and `corr` are provided, since `corr` is then
        ignored.
    UserWarning
        If `nobs` is provided together with `endog`, since `nobs` is then
        taken from `endog`.
    """
    if endog is None and corr is None:
        raise ValueError("Either endog or corr must be provided.")
    if endog is not None and corr is not None:
        warnings.warn(
            "Both endog and corr are provided, endog will be used for factor "
            "analysis.",
            SpecificationWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    if n_factor <= 0:
        raise ValueError(f"n_factor must be larger than 0! {n_factor:d} < 0")

    if nobs is not None and endog is not None:
        warnings.warn(
            "nobs is ignored when endog is provided",
            stacklevel=_stacklevel_outside_statsmodels(),
        )


def _check_args_2(endog, n_factor, corr, nobs, k_endog):
    """
    Validate the arguments provided to Factor after endog is processed

    Parameters
    ----------
    endog : array_like or None
        Variables in columns, observations in rows.
    n_factor : int
        The number of factors to extract.
    corr : array_like
        The correlation matrix used for the factor analysis.
    nobs : int or None
        The number of observations.
    k_endog : int
        The number of variables in the correlation matrix.
    """
    if n_factor > k_endog:
        raise ValueError(
            "n_factor cannot be greater than the number"
            f" of variables! {n_factor:d} > {k_endog:d}"
        )

    if np.max(np.abs(np.diag(corr) - 1)) > 1e-10:
        raise ValueError("corr must be a correlation matrix")

    if corr.shape[0] != corr.shape[1]:
        raise ValueError(
            "Correlation matrix corr must be a square "
            "(rows {:d} != cols {:d})".format(*corr.shape)
        )


class Factor(Model):
    """
    Factor analysis

    Parameters
    ----------
    endog : array_like, optional
        Variables in columns, observations in rows.  May be `None` if
        `corr` is not `None`.
    n_factor : int, optional
        The number of factors to extract
    corr : array_like, optional
        Directly specify the correlation matrix instead of estimating
        it from `endog`.  Exactly one of `endog` and `corr` is required.
        If both are provided a ``SpecificationWarning`` is raised and
        `corr` is ignored in favor of the correlation matrix computed
        from `endog`.
    method : {'pa', 'ml'}, optional
        The method to extract factors, currently must be either 'pa'
        for principal axis factor analysis or 'ml' for maximum
        likelihood estimation.
    smc : bool, optional
        Whether the initial communalities of the principal axis method are
        the squared multiple correlations (True) or ones (False).  Used by
        method 'pa', and by method 'ml' for its default start, the principal
        axis solution.

        .. versionchanged:: 0.16.0

           Under method 'ml', `smc` sets the initial communalities of the
           principal axis start.  Before, method 'ml' did not use it.
    endog_names : array_like of str, optional
        Names of endogenous variables.  If specified, it will be used
        instead of the column names in endog.  If None, the column names
        of endog are used, or, if endog is None, the column names of corr
        if it is a DataFrame.

        .. versionchanged:: 0.16.0

           The column names of a DataFrame corr are used.
    nobs : int, optional
        The number of observations, not used if endog is present. Needs to
        be provided for inference if endog is None.
    missing : {'none', 'drop', 'raise'}, optional
        Missing value handling for endog, default is row-wise deletion 'drop'
        If 'none', no nan checking is done. If 'drop', any observations with
        nans are dropped. If 'raise', an error is raised.

    Notes
    -----
    **Experimental**

    Supported rotations: 'varimax', 'quartimax', 'biquartimax',
    'equamax', 'oblimin', 'parsimax', 'parsimony', 'biquartimin',
    'promax'

    If method='ml', the factors are rotated to satisfy condition IC3
    of Bai and Li (2012).  This means that the scores have covariance
    I, so the model for the covariance matrix is L * L' + diag(U),
    where L are the loadings and U are the uniquenesses.  In addition,
    L' * diag(U)^{-1} L must be diagonal.

    References
    ----------
    .. [1] Hofacker, C. (2004). Exploratory Factor Analysis, Mathematical
       Marketing. http://www.openaccesstexts.org/pdf/Quant_Chapter_11_efa.pdf
    .. [2] J Bai, K Li (2012).  Statistical analysis of factor models of high
       dimension.  Annals of Statistics. https://arxiv.org/pdf/1205.6617.pdf
    """

    def __init__(
        self,
        endog=None,
        n_factor=1,
        corr=None,
        method="pa",
        smc=True,
        endog_names=None,
        nobs=None,
        missing="drop",
    ):

        _check_args_1(endog, n_factor, corr, nobs)

        if endog is not None:
            super().__init__(endog, exog=None, missing=missing)
            endog = self.endog  # after preprocessing like missing, asarray
            k_endog = endog.shape[1]
            nobs = endog.shape[0]
            corr = self.corr = np.corrcoef(endog, rowvar=0)
        else:  # corr is not None, checked in _check_args_1
            if endog_names is None:
                # The column names of a DataFrame correlation matrix
                endog_names = getattr(corr, "columns", None)
            corr = self.corr = array_like(corr, "corr", dtype=np.floating)
            k_endog = self.corr.shape[0]
            self.endog = None

        _check_args_2(endog, n_factor, corr, nobs, k_endog)

        self.n_factor = n_factor
        self.loadings = None
        self.communality = None
        self.method = method
        self.smc = smc
        self.nobs = nobs
        self.method = method
        self.corr = corr
        self.k_endog = k_endog

        # Populated by `fit` (via `_fit_pa`/`_fit_ml`, depending on
        # `method`); declared here so they exist (as None) even before
        # `fit` has been called.
        self.n_comp = None
        self.eigenvals = None
        self.uniqueness = None
        self.mle_retvals = None

        self.endog_names = endog_names

    @property
    def endog_names(self):
        """Names of endogenous variables"""
        if self._endog_names is not None:
            return self._endog_names
        elif self.endog is not None:
            return self.data.ynames
        else:
            d = 0
            n = self.corr.shape[0] - 1
            while n > 0:
                d += 1
                n //= 10
            return [("var%0" + str(d) + "d") % i for i in range(self.corr.shape[0])]

    @endog_names.setter
    def endog_names(self, value):
        # Check validity of endog_names:
        if value is not None:
            if len(value) != self.corr.shape[0]:
                raise ValueError(
                    "The length of `endog_names` must equal the number of variables."
                )
            self._endog_names = np.asarray(value)
        else:
            self._endog_names = None

    def fit(
        self,
        maxiter=50,
        tol=1e-8,
        start=None,
        opt_method="BFGS",
        opt=None,
        em_iter=3,
        rng=None,
        *,
        max_restarts=3,
    ):
        """
        Estimate factor model parameters.

        Parameters
        ----------
        maxiter : int, optional
            Maximum number of iterations of the principal axis method, only
            used for method 'pa'.
        tol : float, optional
            Stopping criterion of the principal axis method, only used for
            method 'pa'.  The iterations stop when the norm of the change
            in the communalities is less than `tol`.  Must be in (0, 0.01].
        start : tuple of (ndarray, ndarray), optional
            Starting values for the loadings (k_endog x n_factor) and the
            uniquenesses (k_endog), only used for ML estimation. If None,
            the start is the principal axis solution if `rng` is None, and
            random otherwise, see `rng`.
        opt_method : str, optional
            Optimization method for ML estimation, passed to
            ``scipy.optimize.minimize``.
        opt : dict, optional
            Options of the optimizer (the `options` argument of
            ``scipy.optimize.minimize``), only used for ML estimation.  The
            default is ``{"gtol": 1e-7}``.  They apply to each run of the
            optimizer, so that a ``maxiter`` limits the iterations of each
            run, see `max_restarts`.
        em_iter : int, optional
            The number of EM iterations after the random start, only used
            for ML estimation when `rng` is given and `start` is None.
        rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
            Only used for ML estimation when `start` is None.  If `rng` is
            None, the start is the principal axis solution (see Notes), so
            that the estimates do not change from run to run.  Otherwise
            the start is random: loadings that are 0.1 times standard
            normal draws from `rng`, and uniquenesses 0.5, followed by
            `em_iter` iterations of the EM algorithm.  If `rng` is an int
            or array of ints, a new ``Generator`` is created, seeded with
            `rng`. If `rng` is already a ``Generator`` or ``RandomState``
            instance, that instance is used.

            .. versionchanged:: 0.16.0

               If `rng` is None, the start is the principal axis solution.
               Before, the start was random, from a ``Generator`` created
               with fresh entropy from the operating system, so that the
               estimates could change from run to run.
        max_restarts : int, optional
            The maximum number of times that ML estimation restarts the
            optimizer from where it stopped without convergence, see Notes.
            The default is 3, and 0 runs the optimizer once.  A ``maxiter``
            in `opt` applies to each run, so that the optimizer runs at most
            ``(max_restarts + 1) * maxiter`` iterations in all.  Only used
            for ML estimation.

            .. versionadded:: 0.16.0

        Returns
        -------
        FactorResults
            Results class instance.

        Notes
        -----
        The sign of each factor is not identified.  The signs of the
        columns of the loadings are chosen so that each column has a
        nonnegative sum.  A column whose loadings sum to nearly zero, such
        as one that is antisymmetric in the variables, can still differ in
        sign between ML fits from different starting values.

        Under ML estimation, the columns of the loadings are ordered by
        decreasing sums of squared loadings, as they are by the principal
        axis method, where these sums are the eigenvalues.

        The default start of ML estimation is the principal axis solution
        (method 'pa' with the model's `smc` and the default `maxiter` and
        `tol`) with the uniquenesses ``1 - communality`` clipped to
        [0.005, 1].  If the optimizer stops without convergence, which
        happens mostly when a uniqueness approaches zero (a Heywood case), it
        is restarted from where it stopped, at most `max_restarts` times, and
        `mle_retvals` holds the result of the last run.  A stop at a
        ``maxiter`` given in `opt` is a stop without convergence, so that the
        optimizer is restarted after it too, unless `max_restarts` is 0.

        For a correlation matrix that is unchanged when some variables are
        exchanged, for example a constructed autoregressive or block matrix,
        the default start has the same symmetry, and ML estimation can stop at
        a saddle point of the likelihood although the optimizer reports
        convergence.  For such a matrix, compare with a fit from a random
        start, see `rng`.

        .. versionchanged:: 0.16.0

           The columns of the loadings are signed so that their sums are
           nonnegative.  Before, the signs were left to the solver, so that
           ML fits with different `rng`, or with `rng` None, could return
           loadings with opposite signs.

           Under ML estimation, the start is the principal axis solution
           if `rng` is None, the optimizer is restarted after a stop without
           convergence, and the columns of the loadings are ordered by
           decreasing sums of squared loadings.  Before, the start was
           always random, the optimizer ran once, and the order of the
           columns was that of an eigen decomposition, not sorted.
        """
        method = string_like(self.method, "method", options=("pa", "ml"))
        if method == "pa":
            return self._fit_pa(maxiter=maxiter, tol=tol)
        else:  # method == "ml"
            if rng is not None:
                rng = check_random_state(rng)
            max_restarts = int_like(max_restarts, "max_restarts")
            if max_restarts < 0:
                raise ValueError(
                    f"max_restarts must be nonnegative, got {max_restarts}"
                )
            return self._fit_ml(start, em_iter, opt_method, opt, rng, max_restarts)

    def _fit_pa(self, maxiter=50, tol=1e-8):
        """
        Extract factors using the iterative principal axis method

        Parameters
        ----------
        maxiter : int, optional
            Maximum number of iterations for communality estimation
        tol : float, optional
            If `norm(communality - last_communality)  < tolerance`,
            estimation stops

        Returns
        -------
        FactorResults
            Results class instance.
        """

        R = self.corr.copy()  # inplace modification below

        # Parameter validation
        self.n_comp = matrix_rank(R)
        if self.n_factor > self.n_comp:
            raise ValueError(
                "n_factor must be smaller or equal to the rank"
                f" of endog! {self.n_factor:d} > {self.n_comp:d}"
            )
        if maxiter <= 0:
            raise ValueError(f"n_max_iter must be larger than 0! {maxiter:d} < 0")
        if tol <= 0 or tol > 0.01:
            raise ValueError(
                "tolerance must be larger than 0 and smaller than"
                f" 0.01! Got {tol:f} instead"
            )

        #  Initial communality estimation
        if self.smc:
            c = 1 - 1 / np.diag(inv(R))
        else:
            c = np.ones(len(R))

        A, c, eigenvals = _principal_axis(R, self.n_factor, c, maxiter, tol)

        self.eigenvals = eigenvals
        self.communality = c
        self.uniqueness = 1 - c
        self.loadings = A * _column_signs(A)
        return FactorResults(self)

    # Unpacks the model parameters from a flat vector, used for ML
    # estimation.  The first k_endog elements of par are the square
    # roots of the uniquenesses.  The remaining elements are the
    # factor loadings, packed one factor at a time.
    def _unpack(self, par):
        return (
            par[0 : self.k_endog] ** 2,
            np.reshape(par[self.k_endog :], (-1, self.k_endog)).T,
        )

    # Packs the model parameters into a flat parameter, used for ML
    # estimation.
    def _pack(self, load, uniq):
        return np.concatenate((np.sqrt(uniq), load.T.flat))

    def loglike(self, par):
        """
        Evaluate the log-likelihood function.

        Parameters
        ----------
        par : ndarray or tuple of (ndarray, ndarray)
            The model parameters, either a packed representation of
            the model parameters or a 2-tuple containing a `k_endog x
            n_factor` matrix of factor loadings and a `k_endog` vector
            of uniquenesses.  The packed representation holds the square
            roots of the uniquenesses followed by the loadings, one factor
            at a time.

        Returns
        -------
        float
            The value of the log-likelihood evaluated at par.

        Notes
        -----
        The value is the normal log-likelihood of the correlation matrix
        ``C`` without its constant term and divided by
        ``nobs * k_endog``, ``-(log|S| + tr(S^{-1} C)) / (2 * k_endog)``,
        where ``S = L L' + diag(U)`` with loadings ``L`` and uniquenesses
        ``U``.

        .. versionchanged:: 0.16.0

           The value is computed from ``S`` itself.  Before, the matrix
           determinant lemma and the Woodbury identity were used, which
           divide by the uniquenesses and lost precision as a uniqueness
           approached zero: the error could exceed 1e-6 for a uniqueness
           below 1e-12, and the value itself below 1e-16.
        """

        if type(par) is np.ndarray:
            uniq, load = self._unpack(par)
        else:
            load, uniq = par[0], par[1]

        # S = L L' + diag(U) stays well conditioned as a uniqueness goes to
        # zero (if its loadings are not all zero), while the matrix
        # determinant lemma and the Woodbury identity divide by it
        sigma = self._sigma(load, uniq)
        _, logdet = np.linalg.slogdet(sigma)
        trace = np.trace(np.linalg.solve(sigma, self.corr))

        # Scaled log-likelihood
        return -(logdet + trace) / (2 * self.k_endog)

    @staticmethod
    def _sigma(load, uniq):
        # The covariance matrix of the factor model, L L' + diag(U)
        sigma = load @ load.T
        sigma.flat[:: sigma.shape[0] + 1] += uniq
        return sigma

    def score(self, par):
        """
        Evaluate the score function (first derivative of loglike).

        Parameters
        ----------
        par : ndarray or tuple of (ndarray, ndarray)
            The model parameters, either a packed representation of
            the model parameters or a 2-tuple containing a `k_endog x
            n_factor` matrix of factor loadings and a `k_endog` vector
            of uniquenesses.  The packed representation holds the square
            roots of the uniquenesses followed by the loadings, one factor
            at a time.

        Returns
        -------
        ndarray
            The score function evaluated at par, with shape
            ``(k_endog * (n_factor + 1),)``.  It is the derivative with
            respect to the packed parameters, also when `par` is a tuple.

        Notes
        -----
        .. versionchanged:: 0.16.0

           The score is computed from ``S = L L' + diag(U)`` itself.
           Before, the Woodbury identity was used, which divides by the
           squares of the uniquenesses and lost precision as a uniqueness
           approached zero: the error could exceed 1e-5 for a uniqueness
           below 1e-6, and the score itself below 1e-8.
        """

        if type(par) is np.ndarray:
            uniq, load = self._unpack(par)
        else:
            load, uniq = par[0], par[1]

        # The derivative of -(log|S| + tr(S^{-1} C)) with respect to S is
        # -(W - W C W) with W = S^{-1}.  Computed from S, see loglike.
        w = np.linalg.inv(self._sigma(load, uniq))
        g = w - w @ self.corr @ w

        # The chain rule for S = L L' + diag(U), with U the squares of the
        # packed parameters
        du = 2 * np.sqrt(uniq) * np.diag(g)
        dl = 2 * g @ load

        # Cannot use _pack because we are working with the square root
        # uniquenesses directly.
        return -np.concatenate((du, dl.T.flat)) / (2 * self.k_endog)

    # Maximum likelihood factor analysis.
    def _fit_ml(self, start, em_iter, opt_method, opt, rng, max_restarts):
        """
        Estimate Factor model using Maximum Likelihood

        Parameters
        ----------
        start : None or tuple of (ndarray, ndarray)
            Starting values for the loadings and uniquenesses. If None,
            the principal axis solution is used if `rng` is None, and
            otherwise random loadings followed by `em_iter` iterations of
            the EM algorithm.
        em_iter : int
            The number of EM iterations after the random start.
        opt_method : str
            Optimization method used by `scipy.optimize.minimize`.
        opt : dict or None
            Keyword arguments passed to the optimizer.
        rng : numpy.random.Generator or numpy.random.RandomState, optional
            Random number generator used to draw starting values when
            `start` is None.  If None, the start is the principal axis
            solution.
        max_restarts : int
            The maximum number of times that the optimizer is restarted from
            where it stopped without convergence.

        Returns
        -------
        FactorResults
            Results class instance.
        """

        # Starting values
        if start is None and rng is None:
            load, uniq = self._start_pa()
            start = self._pack(load, uniq)
        elif start is None:
            load, uniq = self._fit_ml_em(em_iter, rng)
            start = self._pack(load, uniq)
        elif len(start) == 2:
            if len(start[1]) != start[0].shape[0]:
                msg = "Starting values have incompatible dimensions"
                raise ValueError(msg)
            start = self._pack(start[0], start[1])
        else:
            raise ValueError("Invalid starting values")

        def nloglike(par):
            return -self.loglike(par)

        def nscore(par):
            return -self.score(par)

        # Do the optimization.  If the optimizer stops without convergence,
        # which happens mostly near a uniqueness of zero, it is restarted
        # from where it stopped, with the loadings rotated as in the results
        # (the same log-likelihood) and a new approximation of the Hessian.
        if opt is None:
            opt = _opt_defaults
        r = minimize(nloglike, start, jac=nscore, method=opt_method, options=opt)
        for _ in range(max_restarts):
            if r.success:
                break
            uniq, load = self._unpack(r.x)
            start = self._pack(self._rotate(load, uniq), uniq)
            r = minimize(nloglike, start, jac=nscore, method=opt_method, options=opt)
        if not r.success:
            warnings.warn(
                "Fitting did not converge",
                ConvergenceWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        par = r.x
        uniq, load = self._unpack(par)

        if uniq.min() < 1e-10:
            warnings.warn(
                "Some uniquenesses are nearly zero",
                EstimationWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        # Rotate solution to satisfy IC3 of Bai and Li, sign the factors and
        # order them by decreasing sums of squared loadings
        load = self._rotate(load, uniq)
        load = load * _column_signs(load)
        load = load[:, np.argsort(-(load**2).sum(0), kind="stable")]

        self.uniqueness = uniq
        self.communality = 1 - uniq
        self.loadings = load
        self.mle_retvals = r

        return FactorResults(self)

    def _start_pa(self):
        """
        The principal axis solution as the start of ML estimation

        Returns
        -------
        load : ndarray
            The principal axis loadings, from the initial communalities that
            `smc` selects, signed as in the results, with a column of zeros
            for each factor without a positive eigenvalue.
        uniq : ndarray
            The uniquenesses of the loadings, clipped to [0.005, 1].
        """
        if self.smc:
            # The squared multiple correlations 1 - 1 / diag(inv(corr)), from
            # the eigenvalues bounded away from zero, so that the variables of
            # a singular correlation matrix that depend on others get 1
            # rather than raising
            eigenvals, eigenvecs = eigh(self.corr)
            eigenvals = np.maximum(eigenvals, np.finfo(float).eps * eigenvals[-1])
            c = 1 - 1 / (eigenvecs**2 / eigenvals).sum(1)
        else:
            c = np.ones(self.k_endog)
        pa_load, _, _ = _principal_axis(self.corr.copy(), self.n_factor, c, 50, 1e-8)
        load = np.zeros((self.k_endog, self.n_factor))
        load[:, : pa_load.shape[1]] = pa_load * _column_signs(pa_load)
        uniq = np.clip(1 - (load**2).sum(1), 0.005, 1)
        return load, uniq

    def _fit_ml_em(self, iter, rng):
        """
        Estimate Factor model using EM algorithm

        Parameters
        ----------
        iter : int
            The number of EM iterations to perform.
        rng : int, array_like of int, numpy.random.Generator, numpy.random.RandomState, optional
            Random number generator used to draw starting values for the
            loadings. If `rng` is None, a new ``Generator`` is created
            using fresh entropy from the operating system. If `rng` is
            an int or array of ints, a new ``Generator`` is created,
            seeded with `rng`. If `rng` is already a ``Generator`` or
            ``RandomState`` instance, that instance is used.

        Returns
        -------
        load : ndarray
            The estimated factor loadings.
        uniq : ndarray
            The estimated uniquenesses.
        """
        # Starting values
        rng = check_random_state(rng)
        load = 0.1 * rng.standard_normal(size=(self.k_endog, self.n_factor))
        uniq = 0.5 * np.ones(self.k_endog)

        for _ in range(iter):
            load, uniq = self._em_step(load, uniq)

        return load, uniq

    def _em_step(self, load, uniq):
        """
        One iteration of the EM algorithm

        Parameters
        ----------
        load : ndarray
            The factor loadings.
        uniq : ndarray
            The uniquenesses.

        Returns
        -------
        load : ndarray
            The updated factor loadings.
        uniq : ndarray
            The updated uniquenesses.
        """
        # E step: the coefficients of the regression of the factors on the
        # variables, beta = L' S^-1 with S = L L' + diag(U), computed from S,
        # which stays well conditioned as a uniqueness goes to zero, while
        # the Woodbury identity divides by the uniquenesses.  The expected
        # cross products of the factors are E[f f'] = I - beta L +
        # beta C beta', and those of the variables and the factors are
        # E[x f'] = C beta'.
        beta = np.linalg.solve(self._sigma(load, uniq), load).T
        beta_corr = beta @ self.corr
        eff = np.eye(self.n_factor) - beta @ load + beta_corr @ beta.T

        # M step: L = E[x f'] E[f f']^-1 and U = diag(C - L E[f x'])
        load = np.linalg.solve(eff, beta_corr).T
        uniq = np.diag(self.corr) - (load * beta_corr.T).sum(1)
        return load, uniq

    def _rotate(self, load, uniq):
        """
        Rotate loadings for MLE

        Parameters
        ----------
        load : ndarray
            The factor loadings.
        uniq : ndarray
            The uniquenesses.

        Returns
        -------
        ndarray
            The rotated factor loadings satisfying condition IC3 of Bai
            and Li (2012), ``L R`` with an orthogonal ``R`` such that
            ``R' L' diag(U)^-1 L R`` is diagonal.
        """
        # One-sided Jacobi: pairs of columns are rotated until all columns are
        # orthogonal in the inner product weighted by 1 / U, up to the
        # rounding error of the inner product.  Each rotation is computed from
        # the inner products of its two columns and applied to the loadings,
        # so that L L' is kept up to rounding.  The rotated columns are
        # accurate also when a uniqueness is near zero, where the elements of
        # L' diag(U)^-1 L differ in size by many orders of magnitude and its
        # eigenvectors lose the precision of the smaller ones.  Then the
        # loadings of that variable on the other factors are of the size of
        # its uniqueness, and they keep their precision relative to it, which
        # the standard errors need.  A uniqueness below eps**2, too small to
        # change the likelihood, is raised to eps**2, so that a zero has a
        # finite weight.
        load = np.array(load, dtype=float)
        n_var, n_factor = load.shape
        eps = np.finfo(float).eps
        weights = 1 / np.maximum(uniq, eps**2)
        # The relative rounding error of the inner products
        tol = n_var * eps
        for _ in range(100):
            converged = True
            for i in range(n_factor - 1):
                for j in range(i + 1, n_factor):
                    terms = weights * load[:, i] * load[:, j]
                    c = terms.sum()
                    if abs(c) <= tol * np.abs(terms).sum():
                        continue
                    converged = False
                    a = weights @ load[:, i] ** 2
                    b = weights @ load[:, j] ** 2
                    # The rotation by the smaller angle that makes the
                    # columns orthogonal
                    zeta = (b - a) / (2 * c)
                    t = np.copysign(1.0, zeta) / (abs(zeta) + np.hypot(1.0, zeta))
                    cos = 1 / np.hypot(1.0, t)
                    sin = cos * t
                    col_i = load[:, i].copy()
                    load[:, i] = cos * col_i - sin * load[:, j]
                    load[:, j] = sin * col_i + cos * load[:, j]
            if converged:
                break
        return load


class FactorResults:
    """
    Factor results class

    For result summary, scree/loading plots and factor rotations

    Parameters
    ----------
    factor : Factor
        Fitted Factor class

    Attributes
    ----------
    model : Factor
        The model that was fit.
    endog_names : ndarray or list of str
        The names of the variables.
    uniqueness : ndarray
        The uniqueness (variance of uncorrelated errors unique to
        each variable)
    communality : ndarray
        1 - uniqueness
    loadings : ndarray
        Each column is the loading vector for one factor.  These are the
        rotated loadings after `rotate` has been called.  Each column has a
        nonnegative sum, see Notes.
    loadings_no_rot : ndarray
        Unrotated loadings.  Under maximum likelihood estimation these
        are rotated to satisfy condition IC3 of Bai and Li (2012), see
        Notes.
    rotation_method : str or None
        The rotation applied by `rotate`, None if no rotation was applied.
    rotation_matrix : ndarray
        The rotation matrix returned by the rotation method, with its
        columns signed like the rotated loadings, or the identity matrix if
        no rotation was applied.
    eigenvals : ndarray
        The eigenvalues of the reduced correlation matrix at the final
        iteration of the principal axis method; not available under ML
        estimation.
    mle_retvals : scipy.optimize.OptimizeResult
        The result of the optimizer, of its last run if it was restarted;
        only available under ML estimation.
    n_comp : int
        Number of components (factors)
    nobs : int or None
        Number of observations
    fa_method : str
        The method used to obtain the decomposition, either 'pa' for
        'principal axes' or 'ml' for maximum likelihood.
    df : int
        Degrees of freedom of the factor model.

    Notes
    -----
    Under ML estimation, the default rotation (used for `loadings`) is
    condition IC3 of Bai and Li (2012).  Under this rotation, the
    factor scores are iid and standardized.  If `G` is the canonical
    loadings and `U` is the vector of uniquenesses, then the
    covariance matrix implied by the factor analysis is `GG' +
    diag(U)`.

    The sign of each factor is not identified.  The columns of the
    loadings, unrotated and rotated, are signed so that each has a
    nonnegative sum, and the factor scores and the correlations of the
    factors have the matching signs.

    Status: experimental. Some refactoring will be necessary when new
    features are added.
    """

    def __init__(self, factor):
        self.model = factor
        self.endog_names = factor.endog_names
        self.loadings_no_rot = factor.loadings
        if factor.eigenvals is not None:
            self.eigenvals = factor.eigenvals

        self.communality = factor.communality
        self.uniqueness = factor.uniqueness
        self.rotation_method = None
        self.fa_method = factor.method
        self.n_comp = factor.loadings.shape[1]
        self.nobs = factor.nobs
        self._factor = factor
        if factor.mle_retvals is not None:
            self.mle_retvals = factor.mle_retvals

        p, k = self.loadings_no_rot.shape
        self.df = ((p - k) ** 2 - (p + k)) // 2

        # no rotation, overwritten in `rotate`
        self.loadings = factor.loadings
        self.rotation_matrix = np.eye(self.n_comp)

    def __str__(self):
        return self.summary().__str__()

    def rotate(self, method):
        """
        Apply rotation, inplace modification of this Results instance

        Parameters
        ----------
        method : str
            Rotation to be applied.  Allowed methods are varimax,
            quartimax, biquartimax, equamax, oblimin, parsimax,
            parsimony, biquartimin, promax.

        Returns
        -------
        None
            Nothing returned, modifications are made in place.

        Notes
        -----
        The rows of the loadings are not normalized before the rotation (no
        Kaiser normalization), so the rotated loadings differ from those of
        a rotation with row normalization.  equamax is the orthogonal
        Crawford-Ferguson rotation with ``kappa = k / (2 p)`` for ``p``
        variables and ``k`` factors, which is varimax when ``k = 2``.
        oblimin is the oblique quartimin rotation.  promax raises the
        varimax loadings to the power 4, keeping their signs, to form its
        target, and its loadings are the pattern matrix.

        The columns of the rotated loadings are signed like the unrotated
        loadings, so that each has a nonnegative sum, and the columns of
        rotation_matrix change sign with them.

        .. versionchanged:: 0.16.0

           A call that raises, for example for an unknown method, leaves
           rotation_method unchanged.  Before, it was set to the requested
           method, so that summary labeled the loadings as rotated by it.

           The columns of the rotated loadings, and of rotation_matrix with
           them, are signed so that the sums of the loadings are
           nonnegative.  Before, they had the signs that the rotation gave.

        See Also
        --------
        factor_rotation : subpackage that implements rotation methods
        """
        method = string_like(
            method,
            "method",
            options=(
                "varimax",
                "quartimax",
                "biquartimax",
                "equamax",
                "oblimin",
                "parsimax",
                "parsimony",
                "biquartimin",
                "promax",
            ),
            lower=False,
        )

        if method in [
            "varimax",
            "quartimax",
            "biquartimax",
            "equamax",
            "parsimax",
            "parsimony",
            "biquartimin",
        ]:
            loadings, T = rotate_factors(self.loadings_no_rot, method)
        elif method == "oblimin":
            loadings, T = rotate_factors(self.loadings_no_rot, "quartimin")
        else:  # method == "promax"
            loadings, T = promax(self.loadings_no_rot)

        # The rotated factors are signed like the unrotated ones.  The columns
        # of T change sign with them, so that the loadings are still A T, or
        # A inv(T)' for an oblique rotation.
        signs = _column_signs(loadings)
        self.loadings = loadings * signs
        self.rotation_matrix = T * signs
        # set only after a successful rotation, so that a failed call leaves
        # the labels of the results as they were
        self.rotation_method = method

    def _corr_factors(self):
        """
        Correlation of factors implied by rotation

        If the rotation is oblique, then the factors are correlated.

        Returns
        -------
        corr_f : ndarray
            Correlation matrix of rotated factors, assuming initial factors
            are orthogonal.

        Notes
        -----
        Currently not cached.
        """
        T = self.rotation_matrix
        corr_f = T.T.dot(T)
        return corr_f

    def factor_score_params(self, method="bartlett"):
        """
        Compute factor scoring coefficient matrix

        The coefficient matrix is not cached.

        Parameters
        ----------
        method : {'bartlett', 'regression', 'reg', 'ols', 'gls'}, optional
            Method to use for factor scoring. 'regression' is the same as
            `reg`. 'ols' and 'gls' are unofficial, unverified methods, see
            Notes.

            .. versionchanged:: 0.16.0

               'ols' regresses the data on the loadings. Before, the result
               was also multiplied by the correlation matrix of the factors,
               which was wrong after an oblique rotation.

        Returns
        -------
        coeff_matrix : ndarray
            matrix s to compute factors f from a standardized endog ys.
            ``f = ys dot s``

        Notes
        -----
        The `regression` method follows the Stata definition.
        Method bartlett and regression are verified against Stats.
        Two unofficial methods, 'ols' and 'gls', produce similar factor scores
        but are not verified.

        See Also
        --------
        statsmodels.multivariate.factor.FactorResults.factor_scoring
        """
        L = self.loadings
        uni = 1 - self.communality  # self.uniqueness
        method = string_like(
            method, "method", options=("bartlett", "regression", "reg", "ols", "gls")
        )

        if method == "bartlett":
            s_mat = np.linalg.inv(L.T.dot(L / (uni[:, None]))).dot(L.T / uni).T
        elif method in {"regression", "reg"}:
            corr = self.model.corr
            corr_f = self._corr_factors()
            # if orthogonal then corr_f is just eye
            s_mat = corr_f.dot(L.T.dot(np.linalg.inv(corr))).T
        elif method == "ols":
            # least squares regression on the loadings, which does not
            # depend on the correlation of the factors
            s_mat = np.linalg.pinv(L).T
        else:  # method == "gls"
            # not verified
            # s_mat = np.linalg.inv(1*np.eye(L.shape[1]) + L.T.dot(L/(uni[:,None])))
            corr_f = self._corr_factors()
            s_mat = np.linalg.inv(np.linalg.inv(corr_f) + L.T.dot(L / (uni[:, None])))
            s_mat = s_mat.dot(L.T / uni).T

        return s_mat

    def factor_scoring(self, endog=None, method="bartlett", transform=True):
        """
        Factor scoring: compute factors for endog

        If endog was not provided when creating the factor class, then
        a standardized endog needs to be provided here.

        Parameters
        ----------
        endog : array_like, optional
            Data to be scored using the factor scoring coefficient matrix.
            If None, the (standardized) endog used to fit the Factor model
            is used instead.
        method : {'bartlett', 'regression', 'ols', 'gls'}, optional
            Method to use for factor scoring.
            'regression' can be abbreviated to `reg`. 'ols' and 'gls' are
            unofficial, unverified methods, see Notes.

            .. versionchanged:: 0.16.0

               The 'ols' scores after an oblique rotation changed, see
               :meth:`factor_score_params`.
        transform : bool, optional
            If transform is true and endog is provided, then it will be
            standardized using mean and scale of original data, which has to
            be available in this case.
            If transform is False, then a provided endog will be used unchanged.
            The original endog in the Factor class will
            always be standardized if endog is None, independently of `transform`.

        Returns
        -------
        factor_score : ndarray
            estimated factors using scoring matrix s and standardized endog ys
            ``f = ys dot s``

        Notes
        -----
        Status: transform option is experimental and might change.

        See Also
        --------
        statsmodels.multivariate.factor.FactorResults.factor_score_params
        """

        if transform is False and endog is not None:
            # no transformation in this case
            endog = array_like(endog, "endog", dtype=np.floating)
        else:
            # we need to standardize with the original mean and scale
            if self.model.endog is not None:
                m = self.model.endog.mean(0)
                s = self.model.endog.std(ddof=1, axis=0)
                if endog is None:
                    endog = self.model.endog
                else:
                    endog = array_like(endog, "endog", dtype=np.floating)
            else:
                raise ValueError(
                    "If transform is True, then `endog` needs to be available "
                    "in the Factor instance."
                )

            endog = (endog - m) / s

        s_mat = self.factor_score_params(method=method)
        factors = endog.dot(s_mat)
        return factors

    def summary(self):
        """
        Summarize the factor analysis

        Returns
        -------
        Summary
            The eigenvalues (principal axis method only), the
            communalities, the unrotated loadings and, if a rotation was
            applied, the rotated loadings.
        """
        summ = summary2.Summary()
        summ.add_title("Factor analysis results")
        loadings_no_rot = pd.DataFrame(
            self.loadings_no_rot,
            columns=[f"factor {i:d}" for i in range(self.loadings_no_rot.shape[1])],
            index=self.endog_names,
        )
        if hasattr(self, "eigenvals"):
            # eigenvals not available for ML method
            eigenvals = pd.DataFrame(
                [self.eigenvals], columns=self.endog_names, index=[""]
            )
            summ.add_dict({"": "Eigenvalues"})
            summ.add_df(eigenvals)
        communality = pd.DataFrame(
            [self.communality], columns=self.endog_names, index=[""]
        )
        summ.add_dict({"": ""})
        summ.add_dict({"": "Communality"})
        summ.add_df(communality)
        summ.add_dict({"": ""})
        summ.add_dict({"": "Pre-rotated loadings"})
        summ.add_df(loadings_no_rot)
        summ.add_dict({"": ""})
        if self.rotation_method is not None:
            loadings = pd.DataFrame(
                self.loadings,
                columns=[f"factor {i:d}" for i in range(self.loadings.shape[1])],
                index=self.endog_names,
            )
            summ.add_dict({"": f"{self.rotation_method} rotated loadings"})
            summ.add_df(loadings)
        return summ

    def get_loadings_frame(
        self,
        style="display",
        sort_=True,
        threshold=0.3,
        highlight_max=True,
        color_max="yellow",
        decimals=None,
    ):
        """
        Get loadings matrix as DataFrame or pandas Styler

        Parameters
        ----------
        style : {'display', 'raw', 'strings'}, optional
            Style to use for display. The default is 'display'.

            * 'raw' returns just a DataFrame of the loadings matrix, no options are
               applied
            * 'display' add sorting and styling as defined by other keywords
            * 'strings' returns a DataFrame with string elements with optional sorting
               and suppressing small loading coefficients.

        sort_ : bool, optional
            If True, then the rows of the DataFrame is sorted by contribution of each
            factor. applies if style is either 'display' or 'strings'
        threshold : float, optional
            If the threshold is larger than zero, then loading coefficients are
            either colored white (if style is 'display') or replace by empty
            string (if style is 'strings').
        highlight_max : bool, optional
            This add a background color to the largest coefficient in each row.
        color_max : str, optional
            default is 'yellow'. color for background of row maximum
        decimals : int, optional
            If None, then pandas default precision applies. Otherwise values are
            rounded to the specified decimals. If style is 'display', then the
            underlying dataframe is not changed. If style is 'strings', then
            values are rounded before conversion to strings.

        Returns
        -------
        loadings : DataFrame or pandas Styler instance
            The return is a pandas Styler instance, if style is 'display' and
            at least one of highlight_max, threshold or decimals is applied.
            Otherwise, the returned loadings is a DataFrame.

        Examples
        --------
        >>> import statsmodels.api as sm
        >>> from statsmodels.multivariate.api import Factor
        >>> df = sm.datasets.fair.load_pandas().data
        >>> mod = Factor(df, 3, smc=True)
        >>> res = mod.fit()
        >>> styled = res.get_loadings_frame(style='display', decimals=3,
        ...                                 threshold=0.2)

        To get a sorted DataFrame, all styling options need to be turned off:

        >>> df_sorted = res.get_loadings_frame(style='display',
        ...             highlight_max=False, decimals=None, threshold=0)

        Options except for highlighting are available for plain text or LaTeX
        usage:

        >>> lds = res.get_loadings_frame(style='strings', decimals=3,
        ...                              threshold=0.3)
        >>> print(lds.to_latex())
        \\begin{tabular}{llll}
        \\toprule
        ...
        \\bottomrule
        \\end{tabular}
        """

        loadings_df = pd.DataFrame(
            self.loadings,
            columns=[f"factor {i:d}" for i in range(self.loadings.shape[1])],
            index=self.endog_names,
        )

        style = string_like(
            style, "style", options=("raw", "display", "strings"), lower=False
        )

        if style == "raw":
            return loadings_df

        # add sorting and some formatting
        if sort_ is True:
            loadings_df2 = loadings_df.copy()
            n_f = len(loadings_df2)
            high = np.abs(loadings_df2.values).argmax(1)
            loadings_df2["high"] = high
            loadings_df2["largest"] = np.abs(loadings_df.values[np.arange(n_f), high])
            loadings_df2 = loadings_df2.sort_values(
                by=["high", "largest"], ascending=[True, False]
            )
            loadings_df = loadings_df2.drop(["high", "largest"], axis=1)

        if style == "display":
            sty = None
            if threshold > 0:

                def color_white_small(val):
                    """
                    Takes a scalar and returns a string with
                    the css property `'color: white'` for small values, black otherwise.

                    takes threshold from outer scope
                    """
                    color = "white" if np.abs(val) < threshold else "black"
                    return f"color: {color}"

                sty = loadings_df.style.map(color_white_small)

            if highlight_max is True:

                def highlight_max(s):
                    """
                    highlight the maximum in a Series yellow.
                    """
                    s = np.abs(s)
                    is_max = s == s.max()
                    return [
                        "background-color: " + color_max if v else "" for v in is_max
                    ]

                if sty is None:
                    sty = loadings_df.style

                sty = sty.apply(highlight_max, axis=1)

            if decimals is not None:
                if sty is None:
                    sty = loadings_df.style

                sty.format(f"{{:.{decimals}f}}")

            if sty is None:
                return loadings_df
            else:
                return sty

        # style == "strings"
        ld = loadings_df
        if decimals is not None:
            ld = ld.round(decimals)
        ld = ld.astype(str)
        if threshold > 0:
            ld[loadings_df.abs() < threshold] = ""
        return ld

    def plot_scree(self, ncomp=None):
        """
        Plot of the ordered eigenvalues and variance explained for the loadings

        Parameters
        ----------
        ncomp : int, optional
            Number of eigenvalues to include in the plot, between 1 and the
            number of variables.  If None, all eigenvalues are included.

        Returns
        -------
        Figure
            Handle to the figure.
            In a Jupyter notebook, end the line with ``;`` or assign the result
            to avoid showing the figure twice.

        Raises
        ------
        ValueError
            If ncomp is not between 1 and the number of variables.

        Notes
        -----
        After a principal axis fit (method='pa'), the eigenvalues are those of
        the reduced correlation matrix, which has the communalities on its
        diagonal.  Maximum likelihood estimation (method='ml') does not
        compute eigenvalues, and the plot shows the eigenvalues of the
        correlation matrix.  The proportion of the variance explained is the
        eigenvalue divided by the number of variables, the total variance of
        the standardized variables.

        .. versionchanged:: 0.16.0

           The proportions were divided by the number of factors instead of
           the number of variables.  After maximum likelihood estimation the
           eigenvalues of the correlation matrix are plotted instead of
           raising an AttributeError, and ncomp is checked.
        """
        if self.fa_method.lower() == "pa":
            eigenvals = self.eigenvals
        else:  # ML, which has no eigenvalues: those of the correlation matrix
            eigenvals = np.linalg.eigvalsh(self.model.corr)[::-1]
        ncomp = int_like(ncomp, "ncomp", optional=True, bool_deprecated=True)
        n_eigenvals = len(eigenvals)
        if ncomp is not None and not 1 <= ncomp <= n_eigenvals:
            raise ValueError(f"ncomp must be between 1 and {n_eigenvals}, got {ncomp}")
        _import_mpl()
        from .plots import plot_scree

        return plot_scree(eigenvals, self.model.k_endog, ncomp)

    def plot_loadings(self, loading_pairs=None, plot_prerotated=False):
        """
        Plot factor loadings in 2-d plots

        Parameters
        ----------
        loading_pairs : list of tuples, optional
            Specify plots. Each tuple (i, j) represent one figure, i and j is
            the loading number for x-axis and y-axis, respectively. If `None`,
            all combinations of the loadings will be plotted.
        plot_prerotated : bool, optional
            If True, the loadings before rotation applied will be plotted. If
            False, rotated loadings will be plotted.

        Returns
        -------
        list of Figure
            Handles to the figures.

        Notes
        -----
        The axis labels show the percent of the total variance of the
        standardized variables that each unrotated factor explains, the sum
        of its squared unrotated loadings divided by the number of
        variables.  For the principal axis method these sums are the largest
        eigenvalues of the reduced correlation matrix.

        .. versionchanged:: 0.16.0

           The percentages were divided by the number of factors instead of
           the number of variables, and the method raised an
           ``AttributeError`` for maximum likelihood estimates.
        """
        _import_mpl()
        from .plots import plot_loadings

        if self.rotation_method is None:
            plot_prerotated = True
        loadings = self.loadings_no_rot if plot_prerotated else self.loadings
        if plot_prerotated:
            title = "Prerotated Factor Pattern"
        else:
            title = f"{self.rotation_method} Rotated Factor Pattern"
        k_endog = self.model.k_endog
        var_explained = (self.loadings_no_rot**2).sum(0) / k_endog * 100

        return plot_loadings(
            loadings,
            loading_pairs=loading_pairs,
            title=title,
            row_names=self.endog_names,
            percent_variance=var_explained,
        )

    @cache_readonly
    def fitted_cov(self):
        """
        Returns the fitted covariance matrix
        """

        c = np.dot(self.loadings, self.loadings.T)
        c.flat[:: c.shape[0] + 1] += self.uniqueness
        return c

    def _ml_stderr(self, kurt):
        """
        Asymptotic standard errors of the unrotated ML estimates

        Parameters
        ----------
        kurt : ndarray
            The excess kurtosis of the unique errors, one value per variable.

        Returns
        -------
        load_se : ndarray
            The standard errors of the loadings, k_endog x n_factor.
        uniq_se : ndarray
            The standard errors of the uniquenesses.
        """
        if self.fa_method.lower() != "ml":
            msg = "Standard errors only available under ML estimation"
            raise ValueError(msg)

        if self.nobs is None:
            msg = "nobs is required to obtain standard errors."
            raise ValueError(msg)

        load = self.loadings_no_rot
        uniq = self.uniqueness
        p, k = load.shape
        nl = p * k
        npar = nl + p

        # Information matrix of one observation of the covariance structure
        # S = L L' + diag(U), I_ab = tr(S^-1 dS/da S^-1 dS/db) / 2, with the
        # parameters ordered as the loadings one factor at a time, then the
        # uniquenesses
        sigma = load @ load.T
        sigma.flat[:: p + 1] += uniq
        w = np.linalg.inv(sigma)
        g = w @ load
        m = load.T @ g
        info = np.empty((npar, npar))
        info_ll = np.einsum("il,mj->jilm", g, g) + np.einsum("im,jl->jilm", w, m)
        info[:nl, :nl] = info_ll.reshape(nl, nl)
        info[:nl, nl:] = (w[None, :, :] * g.T[:, None, :]).reshape(nl, p)
        info[nl:, :nl] = info[:nl, nl:].T
        info[nl:, nl:] = w**2 / 2

        # The loadings are identified by the condition that G = L' diag(U)^-1 L
        # is diagonal (IC3 of Bai and Li), imposed with the bordered
        # information matrix.  The derivatives of the off-diagonal elements
        # g_ab divide by the uniquenesses and their squares, and as a
        # uniqueness goes to zero, rows that large make the inverse of the
        # bordered matrix lose precision.  They are divided by
        # (1 + g_a)(1 + g_b), which keeps them of order one and does not
        # change the covariance: at the estimates, where G is diagonal, they
        # are then the derivatives of the off-diagonal elements of
        # L' S^-1 L = G (I + G)^-1, the same condition.  Each element is a
        # product, which keeps its precision also when it is small (computed
        # from S^-1 L, the small ones would lose it).  A uniqueness below
        # eps**2 is raised to eps**2 as in the rotation.
        weights = 1 / np.maximum(uniq, np.finfo(float).eps ** 2)
        scale = 1 / (1 + weights @ load**2)
        rows, cols = np.triu_indices(k, 1)
        ncon = rows.shape[0]
        bordered = np.zeros((npar + ncon, npar + ncon))
        bordered[:npar, :npar] = info
        for c, (f1, f2) in enumerate(zip(rows, cols, strict=True)):
            dg = scale[f1] * scale[f2] * weights
            con = np.zeros(npar)
            con[f1 * p : (f1 + 1) * p] = dg * load[:, f2]
            con[f2 * p : (f2 + 1) * p] = dg * load[:, f1]
            con[nl:] = -dg * weights * load[:, f1] * load[:, f2]
            bordered[npar + c, :npar] = con
            bordered[:npar, npar + c] = con
        cov = np.linalg.inv(bordered)[:npar, :npar]

        # The fourth cumulants of the unique errors add kurt * U**2 to the
        # variances of the diagonal of the sample covariance matrix.  The
        # derivatives of the score with respect to these elements are the
        # columns of the information matrix of the uniquenesses.
        score_u = cov @ info[:, nl:]
        cov = cov + (score_u * (kurt * uniq**2)) @ score_u.T

        # The model is fit to the correlation matrix, so the estimates are
        # those of the covariance structure divided by the standard
        # deviations s, L / s and U / s**2, with s = 1 at the estimates
        jac = np.zeros((npar, npar))
        for i in range(p):
            idx = np.arange(i, nl, p)
            jac[np.ix_(idx, idx)] = np.eye(k) - np.outer(load[i], load[i])
            jac[idx, nl + i] = -load[i] / 2
            jac[nl + i, idx] = -2 * uniq[i] * load[i]
            jac[nl + i, nl + i] = 1 - uniq[i]
        cov = jac @ cov @ jac.T / self.nobs

        se = np.sqrt(np.diag(cov))
        return se[:nl].reshape(k, p).T, se[nl:]

    def uniq_stderr(self, kurt=0):
        """
        The standard errors of the uniquenesses

        Parameters
        ----------
        kurt : float or array_like, optional
            The excess kurtosis of the unique errors, either one value for
            all variables or one value per variable.  The default, 0, is the
            excess kurtosis of the normal distribution.

            .. deprecated:: 0.16.0

               One value per variable as a row, such as a (1, k) array, gives
               a ``FutureWarning`` and will raise a ``ValueError`` in
               statsmodels 0.18.

        Returns
        -------
        ndarray
            The standard errors of the uniquenesses

        Notes
        -----
        Standard errors are only available if the model was fit using
        maximum likelihood.  If `endog` is not provided, `nobs` must be
        provided to obtain standard errors.

        These are asymptotic standard errors of the maximum likelihood
        estimates, which are estimated from the correlation matrix.  They
        are computed from the information matrix of the factor model of the
        covariance matrix, with the loadings identified by the condition
        that ``L' diag(U)^{-1} L`` is diagonal, and transformed to the
        scale of the correlation matrix with the delta method.  The factors
        are assumed to be normal, and the unique errors to be independent
        with excess kurtosis `kurt`.

        The standard errors are only applicable to the original,
        unrotated maximum likelihood solution.

        .. versionchanged:: 0.16.0

           The standard errors account for the estimation from the
           correlation matrix and for the sampling variation of the
           factors.  Before, they were ``U * sqrt((2 + kurt) / nobs)``,
           the standard errors of the uniquenesses of a covariance matrix
           with fixed factors and many variables, which differ from the
           standard errors of the estimates by a factor of up to 2 or more.

        References
        ----------
        .. [1] Lawley, D. N. and Maxwell, A. E. (1971). Factor Analysis as a
           Statistical Method, 2nd ed. London: Butterworths.
        .. [2] Jennrich, R. I. (1974). Simplified formulae for standard errors
           in maximum-likelihood factor analysis. British Journal of
           Mathematical and Statistical Psychology, 27, 122-131.
        .. [3] Silvey, S. D. (1959). The Lagrangian multiplier test. Annals of
           Mathematical Statistics, 30, 389-407.
        """
        k_endog = self.uniqueness.shape[0]
        if np.shape(kurt) == (1, k_endog):
            warnings.warn(
                "A row of kurt is deprecated and will raise a ValueError in "
                "statsmodels 0.18. It is used as a 1-d array. Pass a 1-d kurt.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            kurt = array_like(kurt, "kurt", ndim=2)[0]
        kurt = array_like(kurt, "kurt", maxdim=1)
        if kurt.shape[0] not in (1, k_endog):
            raise ValueError(
                f"kurt must be a scalar or have one value per variable ({k_endog})"
            )
        return self._ml_stderr(np.broadcast_to(kurt, (k_endog,)))[1]

    @cache_readonly
    def load_stderr(self):
        """
        The standard errors of the loadings

        Standard errors are only available if the model was fit using
        maximum likelihood.  If `endog` is not provided, `nobs` must be
        provided to obtain standard errors.

        These are asymptotic standard errors of the maximum likelihood
        estimates, which are estimated from the correlation matrix.  They
        are computed from the information matrix of the factor model of the
        covariance matrix, with the loadings identified by the condition
        that ``L' diag(U)^{-1} L`` is diagonal, and transformed to the
        scale of the correlation matrix with the delta method.  The factors
        and the unique errors are assumed to be normal.

        The standard errors are only applicable to the original,
        unrotated maximum likelihood solution.

        .. versionchanged:: 0.16.0

           The standard errors account for the estimation from the
           correlation matrix, for the sampling variation of the factors
           and for the identification of the loadings.  Before, they were
           ``sqrt(U / nobs)`` for every factor, the standard errors of the
           loadings of a covariance matrix with fixed factors and many
           variables, which differ from the standard errors of the
           estimates by a factor of up to 2 or more.

        See Also
        --------
        FactorResults.uniq_stderr
            The standard errors of the uniquenesses, with references.
        """
        return self._ml_stderr(np.zeros(self.uniqueness.shape[0]))[0]
