"""
Multivariate Conditional and Unconditional Kernel Regression
with Mixed Data Types

References
----------
[1] Racine, J., Li, Q. Nonparametric econometrics: theory and practice.
    Princeton University Press. (2007)
[2] Racine, Jeff. "Nonparametric Econometrics: A Primer," Foundation
    and Trends in Econometrics: Vol 3: No 1, pp1-88. (2008)
    http://dx.doi.org/10.1561/0800000009
[3] Racine, J., Li, Q. "Nonparametric Estimation of Distributions
    with Categorical and Continuous Data." Working Paper. (2000)
[4] Racine, J. Li, Q. "Kernel Estimation of Multivariate Conditional
    Distributions Annals of Economics and Finance 5, 211-235 (2004)
[5] Liu, R., Yang, L. "Kernel estimation of multivariate
    cumulative distribution function."
    Journal of Nonparametric Statistics (2008)
[6] Li, R., Ju, G. "Nonparametric Estimation of Multivariate CDF
    with Categorical and Continuous Data." Working Paper
[7] Li, Q., Racine, J. "Cross-validated local linear nonparametric
    regression" Statistica Sinica 14(2004), pp. 485-512
[8] Racine, J.: "Consistent Significance Testing for Nonparametric
        Regression" Journal of Business & Economics Statistics
[9] Racine, J., Hart, J., Li, Q., "Testing the Significance of
        Categorical Predictor Variables in Nonparametric Regression
        Models", 2006, Econometric Reviews 25, 523-544

"""

from statsmodels.compat.pandas import deprecate_kwarg
from statsmodels.compat.scipy import _mquantiles

# TODO: make default behavior efficient=True above a certain n_obs
import copy
import warnings

import numpy as np

from statsmodels.tools._decorators import _python_scalar, _returns_python_scalars
from statsmodels.tools._validation import array_like, string_like
from statsmodels.tools._validation.labels import _match_to_first
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

from ._kernel_base import (
    EstimatorSettings,
    GenericKDE,
    LeaveOneOut,
    _adjust_data,
    _adjust_points,
    _adjust_shape,
    _compute_min_std_IQR,
    _get_type_pos,
    gpke,
    initialize_generator,
    kernel_func,
    pairwise_product_kernel,
)

__all__ = ["KernelCensoredReg", "KernelReg"]


def _check_var_type(var_type):
    """
    Raise if `var_type` has a character that is not a variable type

    Parameters
    ----------
    var_type : str
        The type of the variables, one character per variable.

    Returns
    -------
    str
        `var_type` unchanged.
    """
    if not set(var_type) <= set("cou"):
        raise ValueError(
            "var_type must contain only 'c' (continuous), 'o' (ordered) and "
            f"'u' (unordered), got {var_type!r}"
        )
    return var_type


def _d_ckernel(ckertype, h, Xi, x):
    """
    Derivative of a continuous kernel with respect to x

    Parameters
    ----------
    ckertype : {"gaussian", "tricube"}
        The kernel.
    h : float
        The bandwidth.
    Xi : ndarray
        The values of the training set.
    x : float
        The value at which the derivative is evaluated.

    Returns
    -------
    ndarray
        The derivative of ``kernel_func[ckertype](h, Xi, x)`` with respect
        to `x` at each point in `Xi`.
    """
    u = (Xi - x) / h
    if ckertype == "gaussian":
        return u * kernel_func["gaussian"](h, Xi, x) / h
    # tricube, |u| is clamped to 1 as in the kernel, so that the derivative
    # is 0 outside of its support
    abs_u = np.minimum(np.abs(u), 1)
    return (70.0 / 81) * 9 * u**2 * np.sign(u) * (1 - abs_u**3) ** 2 / h


_KERNELS = {
    "ckertype": ("continuous", ("gaussian", "tricube")),
    "okertype": ("ordered", ("wangryzin", "wangryzin_reg")),
    "ukertype": ("unordered", ("aitchisonaitken", "aitchison_aitken_reg")),
}


def _check_kernels(**kertypes):
    """
    Raise for an unknown kernel and warn for a kernel of another variable type

    Parameters
    ----------
    **kertypes : str
        The kernels, keyed by "ckertype", "okertype" and "ukertype".
    """
    if not all(kertype in kernel_func for kertype in kertypes.values()):
        raise ValueError(
            "user specified kernel must be a supported "
            "kernel from statsmodels.nonparametric.kernels."
        )
    for name, kertype in kertypes.items():
        kind, valid = _KERNELS[name]
        if kertype not in valid:
            warnings.warn(
                f"{name}={kertype!r} is not a kernel for {kind} variables and "
                "will raise a ValueError after statsmodels 0.18 is released. "
                f"Use {valid[0]!r} or {valid[1]!r}.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )


def _check_aic_spelling(bw):
    """
    Read a `bw` that is "aic" in another case as "aic", which is deprecated

    Parameters
    ----------
    bw : str or array_like
        The bandwidth argument of the estimator.

    Returns
    -------
    str or array_like
        "aic" for another spelling of "aic", otherwise `bw` unchanged.
    """
    if isinstance(bw, str) and bw != "aic" and bw.lower() == "aic":
        warnings.warn(
            f"bw={bw!r} is deprecated and will raise a ValueError in "
            "statsmodels 0.18. It is read as 'aic'. Pass bw='aic' instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return "aic"
    return bw


class KernelReg(GenericKDE):
    """
    Nonparametric kernel regression class

    Calculates the conditional mean ``E[y|X]`` where ``y = g(X) + e``.
    Note that the "local constant" type of regression provided here is also
    known as Nadaraya-Watson kernel regression; "local linear" is an extension
    of that which suffers less from bias issues at the edge of the support.
    With the ``tricube`` kernel, local linear regression is a fixed bandwidth
    version of LOESS regression.

    Parameters
    ----------
    endog : array_like
        The dependent variable, 1-D or a single column.
    exog : array_like
        The independent variables, 2-D with one column per variable.  A
        single variable can be 1-D.

        .. deprecated:: 0.16.0

            A 2-D `exog` with one row per variable, such as a sequence of
            the variables, and a 2-D `endog` with one row are read with one
            column per observation, and a FutureWarning is issued.  After
            statsmodels 0.18 is released, a 2-D array is always read with
            one row per observation.  Use ``np.column_stack`` to combine the
            variables.
    var_type : str
        The type of the variables, one character per variable:

            - c: continuous
            - u: unordered (discrete)
            - o: ordered (discrete)

    reg_type : {"ll", "lc"}, optional
        Type of regression estimator. "lc" means local constant and
        "ll" local linear estimator.  Default is "ll".
    bw : str or array_like, optional
        Either a user-specified bandwidth or the method for bandwidth
        selection. If a string, valid values are 'cv_ls' (least-squares
        cross-validation), 'aic' (AIC Hurvich bandwidth estimation) and
        'normal_reference' (normal reference rule of thumb, with bandwidth 0,
        no smoothing, for the discrete variables). Default is
        'cv_ls'. User specified bandwidth must have as many entries as the
        number of variables and must be non-negative, zero is allowed for
        discrete variables.  The bandwidths that are selected by 'cv_ls' or
        'aic' are kept in the range for which the kernels of the discrete
        variables are defined.  With the default kernels, the bandwidth of an
        unordered variable is at most ``(levels - 1) / levels``, where
        ``levels`` is the number of distinct values of the variable, and the
        bandwidth of an ordered variable is less than 1.

        The rule of thumb of 'normal_reference' is
        ``1.06 * min(s, IQR / 1.349) * nobs ** (-1 / (4 + q))`` for a
        continuous variable, where ``s`` and ``IQR`` are its standard deviation
        and interquartile range and ``q`` is the number of continuous
        variables.  The searches of 'cv_ls' and 'aic' start at
        ``1.06 * s * nobs ** (-1 / (4 + k_vars))``.  After statsmodels 0.18 is
        released, they will start at the rule of thumb for the continuous
        variables, and a FutureWarning is issued if it differs.

        .. deprecated:: 0.16.0

            'aic' in another case, such as 'AIC', and a negative bandwidth of
            a continuous variable, which is replaced by its absolute value,
            give a FutureWarning. They will raise a ValueError in statsmodels
            0.18.

        .. versionchanged:: 0.16.0

            The bandwidths of discrete variables that are selected by
            'cv_ls' or 'aic' are bounded.  They were not bounded before and
            could be arbitrarily large.

        .. versionchanged:: 0.16.0

            The efficient estimation selects the bandwidths of the
            sub-samples with the kernels of the model.  It used the default
            kernels before.

    ckertype : str, optional
        The kernel used for the continuous variables, "gaussian" (default)
        or "tricube".
    okertype : str, optional
        The kernel used for the ordered discrete variables, "wangryzin"
        (default), the Wang-Ryzin kernel, or "wangryzin_reg", which is
        ``bw ** abs(x - x_i)``.
    ukertype : str, optional
        The kernel used for the unordered discrete variables,
        "aitchisonaitken" (default), the Aitchison-Aitken kernel, or
        "aitchison_aitken_reg", which is 1 if ``x == x_i`` and `bw` otherwise.

        .. deprecated:: 0.16.0

            A kernel that is not one of the kernels above for its variable
            type, for example ``ckertype="wangryzin"``, warns and will raise a
            ValueError after statsmodels 0.18 is released.

    defaults : EstimatorSettings, optional
        The settings of the efficient bandwidth estimation.  The default does
        not use the efficient estimation.
    rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
        If `rng` is None, the legacy global (singleton) ``RandomState``
        provided by ``numpy.random`` is used; this behavior is
        deprecated and will change to creating a new ``Generator``
        using fresh entropy from the operating system in a future
        release. If `rng` is an int or array of ints, a new
        ``Generator`` is created, seeded with `rng`. If `rng` is
        already a ``Generator`` or ``RandomState`` instance, that
        instance is used.  It is used by the efficient bandwidth estimation
        with ``randomize=True`` and by `sig_test`.

        .. deprecated:: 0.15.0

            In release 0.18.0 or after January 2028, whichever comes sooner,
            using None will initialize a new numpy.random.default_rng using
            system entropy.
    seed : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
        .. deprecated:: 0.15

           seed has been deprecated. In-line with SPEC-007, use
           rng for passing a random number generator or seed.

    Attributes
    ----------
    bw : ndarray
        The bandwidth parameters.
    endog : ndarray
        The dependent variable, 1-D with one value per observation.

        .. versionchanged:: 0.16.0

           `endog` is 1-D.  It was a 2-D array with a single column.
    exog : ndarray
        The independent variables, 2-D with one column per variable.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Integer and boolean data are converted to double. Differences of
       small integer data, such as int8, overflowed
       and gave wrong bandwidths and fitted values.

       Complex data with a nonzero imaginary part are deprecated and give a
       ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    .. deprecated:: 0.16.0

       A Series or DataFrame `exog` is paired with `endog` by position,
       with a ``LabelMatchingWarning`` where matching it by label would
       change the result. After statsmodels 0.18 is released, its index is
       matched to the index of `endog`, as it is now with the option
       ``future.match_labels`` (see :ref:`labelled_inputs`).
    """

    # The leave-one-out criterion at a bandwidth for which an estimate has no
    # observation with a positive weight.  The largest float keeps the
    # bandwidth search away from these bandwidths.
    _cv_penalty = np.finfo(np.float64).max

    @deprecate_kwarg("seed", "rng")
    def __init__(
        self,
        endog,
        exog,
        var_type,
        reg_type="ll",
        bw="cv_ls",
        ckertype="gaussian",
        okertype="wangryzin",
        ukertype="aitchisonaitken",
        defaults=None,
        *,
        rng=None,
    ):
        self.var_type = _check_var_type(var_type)
        self.data_type = var_type
        self.reg_type = string_like(
            reg_type, "reg_type", options=("ll", "lc"), lower=False
        )
        self.ckertype = ckertype
        self.okertype = okertype
        self.ukertype = ukertype
        _check_kernels(ckertype=ckertype, okertype=okertype, ukertype=ukertype)

        self.k_vars = len(self.var_type)
        (exog,) = _match_to_first(
            endog, exog, names=["endog", "exog"], func=type(self).__name__
        ).arrays
        self.endog = _adjust_data(endog, 1, "endog")[:, 0]
        self.exog = _adjust_data(exog, self.k_vars, "exog")
        self.data = np.column_stack((self.endog, self.exog))
        self.nobs = np.shape(self.exog)[0]
        self.est = dict(lc=self._est_loc_constant, ll=self._est_loc_linear)
        defaults = EstimatorSettings() if defaults is None else defaults
        self._set_defaults(defaults)
        self.seed = rng
        self.rng = rng
        self._generator = initialize_generator(rng, warn=self._uses_generator(bw))
        if not isinstance(bw, str):
            bw = array_like(bw, "bw", ndim=1)
            if len(bw) != self.k_vars:
                raise ValueError(
                    "bw must have the same dimension as the number of variables."
                )
        bw = _check_aic_spelling(bw)
        with warnings.catch_warnings():
            self._ignore_search_warnings()
            if not self.efficient:
                self.bw = self._compute_reg_bw(bw)
            else:
                self.bw = self._compute_efficient(bw)
        self._warn_selected_bw()

    def _compute_reg_bw(self, bw):
        if not isinstance(bw, str):
            self._bw_method = "user-specified"
            bw = array_like(bw, "bw", ndim=1)
            if not np.all(bw >= 0):
                # The kernels of the continuous variables are even in the
                # bandwidth, so a negative one fits as its absolute value.
                ix_cont = _get_type_pos(self.data_type)[0]
                if not (
                    len(bw) == self.k_vars
                    and np.all((bw >= 0) | (ix_cont & np.isfinite(bw)))
                ):
                    raise ValueError("bw must be non-negative")
                warnings.warn(
                    "A negative bw of a continuous variable is deprecated and "
                    "will raise a ValueError in statsmodels 0.18. Its absolute "
                    "value is used. Pass bw=np.abs(bw) instead.",
                    FutureWarning,
                    stacklevel=_stacklevel_outside_statsmodels(),
                )
                bw = np.abs(bw)
            return bw
        else:
            # The user specified a bandwidth selection method e.g., 'cv_ls'
            bw = string_like(
                bw, "bw", options=("cv_ls", "aic", "normal_reference"), lower=False
            )
            self._bw_method = bw
            X = np.std(self.exog, axis=0)
            h0 = 1.06 * X * self.nobs ** (-1.0 / (4 + self.k_vars))
            if bw == "normal_reference":
                return self._normal_reference()
            self._warn_search_start()
            # Workaround to avoid instance methods in __dict__
            if bw == "cv_ls":
                # the vectorized criterion of the local constant estimator
                res = self._cv_loo_lc if self.reg_type == "lc" else self.cv_loo
                h0 = self._cv_ls_start(res, h0)
            else:  # bw == 'aic'
                res = self.aic_hurvich
            # only cv_loo takes the estimator
            args = (self.est[self.reg_type],) if bw == "cv_ls" else ()
            return self._minimize_bw(res, h0, args=args)


    def _est_loc_linear(self, bw, endog, exog, data_predict):
        """
        Local linear estimator of g(x) in the regression ``y = g(x) + e``

        Parameters
        ----------
        bw : array_like
            Vector of bandwidth value(s).
        endog : 1D array_like
            The dependent variable.
        exog : 1D or 2D array_like
            The independent variable(s).
        data_predict : 1D array_like of length K, where K is the number of variables.
            The point at which the conditional mean is estimated.

        Returns
        -------
        mean : ndarray
            The value of the conditional mean at `data_predict`.
        mfx : ndarray
            The marginal effects, nan for the discrete variables.

        Notes
        -----
        See p. 81 in [1] and p.38 in [2] for the formulas.
        Unlike other methods, this one requires that `data_predict` be 1D.
        The estimator is linear in the continuous variables, the discrete
        variables only enter the kernel weights, see p. 492 in [7].
        """
        endog = np.reshape(endog, (-1, 1))
        nobs, k_vars = exog.shape
        ker = gpke(
            bw,
            data=exog,
            data_predict=data_predict,
            var_type=self.var_type,
            ckertype=self.ckertype,
            ukertype=self.ukertype,
            okertype=self.okertype,
            tosum=False,
        ) / float(nobs)
        # Create the matrix on p.492 in [7], after the multiplication w/ K_h,ij
        # See also p. 38 in [2]
        ix_cont, _, _ = _get_type_pos(self.var_type)
        k_cont = ix_cont.sum()
        dx = exog[:, ix_cont] - data_predict[ix_cont]

        # Convert ker to a 2-D array to make matrix operations below work
        ker = ker[:, np.newaxis]

        M22 = np.dot(dx.T, dx * ker)
        M12 = (dx * ker).sum(axis=0)
        M = np.empty((k_cont + 1, k_cont + 1))
        M[0, 0] = ker.sum()
        M[0, 1:] = M12
        M[1:, 0] = M12
        M[1:, 1:] = M22

        ker_endog = ker * endog
        V = np.empty((k_cont + 1, 1))
        V[0, 0] = ker_endog.sum()
        V[1:, 0] = (dx * ker_endog).sum(axis=0)

        mean_mfx = self._local_linear_coef(M, V, ker, nobs)
        mean = mean_mfx[0]
        mfx = np.full((k_vars, 1), np.nan)
        mfx[ix_cont] = mean_mfx[1:, :]
        return mean, mfx

    def _est_loc_constant(self, bw, endog, exog, data_predict):
        """
        Local constant estimator of g(x) in the regression
        y = g(x) + e

        Parameters
        ----------
        bw : array_like
            Array of bandwidth value(s).
        endog : 1D array_like
            The dependent variable.
        exog : 1D or 2D array_like
            The independent variable(s).
        data_predict : 1D or 2D array_like
            The point(s) at which the conditional mean is estimated.

        Returns
        -------
        G : ndarray
            The value of the conditional mean at `data_predict`.
        B_x : ndarray
            The marginal effects, the partial derivatives of `G` with respect
            to the continuous variables. They are nan for the discrete
            variables, and for all variables if `ckertype` is not "gaussian"
            or "tricube".
        """
        endog = np.reshape(endog, (-1, 1))
        ker_x = gpke(
            bw,
            data=exog,
            data_predict=data_predict,
            var_type=self.var_type,
            ckertype=self.ckertype,
            ukertype=self.ukertype,
            okertype=self.okertype,
            tosum=False,
        )
        ker_x = np.reshape(ker_x, np.shape(endog))
        G_numer = (ker_x * endog).sum(axis=0)
        G_denom = ker_x.sum(axis=0)
        G = G_numer / G_denom
        # The derivative of G with respect to a continuous variable of
        # data_predict is sum(d_ker * (endog - G)) / sum(ker_x), where d_ker
        # is the product kernel with the factor of this variable replaced by
        # its derivative. The derivative with respect to a discrete variable
        # is not defined, and the derivatives of the continuous kernels are
        # only available for the Gaussian and tricube kernels.
        ix_cont, _, _ = _get_type_pos(self.var_type)
        B_x = np.full(exog.shape[1], np.nan)
        if self.ckertype in ("gaussian", "tricube"):
            kertypes = dict(c=self.ckertype, o=self.okertype, u=self.ukertype)
            k_val = np.column_stack(
                [
                    kernel_func[kertypes[vtype]](bw[ii], exog[:, ii], data_predict[ii])
                    for ii, vtype in enumerate(self.var_type)
                ]
            )
            d_ker = np.empty((exog.shape[0], ix_cont.sum()))
            for col, ii in enumerate(np.flatnonzero(ix_cont)):
                factors = k_val.copy()
                factors[:, ii] = _d_ckernel(
                    self.ckertype, bw[ii], exog[:, ii], data_predict[ii]
                )
                d_ker[:, col] = factors.prod(axis=1)
            d_ker /= np.prod(bw[ix_cont])
            B_x[ix_cont] = (d_ker * (endog - G)).sum(axis=0) / G_denom
        return G, B_x

    # the messages of the FutureWarnings of singular local linear designs
    _singular_ll_msg = (
        "The local linear estimate at a point whose observations with a "
        "nonzero kernel weight do not determine a local linear fit, because "
        "there are fewer of them than coefficients or they lie on a "
        "hyperplane, is the minimum norm least squares solution, which "
        "depends on the units of the variables.  After statsmodels 0.18 is "
        "released, it will be a ridge solution that shrinks the estimate "
        "towards the local constant estimate and the marginal effects "
        "towards 0.  A larger bandwidth avoids such points."
    )
    _singular_bw_msg = (
        "The bandwidth selected by bw={!r} can change after statsmodels 0.18 "
        "is released, because local linear estimates of the criterion at the "
        "selected bandwidth change, see the FutureWarning of fit.  Pass bw "
        "explicitly to keep the current bandwidth, for example the bw "
        "attribute of this model."
    )

    def _local_linear_coef(self, M, V, ker, nobs):
        """
        Solve the normal equations of the local linear estimator

        Parameters
        ----------
        M : ndarray
            The weighted cross products ``Z' K Z`` of the local design, whose
            rows are ``(1, x_i - x)``, with the kernel weights in ``K``.
        V : ndarray
            The weighted cross products ``Z' K y``, a column.
        ker : ndarray
            The kernel weights of the observations.
        nobs : int
            The number of observations.

        Returns
        -------
        ndarray
            The estimate at ``x`` and the slopes, a column.  nan if the sum
            of the kernel weights is 0.

        Notes
        -----
        The local design is singular if fewer observations than coefficients
        have a nonzero weight, or if the smallest singular value of ``D M D``,
        with ``D`` the inverse square root of the absolute diagonal of ``M``,
        is at most ``p * eps / (1 - p * eps)`` times the largest, with ``p``
        coefficients.  With nonnegative weights, the condition number of
        ``D M D`` is at most ``p`` times that of ``M`` (van der Sluis), so that
        its singular values are only computed if ``M`` is badly conditioned.

        The coefficients are ``pinv(M) @ V``, the minimum norm least squares
        solution.  For a singular design, it depends on the units of the
        variables.  After statsmodels 0.18 is released, it will be the solution
        of `_local_linear_ridge`, and a FutureWarning is issued if it differs.
        If ``M`` is badly conditioned but the design is not singular, the
        coefficients are ``D solve(D M D, D V)``, as the pseudo-inverse of
        ``M`` discards the directions of its smallest singular values.
        """
        if M[0, 0] == 0:
            # the estimate is not defined, as the local constant 0 / 0
            return np.full(V.shape, np.nan)
        # np.linalg.pinv(M) @ V with the singular values of M
        u, s, vt = np.linalg.svd(M, full_matrices=False)
        large = s > 1e-15 * s[0]
        s_inv = np.zeros_like(s)
        s_inv[large] = 1 / s[large]
        coef = np.dot(np.matmul(vt.T, s_inv[:, None] * u.T), V)
        p = M.shape[0]
        pu = p * np.finfo(np.float64).eps
        bound = pu / (1 - pu)
        if np.count_nonzero(ker) >= p:
            if ker.min() >= 0 and s[-1] > p * bound * s[0]:
                return coef
            diag = np.abs(np.diag(M))
            if np.all(diag > 0):
                scale = np.sqrt(diag)[:, None]
                scaled = M / (scale * scale.T)
                singular_values = np.linalg.svd(scaled, compute_uv=False)
                if singular_values[-1] > bound * singular_values[0]:
                    return np.linalg.solve(scaled, V / scale) / scale
        future = self._local_linear_ridge(M, V, nobs)
        if not np.allclose(future, coef, rtol=1e-8, atol=1e-8 * np.abs(coef).max()):
            warnings.warn(
                self._singular_ll_msg,
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        return coef

    @staticmethod
    def _local_linear_ridge(M, V, nobs):
        """
        The ridge solution of a singular local linear design

        Parameters
        ----------
        M : ndarray
            The weighted cross products ``Z' K Z`` of the local design, whose
            rows are ``(1, x_i - x)``, with the kernel weights in ``K``.
        V : ndarray
            The weighted cross products ``Z' K y``, a column.
        nobs : int
            The number of observations.

        Returns
        -------
        ndarray
            The estimate at ``x`` and the slopes, a column.

        Notes
        -----
        The solution of ``(M + r I) b = V + r m e_1`` with
        ``r = max(abs(diag(M))) / nobs`` and the local constant estimate
        ``m = V[0] / M[0, 0]``.
        It minimizes the weighted sum of squared residuals plus
        ``r * ((b_0 - m) ** 2 + sum(b_j ** 2))``, so that it shrinks the
        estimate towards the local constant estimate and the slopes towards 0.
        For a singular design with a single variable, it is the local constant
        estimate with slope 0.  With nonnegative kernel weights, ``M`` is
        positive semidefinite and ``M + r I`` positive definite.  Its
        pseudo-inverse is used, as negative weights, of an ordered variable
        with a bandwidth above 1, can make it singular.
        """
        ridge = np.abs(np.diag(M)).max() / nobs
        rhs = V.copy()
        rhs[0] += ridge * V[0] / M[0, 0]
        return np.dot(np.linalg.pinv(M + ridge * np.eye(M.shape[0])), rhs)

    @staticmethod
    def _ignore_search_warnings():
        """
        Ignore the FutureWarnings of singular local linear designs

        Called inside ``warnings.catch_warnings`` around the bandwidth
        selection, whose searches try bandwidths at which local linear
        estimates change after statsmodels 0.18 is released without changing
        the selected bandwidth.  The efficient estimation selects the
        bandwidths of sub-samples, whose models warn for their selected
        bandwidths.
        """
        warnings.filterwarnings(
            "ignore",
            message="The local linear estimate at a point|The bandwidth selected",
            category=FutureWarning,
        )

    def _warn_selected_bw(self):
        """
        Warn if the selected bandwidth can change after statsmodels 0.18

        Notes
        -----
        The criterion of "cv_ls" or "aic" at the selected bandwidth is
        evaluated once more, and a FutureWarning is issued if a local linear
        estimate of it changes after statsmodels 0.18 is released.  The
        efficient estimation is not checked, as this evaluation uses all
        observations.
        """
        if (
            self.reg_type != "ll"
            or self._bw_method not in ("cv_ls", "aic")
            or self.efficient
        ):
            return
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            if self._bw_method == "cv_ls":
                self.cv_loo(self.bw, self.est["ll"])
            else:
                self.aic_hurvich(self.bw)
        if any(str(w.message) == self._singular_ll_msg for w in record):
            warnings.warn(
                self._singular_bw_msg.format(self._bw_method),
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

    def aic_hurvich(self, bw, func=None):
        r"""
        Computes the AIC Hurvich criteria for the estimation of the bandwidth

        Parameters
        ----------
        bw : array_like
            Vector of bandwidth value(s) at which to evaluate the criterion.
        func : callable, optional
            Not used.

            .. deprecated:: 0.16.0

               `func` is not used and will be removed after statsmodels 0.18
               is released.

        Returns
        -------
        aic : float
            The value of the AIC Hurvich criterion.

            .. versionchanged:: 0.16.0

               The value is a float.  It was an array with one element.

        Notes
        -----
        The criterion is

        .. math:: \log(\hat{\sigma}^{2}) + \frac{1 + tr(H) / n}
            {1 - (tr(H) + 2) / n},

        where :math:`H` is the hat matrix of the estimator, which maps `endog`
        to the fitted values, and :math:`\hat{\sigma}^{2}` the mean of the
        squared residuals.  The estimator, local constant or local linear,
        and the kernels are those of the model.

        .. versionchanged:: 0.16.0

           The hat matrix and the fitted values are those of the estimator
           and the kernels of the model.  The hat matrix was the one of the
           local constant estimator, also for the local linear estimator, and
           the fitted values used the default kernels.

        References
        ----------
        See ch.2 in [1] and p.35 in [2].
        """
        if func is not None:
            warnings.warn(
                "func is not used and will be removed after statsmodels 0.18 "
                "is released.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        # the estimators of KernelReg, KernelCensoredReg does not take the
        # censoring into account in the criterion
        est = {
            "lc": KernelReg._est_loc_constant,
            "ll": KernelReg._est_loc_linear,
        }[self.reg_type]
        fitted = np.empty(self.nobs)
        trace = 0.0
        unit = np.zeros((self.nobs, 1))
        for i in range(self.nobs):
            point = self.exog[i, :]
            fitted[i] = est(self, bw, self.endog, self.exog, point)[0].item()
            if self.reg_type == "lc":
                # the weight of observation i in the Nadaraya-Watson mean
                ker = gpke(
                    bw,
                    data=self.exog,
                    data_predict=point,
                    var_type=self.var_type,
                    ckertype=self.ckertype,
                    ukertype=self.ukertype,
                    okertype=self.okertype,
                    tosum=False,
                )
                trace += ker[i] / ker.sum()
            else:
                # the estimator is linear in endog, the fit of the unit
                # vector is the diagonal element of the hat matrix
                unit[i] = 1.0
                trace += est(self, bw, unit, self.exog, point)[0].item()
                unit[i] = 0.0
        sigma = np.mean((self.endog - fitted) ** 2)
        frac = (1 + trace / self.nobs) / (1 - (trace + 2) / self.nobs)
        return float(np.log(sigma) + frac)

    def cv_loo(self, bw, func):
        r"""
        The cross-validation function with leave-one-out estimator

        Parameters
        ----------
        bw : array_like
            Vector of bandwidth values.
        func : callable
            Returns the estimator of g(x).  Can be either ``_est_loc_constant``
            (local constant) or ``_est_loc_linear`` (local_linear).

        Returns
        -------
        L : float
            The value of the CV function.

            .. versionchanged:: 0.16.0

               The value is a float.  It was an array with one element.

        Notes
        -----
        Calculates the cross-validation least-squares function. This function
        is minimized by compute_bw to calculate the optimal value of `bw`.

        For details see p.35 in [2]

        .. math:: CV(h)=n^{-1}\sum_{i=1}^{n}(Y_{i}-g_{-i}(X_{i}))^{2}

        where :math:`g_{-i}(X_{i})` is the leave-one-out estimator of g(X)
        and :math:`h` is the vector of bandwidths

        The leave-one-out estimate at an observation is not defined if the
        product kernel of every other observation is zero there, which
        happens with the tricube kernel when there is no other observation
        within the bandwidth.  The criterion is then the largest float, which
        keeps the bandwidth search away from these bandwidths.  If it is the
        largest float at the start of the search of ``bw="cv_ls"``, the
        bandwidths of the continuous variables of the start are doubled until
        every leave-one-out estimate is defined.

        .. versionchanged:: 0.16.0

           The criterion is the largest float if a leave-one-out estimate is
           not defined.  It was nan for the local constant estimator, and the
           local linear estimate was 0.
        """
        if self._empty_loo_neighbourhood(bw):
            return self._cv_penalty
        LOO_X = LeaveOneOut(self.exog)
        LOO_Y = LeaveOneOut(self.endog[:, None]).__iter__()
        L = 0
        for ii, X_not_i in enumerate(LOO_X):
            Y = next(LOO_Y)
            G = func(bw, endog=Y, exog=-X_not_i, data_predict=-self.exog[ii, :])[0]
            L += ((self.endog[ii] - G) ** 2).item()

        # Note: There might be a way to vectorize this. See p.72 in [1]
        return L / self.nobs

    def _cv_ls_start(self, criterion, h0):
        """
        Widen the start of the search until the leave-one-out estimates exist

        Parameters
        ----------
        criterion : callable
            The leave-one-out criterion, called as ``criterion(bw, func)``.
        h0 : ndarray
            The start of the bandwidth search.

        Returns
        -------
        ndarray
            `h0` with the bandwidths of the continuous variables doubled until
            the criterion is not the penalty for an undefined leave-one-out
            estimate, at most 10 times.

        Notes
        -----
        The search does not leave a start at which the criterion is the
        penalty, because the criterion is the same at the nearby bandwidths.
        The normal reference start is too small for the tricube kernel, whose
        support is the bandwidth.
        """
        ix_cont, _, _ = _get_type_pos(self.var_type)
        func = self.est[self.reg_type]
        # the search starts inside the bounds
        h0 = np.clip(h0, *self._get_bw_bounds())
        for _ in range(10):
            if criterion(h0, func) < self._cv_penalty:
                break
            h0 = np.where(ix_cont, 2 * h0, h0)
        return h0

    def _empty_loo_neighbourhood(self, bw, weights=None):
        """
        Whether a leave-one-out estimate has no observation with a weight

        Parameters
        ----------
        bw : array_like
            Vector of bandwidth values.
        weights : ndarray, optional
            The weights of the observations in the estimator, a column.  The
            default gives every observation the same weight.

        Returns
        -------
        bool
            True if, at some observation, the product kernel times the weight
            is zero for every other observation.
        """
        kernel = pairwise_product_kernel(
            bw,
            data=self.exog,
            var_type=self.var_type,
            ckertype=self.ckertype,
            ukertype=self.ukertype,
            okertype=self.okertype,
        )
        np.fill_diagonal(kernel, 0)
        if weights is not None:
            # the kernel is symmetric, column j is the observation j
            kernel = kernel * weights.T
        return bool(np.any(kernel.sum(axis=1) == 0))

    def _cv_loo_lc(self, bw, func=None):
        """
        The leave-one-out criterion of the local constant estimator

        Parameters
        ----------
        bw : array_like
            Vector of bandwidth values.
        func : callable, optional
            Not used.  The bandwidth search passes the estimator to every
            criterion.

        Returns
        -------
        L : float
            The value of the criterion of `cv_loo` for the local constant
            estimator.

        Notes
        -----
        The leave-one-out estimates are the products of the matrix of the
        kernel weights of every pair of observations, with a zero diagonal,
        and `endog`, divided by the row sums of the matrix.
        """
        endog = self.endog
        exog = self.exog
        K = pairwise_product_kernel(
            bw,
            data=exog,
            var_type=self.var_type,
            ckertype=self.ckertype,
            ukertype=self.ukertype,
            okertype=self.okertype,
        )
        Kzerodiag = K - np.diag(np.diag(K))
        k = np.sum(Kzerodiag, axis=1)
        if np.any(k == 0):
            # a leave-one-out estimate is not defined, see cv_loo
            return self._cv_penalty
        Y = endog
        G = np.dot(Kzerodiag, Y) / k
        L = np.mean((G - Y) ** 2)
        return L

    @_returns_python_scalars
    def r_squared(self):
        r"""
        Returns the R-Squared for the nonparametric regression

        Returns
        -------
        r2 : float
            The R-Squared statistic computed from the fitted mean.

        Notes
        -----
        For more details see p.45 in [2]
        The R-Squared is calculated by:

        .. math:: R^{2}=\frac{\left[\sum_{i=1}^{n}
            (Y_{i}-\bar{y})(\hat{Y_{i}}-\bar{y}\right]^{2}}{\sum_{i=1}^{n}
            (Y_{i}-\bar{y})^{2}\sum_{i=1}^{n}(\hat{Y_{i}}-\bar{y})^{2}},

        where :math:`\hat{Y_{i}}` is the mean calculated in `fit` at the exog
        points and :math:`\bar{y}` is the mean of `endog`.

        .. versionchanged:: 0.16.0

           :math:`\bar{y}` is the mean of `endog`.  It was the mean of the
           fitted values before.
        """
        Y = self.endog
        Yhat = self.fit()[0]
        Y_bar = np.mean(Y)
        R2_numer = (((Y - Y_bar) * (Yhat - Y_bar)).sum()) ** 2
        R2_denom = ((Y - Y_bar) ** 2).sum(axis=0) * ((Yhat - Y_bar) ** 2).sum(axis=0)
        return R2_numer / R2_denom

    def fit(self, data_predict=None):
        """
        Returns the mean and marginal effects at the `data_predict` points

        Parameters
        ----------
        data_predict : array_like, optional
            Points at which to return the mean and marginal effects, one row
            per point and one column per variable.  A single point can be
            1-D, and so can the points of a single variable.  If not given,
            ``data_predict == exog``.

            .. versionchanged:: 0.16.0

                A 2-D array with one row per variable and a different
                number of columns is deprecated and gives a FutureWarning.
                It is read with one column per point, until statsmodels 0.18
                is released.

        Returns
        -------
        mean : ndarray
            The regression result for the mean (i.e., the actual curve), one
            value per point.
        mfx : ndarray
            The marginal effects, i.e., the partial derivatives of the mean,
            with shape ``(n_points, k_vars)``.
            With ``reg_type="lc"``, the marginal effects of the discrete
            variables are nan, as they are with ``reg_type="ll"``, and all
            marginal effects are nan if `ckertype` is not "gaussian" or
            "tricube".

        Notes
        -----
        With ``reg_type="ll"``, the mean and the marginal effects are nan at a
        point at which no observation has a nonzero kernel weight, as with
        ``reg_type="lc"``.  At a point at which the observations with a
        nonzero kernel weight do not determine the local linear fit, because
        there are fewer of them than coefficients or they lie on a hyperplane,
        the estimate is the minimum norm least squares solution, which depends
        on the units of the variables.  It changes after statsmodels 0.18 is
        released, to a ridge solution that shrinks the mean towards the local
        constant estimate and the marginal effects towards 0, and a
        FutureWarning is issued where it changes.

        .. versionchanged:: 0.16.0

           With ``reg_type="ll"``, the mean and the marginal effects at a
           point without an observation with a nonzero kernel weight are nan
           instead of 0.  The estimates at a point whose local design is badly
           conditioned, for example because a variable is measured in units
           of 1e-9, solve the rescaled equations.  The minimum norm least
           squares solution discarded directions of the design.

        .. versionchanged:: 0.16.0

           With ``reg_type="lc"``, the marginal effects are the partial
           derivatives of the mean with respect to each continuous variable.
           Before, they used the derivative of the Gaussian kernel for every
           `ckertype`, were ``2 / nobs`` times the derivative with a single
           variable, and all columns had the same value with several
           variables.

        .. versionchanged:: 0.16.0

           With ``reg_type="ll"``, the estimator is linear in the continuous
           variables only, and the discrete variables only enter the kernel
           weights, so that the marginal effects of the discrete variables
           are nan as with ``reg_type="lc"``.  Before, the estimator was also
           linear in the codes of the discrete variables, so that the fit
           changed when the levels of an unordered variable were relabeled.
        """
        func = self.est[self.reg_type]
        if data_predict is None:
            data_predict = self.exog
        else:
            data_predict = _adjust_points(data_predict, self.k_vars, "data_predict")

        N_data_predict = np.shape(data_predict)[0]
        mean = np.empty((N_data_predict,))
        mfx = np.empty((N_data_predict, self.k_vars))
        for i in range(N_data_predict):
            mean_mfx = func(
                self.bw, self.endog, self.exog, data_predict=data_predict[i, :]
            )
            mean[i] = np.squeeze(mean_mfx[0])
            mfx_c = np.squeeze(mean_mfx[1])
            mfx[i, :] = mfx_c

        return mean, mfx

    def sig_test(self, var_pos, nboot=50, nested_res=25, pivot=False):
        """
        Significance test for the variables in the regression

        Parameters
        ----------
        var_pos : array_like of int
            The positions of the variables in exog to be tested.  Several
            continuous variables are tested jointly.  Continuous and discrete
            variables cannot be tested together, and a discrete variable is
            tested on its own.

            .. deprecated:: 0.16.0

                Several discrete variables warn and will raise a ValueError
                after statsmodels 0.18 is released.  Test one discrete
                variable at a time.

        nboot : int, optional
            Number of bootstrap samples used to determine the distribution
            of the test statistic in a finite sample. Default is 50.
        nested_res : int, optional
            Number of nested resamples used to calculate lambda when
            `pivot` is True. Default is 25.
        pivot : bool, optional
            Pivot the test statistic by dividing by its standard error.
            Significantly increases computational time, but pivot
            statistics have more desirable properties. Default is False.
            Only used for continuous variables.

        Returns
        -------
        sig : str
            The level of significance:

                - ``"*"`` : at 90% confidence level
                - ``"**"`` : at 95% confidence level
                - ``"***"`` : at 99% confidence level
                - ``"Not Significant"`` : if not significant

        Notes
        -----
        The tests are ``TestRegCoefC`` for continuous variables and
        ``TestRegCoefD`` for a discrete variable.  The bootstrap samples are
        drawn with the `rng` of the model.

        The bootstrap samples under the null hypothesis are not built as in
        ``npsigtest`` of the R package ``np``, so that the significance levels
        of the two are not comparable.  In small samples with small bandwidths,
        the test, in particular that of a discrete variable, rejects a true
        null hypothesis more often than its level.

        With a `KernelCensoredReg` model and censored observations, the test
        rejects a true null hypothesis more often than its level in small
        samples, see ``TestRegCoefC`` and ``TestRegCoefD``.
        """
        var_pos = np.asarray(var_pos)
        rng = self.rng
        if rng is None:
            # the bootstrap of the test uses the generator: warn here, so
            # that the warning points at the caller of sig_test
            rng = initialize_generator(None)
        ix_cont, ix_ord, ix_unord = _get_type_pos(self.var_type)
        if not np.any(ix_cont[var_pos]) and var_pos.size > 1:
            # TestRegCoefD sets all tested variables to the same level, which
            # is not a joint test of several discrete variables
            warnings.warn(
                "Testing several discrete variables together is deprecated "
                "and will raise a ValueError after statsmodels 0.18 is "
                "released.  Test one discrete variable at a time.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        if np.any(ix_cont[var_pos]):
            if np.any(ix_ord[var_pos]) or np.any(ix_unord[var_pos]):
                raise ValueError("Discrete variable in hypothesis. Must be continuous")

            Sig = TestRegCoefC(self, var_pos, nboot, nested_res, pivot, rng=rng)
        else:
            Sig = TestRegCoefD(self, var_pos, nboot, rng=rng)

        return Sig.sig

    def __repr__(self):
        """Provide something sane to print"""
        rpr = "KernelReg instance\n"
        rpr += "Number of variables: k_vars = " + str(self.k_vars) + "\n"
        rpr += "Number of samples:   N = " + str(self.nobs) + "\n"
        rpr += "Variable types:      " + self.var_type + "\n"
        rpr += "BW selection method: " + self._bw_method + "\n"
        rpr += "Estimator type: " + self.reg_type + "\n"
        return rpr

    def _get_class_vars_type(self):
        """Helper method to be able to pass needed vars to _compute_subset"""
        class_type = "KernelReg"
        class_vars = (
            self.var_type,
            self.k_vars,
            self.reg_type,
            self.ckertype,
            self.okertype,
            self.ukertype,
        )
        return class_type, class_vars

    def _compute_dispersion(self, data):
        """
        Computes the measure of dispersion

        The minimum of the standard deviation and interquartile range / 1.349

        Parameters
        ----------
        data : ndarray
            The data array, with the dependent variable in the first column
            and the independent variables in the remaining columns.

        Returns
        -------
        ndarray
            The minimum of the standard deviation and IQR / 1.349 for each
            independent variable.

        References
        ----------
        See the user guide for the np package.
        In the notes on bwscaling option in npreg, npudens, npcdens there is
        a discussion on the measure of dispersion
        """
        data = data[:, 1:]
        return _compute_min_std_IQR(data)

    def _normal_reference(self):
        """
        The normal reference rule of thumb bandwidths

        Returns
        -------
        ndarray
            The bandwidths ``1.06 * min(s, IQR / 1.349) * n ** (-1 / (4 + q))``
            of the continuous variables, where ``s`` and ``IQR`` are the
            standard deviation and the interquartile range of the variable,
            ``n`` is the number of observations and ``q`` is the number of
            continuous variables, and 0, no smoothing, for the discrete
            variables.
        """
        ix_cont, _, _ = _get_type_pos(self.var_type)
        bw = np.zeros(self.k_vars)
        n_cont = np.count_nonzero(ix_cont)
        if n_cont > 0:
            dispersion = _compute_min_std_IQR(self.exog[:, ix_cont])
            bw[ix_cont] = 1.06 * dispersion * self.nobs ** (-1.0 / (4 + n_cont))
        return bw

    # the message of the FutureWarning of the start of the bandwidth search
    _search_start_msg = (
        "The bandwidth search of bw={!r} starts at "
        "1.06 * std * nobs ** (-1 / (4 + k_vars)).  After statsmodels 0.18 is "
        "released, it will start at the normal reference bandwidths of the "
        "continuous variables, 1.06 * min(std, IQR / 1.349) * "
        "nobs ** (-1 / (4 + q)), where std and IQR are the standard deviation "
        "and the interquartile range of the variable and q is the number of "
        "continuous variables, so that the selected bandwidths can change.  "
        "Pass bw explicitly to silence this warning, for example the bw "
        "attribute of this model to keep the current bandwidths."
    )

    def _warn_search_start(self):
        """
        Warn if the start of the bandwidth search changes after 0.18

        Notes
        -----
        The search starts at ``1.06 * s * n ** (-1 / (4 + k_vars))``, with the
        standard deviation ``s`` of each variable.  After statsmodels 0.18 is
        released, the start of the continuous variables will be
        `_normal_reference`, and the start of the discrete variables will not
        change.  Whether the selected bandwidths change is not checked, as it
        takes a second search.
        """
        ix_cont, _, _ = _get_type_pos(self.var_type)
        start = 1.06 * np.std(self.exog, axis=0)
        start *= self.nobs ** (-1.0 / (4 + self.k_vars))
        future = self._normal_reference()
        if not np.allclose(start[ix_cont], future[ix_cont], rtol=1e-10, atol=0):
            warnings.warn(
                self._search_start_msg.format(self._bw_method),
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

    def _compute_efficient(self, bw):
        # The models of the sub-samples start their searches at their own
        # normal reference bandwidths, the model warns once for the full sample
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="The bandwidth search of bw=", category=FutureWarning
            )
            bw = super()._compute_efficient(bw)
        if self._bw_method in ("cv_ls", "aic"):
            self._warn_search_start()
        return bw


class KernelCensoredReg(KernelReg):
    """
    Nonparametric censored regression

    Calculates the conditional mean ``E[y|X]`` where ``y = g(X) + e``,
    where y is censored.  The censored variable Y is defined as
    ``Y = min {Y', L}`` where ``L`` is the value at which ``Y`` is censored
    and ``Y'`` is the true value of the variable.

    Parameters
    ----------
    endog : array_like
        The dependent variable, 1-D or a single column.
    exog : array_like
        The independent variables, 2-D with one column per variable.

        .. deprecated:: 0.16.0

            A 2-D `exog` with one row per variable, such as a sequence of
            the variables, and a 2-D `endog` with one row are read with one
            column per observation, and a FutureWarning is issued.  After
            statsmodels 0.18 is released, a 2-D array is always read with
            one row per observation.  Use ``np.column_stack`` to combine the
            variables.
    var_type : str
        The type of the variables, one character per variable:

            - c: Continuous
            - u: Unordered (Discrete)
            - o: Ordered (Discrete)

    reg_type : {"ll"}
        Type of regression estimator.  Only the local linear estimator "ll"
        is implemented.

        .. deprecated:: 0.16.0

            ``reg_type="lc"`` is accepted, but `fit`, `r_squared` and the
            "cv_ls" bandwidth raise a TypeError with it.  It will raise a
            ValueError after statsmodels 0.18 is released.

    bw : str or array_like, optional
        Either a user-specified bandwidth or
        the method for bandwidth selection.

            - cv_ls: cross-validation least squares
            - aic: AIC Hurvich Estimator, which does not take the censoring
              into account
            - normal_reference: normal reference rule of thumb

        .. deprecated:: 0.16.0

            'aic' in another case, such as 'AIC', and a negative bandwidth of
            a continuous variable, which is replaced by its absolute value,
            give a FutureWarning. They will raise a ValueError in statsmodels
            0.18.

    ckertype : str, optional
        The kernel used for the continuous variables, "gaussian" (default)
        or "tricube".
    ukertype : str, optional
        The kernel used for the unordered discrete variables,
        "aitchison_aitken_reg" (default) or "aitchisonaitken".  See
        `KernelReg`.
    okertype : str, optional
        The kernel used for the ordered discrete variables, "wangryzin_reg"
        (default) or "wangryzin".  See `KernelReg`.

        .. deprecated:: 0.16.0

            A kernel that is not one of the kernels above for its variable
            type, for example ``ckertype="wangryzin"``, warns and will raise a
            ValueError after statsmodels 0.18 is released.

    censor_val : float, optional
        Value at which the dependent variable is censored. Default is 0.
        If None, no observation is censored.
    defaults : EstimatorSettings, optional
        The settings of the efficient bandwidth estimation, which does not
        take the censoring into account.  The default does not use the
        efficient estimation.
    rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
        If `rng` is None, the legacy global (singleton) ``RandomState``
        provided by ``numpy.random`` is used; this behavior is
        deprecated and will change to creating a new ``Generator``
        using fresh entropy from the operating system in a future
        release. If `rng` is an int or array of ints, a new
        ``Generator`` is created, seeded with `rng`. If `rng` is
        already a ``Generator`` or ``RandomState`` instance, that
        instance is used.

        .. deprecated:: 0.15.0

            In release 0.18.0 or after January 2028, whichever comes sooner,
            using None will initialize a new numpy.random.default_rng using
            system entropy.
    seed : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
        .. deprecated:: 0.15

           seed has been deprecated. In-line with SPEC-007, use
           rng for passing a random number generator or seed.

    Attributes
    ----------
    bw : ndarray
        The bandwidth parameters.
    endog : ndarray
        The dependent variable, 1-D with one value per observation.

        .. versionchanged:: 0.16.0

           `endog` is 1-D.  It was a 2-D array with a single column.
    exog : ndarray
        The independent variables, 2-D with one column per variable.

    Notes
    -----
    The observations are weighted with the jumps of the Kaplan-Meier estimate
    of the distribution of `endog`, see pp. 341-344 in [1].  With a single
    censoring value at the largest observed value, these weights are the same
    for every uncensored observation and zero for the censored observations.

    The significance test `sig_test` uses this estimator with the censoring
    weights for the test statistic and for the bootstrap, see `TestRegCoefC`
    and `TestRegCoefD`.  With censored observations, the test rejects a true
    null hypothesis more often than its level in small samples, see the
    Notes of these classes for the size in simulations.

    .. versionchanged:: 0.16.0

       Integer and boolean data are converted to double. Differences of
       small integer data, such as int8, overflowed
       and gave wrong bandwidths and fitted values.

       Complex data with a nonzero imaginary part are deprecated and give a
       ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18 is
       released.

    .. deprecated:: 0.16.0

       A Series or DataFrame `exog` is paired with `endog` by position,
       with a ``LabelMatchingWarning`` where matching it by label would
       change the result. After statsmodels 0.18 is released, its index is
       matched to the index of `endog`, as it is now with the option
       ``future.match_labels`` (see :ref:`labelled_inputs`).
    """

    @deprecate_kwarg("seed", "rng")
    def __init__(
        self,
        endog,
        exog,
        var_type,
        reg_type,
        bw="cv_ls",
        ckertype="gaussian",
        ukertype="aitchison_aitken_reg",
        okertype="wangryzin_reg",
        censor_val=0,
        defaults=None,
        *,
        rng=None,
    ):
        self.var_type = _check_var_type(var_type)
        self.data_type = var_type
        self.reg_type = string_like(
            reg_type, "reg_type", options=("ll", "lc"), lower=False
        )
        if self.reg_type == "lc":
            warnings.warn(
                'reg_type="lc" is deprecated and will raise a ValueError after '
                "statsmodels 0.18 is released.  Only the local linear "
                'estimator, reg_type="ll", is implemented.',
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        self.ckertype = ckertype
        self.okertype = okertype
        self.ukertype = ukertype
        _check_kernels(ckertype=ckertype, okertype=okertype, ukertype=ukertype)

        self.k_vars = len(self.var_type)
        (exog,) = _match_to_first(
            endog, exog, names=["endog", "exog"], func=type(self).__name__
        ).arrays
        self.endog = _adjust_data(endog, 1, "endog")[:, 0]
        self.exog = _adjust_data(exog, self.k_vars, "exog")
        self.data = np.column_stack((self.endog, self.exog))
        self.nobs = np.shape(self.exog)[0]
        # the random number generator of sig_test
        self.seed = rng
        self.rng = rng
        self.est = dict(lc=self._est_loc_constant, ll=self._est_loc_linear)
        defaults = EstimatorSettings() if defaults is None else defaults
        self._set_defaults(defaults)
        self._generator = initialize_generator(rng, warn=self._uses_generator(bw))
        self.censor_val = censor_val
        if self.censor_val is not None:
            self.censored(censor_val)
        else:
            self.W_in = np.ones((self.nobs, 1))

        bw = _check_aic_spelling(bw)
        with warnings.catch_warnings():
            self._ignore_search_warnings()
            if not self.efficient:
                self.bw = self._compute_reg_bw(bw)
            else:
                self.bw = self._compute_efficient(bw)
        self._warn_selected_bw()

    def censored(self, censor_val):
        """
        Computes the weights for the censoring

        Parameters
        ----------
        censor_val : float
            Value at which the dependent variable is censored.

        Notes
        -----
        The weights ``W_in`` are the jumps of the Kaplan-Meier estimate of
        the distribution of `endog`, see pp. 341-344 in [1], computed with the
        observations sorted by `endog`.  `endog`, `exog` and ``W_in`` are in
        the order of the observations.  Called by ``__init__``.

        .. versionchanged:: 0.16.0

           `endog`, `exog` and ``W_in`` are in the order of the observations.
           They were sorted by `endog`, and `fit` returned the mean and the
           marginal effects at `exog` in this order.
        """
        self.d = (self.endog != censor_val) * 1.0
        ix = np.argsort(self.endog)
        self.sortix = ix
        self.sortix_rev = np.zeros(ix.shape, int)
        self.sortix_rev[ix] = np.arange(len(ix))
        d = self.d[ix]
        W_in = np.empty((self.nobs, 1))
        for i in range(1, self.nobs + 1):
            P = 1
            for j in range(1, i):
                P *= ((self.nobs - j) / (float(self.nobs) - j + 1)) ** d[j - 1]
            W_in[i - 1, 0] = P * d[i - 1] / (float(self.nobs) - i + 1)
        # the weights of the sorted observations in the order of the
        # observations
        self.W_in = W_in[self.sortix_rev]

    def __repr__(self):
        """Provide something sane to print"""
        rpr = "KernelCensoredReg instance\n"
        rpr += "Number of variables: k_vars = " + str(self.k_vars) + "\n"
        rpr += "Number of samples:   nobs = " + str(self.nobs) + "\n"
        rpr += "Variable types:      " + self.var_type + "\n"
        rpr += "BW selection method: " + self._bw_method + "\n"
        rpr += "Estimator type: " + self.reg_type + "\n"
        return rpr

    def _est_loc_linear(self, bw, endog, exog, data_predict, W):
        """
        Local linear estimator of g(x) in the regression ``y = g(x) + e``

        Parameters
        ----------
        bw : array_like
            Vector of bandwidth value(s)
        endog : 1D array_like
            The dependent variable
        exog : 1D or 2D array_like
            The independent variable(s)
        data_predict : 1D array_like of length K, where K is
            the number of variables. The point at which
            the conditional mean is estimated
        W : array_like
            The weights used to account for the censoring, as computed by
            `censored`.

        Returns
        -------
        mean : ndarray
            The value of the conditional mean at data_predict
        mfx : ndarray
            The marginal effects, nan for the discrete variables.

        Notes
        -----
        See p. 81 in [1] and p.38 in [2] for the formulas
        Unlike other methods, this one requires that data_predict be 1D
        """
        endog = np.reshape(endog, (-1, 1))
        nobs, k_vars = exog.shape
        ker = gpke(
            bw,
            data=exog,
            data_predict=data_predict,
            var_type=self.var_type,
            ckertype=self.ckertype,
            ukertype=self.ukertype,
            okertype=self.okertype,
            tosum=False,
        )
        # Create the matrix on p.492 in [7], after the multiplication w/ K_h,ij
        # See also p. 38 in [2]
        ix_cont, _, _ = _get_type_pos(self.var_type)
        k_cont = ix_cont.sum()
        dx = exog[:, ix_cont] - data_predict[ix_cont]

        # Convert ker to a 2-D array to make matrix operations below work
        ker = W * ker[:, np.newaxis]

        M22 = np.dot(dx.T, dx * ker)
        M12 = (dx * ker).sum(axis=0)
        M = np.empty((k_cont + 1, k_cont + 1))
        M[0, 0] = ker.sum()
        M[0, 1:] = M12
        M[1:, 0] = M12
        M[1:, 1:] = M22

        ker_endog = ker * endog
        V = np.empty((k_cont + 1, 1))
        V[0, 0] = ker_endog.sum()
        V[1:, 0] = (dx * ker_endog).sum(axis=0)

        mean_mfx = self._local_linear_coef(M, V, ker, nobs)
        mean = mean_mfx[0]
        mfx = np.full((k_vars, 1), np.nan)
        mfx[ix_cont] = mean_mfx[1:, :]
        return mean, mfx

    def cv_loo(self, bw, func):
        r"""
        The cross-validation function with leave-one-out
        estimator

        Parameters
        ----------
        bw : array_like
            Vector of bandwidth values
        func : callable
            Returns the estimator of g(x).
            Can be either ``_est_loc_constant`` (local constant) or
            ``_est_loc_linear`` (local_linear).

        Returns
        -------
        L : float
            The value of the CV function

            .. versionchanged:: 0.16.0

               The value is a float.  It was an array with one element.

        Notes
        -----
        Calculates the cross-validation least-squares
        function. This function is minimized by compute_bw
        to calculate the optimal value of bw

        For details see p.35 in [2]

        .. math:: CV(h)=n^{-1}\sum_{i=1}^{n}(Y_{i}-g_{-i}(X_{i}))^{2}

        where :math:`g_{-i}(X_{i})` is the leave-one-out estimator of g(X)
        and :math:`h` is the vector of bandwidths

        The criterion is the largest float if a leave-one-out estimate is not
        defined, see `KernelReg.cv_loo`.  An observation with a zero weight,
        a censored observation at the largest value, does not count.

        .. versionchanged:: 0.16.0

           The criterion is the largest float if a leave-one-out estimate is
           not defined.  The estimate was 0.
        """
        if self._empty_loo_neighbourhood(bw, self.W_in):
            return self._cv_penalty
        LOO_X = LeaveOneOut(self.exog)
        LOO_Y = LeaveOneOut(self.endog[:, None]).__iter__()
        LOO_W = LeaveOneOut(self.W_in).__iter__()
        L = 0
        for ii, X_not_i in enumerate(LOO_X):
            Y = next(LOO_Y)
            w = next(LOO_W)
            G = func(bw, endog=Y, exog=-X_not_i, data_predict=-self.exog[ii, :], W=w)[0]
            L += ((self.endog[ii] - G) ** 2).item()

        # Note: There might be a way to vectorize this. See p.72 in [1]
        return L / self.nobs

    def fit(self, data_predict=None):
        """
        Returns the mean and marginal effects at the `data_predict` points

        Parameters
        ----------
        data_predict : array_like, optional
            Points at which to return the mean and marginal effects, one row
            per point and one column per variable.  A single point can be
            1-D, and so can the points of a single variable.  If not given,
            ``data_predict == exog``.

            .. versionchanged:: 0.16.0

                A 2-D array with one row per variable and a different
                number of columns is deprecated and gives a FutureWarning.
                It is read with one column per point, until statsmodels 0.18
                is released.

        Returns
        -------
        mean : ndarray
            The regression result for the mean (i.e., the actual curve).
        mfx : ndarray
            The marginal effects, i.e., the partial derivatives of the mean.

        Notes
        -----
        .. versionchanged:: 0.16.0

           Without `data_predict`, the mean and the marginal effects are in the
           order of the observations.  They were in the order of the sorted
           `endog`.
        """
        func = self.est[self.reg_type]
        if data_predict is None:
            data_predict = self.exog
        else:
            data_predict = _adjust_points(data_predict, self.k_vars, "data_predict")

        N_data_predict = np.shape(data_predict)[0]
        mean = np.empty((N_data_predict,))
        mfx = np.empty((N_data_predict, self.k_vars))
        for i in range(N_data_predict):
            mean_mfx = func(
                self.bw,
                self.endog,
                self.exog,
                data_predict=data_predict[i, :],
                W=self.W_in,
            )
            mean[i] = np.squeeze(mean_mfx[0])
            mfx_c = np.squeeze(mean_mfx[1])
            mfx[i, :] = mfx_c

        return mean, mfx


class TestRegCoefC:
    """
    Significance test for continuous variables in a nonparametric regression

    The null hypothesis is ``dE(Y|X)/dX_not_i = 0``, the alternative hypothesis
    is ``dE(Y|X)/dX_not_i != 0``.

    .. versionchanged:: 0.16.0

       ``TestRegCoefC``, ``TestRegCoefD`` and ``KernelReg.sig_test`` use the
       kernels of the model.  They used the default kernels before.

    Parameters
    ----------
    model : KernelReg instance
        This is the nonparametric regression model whose elements
        are tested for significance.
    test_vars : sequence of int
        index of position of the continuous variables to be tested
        for significance. e.g., (1,3,5) jointly tests variables at
        position 1,3 and 5 for significance.
    nboot : int, optional
        Number of bootstrap samples used to determine the distribution
        of the test statistic in a finite sample. Default is 400
    nested_res : int, optional
        Number of nested resamples used to calculate lambda. Default is 400.
        Must enable the pivot option
    pivot : bool, optional
        Pivot the test statistic by dividing by its standard error
        Significantly increases computational time. But pivot statistics
        have more desirable properties
        (See references). Default is False.
    rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
        If `rng` is None, the legacy global (singleton) ``RandomState``
        provided by ``numpy.random`` is used; this behavior is
        deprecated and will change to creating a new ``Generator``
        using fresh entropy from the operating system in a future
        release. If `rng` is an int or array of ints, a new
        ``Generator`` is created, seeded with `rng`. If `rng` is
        already a ``Generator`` or ``RandomState`` instance, that
        instance is used.

        .. deprecated:: 0.15.0

            In release 0.18.0 or after January 2028, whichever comes sooner,
            using None will initialize a new numpy.random.default_rng using
            system entropy.
    seed : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
        .. deprecated:: 0.15

           seed has been deprecated. In-line with SPEC-007, use
           rng for passing a random number generator or seed.

    Attributes
    ----------
    sig : str
        The significance level of the variable(s) tested

            - "Not Significant": Not significant at the 90% confidence level,
              fails to reject the null
            - "*": Significant at the 90% confidence level
            - "**": Significant at the 95% confidence level
            - "***": Significant at the 99% confidence level

    test_stat : float
        The test statistic, the sum over the tested variables of the mean of
        the squared marginal effects, divided by its standard error if
        `pivot` is True.
    t_dist : ndarray
        The bootstrap distribution of the test statistic.

    Notes
    -----
    This class allows testing of joint hypothesis as long as all variables
    are continuous.

    The bootstrap samples are the fit with the tested variables at their
    means plus the recentered residuals of this fit, resampled with
    replacement.

    With a `KernelCensoredReg` model, the fits of the test statistic and of
    the bootstrap use the censoring weights of the model.  If observations
    are censored, the bootstrap samples are the restricted fit plus the
    residuals, recentered with the censoring weights, times the two-point
    wild bootstrap weights of `TestRegCoefD`, so that each residual stays
    with the censoring weight of its observation.

    With censored observations, the test rejects a true null hypothesis more
    often than its level in small samples.  In simulations with two
    continuous variables, one of them tested, 19 bootstrap samples and a
    test at the 10% level, the test rejected in 18%, 16% and 15% of the
    samples with 40, 80 and 160 observations when about 14% of the
    observations were censored at random, and in 16%, 15% and 11% of the
    samples when the largest values, about a quarter of the observations,
    were censored.  Without censoring, it rejected in 13%, 12% and 11% of
    the samples.

    .. versionchanged:: 0.16.0

       The test uses the censoring weights of a `KernelCensoredReg` model,
       and a wild bootstrap if observations are censored.  It used the
       estimator of `KernelReg`, which ignores the censoring.

    References
    ----------
    Racine, J.: "Consistent Significance Testing for Nonparametric Regression"
    Journal of Business & Economics Statistics.

    Chapter 12 in [1].
    """

    # Significance of continuous vars in nonparametric regression
    # Racine: Consistent Significance Testing for Nonparametric Regression
    # Journal of Business & Economics Statistics
    @deprecate_kwarg("seed", "rng")
    def __init__(
        self, model, test_vars, nboot=400, nested_res=400, pivot=False, rng=None
    ):
        self.nboot = nboot
        self.nres = nested_res
        self.test_vars = test_vars
        self.model = model
        self.bw = model.bw
        self.var_type = model.var_type
        self.k_vars = len(self.var_type)
        self.endog = np.reshape(model.endog, (-1, 1))
        self.exog = model.exog
        # the censoring weights of KernelCensoredReg, equal weights otherwise
        if isinstance(model, KernelCensoredReg):
            self._weights = model.W_in
        else:
            self._weights = np.ones((np.shape(self.endog)[0], 1))
        self.gx = model.est[model.reg_type]
        self.test_vars = test_vars
        self.pivot = pivot
        self._generator = initialize_generator(rng)
        self.run()

    def run(self):
        self.test_stat = _python_scalar(self._compute_test_stat(self.endog, self.exog))
        self.sig = self._compute_sig()

    def _refit(self, Y, X, weights):
        """
        The model with the data Y and X

        The copy of the model keeps its type of regression, bandwidth and
        kernels, and `weights` are its censoring weights if it is a
        `KernelCensoredReg`.
        """
        model = copy.copy(self.model)
        model.endog = np.reshape(Y, -1)
        model.exog = _adjust_shape(X, self.k_vars)
        if isinstance(model, KernelCensoredReg):
            model.W_in = weights
        return model

    def _wild_residuals(self, u):
        """
        The residuals of a wild bootstrap sample

        Each residual is multiplied by (1 - sqrt(5)) / 2 with probability
        (1 + sqrt(5)) / (2 sqrt(5)) and by (1 + sqrt(5)) / 2 otherwise.
        """
        fct1 = (1 - 5**0.5) / 2.0
        fct2 = (1 + 5**0.5) / 2.0
        u_boot = fct2 * u
        ind = self._uniform(0, 1, size=u.shape) < fct2 / (5**0.5)
        u_boot[ind] = fct1 * u[ind]
        return u_boot

    def _compute_test_stat(self, Y, X):
        """
        Computes the test statistic

        See p.371 in [8].
        """
        lam = self._compute_lambda(Y, X)
        t = lam
        if self.pivot:
            se_lam = self._compute_se_lambda(Y, X)
            t = lam / float(se_lam)

        return t

    def _compute_lambda(self, Y, X, weights=None):
        """Computes only lambda -- the main part of the test statistic"""
        weights = self._weights if weights is None else weights
        n = np.shape(X)[0]
        Y = _adjust_shape(Y, 1)
        X = _adjust_shape(X, self.k_vars)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=FutureWarning,
            )
            b = self._refit(Y, X, weights).fit()[1]

        b = b[:, self.test_vars]
        b = np.reshape(b, (n, len(self.test_vars)))
        # fct = np.std(b)  # Pivot the statistic by dividing by SE
        fct = 1.0  # Do not Pivot -- Bootstrapping works better if Pivot
        lam = ((b / fct) ** 2).sum() / float(n)
        return lam

    def _compute_se_lambda(self, Y, X):
        """
        Calculates the SE of lambda by nested resampling
        Used to pivot the statistic.
        Bootstrapping works better with estimating pivotal statistics
        but slows down computation significantly.
        """
        n = np.shape(Y)[0]
        lam = np.empty(shape=(self.nres,))
        for i in range(self.nres):
            ind = self._integers(0, n, size=(n, 1))
            Y1 = Y[ind, 0]
            X1 = X[ind, :]
            lam[i] = self._compute_lambda(Y1, X1, self._weights[ind, 0])

        se_lambda = np.std(lam)
        return se_lambda

    def _compute_sig(self):
        """
        Computes the significance value for the variable(s) tested

        The empirical distribution of the test statistic is obtained through
        bootstrapping the sample.  The null hypothesis is rejected if the test
        statistic is larger than the 90, 95, 99 percentiles.
        """
        t_dist = np.empty(shape=(self.nboot,))
        Y = self.endog
        X = copy.deepcopy(self.exog)
        n = np.shape(Y)[0]

        X[:, self.test_vars] = np.mean(X[:, self.test_vars], axis=0)
        # Calculate the restricted mean. See p. 372 in [8]
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=FutureWarning,
            )
            M = self._refit(Y, X, self._weights).fit()[0]
        M = np.reshape(M, (n, 1))
        e = Y - M
        # recenter the residuals with the censoring weights
        e = e - np.sum(self._weights * e) / np.sum(self._weights)
        # the censored observations have weight zero
        censored = np.any(self._weights == 0)
        for i in range(self.nboot):
            if censored:
                e_boot = self._wild_residuals(e)
            else:
                ind = self._integers(0, n, size=(n, 1))
                e_boot = e[ind, 0]
            Y_boot = M + e_boot
            t_dist[i] = self._compute_test_stat(Y_boot, self.exog)

        self.t_dist = t_dist
        sig = "Not Significant"
        if self.test_stat > _mquantiles(t_dist, 0.9):
            sig = "*"
        if self.test_stat > _mquantiles(t_dist, 0.95):
            sig = "**"
        if self.test_stat > _mquantiles(t_dist, 0.99):
            sig = "***"

        return sig

    def _integers(self, low: int, upper: int, size: tuple[int, int]):
        if isinstance(self._generator, np.random.RandomState):
            return self._generator.randint(low, upper, size=size)
        return self._generator.integers(low, upper, size=size)

    def _uniform(self, low: float, upper: float, size: tuple[int, int]):
        return self._generator.uniform(low, upper, size=size)


class TestRegCoefD(TestRegCoefC):
    """
    Significance test for the categorical variables in a nonparametric
    regression

    The test statistic is the mean over the observations of the sum over the
    levels of the tested variable of the squared difference between the fits
    at the level and at the first level.

    .. versionchanged:: 0.16.0

       The fits are compared with the fit at the first level of the tested
       variable.  They were compared with the fit at the value 0, which gave
       a different statistic and significance level if the levels did not
       start at 0.

    Parameters
    ----------
    model : Instance of KernelReg class
        This is the nonparametric regression model whose elements
        are tested for significance.
    test_vars : sequence of int
        index of position of the discrete variable to be tested
        for significance. e.g., (3) tests variable at
        position 3 for significance.
    nboot : int, optional
        Number of bootstrap samples used to determine the distribution
        of the test statistic in a finite sample. Default is 400
    nested_res : int, optional
        Not used by the test of a discrete variable.
    pivot : bool, optional
        Not used by the test of a discrete variable.
    rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
        If `rng` is None, the legacy global (singleton) ``RandomState``
        provided by ``numpy.random`` is used; this behavior is
        deprecated and will change to creating a new ``Generator``
        using fresh entropy from the operating system in a future
        release. If `rng` is an int or array of ints, a new
        ``Generator`` is created, seeded with `rng`. If `rng` is
        already a ``Generator`` or ``RandomState`` instance, that
        instance is used.

        .. deprecated:: 0.15.0

            In release 0.18.0 or after January 2028, whichever comes sooner,
            using None will initialize a new numpy.random.default_rng using
            system entropy.

    Attributes
    ----------
    sig : str
        The significance level of the variable(s) tested

            - "Not Significant": Not significant at the 90% confidence level,
              fails to reject the null
            - "*": Significant at the 90% confidence level
            - "**": Significant at the 95% confidence level
            - "***": Significant at the 99% confidence level

    test_stat : ndarray
        The test statistic, with shape (1,).
    t_dist : ndarray
        The bootstrap distribution of the test statistic.

    Notes
    -----
    This class currently does not allow joint hypothesis.
    Only one variable can be tested at a time.

    The bootstrap samples are the mean of the fits at the levels of the
    tested variable plus the recentered residuals times a two-point wild
    bootstrap weight.

    With a `KernelCensoredReg` model, the fits of the test statistic and of
    the bootstrap use the censoring weights of the model, and the residuals
    are recentered with these weights.

    With censored observations, the test rejects a true null hypothesis more
    often than its level in small samples.  In simulations with 40
    observations, a continuous variable and a tested unordered variable with
    three levels, 49 bootstrap samples and a test at the 10% level, the test
    rejected in 15% of the samples when about 14% of the observations were
    censored at random, and in 12% of the samples when the largest values,
    about a quarter of the observations, were censored.

    .. versionchanged:: 0.16.0

       The test statistic uses the censoring weights of a
       `KernelCensoredReg` model.  It used the estimator of `KernelReg`,
       which ignores the censoring, while the mean of the bootstrap samples
       used the censored fit.

    References
    ----------
    See [9] and chapter 12 in [1].
    """

    def _compute_test_stat(self, Y, X):
        """Computes the test statistic"""

        dom_x = np.sort(np.unique(self.exog[:, self.test_vars]))

        n = np.shape(X)[0]
        model = self._refit(Y, X, self._weights)
        X1 = copy.deepcopy(X)
        X1[:, self.test_vars] = dom_x[0]

        m0 = model.fit(data_predict=X1)[0]
        m0 = np.reshape(m0, (n, 1))
        zvec = np.zeros((n, 1))
        for i in dom_x[1:]:
            X1[:, self.test_vars] = i
            m1 = model.fit(data_predict=X1)[0]
            m1 = np.reshape(m1, (n, 1))
            zvec += (m1 - m0) ** 2

        return float(zvec.sum() / n)

    def _compute_sig(self):
        """Calculates the significance level of the variable tested"""

        m = self._est_cond_mean()
        Y = self.endog
        X = self.exog
        u = Y - m
        # center the residuals with the censoring weights
        u = u - np.sum(self._weights * u) / np.sum(self._weights)
        I_dist = np.empty((self.nboot, 1))
        for j in range(self.nboot):
            Y_boot = m + self._wild_residuals(u)
            I_dist[j] = self._compute_test_stat(Y_boot, X)

        self.t_dist = I_dist[:, 0]
        sig = "Not Significant"
        if self.test_stat > _mquantiles(I_dist, 0.9):
            sig = "*"
        if self.test_stat > _mquantiles(I_dist, 0.95):
            sig = "**"
        if self.test_stat > _mquantiles(I_dist, 0.99):
            sig = "***"

        return sig

    def _est_cond_mean(self):
        """
        Calculates the expected conditional mean
        m(X, Z=l) for all possible l
        """
        self.dom_x = np.sort(np.unique(self.exog[:, self.test_vars]))
        X = copy.deepcopy(self.exog)
        m = 0
        for i in self.dom_x:
            X[:, self.test_vars] = i
            m += self.model.fit(data_predict=X)[0]

        m = m / float(len(self.dom_x))
        m = np.reshape(m, (np.shape(self.exog)[0], 1))
        return m
