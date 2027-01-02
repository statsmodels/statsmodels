"""
Module containing the base object for multivariate kernel density and
regression, plus some utilities
"""

from __future__ import annotations

from statsmodels.compat.scipy import _mquantiles

import copy
import functools
import warnings

import numpy as np
from scipy import optimize, spatial

from statsmodels.tools._validation import array_like, string_like
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

try:
    import joblib

    has_joblib = True
except ImportError:
    has_joblib = False

from . import kernels

kernel_func = dict(
    wangryzin=kernels.wang_ryzin,
    aitchisonaitken=kernels.aitchison_aitken,
    gaussian=kernels.gaussian,
    aitchison_aitken_reg=kernels.aitchison_aitken_reg,
    wangryzin_reg=kernels.wang_ryzin_reg,
    gauss_convolution=kernels.gaussian_convolution,
    wangryzin_convolution=kernels.wang_ryzin_convolution,
    aitchisonaitken_convolution=kernels.aitchison_aitken_convolution,
    gaussian_cdf=kernels.gaussian_cdf,
    aitchisonaitken_cdf=kernels.aitchison_aitken_cdf,
    wangryzin_cdf=kernels.wang_ryzin_cdf,
    d_gaussian=kernels.d_gaussian,
    tricube=kernels.tricube,
)


def _compute_min_std_IQR(data):
    """
    Compute minimum of std and IQR for each variable

    Parameters
    ----------
    data : ndarray
        The data for which to compute the dispersion measure, variables
        in columns.

    Returns
    -------
    ndarray
        The minimum of the standard deviation and IQR / 1.349 for each
        variable.
    """
    s1 = np.std(data, axis=0)
    q75 = _mquantiles(data, 0.75, axis=0)
    q25 = _mquantiles(data, 0.25, axis=0)
    s2 = (q75 - q25) / 1.349  # IQR
    dispersion = np.minimum(s1, s2)
    return dispersion


NORMAL_REFERENCE_MSG = (
    "The normal reference bandwidths of this model will change after "
    "statsmodels 0.18 is released. The bandwidth of a continuous variable "
    "will be 1.06 * min(std, IQR / 1.349) * nobs ** (-1 / (4 + q)), where "
    "std and IQR are its standard deviation and interquartile range and q "
    "is the number of continuous variables, instead of "
    "1.06 * std * nobs ** (-1 / (4 + k_vars)). The bandwidth of a discrete "
    "variable will be 0, so that the probabilities of its levels are "
    "estimated by their relative frequencies, instead of the rule of thumb "
    "for continuous variables applied to the numeric codes of its levels. "
    "Pass bw explicitly to silence this warning: the bw attribute of this "
    "model to keep the current bandwidths, or the future ones to use them "
    "now."
)


def _ignore_normal_reference_warning(func):
    # The models of the sub-samples of the efficient bandwidth estimation use
    # the bandwidth method of the full model, which warns once itself
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="The normal reference bandwidths of this model",
                category=FutureWarning,
            )
            return func(*args, **kwargs)

    return wrapper


@_ignore_normal_reference_warning
def _compute_subset(
    class_type,
    sub_data,
    bw,
    co,
    do,
    n_cvars,
    ix_ord,
    ix_unord,
    class_vars,
    generator,
):
    """
    Compute bw on subset of data

    Called from ``GenericKDE._compute_efficient``.

    Parameters
    ----------
    class_type : str
        The class name, one of {"KDEMultivariate", "KDEMultivariateConditional",
        "KernelReg"}, used to determine which class to instantiate on the
        subset of data.
    sub_data : ndarray
        The sub-sample of the data.
    bw : str
        The bandwidth selection method (e.g. "cv_ml", "cv_ls" or
        "normal_reference") used to fit the sub-sample model.
    co : float
        Twice the order of the continuous kernel, used in the scaling
        factor exponent.
    do : float
        Twice the order of the discrete kernel, used in the scaling
        factor exponent.
    n_cvars : int
        The number of continuous variables.
    ix_ord : ndarray
        Boolean index array indicating which variables are ordered
        discrete.
    ix_unord : ndarray
        Boolean index array indicating which variables are unordered
        discrete.
    class_vars : tuple
        Additional variables required to instantiate `class_type`.
    generator : numpy.random.Generator or numpy.random.RandomState
        The random number generator passed to the sub-sample model.

    Returns
    -------
    sample_scale_sub : ndarray
        The estimated scaling factor for the sub-sample.
    bw_sub : ndarray
        The bandwidth estimated on the sub-sample.

    Notes
    -----
    Needs to be outside the class in order for joblib to be able to pickle it.
    """
    if class_type == "KDEMultivariate":
        from .kernel_density import KDEMultivariate

        var_type = class_vars[0]
        sub_model = KDEMultivariate(
            sub_data,
            var_type,
            bw=bw,
            defaults=EstimatorSettings(efficient=False),
            rng=generator,
        )
    elif class_type == "KDEMultivariateConditional":
        from .kernel_density import KDEMultivariateConditional

        k_dep, dep_type, indep_type = class_vars
        endog = sub_data[:, :k_dep]
        exog = sub_data[:, k_dep:]
        sub_model = KDEMultivariateConditional(
            endog,
            exog,
            dep_type,
            indep_type,
            bw=bw,
            defaults=EstimatorSettings(efficient=False),
            rng=generator,
        )
    elif class_type == "KernelReg":
        from .kernel_regression import KernelReg

        var_type, k_vars, reg_type, ckertype, okertype, ukertype = class_vars
        endog = _adjust_shape(sub_data[:, 0], 1)
        exog = _adjust_shape(sub_data[:, 1:], k_vars)
        sub_model = KernelReg(
            endog=endog,
            exog=exog,
            reg_type=reg_type,
            var_type=var_type,
            bw=bw,
            ckertype=ckertype,
            okertype=okertype,
            ukertype=ukertype,
            defaults=EstimatorSettings(efficient=False),
            rng=generator,
        )

    else:
        raise ValueError(
            "class_type not recognized, should be one of "
            "{KDEMultivariate, KDEMultivariateConditional, KernelReg}"
        )

    # Compute dispersion in next 4 lines
    if class_type == "KernelReg":
        sub_data = sub_data[:, 1:]

    dispersion = _compute_min_std_IQR(sub_data)
    # the size of the sub-sample, which differs from n_sub if n_sub does
    # not divide nobs or nobs < n_sub
    n_obs_sub = sub_data.shape[0]

    fct = dispersion * n_obs_sub ** (-1.0 / (n_cvars + co))
    fct[ix_unord] = n_obs_sub ** (-2.0 / (n_cvars + do))
    fct[ix_ord] = n_obs_sub ** (-2.0 / (n_cvars + do))
    sample_scale_sub = sub_model.bw / fct
    bw_sub = sub_model.bw
    return sample_scale_sub, bw_sub


def _read_cv_ls(bw):
    """
    Read a `bw` that is "cv_ls" in another case as "cv_ls"

    0.15.0 ran cross validation least squares for it. This is deprecated.
    Other input is returned unchanged.
    """
    if isinstance(bw, str) and bw != "cv_ls" and bw.lower() == "cv_ls":
        warnings.warn(
            f"bw={bw!r} is deprecated and will raise a ValueError in "
            "statsmodels 0.18. It is read as 'cv_ls'. Pass bw='cv_ls' instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return "cv_ls"
    return bw


class GenericKDE:
    """
    Base class for density estimation and regression KDE classes
    """

    def _compute_bw(self, bw):
        """
        Computes the bandwidth of the data

        Parameters
        ----------
        bw : array_like or str
            If array_like: user-specified bandwidth.
            If a string, should be one of:

                - cv_ml: cross validation maximum likelihood
                - normal_reference: normal reference rule of thumb
                - cv_ls: cross validation least squares

        Notes
        -----
        The default value for bw is 'normal_reference'.

        .. deprecated:: 0.16.0

           'cv_ls' in another case, such as 'CV_LS', gives a FutureWarning. It
           will raise a ValueError in statsmodels 0.18.
        """
        if bw is None:
            bw = "normal_reference"
        bw = _read_cv_ls(bw)

        if not isinstance(bw, str):
            self._bw_method = "user-specified"
            res = array_like(bw, "bw", ndim=1)
            # the kernel of a discrete variable with a zero bandwidth is the
            # indicator of the level
            ix_cont, _, _ = _get_type_pos(self.data_type)
            if np.any(res < 0) or np.any(res[ix_cont] == 0):
                raise ValueError("bw must be positive, or 0 for discrete variables")
        else:
            # The user specified a bandwidth selection method
            bw = string_like(
                bw, "bw", options=("normal_reference", "cv_ml", "cv_ls"), lower=False
            )
            self._bw_method = bw
            # Workaround to avoid instance methods in __dict__
            if bw == "normal_reference":
                bwfunc = self._normal_reference
            elif bw == "cv_ml":
                bwfunc = self._cv_ml
            else:  # bw == 'cv_ls'
                bwfunc = self._cv_ls
            res = bwfunc()

        return res

    def _compute_dispersion(self, data):
        """
        Computes the measure of dispersion

        The minimum of the standard deviation and interquartile range / 1.349

        Parameters
        ----------
        data : ndarray
            The data for which to compute the dispersion measure, variables
            in columns.

        Returns
        -------
        ndarray
            The minimum of the standard deviation and IQR / 1.349 for each
            variable.

        Notes
        -----
        Reimplemented in `KernelReg`, because the first column of `data` has to
        be removed.

        References
        ----------
        See the user guide for the np package.
        In the notes on bwscaling option in npreg, npudens, npcdens there is
        a discussion on the measure of dispersion
        """
        return _compute_min_std_IQR(data)

    def _get_class_vars_type(self):
        """
        Helper method to be able to pass needed vars to _compute_subset

        Notes
        -----
        Needs to be implemented by subclasses.
        """

    def _compute_efficient(self, bw):
        """
        Computes the bandwidth by estimating the scaling factor (c)

        Uses n_res resamples of size ``n_sub`` (in `randomize` case), or by
        dividing ``nobs`` into ``nobs // n_sub`` blocks of consecutive
        observations (if `randomize` is False).  If ``n_sub`` does not divide
        ``nobs``, the remaining observations are spread over the blocks, so
        that some blocks are larger than ``n_sub``.

        Parameters
        ----------
        bw : array_like, str, or None
            If a string, the bandwidth selection method, used to set
            ``self._bw_method``. Otherwise `bw` is returned unchanged.

        Returns
        -------
        ndarray
            The estimated bandwidth if `bw` is a string, otherwise `bw`
            unchanged.

        References
        ----------
        See p.9 in socserv.mcmaster.ca/racine/np_faq.pdf
        """

        # The regression classes used another spelling of cv_ls as aic
        if not hasattr(self, "_compute_reg_bw"):
            bw = _read_cv_ls(bw)
        if bw is None:
            self._bw_method = "normal_reference"
        elif isinstance(bw, str):
            self._bw_method = bw
        else:
            self._bw_method = "user-specified"
            return array_like(bw, "bw", ndim=1)

        nobs = self.nobs
        n_sub = self.n_sub
        data = copy.deepcopy(self.data)
        n_cvars = self.data_type.count("c")
        co = 4  # 2*order of continuous kernel
        do = 4  # 2*order of discrete kernel
        _, ix_ord, ix_unord = _get_type_pos(self.data_type)

        # Draw the sub-samples here and not in the jobs: joblib passes a
        # copy of the generator to each job in another process, so that all
        # random sub-samples would be the same, and can pass the data as a
        # read-only array
        if self.randomize:
            # randomize chooses blocks of size n_sub, independent of nobs
            sub_samples = []
            for _ in range(self.n_res):
                self._generator.shuffle(data)
                sub_samples.append(data[:n_sub, :].copy())
        else:
            # spread the remainder nobs % n_sub over the blocks, a separate
            # last block can have fewer observations than variables
            sub_samples = np.array_split(data, max(nobs // n_sub, 1))

        n_blocks = len(sub_samples)
        sample_scale = np.empty((n_blocks, self.k_vars))
        only_bw = np.empty((n_blocks, self.k_vars))

        class_type, class_vars = self._get_class_vars_type()
        if has_joblib:
            # `res` is a list of tuples (sample_scale_sub, bw_sub)
            res = joblib.Parallel(n_jobs=self.n_jobs)(
                joblib.delayed(_compute_subset)(
                    class_type,
                    sub_data,
                    bw,
                    co,
                    do,
                    n_cvars,
                    ix_ord,
                    ix_unord,
                    class_vars,
                    self._generator,
                )
                for sub_data in sub_samples
            )
        else:
            res = []
            for sub_data in sub_samples:
                res.append(
                    _compute_subset(
                        class_type,
                        sub_data,
                        bw,
                        co,
                        do,
                        n_cvars,
                        ix_ord,
                        ix_unord,
                        class_vars,
                        self._generator,
                    )
                )

        for i in range(n_blocks):
            sample_scale[i, :] = res[i][0]
            only_bw[i, :] = res[i][1]

        s = self._compute_dispersion(data)
        order_func = np.median if self.return_median else np.mean
        m_scale = order_func(sample_scale, axis=0)
        bw = m_scale * s * nobs ** (-1.0 / (n_cvars + co))
        bw[ix_ord] = m_scale[ix_ord] * nobs ** (-2.0 / (n_cvars + do))
        bw[ix_unord] = m_scale[ix_unord] * nobs ** (-2.0 / (n_cvars + do))

        if self.return_only_bw:
            bw = np.median(only_bw, axis=0)

        return bw

    def _set_defaults(self, defaults):
        """
        Sets the default values for the efficient estimation

        Parameters
        ----------
        defaults : EstimatorSettings
            The settings used for the efficient estimation of the
            bandwidth.
        """
        self.n_res = defaults.n_res
        self.n_sub = defaults.n_sub
        self.randomize = defaults.randomize
        self.return_median = defaults.return_median
        self.efficient = defaults.efficient
        self.return_only_bw = defaults.return_only_bw
        self.n_jobs = defaults.n_jobs

    def _uses_generator(self, bw):
        """
        Whether the bandwidth selection draws random sub-samples

        Parameters
        ----------
        bw : array_like, str or None
            The bandwidth argument of the estimator.

        Returns
        -------
        bool
            True if the efficient estimation with ``randomize`` selects
            the bandwidth, the only use of the random number generator
            in the estimators.  A user-specified bandwidth is not
            selected.
        """
        return self.efficient and self.randomize and (bw is None or isinstance(bw, str))

    def _normal_reference(self):
        """
        Returns Scott's normal reference rule of thumb bandwidth parameter

        Returns
        -------
        ndarray
            The bandwidth estimated by the normal reference rule of thumb.

        Notes
        -----
        See p.13 in [2] for an example and discussion.  The formula for the
        bandwidth is

        .. math:: h = 1.06n^{-1/(4+q)}

        where ``n`` is the number of observations and ``q`` is the number of
        variables.

        The rule of thumb is defined for continuous variables, so the
        bandwidths of the discrete variables are passed through
        :meth:`_set_bw_bounds` to keep them inside the range in which the
        discrete kernels are defined.  Otherwise the bandwidth of a discrete
        variable scales with its arbitrary numeric codes and the density
        estimate is no longer valid.
        """
        X = np.std(self.data, axis=0)
        bw = 1.06 * X * self.nobs ** (-1.0 / (4 + self.data.shape[1]))
        return self._set_bw_bounds(bw)

    def _future_normal_reference(self):
        """
        The normal reference bandwidths after statsmodels 0.18 is released

        Returns
        -------
        ndarray
            The bandwidths of the normal reference rule of thumb of the
            continuous variables, and 0 for the discrete variables.

        Notes
        -----
        The bandwidth of a continuous variable is

        ``h = 1.06 * min(s, IQR / 1.349) * n ** (-1 / (4 + q))``

        where ``s`` and ``IQR`` are the standard deviation and the
        interquartile range of the variable, ``n`` is the number of
        observations and ``q`` is the number of continuous variables.  The
        efficient bandwidth estimation rescales the bandwidths of the
        sub-samples with the same scale and rate, so that the normal
        reference bandwidths of the sub-samples are rescaled to the normal
        reference bandwidths of the full sample.
        """
        ix_cont, _, _ = _get_type_pos(self.data_type)
        bw = np.zeros(self.data.shape[1])
        n_cont = np.count_nonzero(ix_cont)
        if n_cont > 0:
            dispersion = _compute_min_std_IQR(self.data[:, ix_cont])
            bw[ix_cont] = 1.06 * dispersion * self.nobs ** (-1.0 / (4 + n_cont))
        return bw

    def _normal_reference_changes(self):
        """
        Whether the normal reference bandwidths change after 0.18

        Returns
        -------
        bool
            True if the bandwidths are normal reference bandwidths that
            differ from :meth:`_future_normal_reference`.
        """
        if self._bw_method != "normal_reference":
            return False
        # The bandwidth of a discrete variable is positive now and 0 in the
        # future.  The future efficient bandwidths equal the future
        # bandwidths of the full sample, except with return_only_bw, whose
        # bandwidths of the sub-samples differ from them, so that it warns.
        future = self._future_normal_reference()
        return not np.allclose(self.bw, future, rtol=1e-10, atol=0)

    def _warn_normal_reference(self):
        """
        Warn if the normal reference bandwidths change after 0.18

        Called by the ``__init__`` methods of the density estimators after
        the bandwidth is computed.  The cross-validation methods start at the
        normal reference bandwidths and do not warn.
        """
        if self._normal_reference_changes():
            warnings.warn(
                NORMAL_REFERENCE_MSG,
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

    def _get_bw_bounds(self):
        """
        The range of bandwidths in which the kernels of the variables are defined

        Returns
        -------
        lower : ndarray
            The lower bound of the bandwidth of each variable, effectively
            zero (1e-10).
        upper : ndarray
            The upper bound of the bandwidth of each variable, infinite for
            continuous variables.

        Notes
        -----
        The bandwidth of an unordered variable is the smoothing probability of
        the Aitchison-Aitken kernel, with the usual smoothing range ending
        at ``bw = (levels - 1) / levels``. This upper end is the fully
        smoothed, uniform kernel, while a larger value puts less weight on an
        observed level than on the unobserved ones.  The number of levels is
        the number of distinct values in the data.  A variable with a single
        level has no such bound and is bounded by 1.

        The bandwidth of an ordered variable enters the Wang-Ryzin kernel as
        ``1 - bw``, so the kernel is zero at ``bw = 1``.  The upper bound is
        ``1 - 1e-10``.

        The kernels of the regression estimators, ``aitchison_aitken_reg``
        and ``wangryzin_reg``, are weights that are 1 for the same value and
        less than 1 for other values.  Their upper bound is 1, for which the
        variable has no effect.

        The variables are in the last columns of ``data``, ``KernelReg``
        puts the dependent variable in front of them.
        """
        _, ix_ord, ix_unord = _get_type_pos(self.data_type)
        k_vars = len(self.data_type)
        lower = np.full(k_vars, 1e-10)
        upper = np.full(k_vars, np.inf)
        okertype = getattr(self, "okertype", "wangryzin")
        ukertype = getattr(self, "ukertype", "aitchisonaitken")
        upper[ix_ord] = 1.0 if okertype.endswith("_reg") else 1.0 - 1e-10
        upper[ix_unord] = 1.0
        if not ukertype.endswith("_reg"):
            data = self.data[:, -k_vars:]
            for i in np.flatnonzero(ix_unord):
                levels = np.unique(data[:, i]).size
                if levels > 1:
                    upper[i] = (levels - 1) / levels
        return lower, upper

    def _set_bw_bounds(self, bw):
        """
        Sets bandwidth lower bound to effectively zero (1e-10), and for
        discrete values upper bound to the largest value the kernel is
        defined for

        Parameters
        ----------
        bw : ndarray
            The bandwidth values to bound.

        Returns
        -------
        ndarray
            The bounded bandwidth values.

        See Also
        --------
        _get_bw_bounds : The range of the bandwidths.
        """
        bw[bw < 0] = 1e-10
        _, upper = self._get_bw_bounds()
        return np.minimum(bw, upper)

    def _minimize_bw(self, func, x0, args=(), xtol=1e-4):
        """
        Minimizes a cross-validation criterion inside the bandwidth bounds

        Parameters
        ----------
        func : callable
            The criterion, called as ``func(bw, *args)``.
        x0 : ndarray
            The starting value, it is moved inside the bounds if necessary.
        args : tuple, optional
            Extra arguments passed to `func`.
        xtol : float, optional
            Absolute error in the bandwidth that is acceptable for convergence.

        Returns
        -------
        ndarray
            The bandwidth that minimizes `func` inside the bounds.

        Notes
        -----
        Clipping the minimizer of an unconstrained search does not give the
        minimizer inside the bounds when there is more than one variable.  The
        search is the Nelder-Mead algorithm of ``optimize.fmin`` applied to
        the criterion at the bandwidth that is reflected at the bounds of
        ``_get_bw_bounds``, which is the bandwidth itself if it is inside the
        bounds.  The result is the one of ``fmin`` if the bounds do not bind.
        Unlike clipping, the reflection keeps the criterion continuous at a
        bound, so that the search does not stop there if the minimum is
        close to the bound.
        """
        lower, upper = self._get_bw_bounds()
        width = upper - lower

        def reflect(bw):
            # fold bw into [lower, upper], the upper end can be infinite
            dist = np.abs(bw - lower)
            period = np.where(np.isfinite(width), 2 * width, 1.0)
            folded = np.mod(dist, period)
            folded = np.where(folded > width, period - folded, folded)
            return lower + np.where(np.isfinite(width), folded, dist)

        res = optimize.minimize(
            lambda bw, *args: func(reflect(bw), *args),
            np.clip(x0, lower, upper),
            args=args,
            method="Nelder-Mead",
            options={"xatol": xtol, "maxiter": 1e3, "maxfev": 1e3},
        )
        return reflect(res.x)

    def _cv_initial_bw(self):
        """
        The starting bandwidths of the cross-validation

        The normal reference bandwidths, except for the unordered variables,
        whose normal reference bandwidths depend on the numeric codes of the
        levels. They start in the middle of their range instead.
        """
        bw = self._normal_reference()
        _, _, ix_unord = _get_type_pos(self.data_type)
        _, upper = self._get_bw_bounds()
        bw[ix_unord] = upper[ix_unord] / 2
        return self._set_bw_bounds(bw)

    def _cv_ml(self):
        r"""
        Returns the cross validation maximum likelihood bandwidth parameter

        Returns
        -------
        ndarray
            The bandwidth that maximizes the leave-one-out likelihood.

        Notes
        -----
        For more details see p.16, 18, 27 in Ref. [1] (see module docstring).

        Returns the bandwidth estimate that maximizes the leave-one-out
        likelihood.  The leave-one-out log likelihood function is:

        .. math:: \ln L=\sum_{i=1}^{n}\ln f_{-i}(X_{i})

        The leave-one-out kernel estimator of :math:`f_{-i}` is:

        .. math:: f_{-i}(X_{i})=\frac{1}{(n-1)h}
                        \sum_{j=1,j\neq i}K_{h}(X_{i},X_{j})

        where :math:`K_{h}` represents the Generalized product kernel
        estimator:

        .. math:: K_{h}(X_{i},X_{j})=\prod_{s=1}^
                        {q}h_{s}^{-1}k\left(\frac{X_{is}-X_{js}}{h_{s}}\right)
        """
        h0 = self._cv_initial_bw()
        return self._minimize_bw(self.loo_likelihood, h0, args=(np.log,), xtol=1e-3)

    def _cv_ls(self):
        r"""
        Returns the cross-validation least squares bandwidth parameter(s)

        Returns
        -------
        ndarray
            The bandwidth that minimizes the integrated mean square error.

        Notes
        -----
        For more details see pp. 16, 27 in Ref. [1] (see module docstring).

        Returns the value of the bandwidth that minimizes the integrated mean
        square error between the estimated and actual distribution.  The
        integrated mean square error (IMSE) is given by:

        .. math:: \int\left[\hat{f}(x)-f(x)\right]^{2}dx

        This is the general formula for the IMSE.  The IMSE differs for
        conditional (``KDEMultivariateConditional``) and unconditional
        (``KDEMultivariate``) kernel density estimation.
        """
        h0 = self._cv_initial_bw()
        return self._minimize_bw(self.imse, h0, xtol=1e-3)

    def loo_likelihood(self):
        """
        Returns the leave-one-out likelihood function

        Notes
        -----
        Needs to be implemented by subclasses.
        """
        raise NotImplementedError


class EstimatorSettings:
    """
    Object to specify settings for density estimation or regression

    `EstimatorSettings` has several properties related to how bandwidth
    estimation for the `KDEMultivariate`, `KDEMultivariateConditional`,
    `KernelReg` and `KernelCensoredReg` classes behaves.

    Parameters
    ----------
    efficient : bool, optional
        If True, the bandwidth estimation is to be performed
        efficiently -- by taking smaller sub-samples and estimating
        the scaling factor of each subsample.  This is useful for large
        samples (nobs >> 300) and/or multiple variables (k_vars > 3).
        If False (default), all data is used at the same time.

        The scaling factor of a sub-sample is its bandwidth divided by
        ``s * n_sub ** (-1 / (4 + q))`` for a continuous variable, with ``s``
        the minimum of the standard deviation and the interquartile range
        divided by 1.349 and ``q`` the number of continuous variables, and
        divided by ``n_sub ** (-2 / (4 + q))`` for a discrete variable.  The
        bandwidth of the full sample is the median or mean of the scaling
        factors times the same expression for the full sample.
    randomize : bool, optional
        If True, the bandwidth estimation is to be performed by taking
        `n_res` random sub-samples of size `n_sub` from the full sample, each
        drawn without replacement.  If set to False (default), the estimation
        is performed by slicing the full sample in sub-samples of size `n_sub`
        so that all samples are used once.
    n_res : int, optional
        The number of random sub-samples used to estimate the bandwidth.
        Only has an effect if ``randomize == True``.  Default value is 25.
    n_sub : int, optional
        Size of the sub-samples.  Default is 50.
    return_median : bool, optional
        If True (default), the estimator uses the median of all scaling factors
        for each sub-sample to estimate the bandwidth of the full sample.
        If False, the estimator uses the mean.
    return_only_bw : bool, optional
        If True, the bandwidth is the median of the bandwidths of the
        sub-samples, which is not scaled to the full sample.  This is *not*
        theoretically justified.  Should be used only for experimenting.
    n_jobs : int, optional
        The number of jobs to use for parallel estimation with
        ``joblib.Parallel``.  Default is -1, meaning all available CPU cores.
        Without joblib the sub-samples are estimated one after the other.
        See the `joblib documentation
        <https://joblib.readthedocs.io/en/latest/generated/joblib.Parallel.html>`_ for more details.

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.nonparametric.api import EstimatorSettings, KDEMultivariate
    >>> rng = np.random.default_rng(12345)
    >>> data = rng.standard_normal((300, 2))
    >>> var_type = 'cc'
    >>> settings = EstimatorSettings(efficient=True, randomize=True, n_jobs=3)
    >>> k_dens = KDEMultivariate(data, var_type, bw='cv_ml', defaults=settings,
    ...                          rng=rng)
    """

    def __init__(
        self,
        efficient=False,
        randomize=False,
        n_res=25,
        n_sub=50,
        return_median=True,
        return_only_bw=False,
        n_jobs=-1,
    ):
        self.efficient = efficient
        self.randomize = randomize
        self.n_res = n_res
        self.n_sub = n_sub
        self.return_median = return_median
        self.return_only_bw = return_only_bw  # TODO: remove this?
        self.n_jobs = n_jobs


class LeaveOneOut:
    """
    Generator to give leave-one-out views on X

    Parameters
    ----------
    X : array_like
        2-D array.

    Notes
    -----
    A little lighter weight than sklearn LOO. We do not need test index.
    Also passes views on X, not the index.

    Examples
    --------
    >>> import numpy as np
    >>> from statsmodels.nonparametric._kernel_base import LeaveOneOut
    >>> X = np.arange(6).reshape(3, 2)
    >>> loo = LeaveOneOut(X)
    >>> for x in loo:
    ...     print(x)
    [[2 3]
     [4 5]]
    [[0 1]
     [4 5]]
    [[0 1]
     [2 3]]
    """

    def __init__(self, X):
        self.X = np.asarray(X)

    def __iter__(self):
        X = self.X
        nobs, k_vars = np.shape(X)

        for i in range(nobs):
            index = np.ones(nobs, dtype=bool)
            index[i] = False
            yield X[index, :]


def _get_type_pos(var_type):
    """
    Splits `var_type` into boolean index arrays by variable type

    Parameters
    ----------
    var_type : str
        The variable types, composed of the characters "c" (continuous),
        "o" (ordered discrete) and "u" (unordered discrete).

    Returns
    -------
    ix_cont : ndarray
        Boolean index array, True for continuous variables.
    ix_ord : ndarray
        Boolean index array, True for ordered discrete variables.
    ix_unord : ndarray
        Boolean index array, True for unordered discrete variables.
    """
    ix_cont = np.array([c == "c" for c in var_type])
    ix_ord = np.array([c == "o" for c in var_type])
    ix_unord = np.array([c == "u" for c in var_type])
    return ix_cont, ix_ord, ix_unord


def _adjust_shape(dat, k_vars):
    """
    Returns an array of shape (nobs, k_vars) for use with `gpke`

    Parameters
    ----------
    dat : array_like
        The data to reshape.
    k_vars : int
        The number of variables (columns) that `dat` should have.

    Returns
    -------
    ndarray
        `dat` reshaped to have shape (nobs, k_vars).
    """
    dat = np.asarray(dat)
    if dat.ndim > 2:
        dat = np.squeeze(dat)
    if dat.ndim == 1 and k_vars > 1:  # one obs many vars
        nobs = 1
    elif dat.ndim == 1 and k_vars == 1:  # one obs one var
        nobs = len(dat)
    else:
        if np.shape(dat)[0] == k_vars and np.shape(dat)[1] != k_vars:
            dat = dat.T

        nobs = np.shape(dat)[0]  # ndim >1 so many obs many vars

    dat = np.reshape(dat, (nobs, k_vars))
    return dat


def _adjust_points(points, k_vars, name):
    """
    Returns evaluation points as an array of shape (n_points, k_vars)

    Parameters
    ----------
    points : array_like
        The points.  A 2-D array has one row per point and one column per
        variable.  A 1-D array is a single point if ``k_vars > 1``, and has
        one point per element if ``k_vars == 1``, as a scalar has one point.
    k_vars : int
        The number of variables.
    name : str
        The name of the argument, used in the error message.

    Returns
    -------
    ndarray
        The points, of shape (n_points, k_vars). Integer and boolean points
        are converted to double.

    Raises
    ------
    ValueError
        If `points` is 2-D with neither ``k_vars`` columns nor ``k_vars``
        rows.

    Notes
    -----
    A 2-D array with ``k_vars`` rows and another number of columns is read
    with one column per point, with a FutureWarning.  After statsmodels 0.18
    is released, it will raise.  An array with ``k_vars`` rows and columns is
    read with one row per point.
    """
    points = array_like(points, name, dtype=np.floating)
    if points.ndim > 2:
        points = np.squeeze(points)
    if points.ndim == 2 and points.shape[1] != k_vars:
        if points.shape[0] != k_vars:
            raise ValueError(
                f"{name} must have one row per point and one column per variable, "
                f"{k_vars} columns, but has shape {points.shape}"
            )
        n_points = points.shape[1]
        variables = "variable" if k_vars == 1 else "variables"
        warnings.warn(
            f"{name} of shape {points.shape} is read as {n_points} points of "
            f"{k_vars} {variables}, one column per point. After statsmodels "
            f"0.18 is released, 2-D {name} will be read with one row per point "
            "and one column per variable, and this shape will raise. Pass an "
            f"array of shape ({n_points}, {k_vars}), for example the transpose "
            f"of {name}, to keep the current result and silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    return _adjust_shape(points, k_vars)


def _adjust_data(data, k_vars, name):
    """
    Returns the data of the variables as an array of shape (nobs, k_vars)

    Parameters
    ----------
    data : array_like
        The data.  A 2-D array has one row per observation and one column
        per variable.  1-D data is one observation if ``k_vars > 1``, and has
        one observation per element if ``k_vars == 1``.
    k_vars : int
        The number of variables.
    name : str
        The name of the argument, used in the warning.

    Returns
    -------
    ndarray
        The data, of shape (nobs, k_vars). Integer and boolean data are
        converted to double.

    Raises
    ------
    ValueError
        If `data` is 2-D with neither ``k_vars`` columns nor ``k_vars`` rows.

    Notes
    -----
    A 2-D array with ``k_vars`` rows and another number of columns, such as a
    sequence of the variables, is still read with one column per observation
    as :func:`_adjust_shape` reads it, with a FutureWarning.  After
    statsmodels 0.18 is released, it will be read with one row per
    observation.  The constructors that call this function are wrapped by
    ``deprecate_kwarg``, so that the warning points at their caller.
    """
    arr = array_like(data, name, dtype=np.floating, allow_complex=False)
    if arr.ndim > 2:
        arr = np.squeeze(arr)
    if arr.ndim == 2 and arr.shape[1] != k_vars:
        if arr.shape[0] != k_vars:
            columns = "column" if k_vars == 1 else "columns"
            raise ValueError(
                f"{name} must have one row per observation and one column per "
                f"variable, {k_vars} {columns}, but has shape {arr.shape}"
            )
        import warnings

        nobs = arr.shape[1]
        variables = "variable" if k_vars == 1 else "variables"
        warnings.warn(
            f"{name} of shape {arr.shape} is read as {nobs} observations of "
            f"{k_vars} {variables}, one column per observation. After "
            f"statsmodels 0.18 is released, 2-D {name} will be read with one "
            "row per observation and one column per variable. Pass an array "
            f"of shape ({nobs}, {k_vars}), for example np.column_stack of the "
            "variables, to keep the current result and silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    return _adjust_shape(arr, k_vars)


def gpke(
    bw,
    data,
    data_predict,
    var_type,
    ckertype="gaussian",
    okertype="wangryzin",
    ukertype="aitchisonaitken",
    tosum=True,
    *,
    num_levels=None,
):
    r"""
    Returns the non-normalized Generalized Product Kernel Estimator

    Parameters
    ----------
    bw : 1-D ndarray
        The user-specified bandwidth parameters.
    data : 2-D ndarray
        The training data.
    data_predict : 1-D ndarray
        The evaluation points at which the kernel estimation is performed.
    var_type : str
        The variable type (continuous, ordered, unordered).
    ckertype : str, optional
        The kernel used for the continuous variables.
    okertype : str, optional
        The kernel used for the ordered discrete variables.
    ukertype : str, optional
        The kernel used for the unordered discrete variables.
    tosum : bool, optional
        Whether or not to sum the calculated array of densities.  Default is
        True.
    num_levels : array_like, optional
        Number of unordered levels for each variable in the full training
        sample. Used by the Aitchison-Aitken density and convolution kernels
        to retain support when `data` is a subset. Entries for other variable
        types and kernels are ignored. If omitted, support is inferred from
        `data` as before.

    Returns
    -------
    dens : float or ndarray
        The generalized product kernel density estimator, summed over
        observations if `tosum` is True, otherwise the per-observation
        array of kernel values.

    Notes
    -----
    The formula for the multivariate kernel estimator for the pdf is:

    .. math:: f(x)=\frac{1}{nh_{1}...h_{q}}\sum_{i=1}^
                        {n}K\left(\frac{X_{i}-x}{h}\right)

    where

    .. math:: K\left(\frac{X_{i}-x}{h}\right) =
                k\left( \frac{X_{i1}-x_{1}}{h_{1}}\right)\times
                k\left( \frac{X_{i2}-x_{2}}{h_{2}}\right)\times...\times
                k\left(\frac{X_{iq}-x_{q}}{h_{q}}\right)
    """
    kertypes = dict(c=ckertype, o=okertype, u=ukertype)
    # Kval = []
    # for ii, vtype in enumerate(var_type):
    #    func = kernel_func[kertypes[vtype]]
    #    Kval.append(func(bw[ii], data[:, ii], data_predict[ii]))

    # Kval = np.column_stack(Kval)

    Kval = np.empty(data.shape)
    for ii, vtype in enumerate(var_type):
        func = kernel_func[kertypes[vtype]]
        if (
            vtype == "u"
            and num_levels is not None
            and ukertype in ("aitchisonaitken", "aitchisonaitken_convolution")
        ):
            Kval[:, ii] = func(
                bw[ii], data[:, ii], data_predict[ii], num_levels=num_levels[ii]
            )
        else:
            Kval[:, ii] = func(bw[ii], data[:, ii], data_predict[ii])

    iscontinuous = np.array([c == "c" for c in var_type])
    dens = Kval.prod(axis=1) / np.prod(bw[iscontinuous])
    if tosum:
        return dens.sum(axis=0)
    else:
        return dens


def pairwise_product_kernel(
    bw,
    data,
    var_type,
    ckertype="gaussian",
    okertype="wangryzin",
    ukertype="aitchisonaitken",
):
    """
    Returns the product kernel at every pair of observations

    Summing row-wise or col-wise gives the `gpke` evaluated at each data
    point in `data`.

    Parameters
    ----------
    bw : 1-D ndarray, shape (k_vars,)
        Bandwidth parameters for the kernel functions.
    data : 2-D ndarray, shape (nobs, k_vars)
        Points at which the kernel function is evaluated.
    var_type : str
        The type of the variables, one character per variable:

            - c: continuous
            - u: unordered (discrete)
            - o: ordered (discrete)

    ckertype : str, optional
        The kernel used for the continuous variables. The default is
        "gaussian".
    okertype : str, optional
        The kernel used for the ordered discrete variables. The default is
        "wangryzin".
    ukertype : str, optional
        The kernel used for the unordered discrete variables. The default is
        "aitchisonaitken".

    Returns
    -------
    K : 2-D ndarray, shape (nobs, nobs)
        The array whose (i, j) element is K(x_i, x_j), where K is the
        product kernel of `gpke`.
    """
    bw = np.asarray(bw, dtype=float)
    nobs, k_vars = np.shape(data)
    # full vectorization only for continuous gaussian kernel
    if (ckertype == "gaussian") and (set(var_type) == set("c")):
        VI = np.diag(1 / bw) ** 2
        D = (
            spatial.distance.squareform(
                spatial.distance.pdist(data, metric="mahalanobis", VI=VI)
            )
            ** 2
        )
        K = np.exp(-0.5 * D) * (1.0 / np.sqrt(2 * np.pi)) ** k_vars
        K = K / np.prod(bw)
    else:
        # the kernels are evaluated elementwise at all pairs, observation j
        # of Xi and observation i of x at position j * nobs + i, so that
        # column i is the gpke at data[i]
        kertypes = dict(c=ckertype, o=okertype, u=ukertype)
        K = np.ones(nobs * nobs)
        for ii, vtype in enumerate(var_type):
            func = kernel_func[kertypes[vtype]]
            column = data[:, ii]
            K *= func(bw[ii], np.repeat(column, nobs), np.tile(column, nobs))
        iscontinuous = np.array([c == "c" for c in var_type])
        K = K.reshape(nobs, nobs) / np.prod(bw[iscontinuous])

    return K


def initialize_generator(
    entropy: int | np.random.RandomState | np.random.Generator | None,
    warn: bool = True,
) -> np.random.Generator | np.random.RandomState:
    """
    Handle seed transformation to a NumPy random generator object

    Parameters
    ----------
    entropy : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
        If `entropy` is None, the legacy global (singleton) ``RandomState``
        provided by ``numpy.random`` is used; this behavior is
        deprecated and will change to creating a new ``Generator``
        using fresh entropy from the operating system in a future
        release. If `entropy` is an int or array of ints, a new
        ``Generator`` is created, seeded with `entropy`. If `entropy`
        is already a ``Generator`` or ``RandomState`` instance, that
        instance is used.

        .. deprecated:: 0.15.0

            In release 0.18.0 or after January 2028, whichever comes sooner,
            using None will initialize a new numpy.random.default_rng using
            system entropy.

    warn : bool, optional
        Whether to warn if `entropy` is None.  A caller that does not use
        the generator passes False, because the change of the default
        does not change its results.

    Returns
    -------
    generator : numpy.random.Generator or numpy.random.RandomState
        The object that is used for random number generation.
    """
    if entropy is None:
        if warn:
            import warnings

            warnings.warn(
                "After 0.18 or January 2028, whichever comes first, the "
                "default behavior will switch to using an entropy initialized "
                "numpy.random.Generator.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        return np.random.mtrand._rand
    return check_random_state(entropy)
