"""
Quantile regression model

Model parameters are estimated using iterated reweighted least squares. The
asymptotic covariance matrix estimated using kernel density estimation.

Author: Vincent Arel-Bundock
License: BSD-3
Created: 2013-03-19

The original IRLS function was written for Matlab by Shapour Mohammadi,
University of Tehran, 2008 (shmohammadi@gmail.com), with some lines based on
code written by James P. Lesage in Applied Econometrics Using MATLAB(1999).PP.
73-4.  Translated to python with permission from original author by Christian
Prinoth (christian at prinoth dot name).
"""

import warnings

import numpy as np
from numpy.linalg import pinv
import pandas as pd
from scipy import stats
from scipy.stats import norm

from statsmodels.base.model import (
    GenericLikelihoodModel,
    GenericLikelihoodModelResults,
    LikelihoodModelResults,
)
import statsmodels.base.wrapper as wrap
from statsmodels.regression.linear_model import (
    RegressionModel,
    RegressionResults,
    RegressionResultsWrapper,
)
from statsmodels.tools._decorators import (
    _returns_python_scalars,
    cache_readonly,
    cache_writable,
)
from statsmodels.tools._lstsq import ScaledLstsq, column_scaled_rank
from statsmodels.tools._validation import array_like, float_like, int_like, string_like
from statsmodels.tools._validation.validation import _to_float
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    IterationLimitWarning,
    _stacklevel_outside_statsmodels,
)


class QuantReg(RegressionModel):
    """
    Quantile Regression

    Estimate a quantile regression model using iterative reweighted least
    squares.

    Parameters
    ----------
    endog : array_like
        Endogenous/response variable.
    exog : array_like
        Exogenous/explanatory variable(s).

    Notes
    -----
    The Least Absolute Deviation (LAD) estimator is a special case where
    quantile is set to 0.5 (q argument of the fit method).

    The asymptotic covariance matrix is estimated with a kernel estimate of
    the density of the errors (kernel and bandwidth arguments of the fit
    method). The default ``vcov="robust"`` uses the sandwich of Powell (1991)
    and Koenker (2005, Section 3.4), ``vcov="iid"`` assumes that the errors
    are independent of exog, as in Greene (2008, p.407-408).

    References
    ----------
    General:

    * Birkes, D. and Y. Dodge (1993). Alternative Methods of Regression, John Wiley and Sons.
    * Green, W. H. (2008). Econometric Analysis. Sixth Edition. International Student Edition.
    * Koenker, R. (2005). Quantile Regression. New York: Cambridge University Press.
    * LeSage, J. P. (1999). Applied Econometrics Using MATLAB,
    * Powell, J. L. (1991). Estimation of monotonic regression models under
      quantile restrictions. In Nonparametric and Semiparametric Methods in
      Econometrics, ed. W. Barnett, J. Powell and G. Tauchen, 357-384.
      Cambridge: Cambridge University Press.

    Kernels (used by the fit method):

    * Green (2008) Table 14.2

    Bandwidth selection (used by the fit method):

    * Bofinger, E. (1975). Estimation of a density function using order statistics. Australian Journal of Statistics 17: 1-17.
    * Chamberlain, G. (1994). Quantile regression, censoring, and the structure of wages. In Advances in Econometrics, Vol. 1: Sixth World Congress, ed. C. A. Sims, 171-209. Cambridge: Cambridge University Press.
    * Hall, P., and S. Sheather. (1988). On the distribution of the Studentized quantile. Journal of the Royal Statistical Society, Series B 50: 381-391.

    Keywords: Least Absolute Deviation(LAD) Regression, Quantile Regression,
    Regression, Robust Estimation.

    """

    def __init__(self, endog, exog, **kwargs):
        self._check_kwargs(kwargs)
        super().__init__(endog, exog, **kwargs)

    def whiten(self, data):
        """
        QuantReg model whitener does nothing: returns data

        Parameters
        ----------
        data : array_like
            Data to whiten.

        Returns
        -------
        array_like
            `data`, unchanged.
        """
        return data

    def fit(
        self,
        q=0.5,
        vcov="robust",
        kernel="epa",
        bandwidth="hsheather",
        max_iter=1000,
        p_tol=1e-6,
        bandwidth_scale=None,
        **kwargs,
    ):
        """
        Solve by Iterative Weighted Least Squares

        Parameters
        ----------
        q : float, optional
            Quantile must be strictly between 0 and 1.
        vcov : {'robust', 'iid'}, optional
            Method used to calculate the variance-covariance matrix
            of the parameters. Default is ``robust``:

            - robust : heteroskedasticity robust standard errors based on a
              kernel estimate of the density of the errors at each
              observation (Powell 1991).
            - iid : iid errors (as in Stata 12)

            .. versionchanged:: 0.16.0

               ``robust`` used a single density estimate for all
               observations, which does not allow for heteroskedasticity and
               is identical to ``iid`` at ``q=0.5``.

        kernel : {'biw', 'cos', 'epa', 'gau', 'par'}, optional
            Kernel to use in the kernel density estimation for the
            asymptotic covariance matrix:

            - biw: Biweight
            - epa: Epanechnikov
            - cos: Cosine
            - gau: Gaussian
            - par: Parzen

        bandwidth : {'hsheather', 'bofinger', 'chamberlain'}, optional
            Bandwidth selection method in kernel density
            estimation for asymptotic covariance estimate (full
            references in QuantReg docstring):

            - hsheather: Hall-Sheather (1988)
            - bofinger: Bofinger (1975)
            - chamberlain: Chamberlain (1994)

            The bandwidth h, on the probability scale, is halved until
            ``q - h`` and ``q + h`` are strictly between 0 and 1.

            .. versionchanged:: 0.16.0

               h is halved when ``q - h`` or ``q + h`` is outside of (0, 1),
               which happens in small samples or for quantiles close to 0
               or 1. The standard errors were nan.
        max_iter : int, optional
            Maximum number of iterations.
        p_tol : float, optional
            Convergence tolerance. The iterations stop when the change of
            every parameter and the root mean square change of the fitted
            values are at most ``p_tol * unit``. With ``s`` the interquartile
            range of the OLS residuals divided by 1.349, ``unit`` is 1 if
            ``s`` is between 10 and 1000, ``s / 10`` if it is smaller and
            ``s / 1000`` if it is larger, so that the tolerance follows the
            units of endog. In an exact fit, ``s`` is the largest absolute
            value of endog.

            .. versionchanged:: 0.16.0

               `p_tol` was an absolute tolerance for the parameters only, so
               the estimates depended on the units of endog, and, without a
               constant, on the units of exog.
        bandwidth_scale : {None, 'resid', 'endog'}, optional
            Scale that converts the bandwidth from the probability scale to
            the scale of the residuals:

            - resid : ``min(std(resid), iqr(resid) / 1.34)``, as in
              Koenker (2005).
            - endog : ``min(std(endog), iqr(resid) / 1.34)``, the bandwidth
              used before statsmodels 0.16.0.
            - None : ``resid``, with a FutureWarning that the bandwidth
              changed. Pass ``resid`` to silence the warning.

            .. versionadded:: 0.16.0

            .. versionchanged:: 0.16.0

               The bandwidth used the standard deviation of `endog` instead
               of the standard deviation of the residuals. This affects the
               standard errors, ``bandwidth`` and ``sparsity``.

            .. deprecated:: 0.16.0

               ``endog`` is deprecated and will be removed in statsmodels
               0.18.0.
        **kwargs
            Not used. Passing any keyword argument, such as ``use_t`` or
            ``cov_type``, which are ignored, warns.

            .. deprecated:: 0.16.0

               Keyword arguments other than the parameters above are
               deprecated and will raise a TypeError after statsmodels 0.18
               is released. They were silently ignored.

        Returns
        -------
        RegressionResultsWrapper
            Results instance for the fitted quantile regression, with
            additional ``q``, ``iterations``, ``sparsity``, ``bandwidth``,
            and ``history`` attributes. Its ``cov_type`` is the value of
            `vcov`.

            .. versionchanged:: 0.16.0

               ``cov_type`` is "robust" or "iid". It was "nonrobust" for
               both.

            .. versionchanged:: 0.16.0

               The estimates do not depend on the units of the columns of
               exog. With a regressor in large units, such as income or GNP,
               ``params`` and ``bse`` could be wrong, without a warning.

            .. versionchanged:: 0.16.0

               The estimates follow the units of endog. With small values of
               endog, ``params`` could be wrong, without a warning.
        """
        if kwargs:
            names = ", ".join(sorted(kwargs))
            warnings.warn(
                f"QuantReg.fit does not use the keyword arguments {names}, "
                "which are ignored. Unknown keyword arguments are deprecated "
                "and will raise a TypeError after statsmodels 0.18 is released.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        q = float_like(q, "q")
        if not 0 < q < 1:
            raise ValueError(f"q must be strictly between 0 and 1, got {q}")
        bandwidth_scale = string_like(
            bandwidth_scale, "bandwidth_scale", optional=True,
            options=("resid", "endog"), lower=False,
        )
        # TODO(0.18.0): remove "endog" and this warning; default to "resid"
        if bandwidth_scale is None:
            warnings.warn(
                "The kernel bandwidth of QuantReg is scaled by the standard "
                "deviation of the residuals since statsmodels 0.16.0, as in "
                "Koenker (2005). It used the standard deviation of endog, so "
                "the standard errors, bandwidth and sparsity can differ from "
                "earlier versions. Pass bandwidth_scale=\"resid\" to silence "
                "this warning, or bandwidth_scale=\"endog\" for the earlier "
                "bandwidth, which is deprecated and will be removed in "
                "statsmodels 0.18.0.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            bandwidth_scale = "resid"
        elif bandwidth_scale == "endog":
            warnings.warn(
                "bandwidth_scale=\"endog\" is deprecated and will be removed "
                "in statsmodels 0.18.0. The residuals give the scale used by "
                "Koenker (2005).",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        vcov, kernel, bandwidth = _check_kernel_cov_options(vcov, kernel, bandwidth)

        endog = self.endog
        exog = self.exog
        # Iterate on an orthonormal basis of the columns of exog. The cross
        # products of exog are numerically singular if a regressor is in
        # large units, and pinv then drops directions of the parameters.
        basis, to_params = ScaledLstsq(exog).orthonormal_basis()
        self.rank = basis.shape[1]
        self.df_model = float(self.rank - self.k_constant)
        self.df_resid = self.nobs - self.rank
        n_iter = 0
        xstar = basis

        beta = np.ones(exog.shape[1])
        # TODO: better start, initial beta is used only for convergence check

        # Note the following does not work yet,
        # the iteration loop always starts with OLS as initial beta
        # if start_params is not None:
        #    if len(start_params) != rank:
        #       raise ValueError('start_params has wrong length')
        #       beta = start_params
        #    else:
        #       # start with OLS
        #       beta = np.dot(np.linalg.pinv(exog), endog)

        diff = np.inf
        tol = 0.0
        cycle = False

        history = dict(params=[], mse=[])
        while n_iter < max_iter and diff > tol and not cycle:
            n_iter += 1
            beta0 = beta
            xtx = np.dot(xstar.T, basis)
            xty = np.dot(xstar.T, endog)
            beta = to_params @ np.dot(pinv(xtx), xty)
            resid = endog - np.dot(exog, beta)
            if n_iter == 1:
                # These are the OLS residuals. Their scale sets the unit of
                # the smallest residual and of the tolerance, which is 1 for
                # a scale between 10 and 1000.
                scale = _robust_scale(resid)
                top = np.max(np.abs(endog), initial=0.0)
                if scale <= 1e-10 * top:
                    # exact fit, the residuals are rounding errors
                    scale = top
                unit = max(min(scale / 10, 1.0), scale / 1000)
                clip, tol = 1e-6 * unit, p_tol * unit

            mask = np.abs(resid) < clip
            resid[mask] = ((resid[mask] >= 0) * 2 - 1) * clip
            resid = np.where(resid < 0, q * resid, (1 - q) * resid)
            resid = np.abs(resid)
            xstar = basis / resid[:, np.newaxis]
            # The first iteration is OLS, there is nothing to compare it with
            if n_iter > 1:
                # The parameter of a column in large units changes by little,
                # so the change of the fitted values is checked too
                step = beta - beta0
                diff = max(
                    np.max(np.abs(step), initial=0.0),
                    np.sqrt(np.mean(np.dot(exog, step) ** 2)),
                )
            history["params"].append(beta)
            history["mse"].append(np.mean(resid * resid))

            if (n_iter >= 300) and (n_iter % 100 == 0):
                # check for convergence circle, should not happen
                for ii in range(2, 10):
                    if np.all(beta == history["params"][-ii]):
                        cycle = True
                        warnings.warn(
                            "Convergence cycle detected",
                            ConvergenceWarning,
                            stacklevel=_stacklevel_outside_statsmodels(),
                        )
                        break

        if n_iter == max_iter:
            warnings.warn(
                "Maximum number of iterations (" + str(max_iter) + ") reached.",
                IterationLimitWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        e = endog - np.dot(exog, beta)
        cov, sparsity, h = _kernel_cov(
            exog, endog, e, q, vcov, kernel, bandwidth, bandwidth_scale
        )

        lfit = QuantRegResults(self, beta, normalized_cov_params=cov)
        # The covariance is that of the quantile regression estimator, not
        # the nonrobust OLS one
        lfit.cov_type = vcov
        lfit.cov_kwds = {"description": _VCOV_DESCRIPTIONS[vcov]}

        lfit.q = q
        lfit.iterations = n_iter
        lfit.sparsity = sparsity
        lfit.bandwidth = h
        lfit.history = history

        return RegressionResultsWrapper(lfit)


_VCOV_DESCRIPTIONS = {
    "robust": (
        "Standard errors are based on a kernel estimate of the density of the "
        "errors at each observation, which allows for heteroskedasticity."
    ),
    "iid": (
        "Standard errors assume that the errors are independent and "
        "identically distributed."
    ),
}


def _check_kernel_cov_options(vcov, kernel, bandwidth):
    """
    Validate the covariance options of QuantReg.fit and QuantRegSmoothed.fit

    Returns `vcov` as a string and `kernel` and `bandwidth` as functions.
    """
    vcov = string_like(vcov, "vcov", options=("robust", "iid"), lower=False)
    kernel = string_like(
        kernel, "kernel", options=("biw", "cos", "epa", "gau", "par"), lower=False
    )
    bandwidth = string_like(
        bandwidth,
        "bandwidth",
        options=("hsheather", "bofinger", "chamberlain"),
        lower=False,
    )
    bandwidths = {
        "hsheather": hall_sheather,
        "bofinger": bofinger,
        "chamberlain": chamberlain,
    }
    return vcov, kernels[kernel], bandwidths[bandwidth]


def _kernel_cov(
    exog, endog, resid, q, vcov, kernel, bandwidth, bandwidth_scale="resid"
):
    """
    Kernel estimate of the covariance of quantile regression parameters

    Parameters
    ----------
    exog : ndarray
        Explanatory variables, (nobs, k_params).
    endog : ndarray
        Response variable, (nobs,).
    resid : ndarray
        Residuals at the parameter estimate, (nobs,).
    q : float
        Quantile, strictly between 0 and 1.
    vcov : {"robust", "iid"}
        "robust" is the Powell (1991) sandwich, "iid" assumes iid errors.
    kernel : callable
        Kernel function, one of the values of ``kernels``.
    bandwidth : callable
        Bandwidth function, one of ``hall_sheather``, ``bofinger`` or
        ``chamberlain``.
    bandwidth_scale : {"resid", "endog"}, optional
        Standard deviation that, with the interquartile range of the
        residuals, converts the bandwidth to the scale of the residuals.
        ``"endog"`` is the deprecated bandwidth of ``QuantReg`` before 0.16.0.

    Returns
    -------
    cov : ndarray
        Covariance of the parameters, (k_params, k_params).
    sparsity : float
        Inverse of the kernel density estimate of the errors at zero.
    h : float
        Bandwidth on the scale of the residuals.
    """
    nobs = exog.shape[0]
    # Greene (2008, p.407) writes that Stata 6 uses this bandwidth:
    # h = 0.9 * np.std(e) / (nobs**0.2)
    # Instead, we calculate bandwidth as in Stata 12
    iqre = stats.scoreatpercentile(resid, 75) - stats.scoreatpercentile(resid, 25)
    h = bandwidth(nobs, q)
    # The sparsity is estimated from the quantiles q - h and q + h
    while q - h <= 0 or q + h >= 1:
        h /= 2
    # R uses sqrt(var(uhat)), with the n - 1 divisor
    sd = np.std(resid, ddof=1) if bandwidth_scale == "resid" else np.std(endog)
    h = min(sd, iqre / 1.34) * (norm.ppf(q + h) - norm.ppf(q - h))

    fhat0 = 1.0 / (nobs * h) * np.sum(kernel(resid / h))

    # The covariance of the parameters of an orthonormal basis of the columns
    # of exog is mapped to the parameters of exog, see QuantReg.fit
    basis, to_params = ScaledLstsq(exog).orthonormal_basis()

    if vcov == "robust":
        # Powell kernel sandwich: the density of the errors is estimated
        # at each observation, which allows it to depend on exog
        fhat = kernel(resid / h) / h
        xfx = np.dot(basis.T * fhat[np.newaxis, :], basis)
        if np.all(np.isfinite(xfx)):
            xfxi = pinv(xfx)
            cov = q * (1 - q) * xfxi @ np.dot(basis.T, basis) @ xfxi
        else:
            # bandwidth is not defined, e.g. in very small samples
            cov = np.full(xfx.shape, np.nan)
    else:  # vcov == "iid"
        cov = (1.0 / fhat0) ** 2 * q * (1 - q) * pinv(np.dot(basis.T, basis))

    cov = to_params @ cov @ to_params.T
    return cov, float(1.0 / fhat0), float(h)


def _parzen(u):
    z = np.where(
        np.abs(u) <= 0.5,
        4.0 / 3 - 8.0 * u**2 + 8.0 * np.abs(u) ** 3,
        8.0 * (1 - np.abs(u)) ** 3 / 3.0,
    )
    z[np.abs(u) > 1] = 0
    return z


kernels = {}
kernels["biw"] = lambda u: 15.0 / 16 * (1 - u**2) ** 2 * np.where(np.abs(u) <= 1, 1, 0)
kernels["cos"] = lambda u: np.where(np.abs(u) <= 0.5, 1 + np.cos(2 * np.pi * u), 0)
kernels["epa"] = lambda u: 3.0 / 4 * (1 - u**2) * np.where(np.abs(u) <= 1, 1, 0)
kernels["gau"] = norm.pdf
kernels["par"] = _parzen
# kernels['bet'] = lambda u: np.where(np.abs(u) <= 1, .75 * (1 - u) * (1 + u), 0)
# kernels['log'] = lambda u: logistic.pdf(u) * (1 - logistic.pdf(u))
# kernels['tri'] = lambda u: np.where(np.abs(u) <= 1, 1 - np.abs(u), 0)
# kernels['trw'] = lambda u: 35. / 32 * (1 - u**2)**3 * np.where(np.abs(u) <= 1, 1, 0)
# kernels['uni'] = lambda u: 1. / 2 * np.where(np.abs(u) <= 1, 1, 0)


@_returns_python_scalars
def hall_sheather(n, q, alpha=0.05):
    r"""
    Hall-Sheather bandwidth for the sparsity estimate

    Parameters
    ----------
    n : int
        The number of observations.
    q : float or array_like
        The quantile, strictly between 0 and 1.
    alpha : float, optional
        The significance level of the confidence intervals that the
        bandwidth is chosen for.

    Returns
    -------
    float or ndarray
        The bandwidth, on the probability scale. An ndarray if `q` is
        array_like.

    Notes
    -----
    The bandwidth is

    .. math::

       h = n^{-1/3} z_{1 - \alpha / 2}^{2/3}
           \left(\frac{1.5 \phi(z_q)^2}{2 z_q^2 + 1}\right)^{1/3}

    where :math:`z_p` is the :math:`p` quantile and :math:`\phi` the density
    of the standard normal distribution.

    References
    ----------
    Hall, P., and S. Sheather. (1988). On the distribution of the
    Studentized quantile. Journal of the Royal Statistical Society,
    Series B 50: 381-391.
    """
    z = norm.ppf(q)
    num = 1.5 * norm.pdf(z) ** 2.0
    den = 2.0 * z**2.0 + 1.0
    h = (
        n ** (-1.0 / 3)
        * norm.ppf(1.0 - alpha / 2.0) ** (2.0 / 3)
        * (num / den) ** (1.0 / 3)
    )
    return h


@_returns_python_scalars
def bofinger(n, q):
    r"""
    Bofinger bandwidth for the sparsity estimate

    Parameters
    ----------
    n : int
        The number of observations.
    q : float or array_like
        The quantile, strictly between 0 and 1.

    Returns
    -------
    float or ndarray
        The bandwidth, on the probability scale. An ndarray if `q` is
        array_like.

    Notes
    -----
    The bandwidth is

    .. math::

       h = n^{-1/5}
           \left(\frac{4.5 \phi(z_q)^4}{(2 z_q^2 + 1)^2}\right)^{1/5}

    where :math:`z_q` is the :math:`q` quantile and :math:`\phi` the density
    of the standard normal distribution.

    .. versionchanged:: 0.16.0

       The density is evaluated at :math:`z_q`. It was evaluated at
       :math:`2 z_q`, which gave a too small bandwidth for every `q` other
       than 0.5.

    References
    ----------
    Bofinger, E. (1975). Estimation of a density function using order
    statistics. Australian Journal of Statistics 17: 1-17.
    """
    num = 9.0 / 2 * norm.pdf(norm.ppf(q)) ** 4
    den = (2 * norm.ppf(q) ** 2 + 1) ** 2
    h = n ** (-1.0 / 5) * (num / den) ** (1.0 / 5)
    return h


@_returns_python_scalars
def chamberlain(n, q, alpha=0.05):
    r"""
    Chamberlain bandwidth for the sparsity estimate

    Parameters
    ----------
    n : int
        The number of observations.
    q : float or array_like
        The quantile, strictly between 0 and 1.
    alpha : float, optional
        The significance level of the confidence intervals that the
        bandwidth is chosen for.

    Returns
    -------
    float or ndarray
        The bandwidth, on the probability scale. An ndarray if `q` is
        array_like.

    Notes
    -----
    The bandwidth is

    .. math::

       h = z_{1 - \alpha / 2} \sqrt{q (1 - q) / n}

    where :math:`z_p` is the :math:`p` quantile of the standard normal
    distribution.

    References
    ----------
    Chamberlain, G. (1994). Quantile regression, censoring, and the
    structure of wages. In Advances in Econometrics, Vol. 1: Sixth World
    Congress, ed. C. A. Sims, 171-209. Cambridge: Cambridge University
    Press.
    """
    return norm.ppf(1 - alpha / 2) * np.sqrt(q * (1 - q) / n)


class QuantRegResults(RegressionResults):
    """Results instance for the QuantReg model"""

    @cache_readonly
    def prsquared(self):
        q = self.q
        endog = self.model.endog
        e = self.resid
        e = np.where(e < 0, (1 - q) * e, q * e)
        e = np.abs(e)
        ered = endog - stats.scoreatpercentile(endog, q * 100)
        ered = np.where(ered < 0, (1 - q) * ered, q * ered)
        ered = np.abs(ered)
        return 1 - np.sum(e) / np.sum(ered)

    def compare_f_test(self, restricted):
        """
        Not available for quantile regression

        The F test compares sums of squared residuals, which quantile
        regression does not minimize. Use ``wald_test`` or ``f_test``.

        .. versionchanged:: 0.16.0

           Raises NotImplementedError. It returned the F test of least squares
           applied to the quantile regression residuals.

        Parameters
        ----------
        restricted : RegressionResults
            Not used.

        Raises
        ------
        NotImplementedError
            Always.
        """
        raise NotImplementedError(
            "compare_f_test uses sums of squared residuals, which quantile "
            "regression does not minimize. Use wald_test or f_test."
        )

    @cache_writable()
    def scale(self):
        return 1.0

    @cache_readonly
    def bic(self):
        return np.nan

    @cache_readonly
    def aic(self):
        return np.nan

    @cache_readonly
    def llf(self):
        return np.nan

    @cache_readonly
    def rsquared(self):
        return np.nan

    @cache_readonly
    def rsquared_adj(self):
        return np.nan

    @cache_readonly
    def mse(self):
        return np.nan

    @cache_readonly
    def mse_model(self):
        return np.nan

    @cache_readonly
    def mse_total(self):
        return np.nan

    @cache_readonly
    def centered_tss(self):
        return np.nan

    @cache_readonly
    def uncentered_tss(self):
        return np.nan

    @cache_readonly
    def fvalue(self):
        # The F statistic of OLS does not apply to a pinball-loss fit, as
        # the overrides above. Without this, a cov_type other than
        # "nonrobust" would select the Wald form of RegressionResults.
        return np.nan

    @cache_readonly
    def HC0_se(self):
        raise NotImplementedError

    @cache_readonly
    def HC1_se(self):
        raise NotImplementedError

    @cache_readonly
    def HC2_se(self):
        raise NotImplementedError

    @cache_readonly
    def HC3_se(self):
        raise NotImplementedError

    def get_prediction(
        self, exog=None, transform=True, weights=None, row_labels=None, pred_kwds=None
    ):
        """
        Compute prediction results for the conditional quantile

        Parameters
        ----------
        exog : array_like, optional
            The values for which you want to predict. If None, the exog of the
            model is used.
        transform : bool, optional
            If the model was fit using a formula, pass exog through the
            formula. Default is True.
        weights : array_like, optional
            Only affect the variance of a new observation, which is NaN, see
            Notes. A scalar or one weight per row of `exog`.
        row_labels : array_like, optional
            Row labels of the prediction. The default is the index of `exog`
            if it has one.
        pred_kwds : dict, optional
            Keyword arguments for the predict method of the model.

        Returns
        -------
        PredictionResults
            The predicted quantile with its standard error and confidence
            interval.

        Notes
        -----
        A quantile regression does not estimate the variance of the errors, so
        it has no prediction interval for a new observation. ``var_resid`` and
        ``se_obs`` of the returned results, the interval of
        ``conf_int(obs=True)`` and the columns ``obs_ci_lower`` and
        ``obs_ci_upper`` of ``summary_frame`` are NaN. The quantile regressions
        for ``alpha / 2`` and ``1 - alpha / 2`` estimate the limits of an
        interval that covers a new observation with probability
        ``1 - alpha``.

        .. versionchanged:: 0.16.0

           The values for a new observation are NaN. They assumed an error
           variance of 1, whatever the units of endog.
        """
        res = super().get_prediction(
            exog=exog,
            transform=transform,
            weights=weights,
            row_labels=row_labels,
            pred_kwds=pred_kwds,
        )
        # scale is 1 in this class, it is not the variance of the errors
        res.var_resid = np.nan
        return res

    def summary(
            self,
            yname=None,
            xname=None,
            title=None,
            alpha=0.05
    ):
        """
        Summarize the Regression Results

        Parameters
        ----------
        yname : str, optional
            Default is `y`.
        xname : list of str, optional
            Names for the exogenous variables. Default is `var_##` where
            `##` is the 0-based index of the regressor. Must match the
            number of parameters in the model.
        title : str, optional
            Title for the top table. If not None, then this replaces the
            default title.
        alpha : float, optional
            Significance level for the confidence intervals.

        Returns
        -------
        Summary
            This holds the summary tables and text, which can be printed or
            converted to various output formats.

        See Also
        --------
        statsmodels.iolib.summary.Summary : class to hold summary results

        Notes
        -----
        .. versionchanged:: 0.16.0

           The method is "IRLS", iterated reweighted least squares. It was
           "Least Squares".
        """
        # Cache the data-dependent scalars computed below as a plain dict
        # (not cache_readonly) so that summary() keeps working after
        # remove_data() has cleared resid/model.exog and the like.
        cache = self.__dict__.setdefault("_summary_cache", {})

        def cached(key, compute):
            if key not in cache:
                cache[key] = compute()
            return cache[key]

        eigvals = cached("eigvals", lambda: self.eigenvals)
        condno = cached("condno", lambda: self.condition_number)
        prsquared = cached("prsquared", lambda: self.prsquared)

        top_left = [
            ("Dep. Variable:", None),
            ("Model:", None),
            ("Method:", ["IRLS"]),
            ("Date:", None),
            ("Time:", None),
        ]

        top_right = [
            ("Pseudo R-squared:", [f"{prsquared:#8.4g}"]),
            ("Bandwidth:", [f"{self.bandwidth:#8.4g}"]),
            ("Sparsity:", [f"{self.sparsity:#8.4g}"]),
            ("No. Observations:", None),
            ("Df Residuals:", None),
            ("Df Model:", None),
        ]

        if title is None:
            title = self.model.__class__.__name__ + " " + "Regression Results"

        # create summary table instance
        from statsmodels.iolib.summary import Summary

        smry = Summary()
        smry.add_table_2cols(
            self,
            gleft=top_left,
            gright=top_right,
            yname=yname,
            title=title,
        )
        smry.add_table_params(
            self, yname=yname, xname=xname, alpha=alpha, use_t=self.use_t
        )

        # add warnings/notes, added to text format only
        etext = []
        if eigvals[-1] < 1e-10:
            wstr = "The smallest eigenvalue is %6.3g. This might indicate "
            wstr += "that there are\n"
            wstr += "strong multicollinearity problems or that the design "
            wstr += "matrix is singular."
            wstr = wstr % eigvals[-1]
            etext.append(wstr)
        elif condno > 1000:  # TODO: what is recommended
            wstr = "The condition number is large, %6.3g. This might "
            wstr += "indicate that there are\n"
            wstr += "strong multicollinearity or other numerical "
            wstr += "problems."
            wstr = wstr % condno
            etext.append(wstr)

        if etext:
            smry.add_extra_txt(etext)

        return smry


def _robust_scale(resid):
    """
    Scale of the starting residuals that sets the units of ``gamma``

    The interquartile range divided by 1.349, the normalized median absolute
    deviation if that is zero, the standard deviation if both are zero, and 1
    if the residuals are constant.
    """
    scale = stats.iqr(resid) / 1.349
    if not scale > 0:
        scale = stats.median_abs_deviation(resid, scale="normal")
    if not scale > 0 and resid.shape[0] > 1:
        scale = np.std(resid, ddof=1)
    if not (scale > 0 and np.isfinite(scale)):
        scale = 1.0
    return scale


def _smoothed_check(u, q, gamma):
    """Huber-type smoothing of the check function, Chen (2007), eq. (2.3)"""
    return np.where(
        u > q * gamma,
        q * u - q**2 * gamma / 2,
        np.where(
            u < (q - 1) * gamma,
            (q - 1) * u - (q - 1) ** 2 * gamma / 2,
            u**2 / (2 * gamma),
        ),
    )


def _smoothed_check_deriv(u, q, gamma):
    return np.clip(u / gamma, q - 1, q)


def _smoothed_check_deriv2(u, q, gamma):
    return ((u >= (q - 1) * gamma) & (u <= q * gamma)) / gamma


def _majorization_decrease(resid, exog, q, eps=1e-6):
    """
    Decrease of the mean check loss that one majorization step still gives

    Half the squared norm of the score of the check loss, with residuals
    within `eps` of zero smoothed, in the metric of the quadratic majorizer of
    Hunter and Lange (2000). It is close to zero at the minimum, where the
    residuals that are zero get a large weight, and not where an optimizer
    stopped short of it.
    """
    weights = 0.5 / (np.abs(resid) + eps)
    score = exog.T @ (weights * resid + q - 0.5)
    step = pinv((exog.T * weights) @ exog) @ score
    return 0.5 * score @ step / resid.shape[0]


class QuantRegSmoothed(GenericLikelihoodModel):
    """
    Quantile regression with a smoothed check function

    The check function is replaced by the Huber-type function of Chen (2007),
    which is quadratic on ``[(q - 1) * gamma, q * gamma]`` and linear outside,
    and the smoothed objective is minimized with a generic optimizer. ``fit``
    shrinks ``gamma`` toward zero in stages, starting each stage from the
    previous estimate, so that the estimate approaches the quantile
    regression estimate.

    .. versionadded:: 0.16.0

    Parameters
    ----------
    endog : array_like
        Endogenous/response variable.
    exog : array_like
        Exogenous/explanatory variable(s).
    q : float, optional
        Quantile, strictly between 0 and 1.
    **kwargs
        Additional keyword arguments passed to ``GenericLikelihoodModel``.

    Notes
    -----
    The smoothed objective is not a likelihood, and its Hessian is singular
    once few residuals are inside the quadratic band. The covariance of the
    parameters is therefore the kernel estimate of ``QuantReg``, evaluated at
    the final estimate, and not the inverse Hessian.

    ``fit`` is converged if the mean check loss changed by at most 1e-6,
    relative, in the last stage, and if a majorization step (Hunter and Lange,
    2000) from the estimate cannot lower it by more than 1e-4, relative. The
    second condition detects an optimizer that stopped without reaching the
    minimum. The convergence flags of the optimizer in each stage are not
    used, because they compare the score with an absolute tolerance, and the
    objective is very curved for small ``gamma``.

    ``method="newton"`` usually fails: the Hessian of the smoothed objective
    only includes the residuals in the quadratic band, and it is singular once
    there are fewer of them than parameters.

    ``gamma_start`` and ``gamma_end`` of ``fit`` are relative to a robust
    scale of the starting residuals, the interquartile range divided by 1.349,
    so that their defaults do not depend on the units of endog. If the
    interquartile range is zero, for example because many values of endog are
    tied, the scale is the normalized median absolute deviation, then the
    standard deviation, and 1 if the starting residuals are constant.

    The bandwidth of the kernel covariance is scaled by the residuals, as in
    ``QuantReg.fit(bandwidth_scale="resid")``.

    The optimizer works on standardized data, the residuals of the starting
    values divided by their scale and an orthonormal basis of the columns of
    exog, so that the estimate does not depend on the units of endog and exog.
    ``mle_retvals`` and ``mle_settings`` of the results refer to this
    standardized problem.

    The smoothed objective is not a log-likelihood, so ``llf``, ``aic`` and
    ``bic`` of the results are NaN.

    References
    ----------
    * Chen, C. (2007). A finite smoothing algorithm for quantile regression.
      Journal of Computational and Graphical Statistics 16(1): 136-164.
    * Hunter, D. R. and Lange, K. (2000). Quantile regression via an MM
      algorithm. Journal of Computational and Graphical Statistics 9(1):
      60-77.
    * Powell, J. L. (1991). Estimation of monotonic regression models under
      quantile restrictions. In Nonparametric and Semiparametric Methods in
      Econometrics, ed. W. Barnett, J. Powell and G. Tauchen, 357-384.
      Cambridge: Cambridge University Press.
    """

    def __init__(self, endog, exog, q=0.5, **kwargs):
        q = float_like(q, "q")
        if not 0 < q < 1:
            raise ValueError(f"q must be strictly between 0 and 1, got {q}")
        # GenericLikelihoodModel needs arrays; keep pandas for the names
        if not isinstance(endog, (pd.Series, pd.DataFrame)):
            endog = array_like(endog, "endog")
        if not isinstance(exog, (pd.Series, pd.DataFrame)):
            exog = array_like(exog, "exog", ndim=2)
        super().__init__(endog, exog, **kwargs)
        self.q = q
        self.gamma = 1.0

    def initialize(self):
        super().initialize()
        # GenericLikelihoodModel assumes a constant, which makes the results
        # warn about df_model when exog has none
        rank = column_scaled_rank(self.exog)
        self.df_model = float(rank - self.k_constant)
        self.df_resid = float(self.exog.shape[0] - rank)

    def predict(self, params, exog=None, *args, **kwargs):
        """
        Predict the conditional quantile of endog

        Parameters
        ----------
        params : array_like
            Parameter vector.
        exog : array_like, optional
            Explanatory variables. The default is the exog of the model.
        *args
            Not used.
        **kwargs
            Not used.

        Returns
        -------
        ndarray
            Predicted quantiles, ``exog @ params``.
        """
        if exog is None:
            exog = self.exog
        return np.dot(_to_float(exog), params)

    def _resid(self, params):
        return self.endog - self.exog @ params

    def _check_loss(self, params):
        u = self._resid(params)
        return np.mean(np.where(u >= 0, self.q * u, (self.q - 1) * u))

    def loglikeobs(self, params):
        """
        Negative smoothed check function of each observation

        Parameters
        ----------
        params : ndarray
            Parameter vector.

        Returns
        -------
        ndarray
            Contribution of each observation to the objective, (nobs,).
        """
        return -_smoothed_check(self._resid(params), self.q, self.gamma)

    def score_obs(self, params, **kwds):
        """
        Derivative of ``loglikeobs`` with respect to the parameters

        Parameters
        ----------
        params : ndarray
            Parameter vector.
        **kwds
            Not used. Accepted for compatibility with
            ``GenericLikelihoodModel.score_obs``.

        Returns
        -------
        ndarray
            Score of each observation, (nobs, k_params).
        """
        psi = _smoothed_check_deriv(self._resid(params), self.q, self.gamma)
        return psi[:, None] * self.exog

    def score(self, params, *args, **kwargs):
        """
        Derivative of ``loglike`` with respect to the parameters

        Parameters
        ----------
        params : ndarray
            Parameter vector.
        *args
            Not used. ``LikelihoodModel.fit`` passes its ``args`` here.
        **kwargs
            Not used.

        Returns
        -------
        ndarray
            Score, (k_params,).
        """
        return self.score_obs(params).sum(0)

    def hessian(self, params):
        """
        Second derivative of ``loglike`` with respect to the parameters

        Parameters
        ----------
        params : ndarray
            Parameter vector.

        Returns
        -------
        ndarray
            Hessian, (k_params, k_params).
        """
        w = _smoothed_check_deriv2(self._resid(params), self.q, self.gamma)
        return -(self.exog.T * w) @ self.exog

    def fit(
        self,
        start_params=None,
        gamma_start=1.0,
        gamma_end=1e-6,
        shrink=4.0,
        vcov="robust",
        kernel="epa",
        bandwidth="hsheather",
        method="bfgs",
        maxiter=500,
        disp=False,
        **kwargs,
    ):
        """
        Fit the model, shrinking the smoothing parameter in stages

        Parameters
        ----------
        start_params : array_like, optional
            Starting values of the first stage. The default is the OLS
            estimate.
        gamma_start : float, optional
            Smoothing parameter of the first stage, relative to the scale of
            the starting residuals.
        gamma_end : float, optional
            Smoothing parameter of the last stage, relative to the scale of
            the starting residuals. Must not be larger than `gamma_start`.
        shrink : float, optional
            ``gamma`` is divided by `shrink` after each stage. Must be larger
            than 1.
        vcov : {"robust", "iid"}, optional
            Covariance of the parameters, as in ``QuantReg.fit``.
        kernel : {"biw", "cos", "epa", "gau", "par"}, optional
            Kernel of the density estimate, as in ``QuantReg.fit``.
        bandwidth : {"hsheather", "bofinger", "chamberlain"}, optional
            Bandwidth of the density estimate, as in ``QuantReg.fit``.
        method : str, optional
            Optimizer of each stage, see ``LikelihoodModel.fit``.
        maxiter : int, optional
            Maximum number of iterations of each stage.
        disp : bool, optional
            Set to True to print the convergence message of the optimizer in
            each stage. Default is False.
        **kwargs
            Additional keyword arguments passed to
            ``GenericLikelihoodModel.fit`` in each stage, for example the
            tolerances of the optimizer. ``skip_hessian``, ``cov_type``,
            ``cov_kwds`` and ``use_t`` are not accepted: the Hessian is not
            used, and the covariance of the parameters is set by `vcov`,
            `kernel` and `bandwidth`.

        Returns
        -------
        QuantRegSmoothedResults
            Results of the last stage with the kernel covariance, and
            additional ``q``, ``gamma`` (on the scale of endog), ``n_stages``,
            ``sparsity`` and ``bandwidth`` attributes.
        """
        # These would be passed twice or ignored, see the Parameters
        for name in ("skip_hessian", "cov_type", "cov_kwds", "use_t"):
            if name in kwargs:
                raise TypeError(
                    f"{name} is not an option of fit: the Hessian is not used "
                    "and the covariance of the parameters is set by vcov, "
                    "kernel and bandwidth"
                )
        vcov, kern, bw = _check_kernel_cov_options(vcov, kernel, bandwidth)
        gamma_start = float_like(gamma_start, "gamma_start")
        gamma_end = float_like(gamma_end, "gamma_end")
        shrink = float_like(shrink, "shrink")
        maxiter = int_like(maxiter, "maxiter")
        # A NaN or infinite value would never end the loop over the stages
        for name, value in (
            ("gamma_start", gamma_start),
            ("gamma_end", gamma_end),
            ("shrink", shrink),
        ):
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value}")
        if not 0 < gamma_end <= gamma_start:
            raise ValueError("gamma_end must be positive and at most gamma_start")
        if shrink <= 1:
            raise ValueError(f"shrink must be larger than 1, got {shrink}")
        if maxiter < 1:
            raise ValueError(f"maxiter must be positive, got {maxiter}")

        k_params = self.exog.shape[1]
        if start_params is None:
            start_params = np.linalg.lstsq(self.exog, self.endog, rcond=None)[0]
        params = array_like(
            start_params, "start_params", ndim=1, shape=(k_params,), dtype=float
        )
        if not np.all(np.isfinite(params)):
            raise ValueError("start_params must be finite")

        start = params
        scale = _robust_scale(self._resid(start))
        # The optimizer fails if the columns of exog or the parameters have
        # very different magnitudes, so it works on standardized data
        basis, to_params = ScaledLstsq(self.exog).orthonormal_basis()
        basis *= np.sqrt(basis.shape[0])
        to_params = to_params * (np.sqrt(basis.shape[0]) * scale)
        std_model = QuantRegSmoothed(self._resid(start) / scale, basis, q=self.q)
        coef = np.zeros(basis.shape[1])
        # The number of stages depends only on the arguments, so that rounding
        # in scale cannot add a stage on some platforms
        ratio = np.log(gamma_start / gamma_end) / np.log(shrink)
        n_stages = 1 + max(int(np.ceil(ratio - 1e-9)), 0)
        check_loss = std_model._check_loss(coef)
        for stage in range(n_stages):
            if stage == n_stages - 1:
                gamma = gamma_end
            else:
                gamma = gamma_start / shrink**stage
            std_model.gamma = gamma
            with warnings.catch_warnings():
                # convergence is checked after the last stage, see below
                warnings.simplefilter("ignore", ConvergenceWarning)
                res = super(QuantRegSmoothed, std_model).fit(
                    start_params=coef,
                    method=method,
                    maxiter=maxiter,
                    disp=disp,
                    skip_hessian=True,
                    **kwargs,
                )
            coef = res.params
            check_loss_prev, check_loss = check_loss, std_model._check_loss(coef)
        params = start + to_params @ coef
        self.gamma = gamma * scale

        # The optimizer's flags are not used, see Notes. A stable loss alone
        # also holds if the optimizer does not move. The loss of std_model is
        # zero for an exact fit, which the last term allows for.
        decrease = _majorization_decrease(
            std_model._resid(coef), std_model.exog, self.q
        )
        converged = bool(
            abs(check_loss - check_loss_prev) <= 1e-6 * check_loss
            and decrease <= 1e-4 * check_loss + 1e-6
        )
        if not converged:
            warnings.warn(
                "The smoothed quantile regression did not converge: the mean "
                "check loss changed by more than 1e-6 (relative) in the last "
                "stage, or it can be lowered by more than 1e-4 (relative). Use "
                "another method, or increase maxiter.",
                ConvergenceWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )

        cov, sparsity, h = _kernel_cov(
            self.exog,
            self.endog,
            self._resid(params),
            self.q,
            vcov,
            kern,
            bw,
            bandwidth_scale="resid",
        )
        mlefit = LikelihoodModelResults(self, params, normalized_cov_params=cov)
        mlefit.mle_retvals = dict(res.mle_retvals, converged=converged)
        mlefit.mle_settings = res.mle_settings
        mlefit.cov_type = vcov
        mlefit.cov_kwds = {"description": _VCOV_DESCRIPTIONS[vcov]}
        results = QuantRegSmoothedResults(self, mlefit)
        results.q = self.q
        results.gamma = float(self.gamma)
        results.n_stages = n_stages
        results.sparsity = sparsity
        results.bandwidth = h
        return QuantRegSmoothedResultsWrapper(results)


class QuantRegSmoothedResults(GenericLikelihoodModelResults):
    """
    Results of QuantRegSmoothed

    ``llf``, ``aic`` and ``bic`` are NaN, see ``QuantRegSmoothed``.
    """

    @cache_readonly
    def llf(self):
        """NaN, the objective is not a likelihood"""
        return np.nan

    @cache_readonly
    def aic(self):
        """NaN, the objective is not a likelihood"""
        return np.nan

    @cache_readonly
    def bic(self):
        """NaN, the objective is not a likelihood"""
        return np.nan

    def _no_likelihood_covariance(self):
        raise NotImplementedError(
            "The smoothed check function is not a log-likelihood, so its score "
            "and hessian do not give the covariance of the estimate. Use bse "
            "or cov_params()."
        )

    @property
    def covjac(self):
        """Not available, the objective is not a likelihood"""
        self._no_likelihood_covariance()

    @property
    def covjhj(self):
        """Not available, the objective is not a likelihood"""
        self._no_likelihood_covariance()

    @property
    def bsejac(self):
        """Not available, the objective is not a likelihood"""
        self._no_likelihood_covariance()

    @property
    def bsejhj(self):
        """Not available, the objective is not a likelihood"""
        self._no_likelihood_covariance()

    def summary(self, yname=None, xname=None, title=None, alpha=0.05):
        """
        Summarize the Regression Results

        Parameters
        ----------
        yname : str, optional
            Default is `y`.
        xname : list of str, optional
            Names for the exogenous variables. Default is `var_##` where
            `##` is the 0-based index of the regressor. Must match the
            number of parameters in the model.
        title : str, optional
            Title for the top table. If not None, then this replaces the
            default title.
        alpha : float, optional
            Significance level for the confidence intervals.

        Returns
        -------
        Summary
            This holds the summary tables and text, which can be printed or
            converted to various output formats.

        See Also
        --------
        statsmodels.iolib.summary.Summary : class to hold summary results
        """
        from statsmodels.iolib.summary import Summary

        top_left = [
            ("Dep. Variable:", None),
            ("Model:", None),
            ("Method:", ["Smoothed BFGS"]),
            ("Quantile:", [f"{self.q:#8.4g}"]),
            ("Stages:", [f"{self.n_stages}"]),
            ("Date:", None),
            ("Time:", None),
        ]
        top_right = [
            ("Bandwidth:", [f"{self.bandwidth:#8.4g}"]),
            ("Sparsity:", [f"{self.sparsity:#8.4g}"]),
            ("Converged:", [str(self.mle_retvals["converged"])]),
            ("No. Observations:", None),
            ("Df Residuals:", None),
            ("Df Model:", None),
        ]
        if title is None:
            title = self.model.__class__.__name__ + " " + "Regression Results"

        smry = Summary()
        smry.add_table_2cols(
            self, gleft=top_left, gright=top_right, yname=yname, title=title
        )
        smry.add_table_params(
            self, yname=yname, xname=xname, alpha=alpha, use_t=self.use_t
        )
        return smry


class QuantRegSmoothedResultsWrapper(RegressionResultsWrapper):
    pass


wrap.populate_wrapper(QuantRegSmoothedResultsWrapper, QuantRegSmoothedResults)
