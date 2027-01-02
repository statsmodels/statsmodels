"""
Univariate Kernel Density Estimators

References
----------
Racine, Jeff. (2008) "Nonparametric Econometrics: A Primer," Foundation and
    Trends in Econometrics: Vol 3: No 1, pp1-88.
    http://dx.doi.org/10.1561/0800000009

https://en.wikipedia.org/wiki/Kernel_%28statistics%29

Silverman, B.W.  Density Estimation for Statistics and Data Analysis.
"""

from __future__ import annotations

from statsmodels.compat.scipy import _mquantiles

from itertools import pairwise
from typing import NamedTuple
import warnings

import numpy as np
import pandas as pd
from scipy import integrate, optimize, special

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.base.covtype import _stacklevel_outside_statsmodels
from statsmodels.nonparametric import kde_kernels as kernels
from statsmodels.tools._decorators import cache_readonly
from statsmodels.tools._validation import (
    array_like,
    bool_like,
    float_like,
    match_by_labels,
    string_like,
)

from . import bandwidths
from .linbin import fast_linbin

# Kernels Switch for estimators

kernel_switch = dict(
    gau=kernels.Gaussian,
    epa=kernels.Epanechnikov,
    uni=kernels.Uniform,
    tri=kernels.Triangular,
    biw=kernels.Biweight,
    triw=kernels.Triweight,
    cos=kernels.Cosine,
    cos2=kernels.Cosine2,
    tric=kernels.Tricube,
)


def _kernel_cdf(kernel, z):
    """Evaluate the integrated standard kernel, with stable small tails."""
    kind = type(kernel)
    if kind is kernels.Gaussian:
        return special.ndtr(z)

    # All built-in kernels are symmetric. Evaluate the smaller tail first,
    # so a survival probability near the right boundary is not 1 - cdf.
    u = np.clip(1.0 - np.abs(z), 0.0, 1.0)
    if kind is kernels.Uniform:
        tail = 0.5 * u
    elif kind is kernels.Triangular:
        tail = 0.5 * u**2
    elif kind is kernels.Epanechnikov:
        t = 0.5 * u
        tail = t**2 * (3.0 - 2.0 * t)
    elif kind is kernels.Biweight:
        t = 0.5 * u
        tail = t**3 * (10.0 + t * (-15.0 + 6.0 * t))
    elif kind is kernels.Triweight:
        t = 0.5 * u
        tail = t**4 * (35.0 + t * (-84.0 + t * (70.0 - 20.0 * t)))
    elif kind is kernels.Cosine:
        tail = np.sin(np.pi * u / 4.0) ** 2
    elif kind is kernels.Cosine2:
        t = np.clip(0.5 - np.abs(z), 0.0, 0.5)
        angle = 2.0 * np.pi * t
        angle2 = angle**2
        # t - sin(2*pi*t)/(2*pi) loses its leading cubic term near zero.
        # The series through angle**12 has sub-roundoff truncation error
        # for angle < 0.1.
        series = (
            t
            * angle2
            * (
                1.0 / 6.0
                + angle2
                * (
                    -1.0 / 120.0
                    + angle2
                    * (
                        1.0 / 5040.0
                        + angle2
                        * (
                            -1.0 / 362880.0
                            + angle2 * (1.0 / 39916800.0 - angle2 / 6227020800.0)
                        )
                    )
                )
            )
        )
        tail = np.where(angle < 0.1, series, t - np.sin(angle) / (2.0 * np.pi))
    elif kind is kernels.Tricube:
        # Integral from -1 to -abs(z), expressed in the distance from
        # the support boundary. This avoids subtracting two nearly
        # equal primitive values when the tail is small.
        tail = (
            (70.0 / 81.0)
            * u**4
            * (
                27.0 / 4.0
                + u
                * (
                    -81.0 / 5.0
                    + u
                    * (
                        18.0
                        + u * (-81.0 / 7.0 + u * (9.0 / 2.0 + u * (-1.0 + u / 10.0)))
                    )
                )
            )
        )
    else:
        return None
    tail = np.clip(tail, 0.0, 0.5)
    return np.where(z > 0, 1.0 - tail, tail)


def _compensated_cumsum(values):
    """
    Cumulative sums of values from 0, to about one rounding error.

    The rounding error of each addition in cumsum is found exactly (TwoSum)
    and added back, since the error of cumsum grows with the index.
    """
    partial = np.cumsum(values)
    previous = np.r_[0.0, partial[:-1]]
    added = partial - previous
    error = (previous - (partial - added)) + (values - added)
    return np.r_[0.0, partial + np.cumsum(error)]


def _checkisfit(self):
    try:
        _ = self.density
    except Exception as exc:
        raise ValueError("Call fit to fit the density first") from exc


# The largest absolute seventh derivative of the standard normal density,
# |He_7(z) phi(z)| at z = 0.539
_GAUSSIAN_D7 = 14.18

# The largest absolute slope of each kernel with bandwidth 1. The density of
# the uniform kernel jumps.
_KERNEL_SLOPE = {
    kernels.Gaussian: 0.242,  # exp(-1 / 2) / sqrt(2 pi)
    kernels.Uniform: np.inf,
    kernels.Triangular: 1.0,
    kernels.Epanechnikov: 1.5,
    kernels.Biweight: 1.444,  # 15 / 4 * z * (1 - z**2) at z**2 = 1 / 3
    kernels.Triweight: 1.879,  # 105 / 16 * z * (1 - z**2)**2 at z**2 = 1 / 5
    kernels.Cosine: 1.234,  # pi**2 / 8
    kernels.Cosine2: 6.284,  # 2 pi
    kernels.Tricube: 1.737,  # 70 / 9 * u**2 * (1 - u**3)**2 at u**3 = 1 / 4
}


def _ppf_tolerance(scaled_density, target):
    """
    Tolerance of the cdf at a quantile.

    The quantile is within 1e-12 bandwidths of the root, to first order, or
    the cdf within 8 rounding errors of the target. scaled_density is the
    density times the bandwidth.
    """
    return 1e-12 * scaled_density + 8 * np.finfo(float).eps * target


# Kernel Density Estimator Class
class KDEUnivariate:
    """
    Univariate Kernel Density Estimator.

    Parameters
    ----------
    endog : array_like
        The variable for which the density estimate is desired, a 1-d array
        or a single column. It is converted to float.

    Attributes
    ----------
    endog : ndarray
        The data, a 1-d float array.
    density : ndarray
        The estimated density at the points of `support`. Set by `fit`.
    support : ndarray
        The equally spaced grid points at which the density is estimated.
        Set by `fit`.
    bw : float
        The bandwidth, including the factor `adjust`. Set by `fit`.
    bw_method : str
        The name of the bandwidth rule, or "user-given" for a bandwidth given
        as a number or callable. Set by `fit`.
    kernel : statsmodels.nonparametric.kde_kernels.CustomKernel
        The kernel instance of the class that ``kernel`` selects in `fit`,
        with bandwidth `bw` and the normalized weights, if any. Set by `fit`.

    Notes
    -----
    If cdf, sf, cumhazard, or entropy are computed, they are computed based on
    the definition of the kernel rather than the FFT approximation, even if
    the density is fit with FFT = True. cdf and sf are the weighted sums of
    the integrals of the kernels in closed form, and sf is not computed as
    1 - cdf, so that small probabilities in the right tail are kept.

    .. versionchanged:: 0.16.0

       cdf and sf are computed from the integrals of the kernels in closed
       form instead of by numerical integration of the density, which was
       slow and gave a cdf above 1 for the bounded kernels, so that
       cumhazard was nan in the right tail. cumhazard is inf where sf is 0,
       past the support of the kernels.

    `KDEUnivariate` is much faster than `KDEMultivariate`, due to its FFT-based
    implementation.  It should be preferred for univariate, continuous data.
    `KDEMultivariate` also supports mixed data.

    .. deprecated:: 0.16.0

       The bandwidth rules "scott", "silverman" and "normal_reference" of
       `fit` do not use `weights`. After statsmodels 0.18 is released, they
       will use the weighted standard deviation and interquartile range and
       the effective number of observations ``sum(weights)**2 /
       sum(weights**2)``, which gives the same bandwidth for equal weights.
       :func:`~statsmodels.nonparametric.bandwidths.select_bandwidth` with
       `weights` computes the weighted bandwidth now. Pass the bandwidth to
       silence the FutureWarning.

    See Also
    --------
    KDEMultivariate : Multivariate Kernel Density Estimator.
    kdensity : Kernel density estimator using direct evaluation.
    kdensityfft : Kernel density estimator using FFT, faster than kdensity
        for large nobs.

    Examples
    --------
    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> import matplotlib.pyplot as plt

    >>> nobs = 300
    >>> rng = np.random.default_rng(1234)
    >>> dens = sm.nonparametric.KDEUnivariate(rng.normal(size=nobs)).fit()
    >>> lines = plt.plot(dens.cdf)
    >>> plt.show()
    """

    def __init__(self, endog):
        # The index of endog, to which the weights of fit are matched
        self._endog_index = None
        if isinstance(endog, (pd.Series, pd.DataFrame)):
            self._endog_index = endog.index
        self.endog = array_like(endog, "endog", ndim=1, contiguous=True)

    def fit(
        self,
        kernel="gau",
        bw="normal_reference",
        fft=True,
        weights=None,
        gridsize=None,
        adjust=1,
        cut=3,
        clip=(-np.inf, np.inf),
    ):
        """
        Attach the density estimate to the KDEUnivariate class

        Parameters
        ----------
        kernel : str, optional
            The Kernel to be used. Choices are:

            - "biw" for biweight
            - "cos" for cosine, pi / 4 * cos(pi * u / 2) on [-1, 1]
            - "cos2" for cosine, 1 + cos(2 * pi * u) on [-1/2, 1/2]
            - "epa" for Epanechnikov
            - "gau" for Gaussian.
            - "tri" for triangular
            - "tric" for tricube
            - "triw" for triweight
            - "uni" for uniform

        bw : str, float, or callable, optional
            The bandwidth to use. Choices are:

            - "scott" - 1.059 * A * nobs ** (-1/5.), where A is
              `min(std(x, ddof=1), IQR/1.349)`, or the std if the IQR is 0
            - "silverman" - .9 * A * nobs ** (-1/5.), where A is
              `min(std(x, ddof=1), IQR/1.349)`, or the std if the IQR is 0
            - "normal_reference" - C * A * nobs ** (-1/5.), where C is
              calculated from the kernel. Equivalent (up to 2 dp) to the
              "scott" bandwidth for gaussian kernels. See bandwidths.py
            - If a float is given, its value is used as the bandwidth.
            - If a callable is given, its return value is used.
              The callable should take exactly two parameters, i.e.,
              fn(x, kern), and return a float, where:

              * x - the clipped input data
              * kern - the kernel instance used

        fft : bool, optional
            Whether or not to use FFT. FFT implementation is more
            computationally efficient. However, only the Gaussian kernel
            is implemented. If FFT is False, then a 'nobs' x 'gridsize'
            intermediate array is created. With FFT the density is
            computed from the data binned on a finer grid and interpolated
            onto `support`; see `kdensityfft`.

            .. versionchanged:: 0.16.0

               The FFT density had a bandwidth that was too large by the
               factor gridsize / (gridsize - 1) and added the kernel mass
               past one end of the grid at the other end. See
               `kdensityfft`.
        weights : array_like, optional
            Optional weights, a 1-d array or a single column. Only used if
            `fft` is False.

            .. versionchanged:: 0.16.0

               Weights in a single column are flattened; they gave a 2-d
               density and wrong values from `evaluate`. Weights with more
               than one column raise ``ValueError``.

            .. deprecated:: 0.16.0

               A Series `weights` is paired with the observations of
               `endog` by position, with a ``LabelMatchingWarning`` where
               matching it by label would change the result. After
               statsmodels 0.18 is released, its index is matched to the
               index of `endog`, as it is now with the option
               ``future.match_labels`` (see :ref:`labelled_inputs`).
        gridsize : int, optional
            The number of grid points. If None, max(nobs, 512) is used with
            FFT and max(nobs, 50) without. With FFT, the number is rounded up
            to the next power of 2.
        adjust : float, optional
            An adjustment factor for the bw. Bandwidth becomes bw * adjust.
        cut : float, optional
            Defines the length of the grid past the lowest and highest values
            of x so that the kernel goes to zero. The end points are
            ``min(x) - cut * adjust * bw`` and ``max(x) + cut * adjust * bw``.
        clip : tuple of float, optional
            Observations in `endog` that are outside of the open interval
            given by clip are dropped from the estimate, also from the
            results of `evaluate`, `cdf`, `sf`, `cumhazard`, `icdf` and
            `entropy`. `endog` itself is not changed.

            .. versionchanged:: 0.16.0

               `evaluate`, `cdf`, `sf`, `cumhazard`, `icdf` and `entropy`
               used all observations and weights, also those outside clip.

            .. deprecated:: 0.16.0

               The two bounds in a single column, an array of shape (2, 1),
               give a ``FutureWarning``. This will raise a ``ValueError`` in
               statsmodels 0.18.

        Returns
        -------
        KDEUnivariate
            The instance that was fit.
        """
        if isinstance(bw, str):
            self.bw_method = bw
        else:
            self.bw_method = "user-given"
            if not callable(bw):
                bw = float_like(bw, "bw")
                if not bw > 0:
                    raise ValueError(f"bw must be positive, got {bw}")
        # The weights are those of the observations of endog
        index = getattr(self, "_endog_index", None)
        if index is not None and len(index) != len(self.endog):
            index = None
        weights = match_by_labels(
            weights,
            names=["weights"],
            func="KDEUnivariate.fit",
            reference=index,
            reference_name="endog.index",
        ).arrays[0]
        weights = array_like(weights, "weights", ndim=1, optional=True)
        if np.shape(clip) == (2, 1):
            warnings.warn(
                "A column of two bounds as clip is deprecated and will raise a "
                "ValueError in statsmodels 0.18. It is flattened. Pass the "
                "pair (lower, upper).",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            clip = np.ravel(clip)
        clip = array_like(clip, "clip", shape=(2,))

        endog = self.endog

        if fft:
            if kernel != "gau":
                msg = "Only gaussian kernel is available for fft"
                raise NotImplementedError(msg)
            if weights is not None:
                msg = "Weights are not implemented for fft"
                raise NotImplementedError(msg)
            density, grid, bw = kdensityfft(
                endog,
                kernel=kernel,
                bw=bw,
                adjust=adjust,
                weights=weights,
                gridsize=gridsize,
                clip=clip,
                cut=cut,
                result_object=False,
            )
        else:
            density, grid, bw = kdensity(
                endog,
                kernel=kernel,
                bw=bw,
                adjust=adjust,
                weights=weights,
                gridsize=gridsize,
                clip=clip,
                cut=cut,
                result_object=False,
            )
        self.density = density
        self.support = grid
        self.bw = bw
        self.kernel = kernel_switch[kernel](h=bw)  # we instantiate twice,
        # should this passed to funcs?
        # put here to ensure empty cache after re-fit with new options
        # the observations outside clip get weight zero in the methods
        self._in_clip = (endog > clip[0]) & (endog < clip[1])
        if weights is not None or not self._in_clip.all():
            weights = self._in_clip if weights is None else weights * self._in_clip
            weights = weights / weights.sum()
        self.kernel.weights = weights
        self._cache = {}
        return self

    @cache_readonly
    def _cdf_sample(self):
        """Combine exactly repeated observations for probability evaluation."""
        endog = self.endog
        weights = self.kernel.weights
        if weights is not None:
            weights = np.asarray(weights, dtype=float)
        # Avoid a full-size sort for small or mostly distinct samples. This
        # only selects an evaluation path: observations are never approximated.
        probe_size = 256
        if len(endog) < probe_size:
            return endog, weights
        if len(np.unique(endog[:probe_size])) > probe_size // 2:
            return endog, weights
        # A repeated prefix alone need not represent the rest of the data.
        stride = max(1, len(endog) // probe_size)
        if len(np.unique(endog[::stride][:probe_size])) > probe_size // 2:
            return endog, weights
        if weights is None:
            values, counts = np.unique(endog, return_counts=True)
            return values, counts / len(endog)

        order = np.argsort(endog, kind="stable")
        sorted_endog = endog[order]
        starts = np.r_[0, np.flatnonzero(sorted_endog[1:] != sorted_endog[:-1]) + 1]
        # reduceat avoids the sequential accumulation error of bincount;
        # stable sorting preserves the order of weights within each value.
        masses = np.add.reduceat(weights[order], starts)
        return sorted_endog[starts], masses

    @cache_readonly
    def _probability_sample(self):
        """
        The sample for probabilities, in increasing order.

        Returns the observations, their masses (1 for each observation
        without weights), and the sums of the masses below and above each
        observation, so that ``below[-1]`` and ``above[0]`` are the total
        mass.
        """
        endog, weights = self._cdf_sample
        mass = np.ones(len(endog)) if weights is None else weights
        order = np.argsort(endog, kind="stable")
        endog, mass = endog[order], mass[order]
        below = _compensated_cumsum(mass)
        above = _compensated_cumsum(mass[::-1])[::-1]
        return endog, mass, below, above

    def _window_reach(self):
        """Distance beyond which the kernel is 0 and its integral 0 or 1."""
        kern = self.kernel
        # the integrated Gaussian kernel is exactly 0 and 1 in double
        # precision beyond about 37.7 standard deviations
        half_width = 40.0 if kern.domain is None else kern.domain[1]
        return half_width * kern.h

    def _kernel_sums(self, points, survival=False, density=False):
        """
        The cdf, or the sf, and the density at points.

        Only the observations within reach of a block of points are
        evaluated. Below the reach, the integrated kernel of an observation
        is exactly 1, so that its mass adds to the cdf, and above it to the
        sf. Requires one of the built-in kernels.

        Returns the cdf, or the sf if survival is True, and also the density
        if density is True. They are relative to the total mass, so that the
        cdf is exactly 1 above the reach of every observation, also where
        normalized weights sum to 1 plus or minus a rounding error.
        """
        kern = self.kernel
        endog, mass, below, above = self._probability_sample
        weighted = self._cdf_sample[1] is not None
        reach = self._window_reach()
        half_width = np.inf if kern.domain is None else kern.domain[1]
        points = np.asarray(points, dtype=float)
        order = np.argsort(points, kind="stable")
        sorted_points = points[order]
        first = np.searchsorted(endog, sorted_points - reach, side="right")
        stop = np.searchsorted(endog, sorted_points + reach, side="left")
        sums = np.empty(len(points))
        densities = np.empty(len(points))
        # A block of points is evaluated at the observations within reach of
        # any of them. Bound the evaluations in a block, and the observations
        # beyond the reach of a point to about a quarter of those within it. A
        # single point can itself have more observations than fit in a
        # block.
        max_elements = 1 << 18
        start = 0
        while start < len(points):
            low = first[start]
            own = stop[start] - low
            most = max_elements // max(own, 1) + 1
            widths = stop[start : start + most] - low
            sizes = np.arange(1, len(widths) + 1) * widths
            too_many = (sizes > max_elements) | (widths > own + own // 4 + 8)
            end = start + max(1, np.searchsorted(too_many, True))
            high = stop[end - 1]
            block = sorted_points[start:end, None]
            subtotal = np.zeros(end - start)
            dsubtotal = np.zeros(end - start)
            step = max(1, max_elements // (end - start))
            for obs_start in range(low, high, step):
                obs_stop = min(obs_start + step, high)
                z = (block - endog[None, obs_start:obs_stop]) / kern.h
                probabilities = _kernel_cdf(kern, -z if survival else z)
                if weighted:
                    probabilities *= mass[None, obs_start:obs_stop]
                subtotal += probabilities.sum(axis=1)
                if density:
                    values = np.where(np.abs(z) < half_width, kern(z), 0.0)
                    if weighted:
                        values *= mass[None, obs_start:obs_stop]
                    dsubtotal += values.sum(axis=1)
            if survival:
                sums[order[start:end]] = (above[high] + subtotal) / above[0]
            else:
                sums[order[start:end]] = (below[low] + subtotal) / below[-1]
            densities[order[start:end]] = dsubtotal / (below[-1] * kern.h)
            start = end
        if density:
            return sums, densities
        return sums

    def _evaluate_cdf(self, survival=False):
        """Sum integrated kernels without a full data-by-support array."""
        kern = self.kernel
        if _kernel_cdf(kern, np.empty(0)) is None:
            return None
        probabilities = self._kernel_sums(self.support, survival=survival)
        # a sum of masses can exceed the total by a rounding error
        return np.clip(probabilities, 0.0, 1.0)

    @cache_readonly
    def cdf(self):
        """
        Returns the cumulative distribution function evaluated at the support

        Note: Will not work if fit has not been called.
        """
        _checkisfit(self)
        probabilities = self._evaluate_cdf()
        if probabilities is not None:
            return probabilities
        kern = self.kernel
        if kern.domain is None:
            a = -np.inf
        else:
            # lowest point with a positive density, in the units of the data
            a = self.endog.min() + kern.domain[0] * kern.h
            a = min(a, self.support[0])

        def func(x, s):
            return np.squeeze(kern.density(s, x))

        support = self.support
        support = np.r_[a, support]
        gridsize = len(support)
        endog = self.endog
        probs = [
            integrate.quad(func, support[i - 1], support[i], args=endog)[0]
            for i in range(1, gridsize)
        ]
        return np.cumsum(probs)

    @cache_readonly
    def cumhazard(self):
        """
        Returns the cumulative hazard function evaluated at the support

        The cumulative hazard is ``-log(sf)``, inf where sf is 0.

        Note: Will not work if fit has not been called.
        """
        _checkisfit(self)
        with np.errstate(divide="ignore"):
            return -np.log(self.sf)

    @cache_readonly
    def sf(self):
        """
        Returns the survival function evaluated at the support

        Note: Will not work if fit has not been called.
        """
        _checkisfit(self)
        probabilities = self._evaluate_cdf(survival=True)
        if probabilities is not None:
            return probabilities
        return 1 - self.cdf

    @cache_readonly
    def entropy(self):
        """
        Returns the differential entropy evaluated at the support

        Returns
        -------
        float
            The estimated differential entropy.

        Notes
        -----
        Will not work if fit has not been called. 1e-12 is added to each
        density value to ensure that log(0) is not called. For unbounded
        kernels, integration is centered on the sample and scaled by the
        bandwidth so that quadrature can locate shifted or narrow densities.
        Integration intervals near the observations also locate separated
        kernel components. Both infinite tails are retained.

        .. versionchanged:: 0.16.0

            ``entropy`` used to return about 0 for data far from zero or
            with a narrow bandwidth. It now returns the entropy of the
            estimated density.
        """
        _checkisfit(self)

        def entr(x, s):
            pdf = kern.density(s, scale * x)
            return np.squeeze(pdf * np.log(pdf + 1e-12))

        kern = self.kernel
        endog = self.endog

        if kern.domain is not None:
            # the density is positive only within the kernel domain around
            # the observations, in the units of the data
            limits = [
                endog.min() + kern.domain[0] * kern.h,
                endog.max() + kern.domain[1] * kern.h,
            ]
            scale = 1
        else:
            # Center and scale the integration variable so quadrature can find
            # shifted or narrow densities for unbounded kernels.
            endog = endog - endog.mean()
            scale = kern.h
            # Group dense observations into bandwidth-sized cells to limit
            # breakpoints while preserving intervals near separated modes.
            cells = np.unique(np.floor(endog / scale))
            # Eight bandwidths contain nearly all Gaussian mass. These
            # breakpoints guide quadrature without truncating infinite tails.
            points = np.unique(cells[:, None] + [-8, -1, 0, 1, 2, 9])
            limits = np.r_[-np.inf, points, np.inf]
        return -scale * sum(
            integrate.quad(entr, a, b, args=(endog,))[0]
            for a, b in pairwise(limits)
        )

    @cache_readonly
    def icdf(self):
        """
        Inverse Cumulative Distribution (Quantile) Function

        Note: Will not work if fit has not been called. Returns the sample
        quantiles of `endog` at the probabilities
        ``np.linspace(0, 1, len(density))``, with the same plotting positions
        as `scipy.stats.mstats.mquantiles` (alphap=0.4, betap=0.4). These are
        not the quantiles of the estimated density, which `ppf` returns.

        .. deprecated:: 0.16.0

           The sample quantiles do not depend on the kernel, the bandwidth
           or the weights. After statsmodels 0.18 is released, icdf will
           return the quantiles of the estimate at the same probabilities,
           the inverse of `cdf`. ``ppf(np.linspace(0, 1, len(density)))``
           returns them now.
        """
        _checkisfit(self)
        warnings.warn(
            "icdf returns the sample quantiles of endog, which do not depend "
            "on the kernel, the bandwidth or the weights. After statsmodels "
            "0.18 is released, it will return the quantiles of the estimate, "
            "the inverse of cdf, at the same probabilities. "
            "ppf(np.linspace(0, 1, len(density))) returns them now.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        gridsize = len(self.density)

        endog = self.endog[self._in_clip]
        return _mquantiles(endog, np.linspace(0, 1, gridsize))

    def _invert_grid_cdf(self, target, interval):
        """
        Invert an interpolation of the cdf on the grid.

        Returns the roots of the polynomial of degree 7 through the cdf at 8
        consecutive points of support, whether they are in the interval
        ``support[interval], support[interval + 1]``, and whether they are
        quantiles.

        For the Gaussian kernel, the polynomial differs from the cdf by at
        most ``|prod(u - k)| * (step / h)**8 / 8! * max|phi_7|``, where u is
        the position in grid steps from the first of the points, k = 0, ...,
        7, h the bandwidth and max|phi_7| < 14.18 the largest absolute
        seventh derivative of the standard normal density. A root is a
        quantile where this bound and the residual are within the tolerance
        of ppf. The cdf of the other kernels has kinks, so that the roots are
        only starting points.
        """
        support, grid_cdf = self.support, self.cdf
        h = self.kernel.h
        step = support[1] - support[0]
        first = np.clip(interval - 3, 0, len(support) - 8)
        values = grid_cdf[first[:, None] + np.arange(8)]
        # forward differences of orders 0, ..., 7 at the first point
        differences = [values[:, 0]]
        for _ in range(7):
            values = np.diff(values, axis=1)
            differences.append(values[:, 0])

        def polynomial(u):
            value, slope = differences[0].copy(), np.zeros_like(u)
            coef, dcoef = np.ones_like(u), np.zeros_like(u)
            for k in range(1, 8):
                dcoef = (dcoef * (u - k + 1) + coef) / k
                coef = coef * (u - k + 1) / k
                value += coef * differences[k]
                slope += dcoef * differences[k]
            return value, slope

        low = (interval - first).astype(float)
        cdf_low = grid_cdf[interval]
        u = low + (target - cdf_low) / (grid_cdf[interval + 1] - cdf_low)
        with np.errstate(divide="ignore", invalid="ignore"):
            for _ in range(5):
                value, slope = polynomial(u)
                u = u - (value - target) / slope
            value, slope = polynomial(u)
        within = (u >= low) & (u <= low + 1) & (slope > 0)
        # from the nearest points of support, since the difference of two of
        # them is the step only up to a rounding error of the points
        roots = support[interval] + (u - low) * (
            support[interval + 1] - support[interval]
        )
        if type(self.kernel) is not kernels.Gaussian:
            return roots, within, np.zeros_like(within)
        omega = np.prod(np.abs(u[:, None] - np.arange(8)), axis=1)
        bound = omega * (step / h) ** 8 / 40320.0 * _GAUSSIAN_D7
        # The cdf values are within about a rounding error of the cdf, at
        # most eps times the last of them. The interpolation amplifies errors
        # of the values by at most its Lebesgue constant, the largest sum of
        # the absolute values of the Lagrange basis polynomials, which is
        # 1.49 between the middle two of the 8 points and 6.93 between the
        # first or the last two. The differences of the values are smaller
        # than the values, and so are the rounding errors of the differences.
        rounding = 8 * np.finfo(float).eps * grid_cdf[first + 7]
        tolerance = _ppf_tolerance(h * slope / step, target)
        error = bound + rounding + np.abs(value - target)
        return roots, within, within & (error <= tolerance)

    def ppf(self, q):
        """
        The quantile function, the inverse of the cdf of the estimate

        Parameters
        ----------
        q : array_like
            The probabilities, between 0 and 1.

        Returns
        -------
        {float, ndarray}
            The quantiles, with the shape of `q`.

        Notes
        -----
        Will not work if fit has not been called. Requires one of the
        built-in kernels.

        The quantile of a probability q strictly between 0 and 1 is a root of
        cdf(x) = q, where the cdf is the weighted sum of the integrated
        kernels, as in `cdf`. The root is within about 1e-12 bandwidths, or
        the cdf at the root within a few rounding errors of q.

        The search starts from the root of the polynomial of degree 7 that
        interpolates `cdf` at 8 points of `support` around q, or from the
        linear interpolation with fewer than 8 points. For the Gaussian
        kernel, this root is the quantile where a bound of the error of the
        interpolation is within the tolerance, as it is on the default grid.
        Otherwise Newton steps on the cdf, with the density as the
        derivative, refine the start. A step is the last where a bound of the
        error of the cdf after it, from the largest slope of the kernel, is
        within the tolerance. Where a Newton step leaves the interval of
        `support` that encloses the root, where the density is 0, or where
        three steps do not converge, Brent's method finds the root in that
        interval. Where the cdf is q on an interval, between groups of
        observations that are further apart than the support of the kernel,
        the quantile is a point of that interval.

        As for the continuous distributions in `scipy.stats`, the quantiles
        of 0 and 1 are the ends of the support of the estimate: the lowest
        and the highest observation with a positive weight, minus and plus
        the bandwidth times the half width of the kernel, or -inf and inf
        for the Gaussian kernel.

        Unlike `icdf`, the quantiles depend on the kernel, the bandwidth
        and the weights.

        .. versionadded:: 0.16.0
        """
        _checkisfit(self)
        q = array_like(q, "q", mindim=0)
        if not np.all((q >= 0) & (q <= 1)):
            raise ValueError("q must be between 0 and 1")
        kern = self.kernel
        if _kernel_cdf(kern, np.empty(0)) is None:
            raise NotImplementedError("ppf requires one of the built-in kernels")
        endog, mass, _, _ = self._probability_sample
        positive = endog[mass > 0]
        if kern.domain is None:
            lower, upper = -np.inf, np.inf
        else:
            lower = positive[0] + kern.domain[0] * kern.h
            upper = positive[-1] + kern.domain[1] * kern.h
        prob = q.reshape(-1)
        quantiles = np.where(prob == 0, lower, upper)
        inner = np.flatnonzero((prob > 0) & (prob < 1))
        if inner.size:
            # The cdf is relative to the total mass, which can differ from 1
            # by a rounding error, so that every probability below 1 has a
            # root.
            target = prob[inner]
            quantiles[inner] = self._invert_cdf(target, positive[0], positive[-1])
        # Newton steps and brentq can stop within their tolerance outside
        # the support. clip returns a scalar for a 0-d q.
        return np.clip(quantiles.reshape(q.shape), lower, upper)

    def _invert_cdf(self, target, lowest, highest):
        """Points where the cdf is target, between 0 and 1."""
        h = self.kernel.h
        support, grid_cdf = self.support, self.cdf
        gridsize = len(support)
        # a bandwidth beyond the reach of the kernels, so that rounding cannot
        # put an observation within it
        reach = self._window_reach()
        below, above = lowest - reach - h, highest + reach + h
        # the first point of support with a cdf of at least target
        j = np.searchsorted(grid_cdf, target)
        left = np.where(j > 0, support[np.maximum(j - 1, 0)], below)
        right = np.where(j < gridsize, support[np.minimum(j, gridsize - 1)], above)
        cdf_left = grid_cdf[np.maximum(j - 1, 0)]
        cdf_right = grid_cdf[np.minimum(j, gridsize - 1)]
        # inside the grid, cdf_left < target <= cdf_right
        inside = (j > 0) & (j < gridsize)
        with np.errstate(divide="ignore", invalid="ignore"):
            fraction = (target - cdf_left) / (cdf_right - cdf_left)
        x = np.where(inside, left + fraction * (right - left), np.where(j, left, right))

        done = np.zeros(len(target), dtype=bool)
        if gridsize >= 8:
            idx = np.flatnonzero(inside)
            roots, within, accept = self._invert_grid_cdf(target[idx], j[idx] - 1)
            x[idx[within]] = roots[within]
            done[idx[accept]] = True

        # Newton steps that stay inside the interval that encloses the root.
        # By Taylor's theorem, the cdf after a step of size d differs from
        # the target by at most lipschitz * d**2 / 2, where lipschitz bounds
        # the slope of the density.
        lipschitz = _KERNEL_SLOPE[type(self.kernel)] / h**2
        todo = np.flatnonzero(~done)
        for _ in range(3):
            if not todo.size:
                break
            cdf, density = self._kernel_sums(x[todo], density=True)
            residual = cdf - target[todo]
            tolerance = _ppf_tolerance(h * density, target[todo])
            converged = np.abs(residual) <= tolerance
            done[todo[converged]] = True
            left[todo] = np.where(residual < 0, x[todo], left[todo])
            right[todo] = np.where(residual > 0, x[todo], right[todo])
            with np.errstate(divide="ignore", invalid="ignore"):
                step = residual / density
                settled = 0.5 * lipschitz * step**2 <= tolerance
            newton = x[todo] - step
            keep = ~converged & (newton > left[todo]) & (newton < right[todo])
            x[todo[keep]] = newton[keep]
            done[todo[keep & settled]] = True
            todo = todo[keep & ~settled]

        def excess(point, level):
            return self._kernel_sums(np.array([point]))[0] - level

        for i in np.flatnonzero(~done):
            a, b = left[i], right[i]
            # the interval from the grid can miss the root by a rounding error
            if excess(a, target[i]) >= 0:
                a = below
            if excess(b, target[i]) < 0:
                b = above
            x[i] = optimize.brentq(excess, a, b, args=(target[i],), xtol=1e-12 * h)
        return x

    def evaluate(self, point):
        """
        Evaluate density at a point or points

        Parameters
        ----------
        point : float or array_like
            Point(s) at which to evaluate the density.

        Returns
        -------
        ndarray
            The estimated density at each point, a 1-d array also for a
            single point.
        """
        _checkisfit(self)
        return self.kernel.density(self.endog, point)


# Kernel Density Estimator Functions
class KDEResult(NamedTuple):
    """
    Result of :func:`kdensity` and :func:`kdensityfft`.

    Parameters
    ----------
    density : ndarray
        The densities estimated at the grid points.
    grid : ndarray
        The grid points at which the density is estimated. Always
        populated, since the grid is computed regardless of ``retgrid``.
    bw : float
        The bandwidth used in the estimation.
    """

    density: np.ndarray
    grid: np.ndarray
    bw: float


def _warn_unweighted_bandwidth(bw):
    warnings.warn(
        f"The bandwidth rule {bw!r} ignores the weights. After statsmodels "
        "0.18 is released, it will use the weighted standard deviation and "
        "interquartile range and the effective number of observations "
        "sum(weights)**2 / sum(weights**2). Pass the bandwidth to silence "
        "this warning: select_bandwidth(x, rule, kernel, weights=weights) "
        "from statsmodels.nonparametric.bandwidths gives the weighted "
        "bandwidth, and select_bandwidth(x, rule, kernel) the current one, "
        "with x and weights inside clip and an instance of the kernel.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )


def kdensity(
    x,
    kernel="gau",
    bw="normal_reference",
    weights=None,
    gridsize=None,
    adjust=1,
    clip=(-np.inf, np.inf),
    cut=3,
    retgrid=True,
    *,
    result_object: bool | None = None,
):
    """
    Rosenblatt-Parzen univariate kernel density estimator

    Parameters
    ----------
    x : array_like
        The variable for which the density estimate is desired, a 1-d array
        or a single column.
    kernel : str, optional
        The Kernel to be used. Choices are:

        - "biw" for biweight
        - "cos" for cosine, pi / 4 * cos(pi * u / 2) on [-1, 1]
        - "cos2" for cosine, 1 + cos(2 * pi * u) on [-1/2, 1/2]
        - "epa" for Epanechnikov
        - "gau" for Gaussian.
        - "tri" for triangular
        - "tric" for tricube
        - "triw" for triweight
        - "uni" for uniform

    bw : str, float, or callable, optional
        The bandwidth to use. Choices are:

        - "scott" - 1.059 * A * nobs ** (-1/5.), where A is
          `min(std(x, ddof=1), IQR/1.349)`, or the std if the IQR is 0
        - "silverman" - .9 * A * nobs ** (-1/5.), where A is
          `min(std(x, ddof=1), IQR/1.349)`, or the std if the IQR is 0
        - "normal_reference" - C * A * nobs ** (-1/5.), where C is
          calculated from the kernel. Equivalent (up to 2 dp) to the
          "scott" bandwidth for gaussian kernels. See bandwidths.py
        - If a float is given, its value is used as the bandwidth.
        - If a callable is given, its return value is used.
          The callable should take exactly two parameters, i.e.,
          fn(x, kern), and return a float, where:

          * x - the clipped input data
          * kern - the kernel instance used

    weights : array_like, optional
        Optional weights, a 1-d array or a single column. If the x value is
        clipped, then this weight is also dropped.

        .. versionchanged:: 0.16.0

           Weights in a single column are flattened; they gave a 2-d
           density. Weights with more than one column raise ``ValueError``.
    gridsize : int, optional
        If gridsize is None, max(len(x), 50) is used.
    adjust : float, optional
        An adjustment factor for the bw. Bandwidth becomes bw * adjust.
    clip : tuple of float, optional
        Observations in x that are outside of the open interval given by clip
        are dropped. The number of observations in x is then shortened.
    cut : float, optional
        Defines the length of the grid past the lowest and highest values of x
        so that the kernel goes to zero. The end points are
        ``min(x) - cut * bw`` and ``max(x) + cut * bw``, where bw includes
        the factor `adjust`.
    retgrid : bool, optional
        Whether or not to return the grid over which the density is estimated.
    result_object : bool, optional
        Flag controlling whether a ``KDEResult`` NamedTuple is returned.
        When ``retgrid`` is True (the default) a ``KDEResult`` is always
        returned; it holds the same three elements as the legacy
        ``(density, grid, bw)`` tuple, so it unpacks and indexes
        identically. When ``retgrid=False`` the legacy ``(density, bw)``
        tuple is returned unless ``result_object=True``.

        .. deprecated:: 0.15.0

            When ``retgrid=False``, in release 0.17.0 or after July 2027,
            whichever is later, the default will change to return a
            ``KDEResult`` rather than a ``(density, bw)`` tuple. Set
            ``result_object=True`` to opt in now, or
            ``result_object=False`` to silence the warning and keep the
            current return type. ``KDEResult`` will be mandatory in 0.18
            or after July 2028, whichever is later.

    Returns
    -------
    KDEResult
        If ``result_object=True``, a NamedTuple with fields ``density``,
        ``grid``, and ``bw``. ``grid`` is always populated, including when
        ``retgrid=False``, because it is computed regardless. See
        :class:`~statsmodels.nonparametric.kde.KDEResult`.

    Otherwise (the deprecated default), a plain tuple made up of:

    density : ndarray
        The densities estimated at the grid points.
    grid : ndarray, optional
        The grid points at which the density is estimated. Only returned
        if `retgrid` is True.
    bw : float
        The bandwidth that was used.

    Notes
    -----
    Creates an intermediate (`gridsize` x `nobs`) array. Use FFT for a more
    computationally efficient version.

    .. deprecated:: 0.16.0

       The bandwidth rules "scott", "silverman" and "normal_reference" do
       not use `weights`. After statsmodels 0.18 is released, they will use
       the weighted standard deviation and interquartile range and the
       effective number of observations ``sum(weights)**2 /
       sum(weights**2)``, which gives the same bandwidth for equal weights.
       :func:`~statsmodels.nonparametric.bandwidths.select_bandwidth` with
       `weights` computes the weighted bandwidth now. Pass the bandwidth to
       silence the FutureWarning.
    """
    result_object = bool_like(result_object, "result_object", optional=True)
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[:, None]
    clip_x = np.logical_and(x > clip[0], x < clip[1])
    x = x[clip_x]

    nobs = len(x)  # after trim

    if gridsize is None:
        gridsize = max(nobs, 50)  # do not need to resize if no FFT

        # handle weights
    if weights is None:
        weights = np.ones(nobs)
        q = nobs
    else:
        weights = array_like(weights, "weights", ndim=1)

        if len(weights) != len(clip_x):
            msg = "The length of the weights must be the same as the given x."
            raise ValueError(msg)
        weights = weights[clip_x.squeeze()]
        q = weights.sum()

    # Get kernel object corresponding to selection
    kern = kernel_switch[kernel]()

    if callable(bw):
        bw = float(bw(x, kern))
        # user passed a callable custom bandwidth function
    elif isinstance(bw, str):
        if weights.size and np.any(weights != weights[0]):
            _warn_unweighted_bandwidth(bw)
        bw = bandwidths.select_bandwidth(x, bw, kern)
        # will cross-val fit this pattern?
    else:
        bw = float_like(bw, "bw")

    bw *= adjust

    a = np.min(x, axis=0) - cut * bw
    b = np.max(x, axis=0) + cut * bw
    grid = np.linspace(a, b, gridsize)

    k = (x.T - grid[:, None]) / bw  # uses broadcasting to make a gridsize x nobs

    # set kernel bandwidth
    kern.seth(bw)

    # truncate to domain
    if kern.domain is not None:  # will not work for piecewise kernels like parzen
        z_lo, z_high = kern.domain
        domain_mask = (k < z_lo) | (k > z_high)
        k = kern(k)  # estimate density
        k[domain_mask] = 0
    else:
        k = kern(k)  # estimate density

    k[k < 0] = 0  # get rid of any negative values, do we need this?

    dens = np.dot(k, weights) / (q * bw)

    # With retgrid=True (the default) KDEResult has exactly the same length
    # and contents as the legacy (density, grid, bw) tuple, so it is adopted
    # with no deprecation.  Only retgrid=False changes shape, from a 2-tuple
    # to the 3-field KDEResult, so that is the only path that warns.
    if result_object is None and not retgrid:
        warnings.warn(
            "kdensity currently returns a plain (density, bw) tuple when "
            "retgrid=False. In release 0.17 or after July 2027, whichever "
            "is later, the default behavior will switch to always "
            "returning a KDEResult NamedTuple, which also carries the "
            "grid. Set result_object=True to switch now, or "
            "result_object=False to keep the current behavior and "
            "silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    if result_object or retgrid:
        # `grid` is always computed, so it is returned even when
        # retgrid=False rather than being None-filled.
        return KDEResult(dens, grid, bw)
    return dens, bw


def kdensityfft(
    x,
    kernel="gau",
    bw="normal_reference",
    weights=None,
    gridsize=None,
    adjust=1,
    clip=(-np.inf, np.inf),
    cut=3,
    retgrid=True,
    *,
    result_object: bool | None = None,
):
    """
    Rosenblatt-Parzen univariate kernel density estimator

    Parameters
    ----------
    x : array_like
        The variable for which the density estimate is desired, a 1-d array
        or a single column.
    kernel : str, optional
        The kernel. Only the Gaussian kernel, "gau" (the default), is
        implemented.

        .. deprecated:: 0.16.0

           The other kernels, "biw", "cos", "cos2", "epa", "tri", "tric",
           "triw" and "uni", are only used to select the bandwidth, and the
           density is the Gaussian kernel density estimate with that
           bandwidth. They emit a FutureWarning and will raise
           NotImplementedError after statsmodels 0.18 is released.
    bw : str, float, or callable, optional
        The bandwidth to use. Choices are:

        - "scott" - 1.059 * A * nobs ** (-1/5.), where A is
          `min(std(x, ddof=1), IQR/1.349)`, or the std if the IQR is 0
        - "silverman" - .9 * A * nobs ** (-1/5.), where A is
          `min(std(x, ddof=1), IQR/1.349)`, or the std if the IQR is 0
        - "normal_reference" - C * A * nobs ** (-1/5.), where C is
          calculated from the kernel. Equivalent (up to 2 dp) to the
          "scott" bandwidth for gaussian kernels. See bandwidths.py
        - If a float is given, its value is used as the bandwidth.
        - If a callable is given, its return value is used.
          The callable should take exactly two parameters, i.e.,
          fn(x, kern), and return a float, where:

          * x - the clipped input data
          * kern - the kernel instance used

    weights : array_like, optional
        Not implemented. Must be None.

        .. deprecated:: 0.16.0

           Weights are ignored, and the density is the unweighted estimate.
           Passing weights emits a FutureWarning and will raise
           NotImplementedError after statsmodels 0.18 is released.
    gridsize : int, optional
        If gridsize is None, max(len(x), 512) is used. Note that the provided
        number is rounded up to the next highest power of 2.
    adjust : float, optional
        An adjustment factor for the bw. Bandwidth becomes bw * adjust.
    clip : tuple of float, optional
        Observations in x that are outside of the open interval given by clip
        are dropped. The number of observations in x is then shortened.
    cut : float, optional
        Defines the length of the grid past the lowest and highest values of x
        so that the kernel goes to zero. The end points are
        ``min(x) - cut * bw`` and ``max(x) + cut * bw``, where bw includes
        the factor `adjust`.
    retgrid : bool, optional
        Whether or not to return the grid over which the density is estimated.
    result_object : bool, optional
        Flag controlling whether a ``KDEResult`` NamedTuple is returned.
        When ``retgrid`` is True (the default) a ``KDEResult`` is always
        returned; it holds the same three elements as the legacy
        ``(density, grid, bw)`` tuple, so it unpacks and indexes
        identically. When ``retgrid=False`` the legacy ``(density, bw)``
        tuple is returned unless ``result_object=True``.

        .. deprecated:: 0.15.0

            When ``retgrid=False``, in release 0.17.0 or after July 2027,
            whichever is later, the default will change to return a
            ``KDEResult`` rather than a ``(density, bw)`` tuple. Set
            ``result_object=True`` to opt in now, or
            ``result_object=False`` to silence the warning and keep the
            current return type. ``KDEResult`` will be mandatory in 0.18
            or after July 2028, whichever is later.

    Returns
    -------
    KDEResult
        If ``result_object=True``, a NamedTuple with fields ``density``,
        ``grid``, and ``bw``. ``grid`` is always populated, including when
        ``retgrid=False``, because it is computed regardless. See
        :class:`~statsmodels.nonparametric.kde.KDEResult`.

    Otherwise (the deprecated default), a plain tuple made up of:

    density : ndarray
        The densities estimated at the grid points.
    grid : ndarray, optional
        The grid points at which the density is estimated. Only returned
        if `retgrid` is True.
    bw : float
        The bandwidth that was used.

    Notes
    -----
    Only the default kernel is implemented. Weights are not implemented yet.
    The observations are linearly binned (Fan and Marron, 1994) on a grid of
    ``max(gridsize, 512)`` points from ``min(x) - (cut + 4) * bw`` to
    ``max(x) + (cut + 4) * bw``. The binned weights are convolved with the
    Gaussian kernel at the distances between the grid points with an FFT of
    twice the length of the grid (Silverman, 1982), so that the kernel mass
    past one end of the grid is not added at the other end, and the result
    is linearly interpolated onto the returned grid. The density differs
    from the exact kernel density estimate by at most
    ``0.1 * (delta / bw) ** 2 / bw``, where delta is the spacing of the
    binning grid, half from the binning and half from the interpolation.

    .. versionchanged:: 0.16.0

       The density was computed on the returned grid, with the range of the
       grid instead of its period in the transform of the kernel, which made
       the bandwidth too large by the factor gridsize / (gridsize - 1), and
       without padding, so the kernel mass past one end of the grid was added
       at the other end. The density changes slightly with the default cut=3
       and substantially for smaller values of cut.

    References
    ----------
    Fan, J. and J.S. Marron. (1994) *Fast implementations of nonparametric
        curve estimators*. Journal of Computational and Graphical Statistics.
        3.1, 35-56.
    Jones, M.C. and H.W. Lotwick. (1984) *Remark AS R50: A Remark on Algorithm
        AS 176. Kernel Density Estimation Using the Fast Fourier Transform*.
        Journal of the Royal Statistical Society. Series C. 33.1, 120-2.
    Silverman, B.W. (1982) *Algorithm AS 176. Kernel density estimation using
        the Fast Fourier Transform*. Journal of the Royal Statistical Society.
        Series C. 31.2, 93-9.
    """
    result_object = bool_like(result_object, "result_object", optional=True)
    # fast_linbin needs float64 in native byte order
    x = np.asarray(x, dtype=np.float64)
    # will not work for two columns.
    x = x[np.logical_and(x > clip[0], x < clip[1])]

    # Get kernel object corresponding to selection
    kernel = string_like(kernel, "kernel", lower=False)
    kern = kernel_switch[kernel]()
    if kernel != "gau":
        warnings.warn(
            f"kdensityfft only implements the Gaussian kernel. kernel="
            f"{kernel!r} is only used to select the bandwidth, and the "
            "density is the Gaussian kernel density estimate. Other kernels "
            "will raise NotImplementedError after statsmodels 0.18 is "
            'released. Use kernel="gau", or KDEUnivariate with fft=False.',
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    if weights is not None:
        warnings.warn(
            "kdensityfft does not implement weights, and the weights are "
            "ignored. Passing weights will raise NotImplementedError after "
            "statsmodels 0.18 is released. Use KDEUnivariate with "
            "fft=False for a weighted estimate.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    if callable(bw):
        bw = float(bw(x, kern))
        # user passed a callable custom bandwidth function
    elif isinstance(bw, str):
        # if bw is None, select optimal bandwidth for kernel
        bw = bandwidths.select_bandwidth(x, bw, kern)
        # will cross-val fit this pattern?
    else:
        bw = float_like(bw, "bw")

    bw *= adjust

    nobs = len(x)  # after trim

    # 1 Make grid and discretize the data
    if gridsize is None:
        gridsize = np.max((nobs, 512.0))
    gridsize = 2 ** np.ceil(np.log2(gridsize))  # round to next power of 2

    a = np.min(x) - cut * bw
    b = np.max(x) + cut * bw
    grid = np.linspace(a, b, int(gridsize))

    # 2 Bin the data linearly on a grid of at least 512 points that extends 4
    # bandwidths past both ends of grid. The binned weights sum to 1.
    nbin = max(int(gridsize), 512)
    lo = a - 4 * bw
    up = b + 4 * bw
    bin_grid, delta = np.linspace(lo, up, nbin, retstep=True)
    binned = fast_linbin(x, lo, up, nbin) / nobs

    # 3 Convolve the binned weights with the gaussian kernel at the distances
    # 0, delta, ..., nbin * delta, -(nbin - 1) * delta, ..., -delta between
    # the grid points. The FFT of length 2 * nbin zero pads the binned
    # weights, so the circular convolution does not wrap around. Negative
    # values are rounding errors.
    nfft = 2 * nbin
    dist = delta * np.r_[np.arange(nbin + 1), -np.arange(nbin - 1, 0, -1)]
    kern_vals = np.exp(-0.5 * (dist / bw) ** 2) / (np.sqrt(2 * np.pi) * bw)
    conv = np.fft.rfft(binned, nfft) * np.fft.rfft(kern_vals)
    f = np.maximum(np.fft.irfft(conv, nfft)[:nbin], 0)

    # 4 Interpolate linearly from the binning grid onto grid
    f = np.interp(grid, bin_grid, f)

    # With retgrid=True (the default) KDEResult has exactly the same length
    # and contents as the legacy (density, grid, bw) tuple, so it is adopted
    # with no deprecation.  Only retgrid=False changes shape, from a 2-tuple
    # to the 3-field KDEResult, so that is the only path that warns.
    if result_object is None and not retgrid:
        warnings.warn(
            "kdensityfft currently returns a plain (density, bw) tuple "
            "when retgrid=False. In release 0.17 or after July 2027, "
            "whichever is later, the default behavior will switch to "
            "always returning a KDEResult NamedTuple, which also carries "
            "the grid. Set result_object=True to switch now, or "
            "result_object=False to keep the current behavior and "
            "silence this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    if result_object or retgrid:
        # `grid` is always computed, so it is returned even when
        # retgrid=False rather than being None-filled.
        return KDEResult(f, grid, bw)
    return f, bw


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "forrt": "statsmodels.nonparametric.kdetools:forrt",
        "revrt": "statsmodels.nonparametric.kdetools:revrt",
        "silverman_transform": "statsmodels.nonparametric.kdetools:silverman_transform",
    },
)
