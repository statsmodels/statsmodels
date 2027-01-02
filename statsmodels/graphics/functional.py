"""Module for functional boxplots"""

from statsmodels.compat.pandas import deprecate_kwarg
from statsmodels.compat.scipy import SEED_RNG

from concurrent.futures import ProcessPoolExecutor
import copy
import itertools
import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import brute, differential_evolution, fmin
from scipy.special import comb
from scipy.stats import rankdata

from statsmodels.graphics.utils import _import_mpl
from statsmodels.multivariate.pca import PCA
from statsmodels.nonparametric.kernel_density import KDEMultivariate
from statsmodels.tools._validation import array_like, float_like, int_like, string_like
from statsmodels.tools.rng_qrng import check_random_state
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

from . import utils

__all__ = ["banddepth", "fboxplot", "hdrboxplot", "rainbowplot"]


class HdrResults:
    """Wrap results and pretty print them"""

    def __init__(self, kwds):
        self.__dict__.update(kwds)

    def __repr__(self):
        msg = (
            "HDR boxplot summary:\n"
            f"-> median:\n{self.median}\n"
            f"-> 50% HDR (max, min):\n{self.hdr_50}\n"
            f"-> 90% HDR (max, min):\n{self.hdr_90}\n"
            f"-> Extra quantiles (max, min):\n{self.extra_quantiles}\n"
            f"-> Outliers:\n{self.outliers}\n"
            f"-> Outliers indices:\n{self.outliers_idx}\n"
        )

        return msg


def _inverse_transform(pca, data):
    """
    Inverse transform on PCA

    Use PCA's `project` method by temporary replacing its factors with
    `data`.

    Parameters
    ----------
    pca : statsmodels Principal Component Analysis instance
        The PCA object to use.
    data : ndarray
        Points in the reduced (PCA factor) space to inverse transform back
        to the original curve space.  Reshaped internally to
        ``(-1, ncomp)`` before being assigned to `pca.factors`.

    Returns
    -------
    projection : ndarray
        nobs by nvar array of the projection onto ncomp factors
    """
    factors = pca.factors
    pca.factors = data.reshape(-1, factors.shape[1])
    projection = pca.project()
    pca.factors = factors
    return projection


def _curve_constrained(x, idx, sign, band, pca, ks_gaussian):
    """
    Find out if the curve is within the band

    The curve value at :attr:`idx` for a given PDF is only returned if
    within bounds defined by the band. Otherwise, 1E6 is returned.

    Parameters
    ----------
    x : ndarray
        Curve in reduced space, (ncomp,), or several curves, (ncomp, ncurves).
    idx : int
        Index value of the components to compute.
    sign : int
        Return positive or negative value.
    band : list of float
        PDF values `[min_pdf, max_pdf]` to be within.
    pca : statsmodels Principal Component Analysis instance
        The PCA object to use.
    ks_gaussian : KDEMultivariate instance
        The kernel density estimate used to compute the PDF of the curve.

    Returns
    -------
    value : float or ndarray
        Curve value at `idx`, (ncurves,) for several curves.
    """
    points = x.reshape(len(x), -1).T
    # The product of Gaussian kernels of ks_gaussian.pdf, which is too slow for
    # the number of evaluations of the search
    bw = ks_gaussian.bw
    u = (ks_gaussian.data[:, None] - points) / bw
    kernels = np.exp(-0.5 * np.sum(u**2, axis=2))
    pdf = kernels.mean(axis=0) / np.prod(np.sqrt(2 * np.pi) * bw)
    curves = sign * _inverse_transform(pca, points)[:, idx]
    values = np.where((band[0] < pdf) & (pdf < band[1]), curves, 1e6)
    return values if x.ndim > 1 else values[0]


_HDR_MAX_DEFAULT_JOBS = 8
_CPUINFO = Path("/proc/cpuinfo")


def _usable_cpu_count():
    """Number of logical CPUs this process may run on (at least 1)."""
    if hasattr(os, "process_cpu_count"):  # Python 3.13+
        count = os.process_cpu_count()
    elif hasattr(os, "sched_getaffinity"):
        count = len(os.sched_getaffinity(0))
    else:
        count = os.cpu_count()
    return max(count or 1, 1)


def _physical_cpu_count():
    """
    Number of physical CPU cores, or None when it cannot be determined.

    Uses psutil when it is installed, else the (physical id, core id) pairs
    in /proc/cpuinfo on Linux.
    """
    try:
        import psutil
    except ImportError:
        pass
    else:
        count = psutil.cpu_count(logical=False)
        if count:
            return count
    try:
        lines = _CPUINFO.read_text(encoding="ascii", errors="replace").splitlines()
    except OSError:
        return None
    cores = set()
    physical_id = core_id = None
    for line in lines + [""]:
        key, _, value = line.partition(":")
        key = key.strip()
        if key == "physical id":
            physical_id = value.strip()
        elif key == "core id":
            core_id = value.strip()
        elif not key:  # a blank line ends one processor's block
            if core_id is not None:
                cores.add((physical_id, core_id))
            physical_id = core_id = None
    return len(cores) or None


def _default_hdr_jobs():
    """
    Default number of hdrboxplot worker processes.

    The smaller of the number of physical CPU cores and 8, and never more
    than the number of CPUs this process may use.
    """
    usable = _usable_cpu_count()
    physical = _physical_cpu_count() or usable
    return max(min(physical, usable, _HDR_MAX_DEFAULT_JOBS), 1)


def _min_max_band(args):
    """
    Min and max values at `idx`

    Global optimization to find the extrema per component.

    Parameters
    ----------
    args : tuple
        It is a tuple of an idx and other arguments as a tuple:
            idx : int
                Index value of the components to compute
        The tuple contains:
            band : list of float
                PDF values `[min_pdf, max_pdf]` to be within.
            pca : statsmodels Principal Component Analysis instance
                The PCA object to use.
            bounds : sequence
                ``(min, max)`` pair for each components
            ks_gaussian : KDEMultivariate instance
                The kernel density estimate used to compute the PDF of the
                curve.
            use_brute : bool
                Use the brute force optimizer instead of the default
                differential evolution to find the curves.
            rng : int, numpy.random.Generator, or numpy.random.RandomState, optional
                Value to pass to scipy.optimize.differential_evolution as
                its `rng` argument (`seed` before SciPy 1.15).

    Returns
    -------
    band : tuple of float
        ``(max, min)`` curve values at `idx`
    """
    idx, (band, pca, bounds, ks_gaussian, use_brute, rng) = args
    if not use_brute:
        values = pca.project()[:, idx]
        pdf = ks_gaussian.pdf(pca.factors)
        inside = (band[0] < pdf) & (pdf < band[1])

        def search(sign):
            # Starting with the most extreme curve of the data in the region
            # ensures that the population is not entirely outside of it, where
            # the search would stop at once.
            best = np.argmin(np.where(inside, sign * values, np.inf))
            return differential_evolution(
                _curve_constrained,
                bounds=bounds,
                args=(idx, sign, band, pca, ks_gaussian),
                # best2bin is less likely than the default to stop at a local
                # extremum of a region that is not convex
                strategy="best2bin",
                maxiter=100,
                tol=0,
                atol=1e-4 * np.ptp(values),
                x0=pca.factors[best],
                # Evaluates all curves of a generation at once, for speed
                vectorized=True,
                updating="deferred",
                **{SEED_RNG: rng},
            ).x

        max_ = search(-1)
        min_ = search(1)
    else:
        max_ = brute(
            _curve_constrained,
            ranges=bounds,
            finish=fmin,
            args=(idx, -1, band, pca, ks_gaussian),
        )

        min_ = brute(
            _curve_constrained,
            ranges=bounds,
            finish=fmin,
            args=(idx, 1, band, pca, ks_gaussian),
        )

    band = (
        _inverse_transform(pca, max_)[0][idx],
        _inverse_transform(pca, min_)[0][idx],
    )
    return band


@deprecate_kwarg("seed", "rng")
@deprecate_kwarg("kernel_seed", "kernel_rng")
def hdrboxplot(
    data,
    ncomp=2,
    alpha=None,
    threshold=0.95,
    bw=None,
    xdata=None,
    labels=None,
    ax=None,
    use_brute=False,
    rng=None,
    *,
    kernel_rng=None,
    n_jobs=None,
):
    """
    High Density Region boxplot

    Parameters
    ----------
    data : array_like
        The vectors of functions to create a functional boxplot from, a 2-D
        array, a DataFrame, or a sequence of 1-D arrays, which should all be
        the same size.
        The first axis is the function index, the second axis the one along
        which the function is defined.  So ``data[0, :]`` is the first
        functional curve.
    ncomp : int, optional
        Number of components to use.  If None, returns as many as the
        smaller of the number of rows or columns in data.
    alpha : sequence of float, optional
        Extra quantile levels to compute, each between 0 and 1. The sequence
        is not modified. Default is None.

        .. versionchanged:: 0.16.0
           A list is no longer modified and any sequence of float is accepted.
    threshold : float between 0 and 1, optional
        Percentile threshold value for outliers detection. High value means
        a lower sensitivity to outliers. Default is `0.95`.
    bw : array_like or str, optional
        If an array, it is a fixed user-specified bandwidth. If `None`, set to
        `normal_reference`. If a string, should be one of:

            - normal_reference: normal reference rule of thumb (default)
            - cv_ml: cross validation maximum likelihood
            - cv_ls: cross validation least squares

        .. deprecated:: 0.16.0

            The normal reference bandwidth of a principal component score
            uses the minimum of its standard deviation and its interquartile
            range / 1.349 instead of its standard deviation after
            statsmodels 0.18 is released, as in
            :class:`~statsmodels.nonparametric.kernel_density.KDEMultivariate`,
            and a FutureWarning is issued until then if the bandwidths
            change.  Pass `bw` explicitly to keep the current bandwidths.

    xdata : array_like, optional
        The independent variable for the data, a 1-D array with one value for
        each point of the curves. If not given, it is assumed to be an array
        of integers 0..N-1 with N the length of the vectors in `data`.
    labels : sequence of scalar or str, optional
        The labels or identifiers of the curves in `data`. If not given,
        outliers are labeled in the plot with the index of `data` if it is a
        DataFrame, and with their positions otherwise.
    ax : AxesSubplot, optional
        If given, this subplot is used to plot in instead of a new figure being
        created.
    use_brute : bool, optional
        Use the brute force optimizer instead of the default differential
        evolution to find the curves. Default is False.
    rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
        Value to pass to scipy.optimize.differential_evolution as its `rng`
        argument (`seed` before SciPy 1.15). If `rng` is None, a new ``Generator`` is created using
        fresh entropy from the operating system. If `rng` is an int or
        array of ints, a new ``Generator`` is created, seeded with `rng`.
        If `rng` is already a ``Generator`` or ``RandomState`` instance,
        that instance is used.
    seed : int, numpy.random.Generator, or numpy.random.RandomState, optional
        .. deprecated:: 0.15

           seed has been deprecated. In-line with SPEC-007, use
           rng for passing a random number generator or seed.
    kernel_rng : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
        A random number generator or seed to use for the kernel density
        estimate. If `kernel_rng` is None, the legacy global (singleton)
        ``RandomState`` provided by ``numpy.random`` is used; this
        behavior is deprecated and will change to creating a new
        ``Generator`` using fresh entropy from the operating system in a
        future release. If `kernel_rng` is an int or array of ints, a new
        ``Generator`` is created, seeded with `kernel_rng`. If `kernel_rng`
        is already a ``Generator`` or ``RandomState`` instance, that instance
        is used.

        .. deprecated:: 0.15.0

            In release 0.18.0 or after January 2028, whichever comes sooner,
            using None will initialize a new numpy.random.default_rng using
            system entropy.
    kernel_seed : int, array_like of int, numpy.random.Generator, or numpy.random.RandomState, optional
        .. deprecated:: 0.15

           kernel_seed has been deprecated. In-line with SPEC-007, use
           kernel_rng for passing a random number generator or seed.
    n_jobs : int, optional
        Number of worker processes used to find the quantile band curves.
        If None (default), the smaller of the number of physical CPU cores
        and 8, and never more than the number of CPUs available to the
        process. If 1, the curves are computed in the calling process and
        no worker processes are started. The results do not depend on
        `n_jobs`. If a worker process dies, ``hdrboxplot`` raises
        ``concurrent.futures.process.BrokenProcessPool``.

        .. versionadded:: 0.16.0

    Returns
    -------
    fig : Figure
        If `ax` is None, the created figure.  Otherwise the figure to which
        `ax` is connected.
    hdr_res : HdrResults instance
        An `HdrResults` instance with the following attributes:

         - 'median', ndarray. Median curve.
         - 'hdr_50', list of tuple of float. 50% quantile band. [sup, inf]
            curves.
         - 'hdr_90', list of tuple of float. 90% quantile band. [sup, inf]
            curves.
         - 'extra_quantiles', list of tuple of float. Extra quantile band.
            [sup, inf] curves.
         - 'outliers', ndarray. Outlier curves.
         - 'outliers_idx', ndarray. Indices of the outlier curves in `data`.

    See Also
    --------
    banddepth, rainbowplot, fboxplot

    Notes
    -----
    The median curve is the curve with the highest probability on the reduced
    space of a Principal Component Analysis (PCA).

    Outliers are defined as curves that fall outside the band corresponding
    to the quantile given by `threshold`.

    The non-outlying region is defined as the band made up of all the
    non-outlying curves.

    Behind the scene, the dataset is represented as a matrix. Each line
    corresponding to a 1D curve. This matrix is then decomposed using Principal
    Components Analysis (PCA). This allows to represent the data using a finite
    number of modes, or components. This compression process allows to turn the
    functional representation into a scalar representation of the matrix. In
    other words, you can visualize each curve from its components. Each curve
    is thus a point in this reduced space. With 2 components, this is called a
    bivariate plot (2D plot).

    In this plot, if some points are adjacent (similar components), it means
    that back in the original space, the curves are similar. Then, finding the
    median curve means finding the higher density region (HDR) in the reduced
    space. Moreover, the more you get away from this HDR, the more the curve is
    unlikely to be similar to the other curves.

    Using a kernel smoothing technique, the probability density function (PDF)
    of the multivariate space can be recovered. From this PDF, it is possible
    to compute the density probability linked to the cluster of points and plot
    its contours.

    Finally, using these contours, the different quantiles can be extracted
    along with the median curve and the outliers. The limits of a quantile band
    are the extrema of the curves over the region bounded by the contour, which
    are found by a numerical search.

    .. versionchanged:: 0.16.0

       The quantile bands are wider and depend much less on `rng`. The search
       by differential evolution stopped early, inside the region, and was
       restricted to the range of the component scores.

    Steps to produce the HDR boxplot include:

    1. Compute a multivariate kernel density estimation
    2. Compute contour lines for quantiles 90%, 50% and `alpha` %
    3. Plot the bivariate plot
    4. Compute median curve along with quantiles and outliers curves.

    References
    ----------
    .. [1] R.J. Hyndman and H.L. Shang, "Rainbow Plots, Bagplots, and Boxplots
           for Functional Data", vol. 19, pp. 29-45, 2010.

    Examples
    --------
    Load the El Nino dataset.  Consists of 60 years worth of Pacific Ocean sea
    surface temperature data.

    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> data = sm.datasets.elnino.load()

    Create an HDR boxplot.  We see that the years 1982-83 and 1997-98 are
    outliers; these are the years where El Nino (a climate pattern
    characterized by warming up of the sea surface and higher air pressures)
    occurred with unusual intensity.

    >>> fig = plt.figure()
    >>> ax = fig.add_subplot(111)
    >>> fig, res = sm.graphics.hdrboxplot(data.raw_data.loc[:, "JAN":],
    ...                                   labels=data.raw_data["YEAR"].astype(int),
    ...                                   ax=ax, bw="cv_ml", rng=12345)

    >>> xlabel = ax.set_xlabel("Month of the year")
    >>> ylabel = ax.set_ylabel("Sea surface temperature (C)")
    >>> xticks = ax.set_xticks(np.arange(13, step=3) - 1)
    >>> xticklabels = ax.set_xticklabels(["", "Mar", "Jun", "Sep", "Dec"])
    >>> xlim = ax.set_xlim([-0.2, 11.2])

    >>> plt.show()

    .. plot:: plots/graphics_functional_hdrboxplot.py
    """
    n_jobs = int_like(n_jobs, "n_jobs", optional=True, strict=True)
    if n_jobs is None:
        n_jobs = _default_hdr_jobs()
    elif n_jobs < 1:
        raise ValueError(f"n_jobs must be a positive integer or None, got {n_jobs}.")

    fig, ax = utils.create_mpl_ax(ax)

    rng = check_random_state(rng)

    if labels is None:
        # For use with pandas, get the labels. A list has an ``index`` method,
        # which is not the index of a DataFrame.
        if isinstance(data, pd.DataFrame):
            labels = data.index
        else:
            labels = np.arange(len(data))

    data = array_like(data, "data", dtype=np.floating)
    if xdata is None:
        xdata = np.arange(data.shape[1])

    n_samples, dim = data.shape
    # PCA and bivariate plot
    pca = PCA(data, ncomp=ncomp)
    data_r = pca.factors

    # Create gaussian kernel
    with warnings.catch_warnings():
        # hdrboxplot warns itself below, so that the warning points at its
        # caller
        warnings.filterwarnings(
            "ignore",
            message="The normal reference bandwidths of this model",
            category=FutureWarning,
        )
        ks_gaussian = KDEMultivariate(
            data_r, bw=bw, var_type="c" * data_r.shape[1], rng=kernel_rng
        )
    if ks_gaussian._normal_reference_changes():
        # hdrboxplot is wrapped by two deprecate_kwarg decorators
        warnings.warn(
            "The normal reference bandwidths of hdrboxplot will change after "
            "statsmodels 0.18 is released. The bandwidth of a principal "
            "component score will use the minimum of its standard deviation "
            "and its interquartile range / 1.349 instead of its standard "
            "deviation. Pass bw explicitly to silence this warning, "
            f"bw={ks_gaussian.bw.tolist()} to keep the current bandwidths.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )

    # Boundaries of the n-variate space
    bounds = np.array([data_r.min(axis=0), data_r.max(axis=0)]).T

    # Compute contour line of pvalue linked to a given probability level
    if alpha is None:
        alpha = [threshold, 0.9, 0.5]
    else:
        alpha = list(alpha)
        alpha.extend([threshold, 0.9, 0.5])
        alpha = list(set(alpha))
    alpha.sort(reverse=True)

    n_quantiles = len(alpha)
    pdf_r = ks_gaussian.pdf(data_r).flatten()
    pvalues = [
        np.percentile(pdf_r, (1 - alpha[i]) * 100, method="midpoint")
        for i in range(n_quantiles)
    ]

    # The region with a density above a level can extend beyond the scores, by
    # at most the distance at which a single Gaussian kernel is below the level
    kernel_max = np.prod(1 / (np.sqrt(2 * np.pi) * ks_gaussian.bw))
    radius = ks_gaussian.bw * np.sqrt(2 * np.log(kernel_max / min(pvalues)))
    band_bounds = bounds if use_brute else bounds + np.outer(radius, [-1, 1])

    # Find mean, outliers curves
    if not use_brute:
        median = differential_evolution(
            lambda x: -ks_gaussian.pdf(x),
            bounds=bounds,
            maxiter=5,
            **{SEED_RNG: rng},
        ).x
    else:
        median = brute(lambda x: -ks_gaussian.pdf(x), ranges=bounds, finish=fmin)

    outliers_idx = np.where(pdf_r < pvalues[alpha.index(threshold)])[0]
    labels_outlier = [labels[i] for i in outliers_idx]
    outliers = data[outliers_idx]

    # Find HDR given some quantiles

    def _band_quantiles(band, use_brute=use_brute, rng=rng):
        """
        Find extreme curves for a quantile band

        From the `band` of quantiles, the associated PDF extrema values
        are computed. If `min_alpha` is not provided (single quantile value),
        `max_pdf` is set to `1E6` in order not to constrain the problem on high
        values.

        An optimization is performed per component in order to find the min and
        max curves. This is done by comparing the PDF value of a given curve
        with the band PDF.

        Parameters
        ----------
        band : array_like
            alpha values ``(max_alpha, min_alpha)`` ex: ``[0.9, 0.5]``
        use_brute : bool, optional
            Use the brute force optimizer instead of the default differential
            evolution to find the curves. Default is False.
        rng : numpy.random.Generator or numpy.random.RandomState, optional
            Already-normalized generator, passed to
            scipy.optimize.differential_evolution as its `rng` argument
            (`seed` before SciPy 1.15).
            Defaults to the `rng` resolved by the enclosing `hdrboxplot`
            call.

        Returns
        -------
        band_quantiles : list of 1-D array
            ``(max_quantile, min_quantile)`` (2, n_features)
        """
        min_pdf = pvalues[alpha.index(band[0])]
        try:
            max_pdf = pvalues[alpha.index(band[1])]
        except IndexError:
            max_pdf = 1e6
        band = [min_pdf, max_pdf]

        shared = (band, pca, band_bounds, ks_gaussian, use_brute, rng)
        if n_jobs == 1:
            # Each task gets its own copy of the shared arguments, as each
            # task in a pool does, so the results do not depend on n_jobs.
            band_quantiles = [
                _min_max_band((idx, copy.deepcopy(shared))) for idx in range(dim)
            ]
        else:
            # chunksize=1: tasks in one chunk would share one unpickled copy
            # of rng, which would make the results depend on n_jobs.
            # ProcessPoolExecutor rather than multiprocessing.Pool: if a
            # worker dies (killed, or failing to import in a fresh
            # interpreter), the executor raises BrokenProcessPool, while
            # Pool replaces the worker, loses its task and waits forever.
            with ProcessPoolExecutor(max_workers=min(n_jobs, dim)) as executor:
                band_quantiles = list(
                    executor.map(
                        _min_max_band,
                        zip(range(dim), itertools.repeat(shared)),
                        chunksize=1,
                    )
                )

        band_quantiles = list(zip(*band_quantiles, strict=True))

        return band_quantiles

    extra_alpha = [i for i in alpha if i not in (0.5, 0.9, threshold)]
    if len(extra_alpha) > 0:
        extra_quantiles = []
        for x in extra_alpha:
            extra_quantiles.extend(
                list(_band_quantiles([x], use_brute=use_brute, rng=rng))
            )
    else:
        extra_quantiles = []

    # Inverse transform from n-variate plot to dataset dataset's shape
    median = _inverse_transform(pca, median)[0]
    hdr_90 = _band_quantiles([0.9, 0.5], use_brute=use_brute, rng=rng)
    hdr_50 = _band_quantiles([0.5], use_brute=use_brute, rng=rng)

    hdr_res = HdrResults(
        {
            "median": median,
            "hdr_50": hdr_50,
            "hdr_90": hdr_90,
            "extra_quantiles": extra_quantiles,
            "outliers": outliers,
            "outliers_idx": outliers_idx,
        }
    )

    # Plots
    ax.plot(np.array([xdata] * n_samples).T, data.T, c="c", alpha=0.1, label=None)
    ax.plot(xdata, median, c="k", label="Median")
    fill_betweens = []
    fill_betweens.append(
        ax.fill_between(xdata, *hdr_50, color="gray", alpha=0.4, label="50% HDR")
    )
    fill_betweens.append(
        ax.fill_between(xdata, *hdr_90, color="gray", alpha=0.3, label="90% HDR")
    )

    if len(extra_quantiles) != 0:
        ax.plot(
            np.array([xdata] * len(extra_quantiles)).T,
            np.array(extra_quantiles).T,
            c="y",
            ls="-.",
            alpha=0.4,
            label="Extra quantiles",
        )

    if len(outliers) != 0:
        for ii, outlier in enumerate(outliers):
            label = str(labels_outlier[ii])
            ax.plot(xdata, outlier, ls="--", alpha=0.7, label=label)

    handles, labels = ax.get_legend_handles_labels()

    # Proxy artist for fill_between legend entry
    # See https://matplotlib.org/1.3.1/users/legend_guide.html
    plt = _import_mpl()
    for label, fill_between in zip(["50% HDR", "90% HDR"], fill_betweens, strict=True):
        p = plt.Rectangle((0, 0), 1, 1, fc=fill_between.get_facecolor()[0])
        handles.append(p)
        labels.append(label)

    by_label = dict(zip(labels, handles, strict=True))
    if len(outliers) != 0:
        by_label.pop("Median")
        by_label.pop("50% HDR")
        by_label.pop("90% HDR")

    ax.legend(by_label.values(), by_label.keys(), loc="best")

    return fig, hdr_res


def fboxplot(
    data,
    xdata=None,
    labels=None,
    depth=None,
    method="MBD",
    wfactor=None,
    ax=None,
    plot_opts=None,
    *,
    factor=None,
):
    """
    Plot functional boxplot

    A functional boxplot is the analog of a boxplot for functional data.
    Functional data is any type of data that varies over a continuum, i.e.
    curves, probability distributions, seasonal data, etc.

    The data is first ordered, the order statistic used here is `banddepth`.
    Plotted are then the median curve, the envelope of the 50% central region,
    the maximum non-outlying envelope and the outlier curves.

    Parameters
    ----------
    data : array_like
        The vectors of functions to create a functional boxplot from, a 2-D
        array, a DataFrame, or a sequence of 1-D arrays, which should all be
        the same size.
        The first axis is the function index, the second axis the one along
        which the function is defined.  So ``data[0, :]`` is the first
        functional curve.
    xdata : array_like, optional
        The independent variable for the data, a 1-D array with one value for
        each point of the curves.  If not given, it is assumed to be an array
        of integers 0..N-1 with N the length of the vectors in `data`.
    labels : sequence of scalar or str, optional
        The labels or identifiers of the curves in `data`.  If given, outliers
        are labeled in the plot.
    depth : ndarray, optional
        A 1-D array of band depths for `data`, or equivalent order statistic.
        If not given, it will be calculated through `banddepth`.
    method : {"MBD", "BD2"}, optional
        The method to use to calculate the band depth.  Default is "MBD".
    wfactor : float, optional
        Factor by which the distances from the pointwise median of the central
        50% region to its edges are multiplied to find the fences.  Used if
        `factor` is not given, with a default of 1.5.

        .. deprecated:: 0.16.0

            `wfactor` will be removed in statsmodels 0.18.0. Use `factor`. If
            the median is halfway between the edges of the central region,
            ``factor=(wfactor - 1) / 2`` gives the same fences.

    ax : AxesSubplot, optional
        If given, this subplot is used to plot in instead of a new figure being
        created.
    plot_opts : dict, optional
        A dictionary with plotting options.  Any of the following can be
        provided, if not present in `plot_opts` the defaults will be used::

          - 'cmap_outliers', a Matplotlib Colormap instance.
          - 'c_inner', valid MPL color. Color of the central 50% region
          - 'c_outer', valid MPL color. Color of the non-outlying region
          - 'c_median', valid MPL color. Color of the median.
          - 'lw_outliers', scalar.  Linewidth for drawing outlier curves.
          - 'lw_median', scalar.  Linewidth for drawing the median curve.
          - 'draw_nonout', bool.  If True, also draw non-outlying curves.
    factor : float, optional
        Factor by which the width of the central 50% region is multiplied to
        find the distance of the fences from its edges (analog of the
        "whiskers" of a classical boxplot), as in [1]_, which uses 1.5.
        Cannot be negative or combined with `wfactor`.

        .. versionadded:: 0.16.0

        .. deprecated:: 0.16.0

            Calls without `factor` use `wfactor` and give a ``FutureWarning``.
            The default will be ``factor=1.5`` in statsmodels 0.18.0, which
            finds fewer outliers than the current default.

    Returns
    -------
    fig : Figure
        If `ax` is None, the created figure.  Otherwise the figure to which
        `ax` is connected.
    depth : ndarray
        A 1-D array containing the calculated band depths of the curves.
    ix_depth : ndarray
        A 1-D array of indices needed to order curves (or `depth`) from most to
        least central curve.
    ix_outliers : ndarray
        A 1-D array of indices of outlying curves in `data`.

    See Also
    --------
    banddepth, rainbowplot

    Notes
    -----
    The median curve is the curve with the highest band depth.

    The central region is the envelope of the deepest half of the curves.  With
    `factor`, the fences are

    .. math::

        L - f (U - L), \\quad U + f (U - L)

    where L and U are the lower and upper edge of the central region and f is
    `factor`, and an odd number of curves is rounded up for the half.  With the
    deprecated `wfactor`, they are :math:`M - w (M - L)` and
    :math:`M + w (U - M)`, where M is the pointwise median of the curves in the
    central region and w is `wfactor`, and the half is rounded down.  The
    default of 1.5 for `wfactor` flags many curves that are not unusual.

    Outliers are defined as curves that fall outside the fences.  Note that the
    range over which they fall outside does not matter, a single data point
    outside the fences is enough.  If the data is noisy, smoothing may therefore
    be required.

    The non-outlying region is defined as the band made up of all the
    non-outlying curves.

    References
    ----------
    .. [1] Y. Sun and M.G. Genton, "Functional Boxplots", Journal of
           Computational and Graphical Statistics, vol. 20, pp. 1-19, 2011.
    .. [2] R.J. Hyndman and H.L. Shang, "Rainbow Plots, Bagplots, and Boxplots
           for Functional Data", vol. 19, pp. 29-45, 2010.

    Examples
    --------
    Load the El Nino dataset.  Consists of 60 years worth of Pacific Ocean sea
    surface temperature data.

    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> data = sm.datasets.elnino.load()

    Create a functional boxplot.  We see that the years 1982-83 and 1997-98 are
    outliers; these are the years where El Nino (a climate pattern
    characterized by warming up of the sea surface and higher air pressures)
    occurred with unusual intensity.

    >>> fig = plt.figure()
    >>> ax = fig.add_subplot(111)
    >>> res = sm.graphics.fboxplot(data.raw_data.loc[:, "JAN":], factor=0.79,
    ...                            labels=data.raw_data["YEAR"].astype(int),
    ...                            ax=ax)

    >>> xlabel = ax.set_xlabel("Month of the year")
    >>> ylabel = ax.set_ylabel("Sea surface temperature (C)")
    >>> xticks = ax.set_xticks(np.arange(13, step=3) - 1)
    >>> xticklabels = ax.set_xticklabels(["", "Mar", "Jun", "Sep", "Dec"])
    >>> xlim = ax.set_xlim([-0.2, 11.2])

    >>> plt.show()

    .. plot:: plots/graphics_functional_fboxplot.py
    """
    factor = float_like(factor, "factor", optional=True)
    wfactor = float_like(wfactor, "wfactor", optional=True)
    if factor is not None:
        if wfactor is not None:
            raise ValueError("Only one of factor and wfactor can be given.")
        if factor < 0:
            raise ValueError("factor cannot be negative.")
    elif wfactor is not None:
        warnings.warn(
            "wfactor is deprecated and will be removed in statsmodels 0.18.0. "
            "Use factor, the distance of the fences from the central region "
            "divided by the width of the region. factor=(wfactor - 1) / 2 gives "
            "similar fences.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    else:
        warnings.warn(
            "The default fences of fboxplot will change to factor=1.5 in "
            "statsmodels 0.18.0, which finds fewer outliers. Set factor=1.5 to "
            "use them now and silence this warning. factor=0.25 is similar to "
            "the current default.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        wfactor = 1.5

    fig, ax = utils.create_mpl_ax(ax)

    plot_opts = {} if plot_opts is None else plot_opts
    if plot_opts.get("cmap_outliers") is None:
        from matplotlib.cm import rainbow_r

        plot_opts["cmap_outliers"] = rainbow_r

    data = array_like(data, "data", dtype=np.floating)
    if xdata is None:
        xdata = np.arange(data.shape[1])

    # Calculate band depth if required.
    if depth is None:
        method = string_like(
            method, "method", options=("MBD", "BD2"), lower=False
        )

        depth = banddepth(data, method=method)
    elif depth.size != data.shape[0]:
        raise ValueError("Provided `depth` array is not of correct size.")

    # Inner area is 25%-75% region of band-depth ordered curves.
    ix_depth = np.argsort(depth)[::-1]
    median_curve = data[ix_depth[0], :]
    nobs = data.shape[0]
    ix_IQR = nobs // 2 if factor is None else (nobs + 1) // 2
    central = data[ix_depth[:ix_IQR], :]
    lower = central.min(axis=0)
    upper = central.max(axis=0)

    # Determine region for outlier detection
    if factor is None:
        inner_median = np.median(central, axis=0)
        lower_fence = inner_median - (inner_median - lower) * wfactor
        upper_fence = inner_median + (upper - inner_median) * wfactor
    else:
        lower_fence = lower - factor * (upper - lower)
        upper_fence = upper + factor * (upper - lower)

    # Find outliers.
    ix_outliers = []
    ix_nonout = []
    for ii in range(data.shape[0]):
        if np.any(data[ii, :] > upper_fence) or np.any(data[ii, :] < lower_fence):
            ix_outliers.append(ii)
        else:
            ix_nonout.append(ii)

    # an integer array also when it is empty, so that it can index the data
    ix_outliers = np.asarray(ix_outliers, dtype=np.intp)

    # Plot envelope of all non-outlying data
    lower_nonout = data[ix_nonout, :].min(axis=0)
    upper_nonout = data[ix_nonout, :].max(axis=0)
    ax.fill_between(
        xdata,
        lower_nonout,
        upper_nonout,
        color=plot_opts.get("c_outer", (0.75, 0.75, 0.75)),
    )

    # Plot central 50% region
    ax.fill_between(
        xdata, lower, upper, color=plot_opts.get("c_inner", (0.5, 0.5, 0.5))
    )

    # Plot median curve
    ax.plot(
        xdata,
        median_curve,
        color=plot_opts.get("c_median", "k"),
        lw=plot_opts.get("lw_median", 2),
    )

    # Plot outliers
    cmap = plot_opts.get("cmap_outliers")
    # A single outlier gets the first color of the colormap
    n_color_steps = max(len(ix_outliers) - 1, 1)
    for ii, ix in enumerate(ix_outliers):
        label = str(labels[ix]) if labels is not None else None
        ax.plot(
            xdata,
            data[ix, :],
            color=cmap(float(ii) / n_color_steps),
            label=label,
            lw=plot_opts.get("lw_outliers", 1),
        )

    if plot_opts.get("draw_nonout", False):
        for ix in ix_nonout:
            ax.plot(xdata, data[ix, :], "k-", lw=0.5)

    if labels is not None:
        ax.legend()

    return fig, depth, ix_depth, ix_outliers


def rainbowplot(data, xdata=None, depth=None, method="MBD", ax=None, cmap=None):
    """
    Create a rainbow plot for a set of curves

    A rainbow plot contains line plots of all curves in the dataset, colored in
    order of functional depth.  The median curve is shown in black.

    Parameters
    ----------
    data : array_like
        The vectors of functions to create a functional boxplot from, a 2-D
        array, a DataFrame, or a sequence of 1-D arrays, which should all be
        the same size.
        The first axis is the function index, the second axis the one along
        which the function is defined.  So ``data[0, :]`` is the first
        functional curve.
    xdata : array_like, optional
        The independent variable for the data, a 1-D array with one value for
        each point of the curves.  If not given, it is assumed to be an array
        of integers 0..N-1 with N the length of the vectors in `data`.
    depth : ndarray, optional
        A 1-D array of band depths for `data`, or equivalent order statistic.
        If not given, it will be calculated through `banddepth`.
    method : {"MBD", "BD2"}, optional
        The method to use to calculate the band depth.  Default is "MBD".
    ax : AxesSubplot, optional
        If given, this subplot is used to plot in instead of a new figure being
        created.
    cmap : Matplotlib Colormap instance, optional
        The colormap used to color curves with.  Default is a rainbow colormap,
        with red used for the most central and purple for the least central
        curves.

    Returns
    -------
    Figure
        If `ax` is None, the created figure.  Otherwise the figure to which
        `ax` is connected.

    See Also
    --------
    banddepth, fboxplot

    References
    ----------
    .. [1] R.J. Hyndman and H.L. Shang, "Rainbow Plots, Bagplots, and Boxplots
           for Functional Data", vol. 19, pp. 29-45, 2010.

    Examples
    --------
    Load the El Nino dataset.  Consists of 60 years worth of Pacific Ocean sea
    surface temperature data.

    >>> import matplotlib.pyplot as plt
    >>> import numpy as np
    >>> import statsmodels.api as sm
    >>> data = sm.datasets.elnino.load()

    Create a rainbow plot:

    >>> fig = plt.figure()
    >>> ax = fig.add_subplot(111)
    >>> res = sm.graphics.rainbowplot(data.raw_data.loc[:, "JAN":], ax=ax)

    >>> xlabel = ax.set_xlabel("Month of the year")
    >>> ylabel = ax.set_ylabel("Sea surface temperature (C)")
    >>> xticks = ax.set_xticks(np.arange(13, step=3) - 1)
    >>> xticklabels = ax.set_xticklabels(["", "Mar", "Jun", "Sep", "Dec"])
    >>> xlim = ax.set_xlim([-0.2, 11.2])
    >>> plt.show()

    .. plot:: plots/graphics_functional_rainbowplot.py
    """
    fig, ax = utils.create_mpl_ax(ax)

    if cmap is None:
        from matplotlib.cm import rainbow_r

        cmap = rainbow_r

    data = array_like(data, "data", dtype=np.floating)
    if xdata is None:
        xdata = np.arange(data.shape[1])

    # Calculate band depth if required.
    if depth is None:
        method = string_like(
            method, "method", options=("MBD", "BD2"), lower=False
        )

        depth = banddepth(data, method=method)
    elif depth.size != data.shape[0]:
        raise ValueError("Provided `depth` array is not of correct size.")

    ix_depth = np.argsort(depth)[::-1]

    # Plot all curves, colored by depth
    num_curves = data.shape[0]
    for ii in range(num_curves):
        ax.plot(xdata, data[ix_depth[ii], :], c=cmap(ii / (num_curves - 1.0)))

    # Plot the median curve
    median_curve = data[ix_depth[0], :]
    ax.plot(xdata, median_curve, "k-", lw=2)

    return fig


def banddepth(data, method="MBD"):
    """
    Calculate the band depth for a set of functional curves

    Band depth is an order statistic for functional data (see `fboxplot`), with
    a higher band depth indicating larger "centrality".  In analog to scalar
    data, the functional curve with highest band depth is called the median
    curve, and the band made up from the first N/2 of N curves is the 50%
    central region.

    Parameters
    ----------
    data : array_like
        The vectors of functions to compute the band depth of, a 2-D array
        (or a DataFrame).
        The first axis is the function index, the second axis the one along
        which the function is defined.  So ``data[0, :]`` is the first
        functional curve.
    method : {"MBD", "BD2"}, optional
        Whether to use the modified band depth ("MBD", the default) or the
        original band depth (with J=2) of [1]_ ("BD2").  See Notes for
        details.

    Returns
    -------
    ndarray
        Depth values for functional curves.

    Notes
    -----
    Functional band depth as an order statistic for functional data was
    proposed in [1]_ and applied to functional boxplots and bagplots in [2]_.

    The method 'BD2' checks for each curve whether it lies completely inside
    bands constructed from two curves.  All permutations of two curves in the
    set of curves are used, and the band depth is normalized to one.  Due to
    the complete curve having to fall within the band, this method yields a lot
    of ties.

    The method 'MBD' is similar to 'BD2', but checks the fraction of the curve
    falling within the bands.  It therefore generates very few ties.  As in
    'BD2', a value equal to a value of a bounding curve counts as inside the
    band, so tied values do not make the depth depend on the order of the
    curves.

    .. versionchanged:: 0.16.0

       For 'MBD', tied values used to be assigned arbitrary ranks, so the
       depths of data with tied values can differ from those of earlier
       versions.

    The method 'MBD' uses the rank-based implementation proposed in [3]_. The
    ranks at each point are not sufficient for 'BD2', since the same two curves
    have to bound the curve at all points. The method 'BD2' therefore compares
    each curve with all other curves at all sampled points. A value equal to a
    value of a bounding curve counts as inside the band, so that a curve is
    inside every band that has a curve equal to it as a boundary.

    Both methods only use the values at the sampled points. The curves are not
    interpolated, and curves that cross between two sampled points do not
    change the depth. 'BD2' is slower than 'MBD', and its cost increases with
    the number of points at which a curve is equal to other curves.

    References
    ----------
    .. [1] S. Lopez-Pintado and J. Romo, "On the Concept of Depth for
           Functional Data", Journal of the American Statistical Association,
           vol.  104, pp. 718-734, 2009.
    .. [2] Y. Sun and M.G. Genton, "Functional Boxplots", Journal of
           Computational and Graphical Statistics, vol. 20, pp. 1-19, 2011.
    .. [3] Y. Sun, M. G. Gentonb and D. W. Nychkac, "Exact fast computation
           of band depth for large functional datasets: How quickly can one
           million curves be ranked?", Journal for the Rapid Dissemination
           of Statistics Research, vol. 1, pp. 68-74, 2012.
    """
    data = array_like(data, "data", dtype=np.double, ndim=2)
    n, p = data.shape

    def _row_keys(patterns):
        # Pack boolean rows into bytes and view each row as a single item
        packed = np.packbits(patterns, axis=1, bitorder="little")
        return np.ascontiguousarray(packed).view(f"V{packed.shape[1]}").ravel()

    # band depth
    def _fbd2():
        depth = np.empty(n)
        for i, curve in enumerate(data):
            above = data > curve
            below = data < curve
            neither = ~(above | below)
            equal = neither.all(axis=1)
            strict = ~neither.any(axis=1)
            tied = ~(equal | strict)

            # Any band with an endpoint identical to the target contains it.
            n_equal = int(equal.sum())
            total = n_equal * (n - n_equal) + n_equal * (n_equal - 1) // 2

            # Curves strictly above or below the target at every point enclose
            # it only in pairs with complementary comparison patterns.
            keys = _row_keys(np.concatenate([above[strict], below[strict]]))
            found, inverse = np.unique(keys, return_inverse=True)
            counts = np.bincount(inverse[: strict.sum()], minlength=len(found))
            # Each pair is counted from both of its curves.
            total += int(counts[inverse[strict.sum() :]].sum()) // 2

            # Curves equal to the target at some, but not all, points enclose
            # it in a pair unless both are strictly on the same side of it at
            # some point.
            if tied.any():
                sides = np.hstack([above, below])
                _, first, weight = np.unique(
                    _row_keys(sides[tied]), return_index=True, return_counts=True
                )
                patterns = sides[tied][first].astype(np.float32)
                strict_sides = sides[strict].astype(np.float32)
                step = max(1, 2**22 // max(len(strict_sides), len(patterns)))
                tied_pairs = 0
                for start in range(0, len(patterns), step):
                    block = patterns[start : start + step]
                    count = weight[start : start + step]
                    disjoint = (block @ strict_sides.T) == 0
                    total += int(count @ disjoint.sum(axis=1))
                    disjoint = (block @ patterns.T) == 0
                    tied_pairs += int(count @ (disjoint @ weight))
                # Each pair is counted from both of its curves.
                total += tied_pairs // 2
            depth[i] = total
        return depth / comb(n, 2)

    # modified band depth
    def _fmbd():
        down = rankdata(data, method="min", axis=0) - 1
        up = n - rankdata(data, method="max", axis=0)
        # Exclude only pairs lying strictly on the same side of the curve.
        outside = comb(down, 2) + comb(up, 2)
        return 1 - np.sum(outside, axis=1) / (p * comb(n, 2))

    method = string_like(method, "method", options=("MBD", "BD2"), lower=False)
    if method == "BD2":
        depth = _fbd2()
    else:  # method == "MBD"
        depth = _fmbd()

    return depth
