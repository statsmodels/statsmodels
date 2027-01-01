"""
Asymmetric kernels for R+ and unit interval

References
----------

.. [1] Bouezmarni, Taoufik, and Olivier Scaillet. 2005. “Consistency of
   Asymmetric Kernel Density Estimators and Smoothed Histograms with
   Application to Income Data.” Econometric Theory 21 (2): 390-412.

.. [2] Chen, Song Xi. 1999. “Beta Kernel Estimators for Density Functions.”
   Computational Statistics & Data Analysis 31 (2): 131-45.
   https://doi.org/10.1016/S0167-9473(99)00010-9.

.. [3] Chen, Song Xi. 2000. “Probability Density Function Estimation Using
   Gamma Kernels.”
   Annals of the Institute of Statistical Mathematics 52 (3): 471-80.
   https://doi.org/10.1023/A:1004165218295.

.. [4] Jin, Xiaodong, and Janusz Kawczak. 2003. “Birnbaum-Saunders and
   Lognormal Kernel Estimators for Modelling Durations in High Frequency
   Financial Data.” Annals of Economics and Finance 4: 103-24.

.. [5] Micheaux, Pierre Lafaye de, and Frédéric Ouimet. 2020. “A Study of Seven
   Asymmetric Kernels for the Estimation of Cumulative Distribution Functions,”
   November. https://arxiv.org/abs/2011.14893v1.

.. [6] Mombeni, Habib Allah, B Masouri, and Mohammad Reza Akhoond. 2019.
   “Asymmetric Kernels for Boundary Modification in Distribution Function
   Estimation.” REVSTAT, 1-27.

.. [7] Scaillet, O. 2004. “Density Estimation Using Inverse and Reciprocal
   Inverse Gaussian Kernels.”
   Journal of Nonparametric Statistics 16 (1-2): 217-26.
   https://doi.org/10.1080/10485250310001624819.


Created on Mon Mar  8 11:12:24 2021

Author: Josef Perktold
License: BSD-3

"""

from decimal import Decimal
import warnings

import numpy as np
from scipy import special, stats

from statsmodels.tools._validation import float_like, is_float_like
from statsmodels.tools._validation.validation import _check_complex
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

doc_params = """\
Parameters
    ----------
    x : float or ndarray
        Points at which the kernel is evaluated. ``x`` is a scalar or an
        array that broadcasts against `sample`, for example an array of shape
        (m, 1) for m points.
    sample : array_like
        1-d sample from which the kernel estimate is computed.

        .. versionchanged:: 0.16.0

           Complex ``x`` and ``sample`` with a nonzero imaginary part are
           deprecated and give a ``FutureWarning``. They will raise a
           ``TypeError`` after statsmodels 0.18 is released.
    bw : float
        Bandwidth parameter, there is currently no default value for it.
        ``bw`` has to be positive.

        .. versionchanged:: 0.16.0

           A ``bw`` that is not positive or is nan raises a ValueError.
           Previously the kernel values were nan or a ZeroDivisionError was
           raised.

        .. deprecated:: 0.16.0

           An array with one bandwidth for each point of `sample` gives a
           ``FutureWarning``. It will raise a ``TypeError`` in statsmodels
           0.18.

    Returns
    -------
    ndarray
        Kernel values at each point in `sample`, of shape (nobs,) for a scalar
        ``x`` and of shape (m, nobs) for ``x`` of shape (m, 1)."""


def pdf_kernel_asym(x, sample, bw, kernel_type, weights=None, batch_size=10):
    """Density estimate based on asymmetric kernel

    Parameters
    ----------
    x : float or array_like
        Points for which density is evaluated. ``x`` can be scalar or 1-dim.
    sample : array_like
        1-d sample from which kernel estimate is computed.
    bw : float
        Bandwidth parameter, there is currently no default value for it.
        ``bw`` has to be positive.

        .. deprecated:: 0.16.0

           An array with one positive bandwidth for each point of `sample`,
           and, for a callable `kernel_type`, any `bw` that is not a number,
           give a ``FutureWarning``. They will raise a ``TypeError`` in
           statsmodels 0.18.
    kernel_type : str or callable
        Kernel name or kernel function.
        Currently supported kernel names are "beta", "beta2", "gamma",
        "gamma2", "bs", "invgamma", "invgauss", "lognorm", "recipinvgauss" and
        "weibull", see :func:`kernel_pdf_beta` and the other ``kernel_pdf_*``
        functions. A callable is called as ``kernel_type(x, sample, bw)``,
        like these functions, and returns the kernel values with the sample
        points along the last axis.
    weights : None or array_like, optional
        Weights of the sample points. The estimate is the sum of the kernel
        values at the sample points times the weights. No weights corresponds
        to uniform weighting of each component with 1 / nobs, where nobs is
        the size of `sample`.

        .. deprecated:: 0.16.0

           The weights are used as given, without normalizing them, so they
           have to sum to one for a density estimate. Weights whose sum
           differs from one by more than 1e-6 give a FutureWarning. After
           statsmodels 0.18 is released, the weights will be divided by
           their sum.
    batch_size : float, optional
        If x is an 1-dim array, then points can be evaluated in vectorized
        form. To limit the amount of memory, a loop works in batches.
        Evaluation points and sample points are split so that the
        intermediate kernel arrays have at most ``batch_size * 1000``
        elements. The value does not need to be an integer.

        Default is to have at most 10000 elements in intermediate arrays.

        .. versionchanged:: 0.16.0

           ``batch_size`` bounds the size of the intermediate kernel arrays
           on both axes, the evaluation points and the sample. Previously a
           sample with more than ``batch_size * 1000`` observations raised an
           error. A single-element ``x`` now always returns a scalar.

        .. deprecated:: 0.16.0

           A :class:`decimal.Decimal` is converted to a float with a
           ``FutureWarning``. It will raise a ``TypeError`` in statsmodels
           0.18.

       Complex ``x`` and ``sample`` with a nonzero imaginary part are deprecated and
       give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18
       is released.

    Returns
    -------
    pdf : float or ndarray
        Estimate of pdf at points x. A float is returned if ``x`` is a scalar
        or has a single element, otherwise an ndarray with one entry for each
        element of ``x``.

    Raises
    ------
    TypeError
        If ``batch_size`` is not a number, for example None, a str or a
        bool, or if ``bw`` is not a number, for example None or a str. A
        bool ``bw`` is deprecated: it gives a FutureWarning and is used as a
        float, and will raise a TypeError after statsmodels 0.18 is released.
    ValueError
        If ``batch_size * 1000`` is smaller than 1 or is nan, if ``bw`` is not
        positive or is nan, or if ``kernel_type`` is neither a callable nor
        one of the kernel names.

        .. versionchanged:: 0.16.0

           A ``bw`` that is not positive or is nan and an unknown kernel name
           raise a ValueError. Previously the estimate was nan, or a
           ZeroDivisionError or a KeyError was raised.

    Notes
    -----
    The kernels "beta" and "beta2" are for data in the unit interval and
    ``x`` in [0, 1]. The other kernels are for positive data and ``x >= 0``.
    At ``x = 0`` the kernels "bs", "invgamma", "invgauss", "lognorm" and
    "weibull" are degenerate, and their values are the limits as ``x``
    decreases to 0. For ``x < bw`` the "recipinvgauss" kernel of Scaillet
    (2004) has total mass less than one. At other points the returned values
    are not estimates, most kernels return nan there.

    .. versionchanged:: 0.16.0

       The estimates at ``x = 0`` with the kernels "bs", "invgamma",
       "invgauss", "lognorm" and "weibull", and at ``0 <= x <= bw`` with
       "recipinvgauss", were nan.
    """

    kfunc = _get_kernel(kernel_type, kernel_dict_pdf)
    bw = _check_bw_of_kernel(bw, sample, kernel_type)

    max_elements = _check_batch_size(batch_size)
    if not is_float_like(bw):
        # a deprecated bw is not split into blocks, so neither is the sample
        max_elements = max(max_elements, len(sample))
    _check_weights_sum(weights)

    if np.size(x) * len(sample) < max_elements:
        # no batch-loop
        if np.size(x) > 1:
            x = np.asarray(x)[:, None]
        elif np.ndim(x) > 0:
            # one-element list, tuple, Series or array: an array is needed
            # for the arithmetic inside the kernel. Scalars and 0-dim arrays
            # are passed on unchanged.
            x = np.asarray(x)

        pdfi = kfunc(x, sample, bw)
        if weights is None:
            pdf = pdfi.mean(-1)
        else:
            pdf = pdfi @ weights
    else:
        pdf = _kernel_asym_batch(
            kfunc, np.atleast_1d(x), sample, bw, weights, max_elements
        )

    return pdf


def cdf_kernel_asym(x, sample, bw, kernel_type, weights=None, batch_size=10):
    """Estimate of cumulative distribution based on asymmetric kernel

    Parameters
    ----------
    x : float or array_like
        Points for which cdf is evaluated. ``x`` can be scalar or 1-dim.
    sample : array_like
        1-d sample from which kernel estimate is computed.
    bw : float
        Bandwidth parameter, there is currently no default value for it.
        ``bw`` has to be positive.

        .. deprecated:: 0.16.0

           An array with one positive bandwidth for each point of `sample`,
           and, for a callable `kernel_type`, any `bw` that is not a number,
           give a ``FutureWarning``. They will raise a ``TypeError`` in
           statsmodels 0.18.
    kernel_type : str or callable
        Kernel name or kernel function.
        Currently supported kernel names are "beta", "beta2", "gamma",
        "gamma2", "bs", "invgamma", "invgauss", "lognorm", "recipinvgauss" and
        "weibull", see :func:`kernel_cdf_beta` and the other ``kernel_cdf_*``
        functions. A callable is called as ``kernel_type(x, sample, bw)``,
        like these functions, and returns the kernel values with the sample
        points along the last axis.
    weights : None or array_like, optional
        Weights of the sample points. The estimate is the sum of the kernel
        values at the sample points times the weights. No weights corresponds
        to uniform weighting of each component with 1 / nobs, where nobs is
        the size of `sample`.

        .. deprecated:: 0.16.0

           The weights are used as given, without normalizing them, so they
           have to sum to one for a cdf estimate. Weights whose sum differs
           from one by more than 1e-6 give a FutureWarning. After
           statsmodels 0.18 is released, the weights will be divided by
           their sum.
    batch_size : float, optional
        If x is an 1-dim array, then points can be evaluated in vectorized
        form. To limit the amount of memory, a loop works in batches.
        Evaluation points and sample points are split so that the
        intermediate kernel arrays have at most ``batch_size * 1000``
        elements. The value does not need to be an integer.

        Default is to have at most 10000 elements in intermediate arrays.

        .. versionchanged:: 0.16.0

           ``batch_size`` bounds the size of the intermediate kernel arrays
           on both axes, the evaluation points and the sample. Previously a
           sample with more than ``batch_size * 1000`` observations raised an
           error. A single-element ``x`` now always returns a scalar.

        .. deprecated:: 0.16.0

           A :class:`decimal.Decimal` is converted to a float with a
           ``FutureWarning``. It will raise a ``TypeError`` in statsmodels
           0.18.

       Complex ``x`` and ``sample`` with a nonzero imaginary part are deprecated and
       give a ``FutureWarning``. They will raise a ``TypeError`` after statsmodels 0.18
       is released.

    Returns
    -------
    cdf : float or ndarray
        Estimate of cdf at points x. A float is returned if ``x`` is a scalar
        or has a single element, otherwise an ndarray with one entry for each
        element of ``x``.

    Raises
    ------
    TypeError
        If ``batch_size`` is not a number, for example None, a str or a
        bool, or if ``bw`` is not a number, for example None or a str. A
        bool ``bw`` is deprecated: it gives a FutureWarning and is used as a
        float, and will raise a TypeError after statsmodels 0.18 is released.
    ValueError
        If ``batch_size * 1000`` is smaller than 1 or is nan, if ``bw`` is not
        positive or is nan, or if ``kernel_type`` is neither a callable nor
        one of the kernel names.

        .. versionchanged:: 0.16.0

           A ``bw`` that is not positive or is nan and an unknown kernel name
           raise a ValueError. Previously the estimate was nan, or a
           ZeroDivisionError or a KeyError was raised.

    Notes
    -----
    The kernel cdf estimate at ``x`` is the weighted mean over the sample of
    the survival function of the kernel distribution at ``x``, that is of
    the probability that a random variable with the kernel distribution
    exceeds the sample point, as in [1]_ and [2]_. As ``bw`` decreases, the
    kernel distribution concentrates at ``x`` and this probability
    converges to the indicator that the sample point is less than ``x``.

    The kernels "beta" and "beta2" are for data in the unit interval and
    ``x`` in [0, 1]. The other kernels are for positive data and ``x >= 0``.
    At ``x = 0`` the kernels "bs", "invgamma", "invgauss", "lognorm" and
    "weibull" are degenerate, and their values are the limits as ``x``
    decreases to 0. For ``x < bw`` the "recipinvgauss" kernel of Scaillet
    (2004) has total mass less than one. At other points the returned values
    are not estimates, most kernels return nan there.

    .. versionchanged:: 0.16.0

       The estimates at ``x = 0`` with the kernels "bs", "invgamma",
       "invgauss", "lognorm" and "weibull", and at ``0 <= x <= bw`` with
       "recipinvgauss", were nan.

    References
    ----------
    .. [1] Mombeni, Habib Allah, B Masouri, and Mohammad Reza Akhoond. 2019.
       “Asymmetric Kernels for Boundary Modification in Distribution Function
       Estimation.” REVSTAT, 1-27.

    .. [2] Micheaux, Pierre Lafaye de, and Frédéric Ouimet. 2020. “A Study of
       Seven Asymmetric Kernels for the Estimation of Cumulative Distribution
       Functions,” November. https://arxiv.org/abs/2011.14893v1.
    """

    kfunc = _get_kernel(kernel_type, kernel_dict_cdf)
    bw = _check_bw_of_kernel(bw, sample, kernel_type)

    max_elements = _check_batch_size(batch_size)
    if not is_float_like(bw):
        # a deprecated bw is not split into blocks, so neither is the sample
        max_elements = max(max_elements, len(sample))
    _check_weights_sum(weights)

    if np.size(x) * len(sample) < max_elements:
        # no batch-loop
        if np.size(x) > 1:
            x = np.asarray(x)[:, None]
        elif np.ndim(x) > 0:
            # one-element list, tuple, Series or array: an array is needed
            # for the arithmetic inside the kernel. Scalars and 0-dim arrays
            # are passed on unchanged.
            x = np.asarray(x)

        cdfi = kfunc(x, sample, bw)
        if weights is None:
            cdf = cdfi.mean(-1)
        else:
            cdf = cdfi @ weights
    else:
        cdf = _kernel_asym_batch(
            kfunc, np.atleast_1d(x), sample, bw, weights, max_elements
        )

    return cdf


def _get_kernel(kernel_type, kernel_dict):
    """Return the kernel function for a kernel name or a callable.

    Parameters
    ----------
    kernel_type : str or callable
        Kernel name, a key of `kernel_dict`, or kernel function.
    kernel_dict : dict
        Kernel functions by name, ``kernel_dict_pdf`` or ``kernel_dict_cdf``.

    Returns
    -------
    callable
        The kernel function.

    Raises
    ------
    ValueError
        If `kernel_type` is neither a callable nor a key of `kernel_dict`.
    """
    if callable(kernel_type):
        return kernel_type
    if isinstance(kernel_type, str) and kernel_type in kernel_dict:
        return kernel_dict[kernel_type]
    names = ", ".join(f'"{name}"' for name in kernel_dict)
    raise ValueError(
        f"kernel_type must be a callable or one of {names}. Got {kernel_type!r}."
    )


def _check_bw_of_kernel(bw, sample, kernel_type):
    """Return the bandwidth that is passed to the kernel.

    Parameters
    ----------
    bw : float
        Bandwidth.
    sample : array_like
        The sample.
    kernel_type : str or callable
        Kernel name or kernel function.

    Returns
    -------
    object
        `bw` checked by ``_check_bw``, or unchanged if it is not a number and
        `kernel_type` is callable, which is deprecated.
    """
    try:
        # a callable kernel receives its bw unchanged, also an array
        return _check_bw(bw, None if callable(kernel_type) else sample)
    except TypeError:
        if not callable(kernel_type):
            raise
        warnings.warn(
            "A bw that is not a number is deprecated for a callable "
            "kernel_type and will raise a TypeError in statsmodels 0.18. It is "
            "passed to kernel_type unchanged. Pass bw as a float, and bind "
            "other values in kernel_type, for example with functools.partial.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        return bw


def _check_bw(bw, sample=None):
    """Return the bandwidth as a float.

    Parameters
    ----------
    bw : float
        Bandwidth.
    sample : array_like, optional
        The sample. If given, `bw` can be an array with one bandwidth for each
        point of `sample`, which is deprecated.

    Returns
    -------
    float or ndarray
        `bw` as a float, or as a float array with one bandwidth for each point
        of `sample`.

    Raises
    ------
    TypeError
        If `bw` is not float_like, for example None or a str.
    ValueError
        If `bw` is not positive or is nan.

    Warns
    -----
    FutureWarning
        If `bw` is a bool, which is used as a float, or an array with one
        bandwidth for each point of `sample`. They will raise a TypeError
        after statsmodels 0.18 is released.
    """
    if np.ndim(bw) == 1 and np.size(bw) > 1 and np.shape(bw) == np.shape(sample):
        values = np.asarray(bw)
        if values.dtype.kind in "iuf" and np.all(values > 0):
            warnings.warn(
                "An array bw with one bandwidth for each point of sample is "
                "deprecated and will raise a TypeError in statsmodels 0.18. "
                "Each bandwidth is used for its point. Pass bw as a float "
                "instead.",
                FutureWarning,
                stacklevel=_stacklevel_outside_statsmodels(),
            )
            return values.astype(float)
    if isinstance(bw, (bool, np.bool_)):
        warnings.warn(
            f"Passing a bool as bw is deprecated, and bw={bw} is used as "
            f"bw={float(bw)}. After statsmodels 0.18 is released, a bool will "
            "raise a TypeError. Pass a positive float instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        bw = float(bw)
    bw = float_like(bw, "bw")
    # written so that nan fails the check
    if not bw > 0:
        raise ValueError(f"bw must be positive. Got bw={bw}.")
    return bw


def _check_batch_size(batch_size):
    """Return the maximum number of elements of an intermediate kernel array.

    Parameters
    ----------
    batch_size : float
        Batch size in units of 1000 elements.

    Returns
    -------
    float
        ``batch_size * 1000``, which is at least 1.

    Raises
    ------
    TypeError
        If `batch_size` is not float_like, for example None, a str or a bool.
    ValueError
        If ``batch_size * 1000`` is smaller than 1 or is nan.
    """
    if isinstance(batch_size, Decimal) and batch_size.is_finite():
        warnings.warn(
            "A decimal.Decimal batch_size is deprecated and will raise a "
            "TypeError in statsmodels 0.18. It is converted to a float. Pass "
            f"batch_size={float(batch_size)} instead.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        batch_size = float(batch_size)
    batch_size = float_like(batch_size, "batch_size")
    max_elements = batch_size * 1000
    # written so that nan fails the check
    if not max_elements >= 1:
        raise ValueError(
            "batch_size * 1000 must be at least 1, the maximum number of "
            f"elements in an intermediate array. Got batch_size={batch_size}."
        )
    return max_elements


def _warn_deprecated_kernel(name, replacement):
    """Warn that an unused explicit-formula kernel function is deprecated."""
    warnings.warn(
        f"{name} is not used. It is deprecated and will be removed after "
        f"statsmodels 0.18 is released. Use {replacement} instead.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )


def _kernel_asym_batch(kfunc, x, sample, bw, weights, max_elements):
    """Evaluate the weighted kernel sum in blocks of bounded size.

    Evaluation points and sample points are split so that each call of
    ``kfunc`` handles at most ``max_elements`` elements.  If the sample alone
    exceeds that budget, one evaluation point is combined with a sample block
    of at most ``max_elements`` points.

    Parameters
    ----------
    kfunc : callable
        Kernel function returning an array with one row per evaluation point
        and one column per sample point.
    x : ndarray
        Array of evaluation points, typically 1-dim.
    sample : array_like
        1-dim sample from which the kernel estimate is computed.
    bw : float
        Bandwidth parameter.
    weights : None or array_like
        If None, the kernel values are averaged over the sample.  Otherwise
        they are summed with these weights, without normalizing them.
    max_elements : int or float
        Upper bound for the number of elements of the intermediate kernel
        arrays, that is ``batch_size * 1000``.

    Returns
    -------
    float or ndarray
        Estimate at the points in `x`.  A scalar is returned if `x` has a
        single element and at most one dimension.
    """
    nobs = len(sample)

    # Evaluation points that can be combined with the full sample.  A
    # non-integer ``batch_size`` was accepted before, so cast for ``range``.
    max_x = max(1, int(max_elements // nobs))
    # Sample points that can be combined with ``max_x`` evaluation points.
    max_obs = max(1, int(max_elements // max_x))

    # The sample only has to be materialized when it is split.  Otherwise the
    # kernel receives the caller's object (Series, list, ...) unchanged.
    sample_array = np.asarray(sample) if nobs > max_obs else None

    if weights is not None:
        weights = np.asarray(weights)
        if weights.ndim == 0 or weights.shape[0] != nobs:
            raise ValueError("weights must have one entry per sample point")

    estimates = []
    for start in range(0, len(x), max_x):
        x_block = x[start : start + max_x]
        chunk_sums = []
        for obs_start in range(0, nobs, max_obs):
            obs_stop = obs_start + max_obs
            if sample_array is None:
                sample_chunk = sample
            else:
                sample_chunk = sample_array[obs_start:obs_stop]
            kernel = kfunc(x_block[:, None], sample_chunk, bw)
            if weights is None:
                chunk_sums.append(kernel.sum(-1))
            else:
                chunk_sums.append(kernel @ weights[obs_start:obs_stop])
        block = np.sum(chunk_sums, axis=0)
        if weights is None:
            block = block / nobs
        estimates.append(block)

    estimate = np.concatenate(estimates)
    if np.size(x) == 1 and x.ndim <= 1:
        estimate = estimate[0]
    return estimate


def _check_weights_sum(weights):
    """Warn if the weights do not sum to one.

    Parameters
    ----------
    weights : None or array_like
        Weights of the sample points, with one column for each estimate if
        they are 2-dim.

    Warns
    -----
    FutureWarning
        If the sum of the weights, of a column if they are 2-dim, differs
        from one by more than 1e-6 or is nan.
    """
    if weights is None:
        return
    totals = np.sum(np.asarray(weights, dtype=float), axis=0)
    # The tolerance allows for rounding, also of float32 weights that were
    # divided by their sum. The comparison is written so that nan warns.
    if not np.all(np.abs(totals - 1) <= 1e-6):
        warnings.warn(
            "The weights do not sum to one, and they are used as given. After "
            "statsmodels 0.18 is released, the weights will be divided by "
            "their sum, which changes the estimate. Divide the weights by "
            "their sum to get that estimate now and to avoid this warning.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )


def _beta_pdf(sample, a, b):
    # scipy 1.8 warns "divide by zero" when the pdf of a beta distribution
    # with a large shape parameter underflows to 0, near x = 1
    with np.errstate(divide="ignore"):
        return stats.beta.pdf(sample, a, b)


def kernel_pdf_beta(x, sample, bw):
    bw = _check_bw(bw, sample)
    x = _check_complex(x, "x")
    sample = _check_complex(sample, "sample")
    # Beta kernel for density, pdf, estimation
    return _beta_pdf(sample, x / bw + 1, (1 - x) / bw + 1)


kernel_pdf_beta.__doc__ = f"""\
    Beta kernel for density, pdf, estimation

    The kernel of Chen (1999) is the density of the beta distribution with
    shape parameters ``x / bw + 1`` and ``(1 - x) / bw + 1``, for ``x`` in
    the unit interval.

    {doc_params}

    References
    ----------
    .. [1] Bouezmarni, Taoufik, and Olivier Scaillet. 2005. “Consistency of
       Asymmetric Kernel Density Estimators and Smoothed Histograms with
       Application to Income Data.” Econometric Theory 21 (2): 390-412.

    .. [2] Chen, Song Xi. 1999. “Beta Kernel Estimators for Density Functions.”
       Computational Statistics & Data Analysis 31 (2): 131-45.
       https://doi.org/10.1016/S0167-9473(99)00010-9.
    """


def kernel_cdf_beta(x, sample, bw):
    bw = _check_bw(bw, sample)
    x = _check_complex(x, "x")
    sample = _check_complex(sample, "sample")
    # Beta kernel for cumulative distribution, cdf, estimation
    return stats.beta.sf(sample, x / bw + 1, (1 - x) / bw + 1)


kernel_cdf_beta.__doc__ = f"""\
    Beta kernel for cumulative distribution, cdf, estimation

    The kernel is the survival function of the beta distribution with shape
    parameters ``x / bw + 1`` and ``(1 - x) / bw + 1``, for ``x`` in the
    unit interval.

    {doc_params}

    References
    ----------
    .. [1] Bouezmarni, Taoufik, and Olivier Scaillet. 2005. “Consistency of
       Asymmetric Kernel Density Estimators and Smoothed Histograms with
       Application to Income Data.” Econometric Theory 21 (2): 390-412.

    .. [2] Chen, Song Xi. 1999. “Beta Kernel Estimators for Density Functions.”
       Computational Statistics & Data Analysis 31 (2): 131-45.
       https://doi.org/10.1016/S0167-9473(99)00010-9.
    """


def kernel_pdf_beta2(x, sample, bw):
    bw = _check_bw(bw, sample)
    x = _check_complex(x, "x")
    sample = _check_complex(sample, "sample")
    # Beta kernel for density, pdf, estimation with boundary corrections

    # a = 2 * bw**2 + 2.5 -
    #     np.sqrt(4 * bw**4 + 6 * bw**2 + 2.25 - x**2 - x / bw)
    # terms a1 and a2 are independent of x
    a1 = 2 * bw**2 + 2.5
    a2 = 4 * bw**4 + 6 * bw**2 + 2.25

    if np.size(x) == 1:
        # without vectorizing:
        if x < 2 * bw:
            a = a1 - np.sqrt(a2 - x**2 - x / bw)
            pdf = _beta_pdf(sample, a, (1 - x) / bw)
        elif x > (1 - 2 * bw):
            x_ = 1 - x
            a = a1 - np.sqrt(a2 - x_**2 - x_ / bw)
            pdf = _beta_pdf(sample, x / bw, a)
        else:
            pdf = _beta_pdf(sample, x / bw, (1 - x) / bw)
    else:
        alpha = x / bw
        beta = (1 - x) / bw

        mask_low = x < 2 * bw
        x_ = x[mask_low]
        alpha[mask_low] = a1 - np.sqrt(a2 - x_**2 - x_ / bw)

        mask_upp = x > (1 - 2 * bw)
        x_ = 1 - x[mask_upp]
        beta[mask_upp] = a1 - np.sqrt(a2 - x_**2 - x_ / bw)

        pdf = _beta_pdf(sample, alpha, beta)

    return pdf


kernel_pdf_beta2.__doc__ = f"""\
    Beta kernel for density, pdf, estimation with boundary corrections

    The modified kernel of Chen (1999) is the density of the beta
    distribution with shape parameters ``x / bw`` and ``(1 - x) / bw`` for
    ``2 * bw <= x <= 1 - 2 * bw``. For ``x < 2 * bw`` the first shape
    parameter is ``rho(x)``, for ``x > 1 - 2 * bw`` the second one is
    ``rho(1 - x)``, where::

        rho(z) = 2 * bw**2 + 2.5
                 - sqrt(4 * bw**4 + 6 * bw**2 + 2.25 - z**2 - z / bw)

    ``x`` is in the unit interval, and ``bw`` is less than 1/4 so that the
    two boundary regions do not overlap.

    {doc_params}

    References
    ----------
    .. [1] Bouezmarni, Taoufik, and Olivier Scaillet. 2005. “Consistency of
       Asymmetric Kernel Density Estimators and Smoothed Histograms with
       Application to Income Data.” Econometric Theory 21 (2): 390-412.

    .. [2] Chen, Song Xi. 1999. “Beta Kernel Estimators for Density Functions.”
       Computational Statistics & Data Analysis 31 (2): 131-45.
       https://doi.org/10.1016/S0167-9473(99)00010-9.
    """


def kernel_cdf_beta2(x, sample, bw):
    bw = _check_bw(bw, sample)
    x = _check_complex(x, "x")
    sample = _check_complex(sample, "sample")
    # Beta kernel for cdf estimation with boundary correction

    # a = 2 * bw**2 + 2.5 -
    #     np.sqrt(4 * bw**4 + 6 * bw**2 + 2.25 - x**2 - x / bw)
    # terms a1 and a2 are independent of x
    a1 = 2 * bw**2 + 2.5
    a2 = 4 * bw**4 + 6 * bw**2 + 2.25

    if np.size(x) == 1:
        # without vectorizing:
        if x < 2 * bw:
            a = a1 - np.sqrt(a2 - x**2 - x / bw)
            pdf = stats.beta.sf(sample, a, (1 - x) / bw)
        elif x > (1 - 2 * bw):
            x_ = 1 - x
            a = a1 - np.sqrt(a2 - x_**2 - x_ / bw)
            pdf = stats.beta.sf(sample, x / bw, a)
        else:
            pdf = stats.beta.sf(sample, x / bw, (1 - x) / bw)
    else:
        alpha = x / bw
        beta = (1 - x) / bw
        mask_low = x < 2 * bw

        x_ = x[mask_low]
        alpha[mask_low] = a1 - np.sqrt(a2 - x_**2 - x_ / bw)

        mask_upp = x > (1 - 2 * bw)
        x_ = 1 - x[mask_upp]
        beta[mask_upp] = a1 - np.sqrt(a2 - x_**2 - x_ / bw)

        pdf = stats.beta.sf(sample, alpha, beta)

    return pdf


kernel_cdf_beta2.__doc__ = f"""\
    Beta kernel for cdf estimation with boundary correction

    The kernel is the survival function of the beta distribution of the
    modified kernel of Chen (1999), see :func:`kernel_pdf_beta2`.

    {doc_params}

    References
    ----------
    .. [1] Bouezmarni, Taoufik, and Olivier Scaillet. 2005. “Consistency of
       Asymmetric Kernel Density Estimators and Smoothed Histograms with
       Application to Income Data.” Econometric Theory 21 (2): 390-412.

    .. [2] Chen, Song Xi. 1999. “Beta Kernel Estimators for Density Functions.”
       Computational Statistics & Data Analysis 31 (2): 131-45.
       https://doi.org/10.1016/S0167-9473(99)00010-9.
    """


def kernel_pdf_gamma(x, sample, bw):
    bw = _check_bw(bw, sample)
    x = _check_complex(x, "x")
    sample = _check_complex(sample, "sample")
    # Gamma kernel for density, pdf, estimation
    pdfi = stats.gamma.pdf(sample, x / bw + 1, scale=bw)
    return pdfi


kernel_pdf_gamma.__doc__ = f"""\
    Gamma kernel for density, pdf, estimation

    The kernel of Chen (2000) is the density of the gamma distribution with
    shape ``x / bw + 1`` and scale ``bw``, for ``x >= 0``.

    {doc_params}

    References
    ----------
    .. [1] Bouezmarni, Taoufik, and Olivier Scaillet. 2005. “Consistency of
       Asymmetric Kernel Density Estimators and Smoothed Histograms with
       Application to Income Data.” Econometric Theory 21 (2): 390-412.

    .. [2] Chen, Song Xi. 2000. “Probability Density Function Estimation Using
       Gamma Kernels.”
       Annals of the Institute of Statistical Mathematics 52 (3): 471-80.
       https://doi.org/10.1023/A:1004165218295.
    """


def kernel_cdf_gamma(x, sample, bw):
    bw = _check_bw(bw, sample)
    x = _check_complex(x, "x")
    sample = _check_complex(sample, "sample")
    # Gamma kernel for cumulative distribution, cdf, estimation
    # The cdf estimate is the mean of the probability that a variable with the
    # kernel distribution at x exceeds the sample points, see cdf_kernel_asym.
    cdfi = stats.gamma.sf(sample, x / bw + 1, scale=bw)
    return cdfi


kernel_cdf_gamma.__doc__ = f"""\
    Gamma kernel for cumulative distribution, cdf, estimation

    The kernel is the survival function of the gamma distribution with shape
    ``x / bw + 1`` and scale ``bw``, for ``x >= 0``.

    {doc_params}

    References
    ----------
    .. [1] Bouezmarni, Taoufik, and Olivier Scaillet. 2005. “Consistency of
       Asymmetric Kernel Density Estimators and Smoothed Histograms with
       Application to Income Data.” Econometric Theory 21 (2): 390-412.

    .. [2] Chen, Song Xi. 2000. “Probability Density Function Estimation Using
       Gamma Kernels.”
       Annals of the Institute of Statistical Mathematics 52 (3): 471-80.
       https://doi.org/10.1023/A:1004165218295.
    """


def kernel_pdf_gamma2(x, sample, bw):
    bw = _check_bw(bw, sample)
    x = _check_complex(x, "x")
    sample = _check_complex(sample, "sample")
    # Gamma kernel for density, pdf, estimation with boundary correction
    if np.size(x) == 1:
        # without vectorizing, easier to read
        if x < 2 * bw:
            a = (x / bw) ** 2 / 4 + 1
        else:
            a = x / bw
    else:
        a = x / bw
        mask = x < 2 * bw
        a[mask] = a[mask] ** 2 / 4 + 1
    pdf = stats.gamma.pdf(sample, a, scale=bw)

    return pdf


kernel_pdf_gamma2.__doc__ = f"""\
    Gamma kernel for density, pdf, estimation with boundary correction

    The modified kernel of Chen (2000) is the density of the gamma
    distribution with shape ``rho(x)`` and scale ``bw``, where
    ``rho(x) = x / bw`` for ``x >= 2 * bw`` and
    ``rho(x) = (x / bw)**2 / 4 + 1`` for ``0 <= x < 2 * bw``.

    .. versionchanged:: 0.16.0

       The shape for ``x < 2 * bw`` is ``(x / bw)**2 / 4 + 1`` as in
       Chen (2000). It was ``(x / bw)**2 + 1``, so that the kernel and the
       estimate jumped at ``x = 2 * bw``.

    {doc_params}

    References
    ----------
    .. [1] Bouezmarni, Taoufik, and Olivier Scaillet. 2005. “Consistency of
       Asymmetric Kernel Density Estimators and Smoothed Histograms with
       Application to Income Data.” Econometric Theory 21 (2): 390-412.

    .. [2] Chen, Song Xi. 2000. “Probability Density Function Estimation Using
       Gamma Kernels.”
       Annals of the Institute of Statistical Mathematics 52 (3): 471-80.
       https://doi.org/10.1023/A:1004165218295.
    """


def kernel_cdf_gamma2(x, sample, bw):
    bw = _check_bw(bw, sample)
    x = _check_complex(x, "x")
    sample = _check_complex(sample, "sample")
    # Gamma kernel for cdf estimation with boundary correction
    if np.size(x) == 1:
        # without vectorizing
        if x < 2 * bw:
            a = (x / bw) ** 2 / 4 + 1
        else:
            a = x / bw
    else:
        a = x / bw
        mask = x < 2 * bw
        a[mask] = a[mask] ** 2 / 4 + 1
    pdf = stats.gamma.sf(sample, a, scale=bw)

    return pdf


kernel_cdf_gamma2.__doc__ = f"""\
    Gamma kernel for cdf estimation with boundary correction

    The kernel is the survival function of the gamma distribution of the
    modified kernel of Chen (2000), see :func:`kernel_pdf_gamma2`.

    .. versionchanged:: 0.16.0

       The shape for ``x < 2 * bw`` is ``(x / bw)**2 / 4 + 1`` as in
       Chen (2000). It was ``(x / bw)**2 + 1``, so that the kernel and the
       estimate jumped at ``x = 2 * bw``.

    {doc_params}

    References
    ----------
    .. [1] Bouezmarni, Taoufik, and Olivier Scaillet. 2005. “Consistency of
       Asymmetric Kernel Density Estimators and Smoothed Histograms with
       Application to Income Data.” Econometric Theory 21 (2): 390-412.

    .. [2] Chen, Song Xi. 2000. “Probability Density Function Estimation Using
       Gamma Kernels.”
       Annals of the Institute of Statistical Mathematics 52 (3): 471-80.
       https://doi.org/10.1023/A:1004165218295.
    """


def _split_at_zero(x):
    """Prepare the evaluation points x = 0 of the degenerate R+ kernels.

    At x = 0 the scale or the mean of the Birnbaum-Saunders, inverse gamma,
    inverse Gaussian, lognormal and Weibull kernels is 0. The points equal to
    0 are replaced by 1, so that the kernel can be computed without dividing
    by 0, and :func:`_limit_at_zero` replaces the kernel values there by
    their limit.

    Parameters
    ----------
    x : float or ndarray
        Evaluation points.

    Returns
    -------
    at_zero : bool or ndarray
        Mask of the points equal to 0.
    x : float or ndarray
        `x`, with the points equal to 0 replaced by 1 if there are any.
    """
    at_zero = np.asarray(x) == 0
    if np.any(at_zero):
        x = np.where(at_zero, 1.0, x)
    return at_zero, x


def _limit_at_zero(values, at_zero, sample, kind):
    """Replace kernel values at x = 0 by their limit as x decreases to 0.

    As x decreases to 0 the kernel distribution converges to a point mass at
    0. Its density at the sample points converges to 0. The probability that
    the kernel variable exceeds a sample point converges to 1 for sample
    points that are at most 0 and to 0 for positive sample points.

    Parameters
    ----------
    values : ndarray
        Kernel values, with the sample points along the last axis.
    at_zero : bool or ndarray
        Mask of the evaluation points equal to 0, from :func:`_split_at_zero`.
    sample : array_like
        Sample points.
    kind : {"pdf", "cdf"}
        Kernel for density or for cdf estimation.

    Returns
    -------
    ndarray
        `values` with the limits at the points ``x = 0``.
    """
    if not np.any(at_zero):
        return values
    if kind == "pdf":
        limit = 0.0
    else:
        limit = np.asarray(sample) <= 0
    return np.where(at_zero, limit, values)


_doc_pdf_at_zero = """\
    At ``x = 0`` the kernel values are 0, their limit as ``x`` decreases to
    0.

    .. versionchanged:: 0.16.0

       The kernel values at ``x = 0`` were nan."""

_doc_cdf_at_zero = """\
    At ``x = 0`` the kernel values are their limit as ``x`` decreases to 0,
    which is 1 for sample points that are at most 0 and 0 for positive
    sample points.

    .. versionchanged:: 0.16.0

       The kernel values at ``x = 0`` were nan."""


def _recipinvgauss_kernel(x, sample, bw, method):
    """Reciprocal inverse Gaussian kernel of Scaillet (2004).

    Scaillet's kernel at the sample point ``u > 0`` is, with ``c = x - bw``,

        (2 pi bw u)**(-1/2) * exp(-c / (2 bw) * (u / c - 2 + c / u))
        = (2 pi bw u)**(-1/2) * exp(-(u - c)**2 / (2 bw u)).

    For x > bw this is the density of the reciprocal inverse Gaussian
    distribution with m = 1 / c and lambda = 1 / bw. For x < bw,
    (u - c)**2 = (u - |c|)**2 + 4 u |c| shows that it is exp(-2 |c| / bw)
    times that density with |c| in place of c, a kernel with total mass
    less than one. For x = bw it is the density of bw times a chi-square
    variable with one degree of freedom, the limit from both sides. Points
    x < 0 are outside the support, the kernel values there are nan.

    Parameters
    ----------
    x : float or ndarray
        Evaluation points.
    sample : array_like
        Sample points.
    bw : float
        Bandwidth.
    method : {"pdf", "sf"}
        "pdf" for the kernel density, "sf" for its integral above the sample
        points.

    Returns
    -------
    ndarray
        Kernel values, with the sample points along the last axis.
    """
    c = x - bw
    below = np.asarray(c) < 0
    at_bw = np.asarray(c) == 0
    if np.any(below) or np.any(at_bw):
        # |c|, with c = 0 replaced by 1 so that nothing is divided by 0
        c = np.where(at_bw, 1.0, np.abs(c))
    # need shape-scale parameterization for scipy
    # references use m, lambda parameterization
    m = 1 / c
    lam = 1 / bw
    values = getattr(stats.recipinvgauss, method)(sample, m / lam, scale=1 / lam)
    if np.any(below):
        # total mass of the kernel for x < bw
        mass = np.exp(-2 * c / bw)
        values = np.where(below, mass * values, values)
    if np.any(at_bw):
        chi2 = getattr(stats.chi2, method)(sample, 1, scale=bw)
        values = np.where(at_bw, chi2, values)
    outside = np.asarray(x) < 0
    if np.any(outside):
        values = np.where(outside, np.nan, values)
    return values


def kernel_pdf_invgamma(x, sample, bw):
    bw = _check_bw(bw, sample)
    x = _check_complex(x, "x")
    sample = _check_complex(sample, "sample")
    # Inverse gamma kernel for density, pdf, estimation
    at_zero, x = _split_at_zero(x)
    pdf = stats.invgamma.pdf(sample, 1 / bw + 1, scale=x / bw)
    return _limit_at_zero(pdf, at_zero, sample, "pdf")


kernel_pdf_invgamma.__doc__ = f"""\
    Inverse gamma kernel for density, pdf, estimation

    Based on cdf kernel by Micheaux and Ouimet (2020)

    The kernel is the density of the inverse gamma distribution with shape
    ``1 / bw + 1`` and scale ``x / bw``, whose mean is ``x``, for ``x > 0``.

{_doc_pdf_at_zero}

    {doc_params}

    References
    ----------
    .. [1] Micheaux, Pierre Lafaye de, and Frédéric Ouimet. 2020. “A Study of
       Seven Asymmetric Kernels for the Estimation of Cumulative Distribution
       Functions,” November. https://arxiv.org/abs/2011.14893v1.
    """


def kernel_cdf_invgamma(x, sample, bw):
    bw = _check_bw(bw, sample)
    x = _check_complex(x, "x")
    sample = _check_complex(sample, "sample")
    # Inverse gamma kernel for cumulative distribution, cdf, estimation
    at_zero, x = _split_at_zero(x)
    cdf = stats.invgamma.sf(sample, 1 / bw + 1, scale=x / bw)
    return _limit_at_zero(cdf, at_zero, sample, "cdf")


kernel_cdf_invgamma.__doc__ = f"""\
    Inverse gamma kernel for cumulative distribution, cdf, estimation

    The kernel of Micheaux and Ouimet (2020) is the survival function of the
    inverse gamma distribution with shape ``1 / bw + 1`` and scale
    ``x / bw``, whose mean is ``x``, for ``x > 0``.

{_doc_cdf_at_zero}

    {doc_params}

    References
    ----------
    .. [1] Micheaux, Pierre Lafaye de, and Frédéric Ouimet. 2020. “A Study of
       Seven Asymmetric Kernels for the Estimation of Cumulative Distribution
       Functions,” November. https://arxiv.org/abs/2011.14893v1.
    """


def kernel_pdf_invgauss(x, sample, bw):
    bw = _check_bw(bw, sample)
    x = _check_complex(x, "x")
    sample = _check_complex(sample, "sample")
    # Inverse gaussian kernel for density, pdf, estimation
    at_zero, x = _split_at_zero(x)
    m = x
    lam = 1 / bw
    pdf = stats.invgauss.pdf(sample, m / lam, scale=lam)
    return _limit_at_zero(pdf, at_zero, sample, "pdf")


kernel_pdf_invgauss.__doc__ = f"""\
    Inverse gaussian kernel for density, pdf, estimation

    The kernel of Scaillet (2004) is the density of the inverse Gaussian
    distribution with mean ``x`` and shape ``1 / bw``, for ``x > 0``.

{_doc_pdf_at_zero}

    {doc_params}

    References
    ----------
    .. [1] Scaillet, O. 2004. “Density Estimation Using Inverse and Reciprocal
       Inverse Gaussian Kernels.”
       Journal of Nonparametric Statistics 16 (1-2): 217-26.
       https://doi.org/10.1080/10485250310001624819.
    """


def kernel_pdf_invgauss_(x, sample, bw):
    """Inverse gaussian kernel density, explicit formula

    .. deprecated:: 0.16.0

       ``kernel_pdf_invgauss_`` is not used. It is deprecated and will be
       removed after statsmodels 0.18 is released. Use
       ``pdf_kernel_asym(x, sample, bw, "invgauss")``, which gives the same
       estimate.

    Scaillet 2004

    Parameters
    ----------
    x : float or ndarray
        Points for which density is evaluated. ``x`` is a scalar or an array
        of shape (m, 1) for m points.
    sample : array_like
        1-d sample from which kernel estimate is computed.
    bw : float
        Bandwidth parameter, there is currently no default value for it.

    Returns
    -------
    pdf : float or ndarray
        Estimate of pdf at points x, averaged over `sample`.
    """
    _warn_deprecated_kernel(
        "kernel_pdf_invgauss_", 'pdf_kernel_asym(x, sample, bw, "invgauss")'
    )
    pdf = (
        1
        / np.sqrt(2 * np.pi * bw * sample**3)
        * np.exp(-1 / (2 * bw * x) * (sample / x - 2 + x / sample))
    )
    return pdf.mean(-1)


def kernel_cdf_invgauss(x, sample, bw):
    bw = _check_bw(bw, sample)
    x = _check_complex(x, "x")
    sample = _check_complex(sample, "sample")
    # Inverse gaussian kernel for cumulative distribution, cdf, estimation
    at_zero, x = _split_at_zero(x)
    m = x
    lam = 1 / bw
    cdf = stats.invgauss.sf(sample, m / lam, scale=lam)
    return _limit_at_zero(cdf, at_zero, sample, "cdf")


kernel_cdf_invgauss.__doc__ = f"""\
    Inverse gaussian kernel for cumulative distribution, cdf, estimation

    The kernel is the survival function of the inverse Gaussian distribution
    with mean ``x`` and shape ``1 / bw``, for ``x > 0``.

{_doc_cdf_at_zero}

    {doc_params}

    References
    ----------
    .. [1] Scaillet, O. 2004. “Density Estimation Using Inverse and Reciprocal
       Inverse Gaussian Kernels.”
       Journal of Nonparametric Statistics 16 (1-2): 217-26.
       https://doi.org/10.1080/10485250310001624819.
    """


def kernel_pdf_recipinvgauss(x, sample, bw):
    bw = _check_bw(bw, sample)
    x = _check_complex(x, "x")
    sample = _check_complex(sample, "sample")
    # Reciprocal inverse gaussian kernel for density, pdf, estimation
    return _recipinvgauss_kernel(x, sample, bw, "pdf")


kernel_pdf_recipinvgauss.__doc__ = f"""\
    Reciprocal inverse gaussian kernel for density, pdf, estimation

    The kernel of Scaillet (2004) at a sample point ``u > 0`` is::

        (2 * pi * bw * u)**(-1/2)
        * exp(-(x - bw) / (2 * bw) * (u / (x - bw) - 2 + (x - bw) / u))

    For ``x > bw`` it is the density of the reciprocal inverse Gaussian
    distribution, the distribution of ``1 / Y`` for ``Y`` inverse Gaussian
    with mean ``1 / (x - bw)`` and shape ``1 / bw``. For ``0 <= x < bw`` it
    is ``exp(-2 * (bw - x) / bw)`` times that density with ``bw - x`` in
    place of ``x - bw``, so its total mass is less than one. At ``x = bw``,
    where the exponent is ``-u / (2 * bw)``, it is the density of ``bw``
    times a chi-square variable with one degree of freedom. The kernel
    values are nan for ``x < 0``.

    .. versionchanged:: 0.16.0

       The kernel values for ``0 <= x <= bw`` are those of Scaillet's
       kernel. They were nan, and a float ``x`` equal to ``bw`` raised a
       ZeroDivisionError.

    {doc_params}

    References
    ----------
    .. [1] Scaillet, O. 2004. “Density Estimation Using Inverse and Reciprocal
       Inverse Gaussian Kernels.”
       Journal of Nonparametric Statistics 16 (1-2): 217-26.
       https://doi.org/10.1080/10485250310001624819.
    """


def kernel_pdf_recipinvgauss_(x, sample, bw):
    """Reciprocal inverse gaussian kernel density, explicit formula

    .. deprecated:: 0.16.0

       ``kernel_pdf_recipinvgauss_`` is not used. It is deprecated and will
       be removed after statsmodels 0.18 is released. Use
       :func:`kernel_pdf_recipinvgauss`, which computes the same kernel.

    Scaillet 2004

    Parameters
    ----------
    x : float or ndarray
        Points for which density is evaluated. ``x`` is a scalar or an array
        of shape (m, 1) for m points.
    sample : array_like
        1-d sample from which kernel estimate is computed.
    bw : float
        Bandwidth parameter, there is currently no default value for it.

    Returns
    -------
    pdf : float or ndarray
        Kernel component of the pdf estimate at points x, one value for
        each point in `sample`.

    Notes
    -----
    .. versionchanged:: 0.16.0

       The exponent is ``-(x - bw) / (2 * bw) * (sample / (x - bw) - 2 +
       (x - bw) / sample)`` as in Scaillet (2004). Misplaced parentheses
       made it ``-sample / (2 * bw) - 2 + (x - bw) / sample``.
    """
    _warn_deprecated_kernel("kernel_pdf_recipinvgauss_", "kernel_pdf_recipinvgauss")
    c = x - bw
    pdf = (
        1
        / np.sqrt(2 * np.pi * bw * sample)
        * np.exp(-c / (2 * bw) * (sample / c - 2 + c / sample))
    )
    return pdf


def kernel_cdf_recipinvgauss(x, sample, bw):
    bw = _check_bw(bw, sample)
    x = _check_complex(x, "x")
    sample = _check_complex(sample, "sample")
    # Reciprocal inverse gaussian kernel for cdf estimation
    return _recipinvgauss_kernel(x, sample, bw, "sf")


kernel_cdf_recipinvgauss.__doc__ = f"""\
    Reciprocal inverse gaussian kernel for cdf estimation

    The kernel is the integral of the kernel of
    :func:`kernel_pdf_recipinvgauss` above the sample point, for ``x > bw``
    the survival function of the reciprocal inverse Gaussian distribution.
    For ``0 <= x < bw`` the kernel has total mass ``exp(-2 * (bw - x) / bw)``,
    less than one. The kernel values are nan for ``x < 0``.

    .. versionchanged:: 0.16.0

       The kernel values for ``0 <= x <= bw`` are those of Scaillet's
       kernel. They were nan, and a float ``x`` equal to ``bw`` raised a
       ZeroDivisionError.

    {doc_params}

    References
    ----------
    .. [1] Scaillet, O. 2004. “Density Estimation Using Inverse and Reciprocal
       Inverse Gaussian Kernels.”
       Journal of Nonparametric Statistics 16 (1-2): 217-26.
       https://doi.org/10.1080/10485250310001624819.
    """


def kernel_pdf_bs(x, sample, bw):
    bw = _check_bw(bw, sample)
    x = _check_complex(x, "x")
    sample = _check_complex(sample, "sample")
    # Birnbaum Saunders (normal) kernel for density, pdf, estimation
    at_zero, x = _split_at_zero(x)
    pdf = stats.fatiguelife.pdf(sample, bw, scale=x)
    return _limit_at_zero(pdf, at_zero, sample, "pdf")


kernel_pdf_bs.__doc__ = f"""\
    Birnbaum Saunders (normal) kernel for density, pdf, estimation

    The kernel is the density of the Birnbaum-Saunders distribution with
    shape ``bw`` and scale ``x``, the median of the distribution, for
    ``x > 0``. Jin and Kawczak (2003) use the shape ``sqrt(b)``, so their
    bandwidth ``b`` corresponds to ``bw**2``.

{_doc_pdf_at_zero}

    {doc_params}

    References
    ----------
    .. [1] Jin, Xiaodong, and Janusz Kawczak. 2003. “Birnbaum-Saunders and
       Lognormal Kernel Estimators for Modelling Durations in High Frequency
       Financial Data.” Annals of Economics and Finance 4: 103-24.
    """


def kernel_cdf_bs(x, sample, bw):
    bw = _check_bw(bw, sample)
    x = _check_complex(x, "x")
    sample = _check_complex(sample, "sample")
    # Birnbaum Saunders (normal) kernel for cdf estimation
    at_zero, x = _split_at_zero(x)
    cdf = stats.fatiguelife.sf(sample, bw, scale=x)
    return _limit_at_zero(cdf, at_zero, sample, "cdf")


kernel_cdf_bs.__doc__ = f"""\
    Birnbaum Saunders (normal) kernel for cdf estimation

    The kernel of Mombeni et al. (2019) is the survival function of the
    Birnbaum-Saunders distribution with shape ``bw`` and scale ``x``, the
    median of the distribution, for ``x > 0``.

{_doc_cdf_at_zero}

    {doc_params}

    References
    ----------
    .. [1] Jin, Xiaodong, and Janusz Kawczak. 2003. “Birnbaum-Saunders and
       Lognormal Kernel Estimators for Modelling Durations in High Frequency
       Financial Data.” Annals of Economics and Finance 4: 103-24.
    .. [2] Mombeni, Habib Allah, B Masouri, and Mohammad Reza Akhoond. 2019.
       “Asymmetric Kernels for Boundary Modification in Distribution Function
       Estimation.” REVSTAT, 1-27.
    """


def kernel_pdf_lognorm(x, sample, bw):
    bw = _check_bw(bw, sample)
    x = _check_complex(x, "x")
    sample = _check_complex(sample, "sample")
    # Log-normal kernel for density, pdf, estimation

    # need shape-scale parameterization for scipy
    # not sure why JK picked this normalization, makes required bw small
    # maybe we should skip this transformation and just use bw
    # Funke and Kawka 2015 (table 1) use bw (or bw**2) corresponding to
    #    variance of normal pdf
    # bw = np.exp(bw_**2 / 4) - 1  # this is inverse transformation
    bw_ = np.sqrt(4 * np.log(1 + bw))
    at_zero, x = _split_at_zero(x)
    pdf = stats.lognorm.pdf(sample, bw_, scale=x)
    return _limit_at_zero(pdf, at_zero, sample, "pdf")


kernel_pdf_lognorm.__doc__ = f"""\
    Log-normal kernel for density, pdf, estimation

    The kernel of Jin and Kawczak (2003) is the density of the lognormal
    distribution whose logarithm has mean ``log(x)`` and variance
    ``4 * log(1 + bw)``, for ``x > 0``.

{_doc_pdf_at_zero}

    {doc_params}

    Notes
    -----
    Warning: parameterization of bandwidth will likely be changed

    References
    ----------
    .. [1] Jin, Xiaodong, and Janusz Kawczak. 2003. “Birnbaum-Saunders and
       Lognormal Kernel Estimators for Modelling Durations in High Frequency
       Financial Data.” Annals of Economics and Finance 4: 103-24.
    """


def kernel_cdf_lognorm(x, sample, bw):
    bw = _check_bw(bw, sample)
    x = _check_complex(x, "x")
    sample = _check_complex(sample, "sample")
    # Log-normal kernel for cumulative distribution, cdf, estimation

    # need shape-scale parameterization for scipy
    # not sure why JK picked this normalization, makes required bw small
    # maybe we should skip this transformation and just use bw
    # Funke and Kawka 2015 (table 1) use bw (or bw**2) corresponding to
    #    variance of normal pdf
    # bw = np.exp(bw_**2 / 4) - 1  # this is inverse transformation
    bw_ = np.sqrt(4 * np.log(1 + bw))
    at_zero, x = _split_at_zero(x)
    cdf = stats.lognorm.sf(sample, bw_, scale=x)
    return _limit_at_zero(cdf, at_zero, sample, "cdf")


kernel_cdf_lognorm.__doc__ = f"""\
    Log-normal kernel for cumulative distribution, cdf, estimation

    The kernel is the survival function of the lognormal distribution whose
    logarithm has mean ``log(x)`` and variance ``4 * log(1 + bw)``, for
    ``x > 0``.

{_doc_cdf_at_zero}

    {doc_params}

    Notes
    -----
    Warning: parameterization of bandwidth will likely be changed

    References
    ----------
    .. [1] Jin, Xiaodong, and Janusz Kawczak. 2003. “Birnbaum-Saunders and
       Lognormal Kernel Estimators for Modelling Durations in High Frequency
       Financial Data.” Annals of Economics and Finance 4: 103-24.
    """


def kernel_pdf_lognorm_(x, sample, bw):
    """Log-normal kernel for density, pdf, estimation, explicit formula

    .. deprecated:: 0.16.0

       ``kernel_pdf_lognorm_`` is not used. It is deprecated and will be
       removed after statsmodels 0.18 is released. Use
       ``pdf_kernel_asym(x, sample, bw, "lognorm")``, which gives the same
       estimate.

    Jin, Kawczak 2003

    Parameters
    ----------
    x : float or ndarray
        Points for which density is evaluated. ``x`` is a scalar or an array
        of shape (m, 1) for m points.
    sample : array_like
        1-d sample from which kernel estimate is computed.
    bw : float
        Bandwidth parameter, there is currently no default value for it.

    Returns
    -------
    pdf : float or ndarray
        Estimate of pdf at points x, averaged over `sample`.
    """
    _warn_deprecated_kernel(
        "kernel_pdf_lognorm_", 'pdf_kernel_asym(x, sample, bw, "lognorm")'
    )
    term = 8 * np.log(1 + bw)  # this is 2 * variance in normal pdf
    pdf = (
        1
        / np.sqrt(term * np.pi)
        / sample
        * np.exp(-((np.log(x) - np.log(sample)) ** 2) / term)
    )
    return pdf.mean(-1)


def kernel_pdf_weibull(x, sample, bw):
    bw = _check_bw(bw, sample)
    x = _check_complex(x, "x")
    sample = _check_complex(sample, "sample")
    # Weibull kernel for density, pdf, estimation

    # need shape-scale parameterization for scipy
    # references use m, lambda parameterization
    at_zero, x = _split_at_zero(x)
    pdf = stats.weibull_min.pdf(sample, 1 / bw, scale=x / special.gamma(1 + bw))
    return _limit_at_zero(pdf, at_zero, sample, "pdf")


kernel_pdf_weibull.__doc__ = f"""\
    Weibull kernel for density, pdf, estimation

    Based on cdf kernel by Mombeni et al. (2019)

    The kernel is the density of the Weibull distribution with shape
    ``1 / bw`` and scale ``x / Gamma(1 + bw)``, whose mean is ``x``, for
    ``x > 0``.

{_doc_pdf_at_zero}

    {doc_params}

    References
    ----------
    .. [1] Mombeni, Habib Allah, B Masouri, and Mohammad Reza Akhoond. 2019.
       “Asymmetric Kernels for Boundary Modification in Distribution Function
       Estimation.” REVSTAT, 1-27.
    """


def kernel_cdf_weibull(x, sample, bw):
    bw = _check_bw(bw, sample)
    x = _check_complex(x, "x")
    sample = _check_complex(sample, "sample")
    # Weibull kernel for cumulative distribution, cdf, estimation

    # need shape-scale parameterization for scipy
    # references use m, lambda parameterization
    at_zero, x = _split_at_zero(x)
    cdf = stats.weibull_min.sf(sample, 1 / bw, scale=x / special.gamma(1 + bw))
    return _limit_at_zero(cdf, at_zero, sample, "cdf")


kernel_cdf_weibull.__doc__ = f"""\
    Weibull kernel for cumulative distribution, cdf, estimation

    The kernel of Mombeni et al. (2019) is the survival function of the
    Weibull distribution with shape ``1 / bw`` and scale
    ``x / Gamma(1 + bw)``, whose mean is ``x``, for ``x > 0``.

{_doc_cdf_at_zero}

    {doc_params}

    References
    ----------
    .. [1] Mombeni, Habib Allah, B Masouri, and Mohammad Reza Akhoond. 2019.
       “Asymmetric Kernels for Boundary Modification in Distribution Function
       Estimation.” REVSTAT, 1-27.
    """


# produced wth
# print("\n".join(['"%s": %s,' % (i.split("_")[-1], i) for i in dir(kern)
#                  if "kernel" in i and not i.endswith("_")]))
kernel_dict_cdf = {
    "beta": kernel_cdf_beta,
    "beta2": kernel_cdf_beta2,
    "bs": kernel_cdf_bs,
    "gamma": kernel_cdf_gamma,
    "gamma2": kernel_cdf_gamma2,
    "invgamma": kernel_cdf_invgamma,
    "invgauss": kernel_cdf_invgauss,
    "lognorm": kernel_cdf_lognorm,
    "recipinvgauss": kernel_cdf_recipinvgauss,
    "weibull": kernel_cdf_weibull,
}

kernel_dict_pdf = {
    "beta": kernel_pdf_beta,
    "beta2": kernel_pdf_beta2,
    "bs": kernel_pdf_bs,
    "gamma": kernel_pdf_gamma,
    "gamma2": kernel_pdf_gamma2,
    "invgamma": kernel_pdf_invgamma,
    "invgauss": kernel_pdf_invgauss,
    "lognorm": kernel_pdf_lognorm,
    "recipinvgauss": kernel_pdf_recipinvgauss,
    "weibull": kernel_pdf_weibull,
}
