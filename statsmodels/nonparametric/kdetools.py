# ### Convenience Functions to be moved to kerneltools ####
import warnings

import numpy as np

from statsmodels.tools._validation import array_like
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


def forrt(X, m=None):
    """
    RFFT with order like Munro (1976) FORTT routine

    .. deprecated:: 0.16.0

       forrt is not used in statsmodels and will be removed after
       statsmodels 0.18 is released. Use ``y = np.fft.rfft(X, m) / m`` and
       ``np.r_[y.real, y[1:-1].imag]``.

    Parameters
    ----------
    X : ndarray
        The array to transform.
    m : int, optional
        The length used for the FFT, an even number. `X` is zero padded to
        this length. If None, ``len(X)`` is used.

    Returns
    -------
    ndarray
        The real parts 0, ..., m/2 and the imaginary parts 1, ..., m/2 - 1 of
        the RFFT divided by m, concatenated in the Munro (1976) FORTT order.
        The array has length m.

    Notes
    -----
    For an odd length the last imaginary part is dropped, and `revrt` does
    not invert the result.
    """
    warnings.warn(
        "forrt is not used in statsmodels and is deprecated. It will be "
        "removed after statsmodels 0.18 is released. Use "
        "y = np.fft.rfft(X, m) / m and np.r_[y.real, y[1:-1].imag].",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    if m is None:
        m = len(X)
    y = np.fft.rfft(X, m) / m
    return np.r_[y.real, y[1:-1].imag]


def revrt(X, m=None):
    """
    Inverse of forrt, equivalent to Munro (1976) REVRT routine

    .. deprecated:: 0.16.0

       revrt is not used in statsmodels and will be removed after
       statsmodels 0.18 is released. Use
       ``np.fft.irfft(X[: m // 2 + 1] + 1j * np.r_[0, X[m // 2 + 1 :], 0]) * m``.

    Parameters
    ----------
    X : ndarray
        The array, in the Munro (1976) FORTT order, to invert.
    m : int, optional
        The length of `X`, an even number. If None, ``len(X)`` is used.

    Returns
    -------
    ndarray
        The inverse real FFT of `X` multiplied by m, of length m.
    """
    warnings.warn(
        "revrt is not used in statsmodels and is deprecated. It will be "
        "removed after statsmodels 0.18 is released. Use "
        "np.fft.irfft(X[:m // 2 + 1] + 1j * np.r_[0, X[m // 2 + 1:], 0]) * m.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    if m is None:
        m = len(X)
    i = int(m // 2 + 1)
    y = X[:i] + np.r_[0, X[i:], 0] * 1j
    return np.fft.irfft(y) * m


def silverman_transform(bw, M, RANGE):
    """
    FFT of Gaussian kernel following to Silverman AS 176

    .. deprecated:: 0.16.0

       silverman_transform is not used in statsmodels and will be removed
       after statsmodels 0.18 is released. The Fourier transform of the
       Gaussian kernel at the frequencies ``j / RANGE`` is
       ``np.exp(-2 * (np.pi * bw * j / RANGE) ** 2)``.

    Parameters
    ----------
    bw : float
        The bandwidth used in the Gaussian kernel.
    M : int
        The number of grid points.
    RANGE : float
        The range of the grid over which the kernel is evaluated.

    Returns
    -------
    ndarray
        The FFT of the Gaussian kernel evaluated at the grid points.

    Notes
    -----
    Underflow is intentional as a dampener.
    """
    warnings.warn(
        "silverman_transform is not used in statsmodels and is deprecated. "
        "It will be removed after statsmodels 0.18 is released. The Fourier "
        "transform of the Gaussian kernel at the frequencies j / RANGE is "
        "np.exp(-2 * (np.pi * bw * j / RANGE) ** 2).",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    J = np.arange(M / 2 + 1)
    FAC1 = 2 * (np.pi * bw / RANGE) ** 2
    JFAC = J**2 * FAC1
    BC = 1 - 1.0 / 3 * (J * 1.0 / M * np.pi) ** 2
    FAC = np.exp(-JFAC) / BC
    kern_est = np.r_[FAC, FAC[1:-1]]
    return kern_est


def counts(x, v):
    """
    Counts the number of elements of x that fall within the grid points v

    .. deprecated:: 0.16.0

       counts is not used in statsmodels and will be removed after
       statsmodels 0.18 is released. Use
       ``np.bincount(np.digitize(x, v), minlength=len(v))``.

    Parameters
    ----------
    x : array_like
        The data whose elements are counted.
    v : array_like
        The grid points (bin edges) used to bin `x`.

    Returns
    -------
    ndarray
        The number of elements of `x` falling in each bin defined by `v`.

    Notes
    -----
    Using np.digitize and np.bincount
    """
    warnings.warn(
        "counts is not used in statsmodels and is deprecated. It will be "
        "removed after statsmodels 0.18 is released. Use "
        "np.bincount(np.digitize(x, v), minlength=len(v)).",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    idx = np.digitize(x, v)
    return np.bincount(idx, minlength=len(v))


def kdesum(x, axis=0):
    """
    Computes the sum of pairwise differences of x along the given axis

    .. deprecated:: 0.16.0

       kdesum is not used in statsmodels and will be removed after
       statsmodels 0.18 is released. Use
       ``x.shape[axis] * x - x.sum(axis=axis, keepdims=True)``, or
       ``x.size * x - x.sum()`` for ``axis=None``.

    Parameters
    ----------
    x : array_like
        The data for which pairwise differences are summed.
    axis : int or None, optional
        The axis along which the differences ``x[i] - x`` are summed. If
        None, the differences to all elements of `x` are summed.

    Returns
    -------
    ndarray
        The array of summed pairwise differences, one entry per element
        of `x`.

    Notes
    -----
    .. versionchanged:: 0.16.0
       An `axis` other than the first, or None, sums the differences along
       that axis. With 2d `x`, ``axis=1`` used to return the sums over
       columns of the differences between rows, an array of shape
       ``(nobs, nobs)``, and ``axis=None`` one sum per row.
    """
    warnings.warn(
        "kdesum is not used in statsmodels and is deprecated. It will be "
        "removed after statsmodels 0.18 is released. Use "
        "x.shape[axis] * x - x.sum(axis=axis, keepdims=True).",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    x = array_like(x, "x", dtype=None)
    if axis is None:
        return x.size * x - x.sum()
    # The differences to every element along axis sum to nobs * x - total.
    total = x.sum(axis=axis, keepdims=True)
    return x.shape[axis] * x - total
