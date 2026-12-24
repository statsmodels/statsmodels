#!python
#cython: wraparound=False, boundscheck=False, cdivision=True, initializedcheck=False
"""
One-step errors of the innovations state space form of TBATS

The compiled version of ``statsmodels.tsa.statespace.tbats.
_innovations_errors_loop``, for float64 only. Complex values, of
complex-step differentiation, use the Kalman filter.

Private: the only caller is ``TBATSModel.loglike``, which passes arrays of
the required type and layout.
"""
import numpy as np

cimport numpy as np

np.import_array()


def _innovations_errors(
    const double[::1] y,
    const double[::1] w,
    const double[:, ::1] F,
    const double[::1] g,
    const double[::1] x0,
):
    """
    _innovations_errors(y, w, F, g, x0)

    One-step errors of an innovations state space model

    The recursion e_t = y_t - w' x_{t-1}, x_t = F x_{t-1} + g e_t.

    Every array must be float64 and C-contiguous; nothing is converted, and
    any other dtype or layout raises a ValueError (from the typed memoryviews).

    Parameters
    ----------
    y : ndarray[float64]
        The observations, without missing values, shape (nobs,), C-contiguous.
    w : ndarray[float64]
        The measurement vector, shape (k,), C-contiguous.
    F : ndarray[float64]
        The transition matrix, shape (k, k), C-contiguous.
    g : ndarray[float64]
        The persistence vector, shape (k,), C-contiguous.
    x0 : ndarray[float64]
        The initial state, shape (k,), C-contiguous.

    Returns
    -------
    ndarray
        The errors, shape (nobs,).
    """
    cdef Py_ssize_t nobs = y.shape[0]
    cdef Py_ssize_t k = x0.shape[0]
    cdef Py_ssize_t t, i, j, cur, nxt
    cdef double e, value
    if w.shape[0] != k or g.shape[0] != k or F.shape[0] != k or F.shape[1] != k:
        raise ValueError("w, F, g and x0 must have conforming shapes.")
    errors_arr = np.empty(nobs)
    # The states of two periods, x_{t-1} and x_t, in alternate rows
    states_arr = np.empty((2, k))
    states_arr[0] = x0
    cdef double[::1] errors = errors_arr
    cdef double[:, ::1] states = states_arr
    with nogil:
        for t in range(nobs):
            cur = t % 2
            nxt = 1 - cur
            value = 0.0
            for j in range(k):
                value += w[j] * states[cur, j]
            e = y[t] - value
            errors[t] = e
            for i in range(k):
                value = g[i] * e
                for j in range(k):
                    value += F[i, j] * states[cur, j]
                states[nxt, i] = value
    return errors_arr
