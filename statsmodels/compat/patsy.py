import numpy as np


# Vendored from patsy.mgcv_cubic_splines._get_all_sorted_knots
def get_all_sorted_knots(x, n_inner_knots):
    """
    Get all knots locations with lower and upper exterior knots included

    The exterior knots are the minimum and the maximum of ``x``. The inner
    knots are equally spaced percentiles of the distinct values of ``x``.

    Parameters
    ----------
    x : ndarray
        The 1-d array data values.
    n_inner_knots : int
        Number of inner knots to compute.

    Returns
    -------
    ndarray
        The sorted knots: the minimum of ``x``, the inner knots and the
        maximum of ``x``. Knots that coincide are included once.

    Raises
    ------
    ValueError
        If ``x`` contains NaN.
    """
    lower_bound = np.min(x)
    upper_bound = np.max(x)
    # No value is between the bounds if x contains NaN, as both are then NaN
    x = np.unique(x[(lower_bound <= x) & (x <= upper_bound)])
    if x.size == 0:
        raise ValueError(
            f"No data values between lower_bound(={lower_bound!r}) and "
            f"upper_bound(={upper_bound!r}): cannot compute requested "
            f"{n_inner_knots!r} inner knot(s)."
        )
    inner_knots_q = np.linspace(0, 100, n_inner_knots + 2)[1:-1]
    inner_knots = np.percentile(x, inner_knots_q)
    return np.unique(np.concatenate(([lower_bound, upper_bound], inner_knots)))
