import functools

import numpy as np
import pandas as pd

from statsmodels._deprecated_names import VERSION_FLAG, deprecated_getattr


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


def _monkey_patch_cat_dtype():
    """
    The monkey_patch_cat_dtype of statsmodels 0.15, deprecated

    Patch patsy to test for a pandas categorical dtype with isinstance.
    """
    try:
        import patsy.util
    except ImportError:
        return
    patsy.util.safe_is_pandas_categorical_dtype = lambda dt: isinstance(
        dt, pd.CategoricalDtype
    )


@functools.cache
def _ensure_patsy_compat():
    """
    The ensure_patsy_compat of statsmodels 0.15, deprecated
    """
    _monkey_patch_cat_dtype()


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "PD_LT_2": (
            "statsmodels.compat.pandas:_PD_LT_2",
            VERSION_FLAG,
        ),
        "ensure_patsy_compat": (
            "statsmodels.compat.patsy:_ensure_patsy_compat",
            "statsmodels no longer patches patsy. Remove the call.",
        ),
        "monkey_patch_cat_dtype": (
            "statsmodels.compat.patsy:_monkey_patch_cat_dtype",
            "statsmodels no longer patches patsy. Remove the call.",
        ),
    },
)
