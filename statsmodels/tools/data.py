"""Compatibility tools for various data structure inputs"""

from statsmodels.compat.pandas import infer_freq

import warnings

import numpy as np
from numpy.lib.recfunctions import structured_to_unstructured
import pandas as pd

from statsmodels._deprecated_names import VERSION_FLAG, deprecated_getattr
from statsmodels.tools._validation import array_like
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

try:
    import polars as pl
    _POLARS_TYPES = (pl.DataFrame, pl.Series)
except ImportError:
    _POLARS_TYPES = ()


def _check_period_index(x, freq="M"):
    from pandas import DatetimeIndex, PeriodIndex

    if not isinstance(x.index, (DatetimeIndex, PeriodIndex)):
        raise ValueError("The index must be a DatetimeIndex or PeriodIndex")

    if x.index.freq is not None:
        inferred_freq = x.index.freqstr
    else:
        inferred_freq = infer_freq(x.index)
    # None if the dates have no regular frequency
    if inferred_freq is None or not inferred_freq.startswith(freq):
        raise ValueError(f"Expected frequency {freq}. Got {inferred_freq}")


def is_series(obj):
    """Return whether obj is a pandas Series"""
    return isinstance(obj, pd.Series)


def is_data_frame(obj):
    """Return whether obj is a pandas DataFrame"""
    return isinstance(obj, pd.DataFrame)


def is_design_matrix(obj):
    """Return whether obj is a patsy DesignMatrix"""
    try:
        from patsy import DesignMatrix
    except ImportError:
        return False

    return isinstance(obj, DesignMatrix)


def is_model_matrix(obj):
    """Return whether obj is a formulaic ModelMatrix"""
    try:
        from formulaic import ModelMatrix
    except ImportError:
        return False

    return isinstance(obj, ModelMatrix)


def _is_structured_ndarray(obj):
    return isinstance(obj, np.ndarray) and obj.dtype.names is not None


def interpret_data(data, colnames=None, rownames=None):
    """
    Convert a data structure to the form required by estimation classes

    .. deprecated:: 0.16.0

       ``interpret_data`` is not used by statsmodels and will be removed
       after statsmodels 0.18 is released. Use the values, columns and
       index of the DataFrame directly.

    Parameters
    ----------
    data : ndarray or DataFrame
        Data to convert, 2-dimensional. The rows of a DataFrame that
        contain missing values are dropped.
    colnames : sequence, optional
        Column names of an ndarray. The default is ``Y_0``, ``Y_1``, ....
        Ignored if `data` is a DataFrame, whose columns are used.
    rownames : sequence, optional
        Row names of an ndarray. Ignored if `data` is a DataFrame, whose
        index is used.

    Returns
    -------
    values : ndarray
        Converted, homogeneous data values.
    colnames : list
        Column names.
    rownames : Index, sequence or None
        The index of the rows that are kept if `data` is a DataFrame,
        otherwise `rownames`.

    """
    warnings.warn(
        "interpret_data is deprecated and will be removed after statsmodels "
        "0.18 is released. Use the values, columns and index of the "
        "DataFrame directly.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    if isinstance(data, np.ndarray):
        values = np.asarray(data)

        if colnames is None:
            colnames = [f"Y_{i:d}" for i in range(values.shape[1])]
    elif is_data_frame(data):
        # XXX: hack
        data = data.dropna()
        values = data.values
        colnames = data.columns
        rownames = data.index
    else:  # pragma: no cover
        raise TypeError(
            f"Cannot handle input type {type(data).__name__}"
        )

    if not isinstance(colnames, list):
        colnames = list(colnames)

    # sanity check
    if len(colnames) != values.shape[1]:
        raise ValueError(
            "length of colnames does not match number of columns in data"
        )

    if rownames is not None and len(rownames) != len(values):
        raise ValueError("length of rownames does not match number of rows in data")

    return values, colnames, rownames


def struct_to_ndarray(arr):
    """
    Convert a structured ndarray to a homogeneous ndarray view

    Parameters
    ----------
    arr : ndarray
        A 1-dimensional structured array with numeric fields.

    Returns
    -------
    ndarray
        A float64 array with one column per field. It is a view of `arr`
        if every field is float64, otherwise a converted copy.

    Notes
    -----
    .. versionchanged:: 0.16.0

       Fields that are not float64 are converted to float64. Their bytes
       were reinterpreted as float64, so integer fields gave wrong values
       without an error, and float32 fields raised.
    """
    return structured_to_unstructured(arr, dtype=np.float64)


def _is_using_ndarray_type(endog, exog):
    return type(endog) is np.ndarray and (type(exog) is np.ndarray or exog is None)


def _is_using_ndarray(endog, exog):
    return isinstance(endog, np.ndarray) and (
        isinstance(exog, np.ndarray) or exog is None
    )


def _is_using_ndarray_like(endog, exog):
    return hasattr(endog, "__array__") and hasattr(exog, "__array__")


def _is_using_pandas(endog, exog):
    from statsmodels.compat.pandas import data_klasses as klasses

    return isinstance(endog, klasses) or isinstance(exog, klasses)


def _is_using_pandas_like(endog, exog):
    return hasattr(endog, "__dataframe__") or hasattr(exog, "__dataframe__")


def _is_using_patsy(endog, exog):
    # we get this when a structured array is passed through a formula
    return is_design_matrix(endog) and (is_design_matrix(exog) or exog is None)


def _is_using_formulaic(endog, exog):
    # we get this when a structured array is passed through a formula
    return is_model_matrix(endog) and (is_model_matrix(exog) or exog is None)


def _is_recarray(data):
    """Return whether data is a recarray"""
    return isinstance(data, np.rec.recarray)


def _as_array_with_name(obj, default_name):
    """
    Convert obj to a floating point array and get the name if it is a Series

    Parameters
    ----------
    obj : array_like
        Array, or pandas Series, to convert to an array.
    default_name : str
        The default name to return in case the object isn't a Series or has
        no name attribute.

    Returns
    -------
    array_and_name : tuple (ndarray, str)
        The data as a floating point ndarray, and the series name or None.
        Integer and boolean data are converted to double.
    """
    arr = array_like(
        obj, default_name, dtype=np.floating, mindim=None, allow_complex=False
    )
    if is_series(obj):
        return (arr, obj.name)
    return (arr, default_name)


def _to_pandas(obj):
    """
    Convert a Polars DataFrame/Series to a pandas object via .to_pandas().

    Parameters
    ----------
    obj : array_like
        Input object to potentially convert

    Returns
    -------
    obj_converted : object
        Returns a pandas DataFrame/Series if obj is a Polars DataFrame/Series.
        Returns the original object unchanged otherwise.
    """
    if _POLARS_TYPES and isinstance(obj, _POLARS_TYPES):
        return obj.to_pandas()
    return obj


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "NP_LT_2": (
            "statsmodels.compat.numpy:_NP_LT_2",
            VERSION_FLAG,
        ),
    },
)
