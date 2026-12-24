"""
Deprecated location of the input validation helpers

.. deprecated:: 0.16.0

   ``statsmodels.tools.validation.validation`` is deprecated and will be
   removed after statsmodels 0.18 is released. Importing it imports
   :mod:`statsmodels.tools.validation`, which raises a ``FutureWarning``.
   Only the helpers that it held in statsmodels 0.15 can still be imported
   from it.
"""

from statsmodels.tools._validation.validation import (
    PandasWrapper,
    array_like,
    bool_like,
    dict_like,
    float_like,
    int_like,
    required_int_like,
    string_like,
)

__all__ = [
    "PandasWrapper",
    "array_like",
    "bool_like",
    "dict_like",
    "float_like",
    "int_like",
    "required_int_like",
    "string_like",
]
