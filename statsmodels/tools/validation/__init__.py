"""
Deprecated location of the input validation helpers

.. deprecated:: 0.16.0

   ``statsmodels.tools.validation`` is deprecated and will be removed after
   statsmodels 0.18 is released. Importing it raises a ``FutureWarning``.
   The validation helpers are internal to statsmodels; only those that it
   held in statsmodels 0.15 can still be imported from it.
"""

import warnings

from statsmodels._deprecated_names import deprecated_getattr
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
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

warnings.warn(
    "statsmodels.tools.validation is deprecated and will be removed after "
    "statsmodels 0.18 is released. Its validation helpers are internal to "
    "statsmodels and have no public replacement.",
    FutureWarning,
    stacklevel=_stacklevel_outside_statsmodels(),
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


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    submodules=("validation",),
)
