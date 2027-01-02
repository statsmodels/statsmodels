"""
Deprecated location of Stata output that the tests of iolib hold

.. deprecated:: 0.16.0

   ``statsmodels.iolib.stata_summary_examples`` defines no names and will be
   removed in statsmodels 0.18.
"""

import importlib
import sys
import warnings

from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels

_HOME = "statsmodels.iolib.tests.results.stata_summary_examples"

warnings.warn(
    "statsmodels.iolib.stata_summary_examples is deprecated and will be removed "
    f"in statsmodels 0.18. Use `import {_HOME} as stata_summary_examples` "
    "instead.",
    FutureWarning,
    stacklevel=_stacklevel_outside_statsmodels(),
)

# An import of this module gives the module at its present location
sys.modules[__name__] = importlib.import_module(_HOME)
