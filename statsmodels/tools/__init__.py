"""Utility functions and testing helpers for statsmodels"""

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.tools._test_runner import PytestTester

from .tools import add_constant

__all__ = ["add_constant", "test"]

test = PytestTester()


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    submodules=("docstring", "validation"),
)
