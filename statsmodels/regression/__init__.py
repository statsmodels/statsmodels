"""Regression models and results"""

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.tools._test_runner import PytestTester

from .linear_model import yule_walker

__all__ = ["test", "yule_walker"]

test = PytestTester()


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    submodules=("feasible_gls",),
)
