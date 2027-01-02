"""
Tools for nonparametric statistics, mainly density estimation and regression

For an overview of this module, see docs/source/nonparametric.rst
"""

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.tools._test_runner import PytestTester

test = PytestTester()


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    submodules=("kdetools",),
)
