"""
Deprecated sandbox

The tested parts of the sandbox moved into statsmodels. Everything else in
statsmodels.sandbox is deprecated and will be removed in statsmodels 0.18.0.
See the sandbox page of the documentation for where each part
went.
"""

from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.tools._test_runner import PytestTester

test = PytestTester()


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    submodules=("nonparametric", "regression", "stats"),
)
