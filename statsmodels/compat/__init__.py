from statsmodels._deprecated_names import deprecated_getattr
from statsmodels.tools._test_runner import PytestTester

from .python import (
    lmap,
    lrange,
    lzip,
)

__all__ = [
    "lmap",
    "lrange",
    "lzip",
    "test",
]

test = PytestTester()


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    {
        "asbytes": "statsmodels.compat.python:asbytes",
    },
    submodules=("numpy", "patsy", "scipy"),
)
