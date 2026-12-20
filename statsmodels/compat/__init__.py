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
