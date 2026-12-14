from __future__ import annotations

from typing import TYPE_CHECKING
import warnings

import pytest

if TYPE_CHECKING:
    from _pytest.recwarn import WarningsChecker

__all__ = ["pytest_warns"]


class NoWarningsChecker:
    """Context manager that asserts no warnings are raised in its block"""

    def __init__(self):
        self.cw = warnings.catch_warnings(record=True)
        self.rec = []

    def __enter__(self):
        self.rec = self.cw.__enter__()

    def __exit__(self, type, value, traceback):
        # Restore the warnings filters and showwarning of the caller
        self.cw.__exit__(type, value, traceback)
        # An exception raised in the block propagates unchanged
        if type is None and self.rec:
            names = [w.category.__name__ for w in self.rec]
            joined = "\n".join(names)
            raise AssertionError(
                "Function is marked as not warning but the following "
                "warnings were found: \n"
                f"{joined}"
            )


def pytest_warns(
    warning: type[Warning] | tuple[type[Warning], ...] | None,
) -> WarningsChecker | NoWarningsChecker:
    """
    Shim for pytest warn compatibility

    Parameters
    ----------
    warning : Warning subclass, tuple of Warning subclasses, or None
        The expected warning category, or categories, or None if the block
        must not warn.

    Returns
    -------
    WarningsChecker or NoWarningsChecker
        A context manager that checks for the expected warning(s), or
        that verifies no warnings are raised if `warning` is None.
    """
    if warning is None:
        return NoWarningsChecker()
    else:
        assert warning is not None

        return pytest.warns(warning)
