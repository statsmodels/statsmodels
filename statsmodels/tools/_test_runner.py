"""Pytest runner that allows tests to be run within Python"""
from pathlib import Path
import sys


class PytestTester:
    """Run a package test suite using pytest"""

    def __init__(self, package_path=None):
        """
        Initialize the tester for the calling module's package

        Parameters
        ----------
        package_path : str or os.PathLike, optional
            Path of a file in the package, usually its ``__init__.py``.
            The tests in the directory that contains this file are run.
            If None, the ``__file__`` of the module that instantiated this
            class is used.

        Raises
        ------
        ValueError
            If `package_path` is None and the module that instantiated this
            class has no ``__file__``.
        """
        f = sys._getframe(1)
        if package_path is None:
            package_path = f.f_locals.get("__file__", None)
            if package_path is None:
                raise ValueError("Unable to determine path")
        self.package_path = str(Path(package_path).parent)
        self.package_name = f.f_locals.get("__name__", None)

    def __call__(self, extra_args=None, exit=False):
        """
        Run the package test suite using pytest

        Parameters
        ----------
        extra_args : list of str, optional
            Command line arguments to pass to pytest. If None, defaults
            to ``["--tb=short", "--disable-pytest-warnings"]``.
        exit : bool, optional
            If True, call `sys.exit` with the pytest exit status after
            the run completes.

        Returns
        -------
        bool
            True if the exit status of pytest is 0, that is, if all tests
            passed. Nothing is returned if `exit` is True.
        """
        import pytest

        if extra_args is None:
            extra_args = ["--tb=short", "--disable-pytest-warnings"]
        cmd = [self.package_path, *extra_args]
        print("Running pytest " + " ".join(cmd))
        status = pytest.main(cmd)
        if exit:
            print(f"Exit status: {status}")
            sys.exit(status)

        return status == 0
