from statsmodels._deprecated_names import deprecated_getattr
from statsmodels._options import get_option, option_context, set_option
from statsmodels._version import __version__, __version_tuple__

__version_info__ = __version_tuple__


def test(extra_args=None, exit=False):
    """
    Run the test suite

    Parameters
    ----------
    extra_args : list of str, optional
        Command line arguments to pass to pytest. If None, the default is
        ``["--tb=short", "--disable-pytest-warnings"]``.
    exit : bool, optional
        If True, call `sys.exit` with the pytest exit status after the run
        completes.

    Returns
    -------
    bool
        True if the exit status of pytest is 0, that is, if all tests
        passed. Nothing is returned if `exit` is True.
    """
    from .tools._test_runner import PytestTester

    tst = PytestTester(package_path=__file__)
    return tst(extra_args=extra_args, exit=exit)


__all__ = [
    "__version__",
    "__version_info__",
    "__version_tuple__",
    "get_option",
    "option_context",
    "set_option",
    "test",
]


# statsmodels 0.15 had these, deprecated until 0.18
__getattr__ = deprecated_getattr(
    __name__,
    submodules=("base", "sandbox"),
)
