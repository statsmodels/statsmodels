"""
Tests of the test runner behind statsmodels.test and the subpackage tests

pytest.main is replaced, so that no tests are run.
"""

from pathlib import Path

import pytest

import statsmodels
import statsmodels.tools
from statsmodels.tools._test_runner import PytestTester
import statsmodels.tsa.statespace

DEFAULT_ARGS = ["--tb=short", "--disable-pytest-warnings"]

# statsmodels.test passes its path, the subpackages infer it when imported
PACKAGES = [statsmodels, statsmodels.tools, statsmodels.tsa.statespace]
PACKAGE_IDS = ["statsmodels", "tools", "statespace"]


class _PytestMain:
    """Stand-in for pytest.main that records its arguments"""

    def __init__(self):
        self.calls = []
        self.status = 0

    def __call__(self, args):
        self.calls.append(args)
        return self.status


@pytest.fixture
def pytest_main(monkeypatch):
    main = _PytestMain()
    monkeypatch.setattr(pytest, "main", main)
    return main


def test_runner_path_from_caller():
    # A function's locals, unlike a module's, have no __file__, so the
    # path must be given
    with pytest.raises(ValueError, match="Unable to determine path"):
        PytestTester()
    tester = PytestTester(package_path=__file__)
    assert tester.package_path == str(Path(__file__).parent)


@pytest.mark.parametrize("package", PACKAGES, ids=PACKAGE_IDS)
@pytest.mark.parametrize("extra_args", [None, ["-k", "doesnotexist", "-x"]])
def test_runner_command(pytest_main, capsys, package, extra_args):
    assert package.test(extra_args=extra_args) is True
    expected_args = DEFAULT_ARGS if extra_args is None else extra_args
    # the tests in the directory of the package's __init__.py are run; not
    # __path__[0], which is a loader pseudo-path in editable installs
    expected = [str(Path(package.__file__).parent), *expected_args]
    assert pytest_main.calls == [expected]
    assert capsys.readouterr().out == "Running pytest " + " ".join(expected) + "\n"


@pytest.mark.parametrize("package", PACKAGES, ids=PACKAGE_IDS)
@pytest.mark.parametrize("status, passed", [(0, True), (1, False), (5, False)])
def test_runner_status(pytest_main, package, status, passed):
    # 1 is a test failure, 5 means that no tests were collected
    pytest_main.status = status
    assert package.test() is passed


@pytest.mark.parametrize("package", PACKAGES, ids=PACKAGE_IDS)
@pytest.mark.parametrize("status", [0, 1])
def test_runner_exit(pytest_main, capsys, package, status):
    pytest_main.status = status
    with pytest.raises(SystemExit) as excinfo:
        package.test(exit=True)
    assert excinfo.value.code == status
    assert capsys.readouterr().out.endswith(f"\nExit status: {status}\n")
