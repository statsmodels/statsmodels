"""
statsmodels.tools.validation is deprecated and keeps the helpers of 0.15
"""

from statsmodels.compat.python import PYTHON_IMPL_WASM

import importlib
import subprocess
import sys

import pytest

import statsmodels.tools
import statsmodels.tools._validation as private

PACKAGE = "statsmodels.tools.validation"
MATCH = (
    r"statsmodels\.tools\.validation is deprecated and will be removed after "
    r"statsmodels 0\.18 is released"
)
# The names that statsmodels.tools.validation held in statsmodels 0.15
RELEASED = [
    "PandasWrapper",
    "array_like",
    "bool_like",
    "dict_like",
    "float_like",
    "int_like",
    "required_int_like",
    "string_like",
]
# Added in 0.16, only in statsmodels.tools._validation
UNRELEASED = [
    "LabelMatch",
    "is_bool_like",
    "is_default_index",
    "is_float_like",
    "is_int_like",
    "match_by_labels",
]


def _forget(monkeypatch):
    # Remove the package and its modules, so that an import executes them again
    for name in list(sys.modules):
        if name == PACKAGE or name.startswith(PACKAGE + "."):
            monkeypatch.delitem(sys.modules, name)
    # delitem, as delattr would import the package through statsmodels.tools
    monkeypatch.delitem(vars(statsmodels.tools), "validation", raising=False)


@pytest.fixture
def deprecated(monkeypatch):
    _forget(monkeypatch)
    with pytest.warns(FutureWarning, match=MATCH):
        package = importlib.import_module(PACKAGE)
    return package, importlib.import_module(PACKAGE + ".validation")


@pytest.mark.thread_unsafe(reason="removes the module from sys.modules")
def test_import_warns(monkeypatch):
    _forget(monkeypatch)
    line = sys._getframe().f_lineno + 2
    with pytest.warns(FutureWarning, match=MATCH) as record:
        from statsmodels.tools import validation
    # one warning, at the import
    assert len(record) == 1
    assert record[0].filename == __file__
    assert record[0].lineno == line
    assert sorted(validation.__all__) == RELEASED


@pytest.mark.thread_unsafe(reason="removes the module from sys.modules")
def test_module_import_warns_once(monkeypatch):
    # The validation module of 0.15 warns through the package
    _forget(monkeypatch)
    line = sys._getframe().f_lineno + 2
    with pytest.warns(FutureWarning, match=MATCH) as record:
        from statsmodels.tools.validation import validation
    assert len(record) == 1
    assert record[0].filename == __file__
    assert record[0].lineno == line
    assert sorted(validation.__all__) == RELEASED


@pytest.mark.thread_unsafe(reason="removes the module from sys.modules")
@pytest.mark.parametrize("name", RELEASED)
def test_released_names(deprecated, name):
    # The helpers themselves, not copies
    package, module = deprecated
    assert getattr(package, name) is getattr(private, name)
    assert getattr(module, name) is getattr(private, name)


@pytest.mark.thread_unsafe(reason="removes the module from sys.modules")
@pytest.mark.parametrize("name", UNRELEASED)
def test_unreleased_names_not_available(deprecated, name):
    package, module = deprecated
    assert not hasattr(package, name)
    assert not hasattr(module, name)
    assert callable(getattr(private, name))


@pytest.mark.skipif(PYTHON_IMPL_WASM, reason="no subprocesses in Pyodide")
def test_statsmodels_does_not_import_it():
    # The public modules import the helpers from tools._validation
    code = (
        "import sys; import statsmodels.api, statsmodels.formula.api, "
        "statsmodels.stats.api, statsmodels.tsa.api, statsmodels.genmod.api, "
        "statsmodels.discrete.discrete_model, statsmodels.robust; "
        f"print({PACKAGE!r} in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip().splitlines()[-1] == "False"
