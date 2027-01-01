import sys

import pytest

import statsmodels.tools

PACKAGE = "statsmodels.tools.validation"


@pytest.mark.thread_unsafe(reason="removes the module from sys.modules")
def test_import_deprecated(monkeypatch):
    # remove the module and its deprecated package, so that both are executed
    # again whichever test imported them first
    for name in list(sys.modules):
        if name == PACKAGE or name.startswith(PACKAGE + "."):
            monkeypatch.delitem(sys.modules, name)
    # delitem, as delattr would import the package through statsmodels.tools
    monkeypatch.delitem(vars(statsmodels.tools), "validation", raising=False)
    line = sys._getframe().f_lineno + 2
    with pytest.warns(FutureWarning) as record:
        import statsmodels.tools.validation.decorators as module
    messages = sorted(str(w.message) for w in record)
    assert len(messages) == 2
    assert messages[0].startswith("statsmodels.tools.validation is deprecated")
    assert messages[1].startswith(
        "statsmodels.tools.validation.decorators is deprecated and will be "
        "removed in statsmodels 0.18.0"
    )
    # both warnings point at the import
    assert all(w.filename == __file__ and w.lineno == line for w in record)
    assert callable(module.array_like)
