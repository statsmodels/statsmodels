import sys

import pytest

MODULE = "statsmodels.tools.validation.decorators"


@pytest.mark.thread_unsafe(reason="removes the module from sys.modules")
def test_import_deprecated(monkeypatch):
    # remove the module, so that it is executed again whichever test
    # imported it first
    monkeypatch.delitem(sys.modules, MODULE, raising=False)
    with pytest.warns(
        FutureWarning,
        match=r"validation\.decorators is deprecated and will be removed in "
        r"statsmodels 0\.18\.0",
    ) as record:
        import statsmodels.tools.validation.decorators as module
    # the warning points at the import
    assert record[0].filename == __file__
    assert callable(module.array_like)
