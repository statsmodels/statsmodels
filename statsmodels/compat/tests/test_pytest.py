from statsmodels.compat.pytest import pytest_warns

import warnings

import pytest


def test_pytest_warns_none_without_warnings():
    with pytest_warns(None):
        total = sum([1, 2, 3])
    assert total == 6


def test_pytest_warns_none_raises_on_warnings():
    msg = "the following warnings were found: \nUserWarning\nRuntimeWarning$"
    with pytest.raises(AssertionError, match=msg):
        with pytest_warns(None):
            warnings.warn("first", UserWarning, stacklevel=1)
            warnings.warn("second", RuntimeWarning, stacklevel=1)


@pytest.mark.parametrize("warn_in_block", [False, True])
def test_pytest_warns_none_restores_warnings_state(warn_in_block):
    # Warnings after the block reach the caller's recorder again
    with warnings.catch_warnings(record=True) as outer:
        warnings.simplefilter("always")
        if warn_in_block:
            with pytest.raises(AssertionError, match="UserWarning"):
                with pytest_warns(None):
                    warnings.warn("in the block", UserWarning, stacklevel=1)
        else:
            with pytest_warns(None):
                pass
        warnings.warn("after the block", UserWarning, stacklevel=1)
    assert [str(w.message) for w in outer] == ["after the block"]


def test_pytest_warns_none_exception_propagates():
    with pytest.raises(ValueError, match="raised in the block"):
        with pytest_warns(None):
            warnings.warn("before the exception", UserWarning, stacklevel=1)
            raise ValueError("raised in the block")


@pytest.mark.parametrize(
    "expected", [UserWarning, (FutureWarning, UserWarning)], ids=["one", "tuple"]
)
def test_pytest_warns_warning(expected):
    with pytest_warns(expected) as record:
        warnings.warn("expected", UserWarning, stacklevel=1)
    assert [w.category for w in record] == [UserWarning]
    with pytest.raises(pytest.fail.Exception, match="DID NOT WARN"):
        with pytest_warns(expected):
            pass
