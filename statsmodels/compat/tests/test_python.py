from statsmodels.compat import lmap as package_lmap, lrange as package_lrange
from statsmodels.compat.python import (
    PYTHON_IMPL_WASM,
    asbytes,
    lmap,
    lrange,
    lzip,
    with_metaclass,
)

from abc import ABCMeta, abstractmethod
import sys

import pytest


def test_python_impl_wasm():
    assert PYTHON_IMPL_WASM is (sys.platform in ("emscripten", "wasi"))


@pytest.mark.parametrize(
    "value, expected",
    [("abc", b"abc"), ("\xe9\xff", b"\xe9\xff"), (b"\x00\xe9", b"\x00\xe9")],
    ids=["ascii", "latin1", "bytes"],
)
def test_asbytes(value, expected):
    # str is encoded as latin1, one byte per character; bytes pass through
    out = asbytes(value)
    assert type(out) is bytes
    assert out == expected
    if isinstance(value, bytes):
        assert out is value


def test_asbytes_not_latin1():
    with pytest.raises(UnicodeEncodeError):
        asbytes("€")


def test_lrange():
    assert lrange(4) == [0, 1, 2, 3]
    assert lrange(2, 11, 3) == [2, 5, 8]
    assert lrange(3, 0, -1) == [3, 2, 1]
    assert package_lrange is lrange


def test_lmap():
    assert lmap(str.upper, "ab") == ["A", "B"]
    assert lmap(pow, [2, 3], [3, 2]) == [8, 9]
    assert package_lmap is lmap


def test_lzip():
    assert lzip("ab", [1, 2]) == [("a", 1), ("b", 2)]
    assert lzip([1, 2, 3]) == [(1,), (2,), (3,)]
    assert lzip() == []


def test_lzip_unequal_lengths():
    with pytest.raises(ValueError, match="shorter than argument 1"):
        lzip([1, 2, 3], "ab")


class _Base:
    def base_method(self):
        return "base"


@pytest.mark.parametrize("bases", [(), (_Base,)], ids=["no-base", "base"])
def test_with_metaclass(bases):
    class Abstract(with_metaclass(ABCMeta, *bases)):
        @abstractmethod
        def value(self):
            pass

    class Concrete(Abstract):
        def value(self):
            return 1

    assert type(Abstract) is ABCMeta
    # The temporary class is not a base of the class
    assert Abstract.__bases__ == (bases or (object,))
    assert Abstract.__mro__ == (Abstract, *bases, object)
    with pytest.raises(TypeError, match="abstract"):
        Abstract()
    assert Concrete().value() == 1
    assert isinstance(Concrete(), Abstract)
    if bases:
        assert Concrete().base_method() == "base"
