"""Tests for statsmodels.iolib.openfile"""
import gzip
import io
from pathlib import Path
import warnings

import pytest

from statsmodels.iolib.openfile import EmptyContextManager, get_file_obj


@pytest.mark.parametrize("as_str", [True, False], ids=["str", "Path"])
def test_get_file_obj_path_write_then_read(tmp_path, as_str):
    path = tmp_path / "file.txt"
    fname = str(path) if as_str else path

    with get_file_obj(fname, "w") as fh:
        assert not isinstance(fh, EmptyContextManager)
        fh.write("line 1\nline 2\n")
    # A file that the function opened is closed on exit
    assert fh.closed
    assert path.read_bytes().replace(b"\r\n", b"\n") == b"line 1\nline 2\n"

    with get_file_obj(fname) as fh:
        assert fh.read() == "line 1\nline 2\n"
    assert fh.closed


def test_get_file_obj_default_mode_is_read(tmp_path):
    path = tmp_path / "file.txt"
    path.write_text("abc", encoding="utf-8")
    with get_file_obj(path) as fh:
        assert fh.mode == "r"
        assert not fh.writable()


def test_get_file_obj_binary_modes(tmp_path):
    path = tmp_path / "file.bin"
    payload = bytes(range(256))
    with get_file_obj(str(path), "wb") as fh:
        fh.write(payload)
    with get_file_obj(path, "rb") as fh:
        assert fh.read() == payload


def test_get_file_obj_append(tmp_path):
    path = tmp_path / "file.txt"
    with get_file_obj(path, "w", encoding="utf-8") as fh:
        fh.write("a")
    with get_file_obj(path, "a", encoding="utf-8") as fh:
        fh.write("b")
    assert path.read_text(encoding="utf-8") == "ab"


@pytest.mark.parametrize("as_str", [True, False], ids=["str", "Path"])
def test_get_file_obj_encoding(tmp_path, as_str):
    path = tmp_path / "file.txt"
    fname = str(path) if as_str else path
    text = "café 中文"
    with get_file_obj(fname, "w", encoding="utf-16") as fh:
        fh.write(text)
    assert path.read_bytes() == text.encode("utf-16")
    with get_file_obj(fname, "r", encoding="utf-16") as fh:
        assert fh.read() == text


GZ_NAMES = ["file.txt.gz", "file.gz", "archive.tar.gz"]


@pytest.mark.parametrize("name", GZ_NAMES)
@pytest.mark.parametrize("as_str", [True, False], ids=["str", "Path"])
def test_get_file_obj_gz_text_roundtrip(tmp_path, name, as_str):
    path = tmp_path / name
    fname = str(path) if as_str else path
    text = "line 1\nline 2 \u00e9\n"

    with get_file_obj(fname, "w", encoding="utf-8") as fh:
        fh.write(text)
    assert fh.closed
    # The file is a gzip file, with the content of the text
    raw = path.read_bytes()
    assert raw[:2] == b"\x1f\x8b"
    assert gzip.decompress(raw).replace(b"\r\n", b"\n") == text.encode("utf-8")

    with get_file_obj(fname, "r", encoding="utf-8") as fh:
        assert fh.read() == text
    assert fh.closed


def test_get_file_obj_gz_binary_roundtrip(tmp_path):
    path = tmp_path / "file.bin.gz"
    payload = bytes(range(256)) * 4
    with get_file_obj(path, "wb") as fh:
        fh.write(payload)
    assert gzip.decompress(path.read_bytes()) == payload
    with get_file_obj(str(path), "rb") as fh:
        assert fh.read() == payload


def test_get_file_obj_gz_append(tmp_path):
    path = tmp_path / "file.txt.gz"
    with get_file_obj(path, "w") as fh:
        fh.write("a")
    with get_file_obj(path, "a") as fh:
        fh.write("b")
    with get_file_obj(path) as fh:
        assert fh.read() == "ab"


def test_get_file_obj_gz_append_to_gzip_file_keeps_it_gzip(tmp_path):
    path = tmp_path / "file.txt.gz"
    with gzip.open(path, "wb") as fh:
        fh.write(b"first\n")
    with get_file_obj(path, "ab") as fh:
        fh.write(b"second\n")
    # Two gzip members, which gzip reads as one stream
    assert path.read_bytes().count(b"\x1f\x8b\x08") == 2
    with gzip.open(path, "rb") as fh:
        assert fh.read() == b"first\nsecond\n"


@pytest.mark.parametrize("mode", ["a", "a+", "r+"])
def test_get_file_obj_gz_extend_plain_file_is_deprecated(tmp_path, mode):
    # Extending a file that was written with a .gz name before gzip was
    # supported must not add a gzip member to uncompressed text
    path = tmp_path / "plain.txt.gz"
    path.write_bytes(b"old\n")
    with pytest.warns(FutureWarning, match="is not gzip compressed"):
        fh = get_file_obj(path, mode)
    with fh:
        if mode == "r+":
            fh.write("NEW")
        else:
            fh.write("new\n")
    expected = b"NEW\n" if mode == "r+" else b"old\nnew\n"
    assert path.read_bytes().replace(b"\r\n", b"\n") == expected


@pytest.mark.parametrize("content", [b"plain\n", b""])
def test_get_file_obj_gz_exclusive_mode_on_existing_file(tmp_path, content):
    # Creating a file that exists fails, and an existing file is not
    # reported as uncompressed since it is not read
    path = tmp_path / "file.txt.gz"
    path.write_bytes(content)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(FileExistsError):
            get_file_obj(path, "x")
    assert path.read_bytes() == content

def test_get_file_obj_gz_empty_file_is_gzip(tmp_path):
    # An empty file is not an uncompressed file with content: it is
    # extended and read without a warning
    path = tmp_path / "empty.txt.gz"
    path.write_bytes(b"")
    with get_file_obj(path) as fh:
        assert fh.read() == ""
    with get_file_obj(path, "a") as fh:
        fh.write("text")
    assert gzip.decompress(path.read_bytes()) == b"text"

@pytest.mark.parametrize("name", ["file.gzip", "file.txt.GZ", "gz", "gz.txt"])
def test_get_file_obj_other_names_are_not_gz(tmp_path, name):
    path = tmp_path / name
    with get_file_obj(path, "w", encoding="utf-8") as fh:
        fh.write("plain")
    assert path.read_bytes() == b"plain"


def test_get_file_obj_gz_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        get_file_obj(tmp_path / "missing.txt.gz")


@pytest.mark.parametrize("mode", ["r", "rb"])
def test_get_file_obj_gz_name_without_gzip_is_deprecated(tmp_path, mode):
    # Files with a .gz name that were written before gzip was supported are
    # not gzip files; they are read as uncompressed files with a warning
    path = tmp_path / "plain.txt.gz"
    path.write_bytes(b"not compressed\n")
    with pytest.warns(FutureWarning, match="is not gzip compressed"):
        fh = get_file_obj(path, mode)
    with fh:
        content = fh.read()
    assert content == ("not compressed\n" if mode == "r" else b"not compressed\n")

def test_get_file_obj_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        get_file_obj(tmp_path / "missing.txt", "r")


@pytest.mark.parametrize("as_str", [True, False], ids=["str", "Path"])
@pytest.mark.parametrize("mode", [3, None, b"r", ["r"]], ids=repr)
def test_get_file_obj_path_mode_must_be_str(tmp_path, as_str, mode):
    path = tmp_path / "file.txt"
    path.write_text("text", encoding="utf-8")
    with pytest.raises(TypeError, match="mode must be a string"):
        get_file_obj(str(path) if as_str else path, mode)


@pytest.mark.parametrize("as_str", [True, False], ids=["str", "Path"])
@pytest.mark.parametrize("encoding", [3, b"utf-8", ["utf-8"]], ids=repr)
def test_get_file_obj_path_encoding_must_be_str(tmp_path, as_str, encoding):
    path = tmp_path / "file.txt"
    path.write_text("text", encoding="utf-8")
    with pytest.raises(TypeError, match="encoding must be a string or None"):
        get_file_obj(str(path) if as_str else path, "r", encoding=encoding)


def test_get_file_obj_file_object_ignores_encoding_but_it_is_checked():
    # A file object ignores the encoding. A value that is not a str was
    # accepted, and it warns before it raises
    buffer = io.StringIO("text")
    with pytest.warns(FutureWarning, match="encoding must be a string or None"):
        manager = get_file_obj(buffer, "r", encoding=3)
    with manager as fh:
        assert fh.read() == "text"


def test_get_file_obj_file_object_mode_not_str():
    # "r" in ["r"] is True, so a list was accepted as the mode of a file object
    buffer = io.StringIO("text")
    with pytest.warns(FutureWarning, match="mode must be a string"):
        manager = get_file_obj(buffer, ["r"])
    with manager as fh:
        assert fh.read() == "text"


def test_get_file_obj_open_method_mode_not_str():
    calls = []

    class Opener:
        def open(self, mode, encoding):
            calls.append((mode, encoding))
            return io.StringIO("text")

    with pytest.warns(FutureWarning, match="mode must be a string"):
        manager = get_file_obj(Opener(), mode=("r", "t"), encoding=None)
    with manager as fh:
        assert fh.read() == "text"
    assert calls == [(("r", "t"), None)]

class _OnlyRead:
    def read(self):
        return "text"


class _OnlyWrite:
    def write(self, text):
        return len(text)


@pytest.mark.parametrize("mode", ["r", "rb", "w", "wb", "a"])
@pytest.mark.parametrize("obj", [3, None, 1.5, object()], ids=lambda o: type(o).__name__)
def test_get_file_obj_not_a_file_raises(obj, mode):
    with pytest.raises(ValueError, match="fname must be a string or a file-like"):
        get_file_obj(obj, mode)


@pytest.mark.parametrize(
    "obj, mode",
    [(_OnlyRead(), "w"), (_OnlyRead(), "a"), (_OnlyWrite(), "r"), (_OnlyWrite(), "rb")],
    ids=["read-w", "read-a", "write-r", "write-rb"],
)
def test_get_file_obj_missing_method_raises(obj, mode):
    with pytest.raises(ValueError, match="fname must be a string or a file-like"):
        get_file_obj(obj, mode)


@pytest.mark.parametrize(
    "obj, mode", [(_OnlyRead(), "r"), (_OnlyWrite(), "w"), (_OnlyWrite(), "a")]
)
def test_get_file_obj_object_with_only_needed_method(obj, mode):
    with get_file_obj(obj, mode) as fh:
        assert fh is obj


@pytest.mark.parametrize("mode", ["r", "w", "a"])
def test_get_file_obj_file_object_is_not_closed(mode):
    # A file-like object passes through in a context manager that does not
    # close it
    buffer = io.StringIO("some text")
    with get_file_obj(buffer, mode) as fh:
        assert fh is buffer
    assert not buffer.closed
    assert buffer.read() == "some text"


def test_get_file_obj_open_file_handle_not_closed(tmp_path):
    path = tmp_path / "file.txt"
    with path.open("w", encoding="utf-8") as handle:
        with get_file_obj(handle, "w") as fh:
            fh.write("text")
        assert not handle.closed
    assert handle.closed
    assert path.read_text(encoding="utf-8") == "text"


def test_get_file_obj_binary_file_object():
    buffer = io.BytesIO()
    with get_file_obj(buffer, "wb") as fh:
        fh.write(b"\x00\x01")
    assert not buffer.closed
    assert buffer.getvalue() == b"\x00\x01"


def test_get_file_obj_returns_context_manager_forwarding_attributes():
    # The wrapper of a file object forwards every attribute to the object
    buffer = io.StringIO("abc\ndef\n")
    manager = get_file_obj(buffer, "r")
    assert isinstance(manager, EmptyContextManager)
    assert manager.readline() == "abc\n"
    assert manager.tell() == buffer.tell() == 4
    assert manager.closed is False
    with pytest.raises(AttributeError):
        manager.no_such_attribute  # noqa: B018


def test_empty_context_manager_does_not_hide_exceptions():
    buffer = io.StringIO()
    with pytest.raises(KeyError, match="boom"):
        with EmptyContextManager(buffer):
            raise KeyError("boom")
    assert not buffer.closed


def test_empty_context_manager_exit_returns_false():
    buffer = io.StringIO()
    manager = EmptyContextManager(buffer)
    assert manager.__enter__() is buffer
    assert manager.__exit__(None, None, None) is False


def test_get_file_obj_object_with_open_method(tmp_path):
    # Anything with an ``open`` method is opened through it
    calls = []

    class PathLike:
        def __init__(self, path):
            self._path = Path(path)

        def open(self, mode="r", encoding=None):
            calls.append((mode, encoding))
            return self._path.open(mode=mode, encoding=encoding)

    path = tmp_path / "file.txt"
    with get_file_obj(PathLike(path), "w", encoding="utf-8") as fh:
        fh.write("text")
    with get_file_obj(PathLike(path)) as fh:
        assert fh.read() == "text"
    assert calls == [("w", "utf-8"), ("r", None)]
