"""Tests for statsmodels.iolib.foreign"""
import gzip
import io

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels.iolib.foreign import savetxt


def test_savetxt_plain_array(tmp_path):
    # savetxt is exported from statsmodels.iolib.api but had no test
    # coverage at all.
    path = tmp_path / "out.csv"
    x = np.array([[1.0, 2.5], [3.0, 4.5]])
    savetxt(str(path), x, fmt="%.2f", delimiter=",")

    content = path.read_text(encoding="utf-8")
    assert content == "1.00,2.50\n3.00,4.50\n"


@pytest.mark.parametrize("as_str", [True, False], ids=["str", "Path"])
def test_savetxt_path_types(tmp_path, as_str):
    path = tmp_path / "out.txt"
    x = np.array([[1.0, 2.5], [3.0, 4.5]])
    savetxt(str(path) if as_str else path, x, fmt="%.1f")

    assert path.read_text(encoding="utf-8").splitlines() == ["1.0 2.5", "3.0 4.5"]


@pytest.mark.parametrize("as_str", [True, False], ids=["str", "Path"])
def test_savetxt_gz_is_compressed(tmp_path, as_str):
    # Files that end in .gz are gzip files that np.loadtxt reads
    path = tmp_path / "out.txt.gz"
    x = np.random.default_rng(2).standard_normal((5, 2))
    savetxt(str(path) if as_str else path, x, names=["a", "b"], delimiter=",")

    assert path.read_bytes()[:2] == b"\x1f\x8b"
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        assert fh.readline().rstrip("\r\n") == "a,b"
    assert_allclose(np.loadtxt(path, delimiter=",", skiprows=1), x, rtol=1e-15)


def test_savetxt_leaves_file_object_open():
    # A file object that is passed in is written to but not closed
    buffer = io.StringIO()
    savetxt(buffer, np.array([[1.0, 2.0]]), fmt="%.1f", delimiter=";")
    assert not buffer.closed
    assert buffer.getvalue() == "1.0;2.0\n"


def test_savetxt_list_input():
    buffer = io.StringIO()
    savetxt(buffer, [[1, 2], [3, 4]], fmt="%d", delimiter="\t")
    assert buffer.getvalue() == "1\t2\n3\t4\n"


def test_savetxt_1d_is_one_column(tmp_path):
    # A 1-d array is written as a single column, one value per line
    path = tmp_path / "out.txt"
    x = np.array([1.5, -2.25, 3.0])
    savetxt(path, x, fmt="%.2f")

    assert path.read_text(encoding="utf-8").splitlines() == ["1.50", "-2.25", "3.00"]


@pytest.mark.parametrize("shape", [(3,), (3, 1)], ids=["1d", "n_by_1"])
def test_savetxt_one_column_roundtrip(tmp_path, shape):
    path = tmp_path / "out.txt"
    x = np.random.default_rng(0).standard_normal(shape)
    savetxt(path, x)  # the default format keeps the full double precision

    assert_allclose(np.loadtxt(path).reshape(shape), x, rtol=1e-15)


def test_savetxt_with_names(tmp_path):
    path = tmp_path / "out.csv"
    x = np.array([[1.0, 2.5], [3.0, 4.5]])
    savetxt(str(path), x, names=["a", "b"], fmt="%.1f", delimiter=",")

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "a,b"
    assert lines[1] == "1.0,2.5"
    assert lines[2] == "3.0,4.5"


def test_savetxt_names_header_roundtrip(tmp_path):
    path = tmp_path / "out.csv"
    x = np.random.default_rng(1).standard_normal((4, 3))
    savetxt(path, x, names=("a", "b", "c"), delimiter=",")

    with path.open(encoding="utf-8") as fh:
        assert fh.readline().rstrip("\n") == "a,b,c"
    assert_allclose(np.loadtxt(path, delimiter=",", skiprows=1), x, rtol=1e-15)


def test_savetxt_structured_array_uses_field_names(tmp_path):
    path = tmp_path / "out.csv"
    x = np.array(
        [(1.0, 2), (3.0, 4)], dtype=[("weight", float), ("count", int)]
    )
    savetxt(str(path), x, fmt=["%.1f", "%d"], delimiter=",")

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "weight,count"
    assert lines[1] == "1.0,2"
    assert lines[2] == "3.0,4"


def test_savetxt_names_override_field_names():
    x = np.array(
        [(1.0, 2), (3.0, 4)], dtype=[("weight", float), ("count", int)]
    )
    buffer = io.StringIO()
    savetxt(buffer, x, names=["w", "n"], fmt=("%.1f", "%d"), delimiter=",")
    assert buffer.getvalue() == "w,n\n1.0,2\n3.0,4\n"


@pytest.mark.parametrize("fmt", [["%.1f", "%.3e"], ("%.1f", "%.3e")])
def test_savetxt_sequence_of_formats(fmt):
    # One format for each column, joined with the delimiter
    buffer = io.StringIO()
    savetxt(buffer, np.array([[1.0, 2.0], [3.0, 4.0]]), fmt=fmt, delimiter="|")
    assert buffer.getvalue() == "1.0|2.000e+00\n3.0|4.000e+00\n"


def test_savetxt_array_of_formats():
    # fmt is documented as a sequence of str, which includes an array of str
    buffer = io.StringIO()
    savetxt(
        buffer,
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        fmt=np.array(["%.1f", "%.3e"]),
        delimiter="|",
    )
    assert buffer.getvalue() == "1.0|2.000e+00\n3.0|4.000e+00\n"


def test_savetxt_array_of_formats_wrong_length():
    with pytest.raises(ValueError, match="fmt has wrong shape"):
        savetxt(io.StringIO(), np.ones((2, 3)), fmt=np.array(["%d", "%d"]))


def test_savetxt_multi_format_string():
    # A single string with one % for each column is used as is, so that the
    # delimiter is ignored
    buffer = io.StringIO()
    savetxt(
        buffer,
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        fmt="x=%.1f, y=%.2f",
        delimiter="|",
    )
    assert buffer.getvalue() == "x=1.0, y=2.00\nx=3.0, y=4.00\n"


def test_savetxt_scalar_is_one_value():
    buffer = io.StringIO()
    savetxt(buffer, 2.5, fmt="%.2f")
    assert buffer.getvalue() == "2.50\n"


def test_savetxt_pandas_input():
    buffer = io.StringIO()
    frame = pd.DataFrame({"a": [1.0, 2.0], "b": [3, 4]}, index=["x", "y"])
    savetxt(buffer, frame, names=list(frame.columns), fmt=["%.1f", "%d"], delimiter=",")
    assert buffer.getvalue() == "a,b\n1.0,3\n2.0,4\n"
    buffer = io.StringIO()
    savetxt(buffer, pd.Series([1.0, 2.0]), fmt="%.1f")
    assert buffer.getvalue() == "1.0\n2.0\n"


def test_savetxt_x_with_three_dimensions_raises():
    with pytest.raises(ValueError, match="ndim"):
        savetxt(io.StringIO(), np.ones((2, 2, 2)))


@pytest.mark.parametrize("fmt", [3, None, b"%d", [3], ["%d", None]], ids=repr)
def test_savetxt_fmt_must_be_str_or_sequence_of_str(fmt):
    with pytest.raises(TypeError, match="fmt must be a string"):
        savetxt(io.StringIO(), np.ones((2, 2)), fmt=fmt)


@pytest.mark.parametrize("names", [3, ["a", 1], [None, "b"]], ids=repr)
def test_savetxt_names_must_be_sequence_of_str(names):
    with pytest.raises(TypeError, match="name"):
        savetxt(io.StringIO(), np.ones((2, 2)), names=names, fmt="%d")


@pytest.mark.parametrize("delimiter", [None, 3, b","], ids=repr)
def test_savetxt_delimiter_must_be_str(delimiter):
    with pytest.raises(TypeError, match="delimiter must be a string"):
        savetxt(io.StringIO(), np.ones((2, 2)), fmt="%d", delimiter=delimiter)


def test_savetxt_invalid_arguments_do_not_change_the_file(tmp_path):
    # The arguments are checked before the file is opened for writing
    path = tmp_path / "out.txt"
    path.write_text("keep\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fmt has wrong shape"):
        savetxt(path, np.ones((2, 3)), fmt=["%d", "%d"])
    with pytest.raises(TypeError, match="delimiter must be a string"):
        savetxt(path, np.ones((2, 2)), fmt="%d", delimiter=None)
    assert path.read_text(encoding="utf-8") == "keep\n"


def test_savetxt_names_length_mismatch_is_deprecated():
    # A header that does not match the columns was written without a warning
    buffer = io.StringIO()
    with pytest.warns(FutureWarning, match="names has 3 elements but X has 2"):
        savetxt(buffer, np.ones((1, 2)), names=["a", "b", "c"], fmt="%d", delimiter=",")
    assert buffer.getvalue() == "a,b,c\n1,1\n"


def test_savetxt_unused_delimiter_not_str_is_deprecated():
    # With a multi-format string and no names the delimiter is not used, so
    # that any value was accepted
    buffer = io.StringIO()
    with pytest.warns(FutureWarning, match="delimiter must be a str"):
        savetxt(buffer, np.ones((1, 2)), fmt="%d,%d", delimiter=None)
    assert buffer.getvalue() == "1,1\n"

def test_savetxt_wrong_number_of_formats_in_sequence():
    with pytest.raises(ValueError, match="fmt has wrong shape"):
        savetxt(io.StringIO(), np.ones((2, 3)), fmt=["%d", "%d"])


def test_savetxt_wrong_number_of_formats_in_string():
    with pytest.raises(ValueError, match="fmt has wrong number of % formats"):
        savetxt(io.StringIO(), np.ones((2, 3)), fmt="%d %d")
