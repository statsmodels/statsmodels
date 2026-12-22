from statsmodels.compat.python import lrange

import gzip
from io import BytesIO
import pathlib
from pathlib import Path
import pickle
import tempfile

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest

from statsmodels.iolib.smpickle import load_pickle, save_pickle
from statsmodels.tools._decorators import ResettableCache


def test_pickle():
    tmpdir = tempfile.mkdtemp(prefix="pickle")
    a = lrange(10)

    # test with str
    path_str = tmpdir + "/res.pkl"
    save_pickle(a, path_str)
    b = load_pickle(path_str)
    assert_equal(a, b)

    # test with pathlib
    path_pathlib = pathlib.Path(tmpdir) / "res2.pkl"
    save_pickle(a, path_pathlib)
    c = load_pickle(path_pathlib)
    assert_equal(a, c)

    # cleanup, tested on Windows
    try:
        Path(path_str).unlink()
        Path(path_pathlib).unlink()
        Path(tmpdir).rmdir()
    except OSError:
        pass
    assert not Path(tmpdir).exists()

    # test with file handle
    fh = BytesIO()
    save_pickle(a, fh)
    fh.seek(0, 0)
    d = load_pickle(fh)
    fh.close()
    assert_equal(a, d)


def test_pickle_supports_open(tmp_path):
    a = lrange(10)

    class SubPath:
        def __init__(self, path):
            self._path = pathlib.Path(path)

        def open(
            self,
            mode="r",
            buffering=-1,
            encoding=None,
            errors=None,
            newline=None,
        ):
            return self._path.open(
                mode=mode,
                buffering=buffering,
                encoding=encoding,
                errors=errors,
                newline=newline,
            )

    # test with pathlib
    path_pathlib = SubPath(tmp_path / "res2.pkl")
    save_pickle(a, path_pathlib)
    c = load_pickle(path_pathlib)
    assert_equal(a, c)


def test_pickle_open_file_handles_are_left_open(tmp_path):
    # A file that is passed in is not closed by either function
    a = {"x": np.arange(5.0), "y": "text"}
    path = tmp_path / "res.pkl"
    with path.open("wb") as fout:
        save_pickle(a, fout)
        assert not fout.closed
        # the handle is still usable
        fout.write(b"")
    with path.open("rb") as fin:
        b = load_pickle(fin)
        assert not fin.closed
    assert b.keys() == a.keys()
    assert_equal(b["x"], a["x"])
    assert b["y"] == "text"


def test_pickle_uses_highest_protocol():
    buffer = BytesIO()
    save_pickle([1, 2], buffer)
    data = buffer.getvalue()
    # PROTO opcode followed by the protocol number
    assert data[:2] == b"\x80" + bytes([pickle.HIGHEST_PROTOCOL])
    assert pickle.loads(data) == [1, 2]


@pytest.mark.parametrize("as_str", [True, False], ids=["str", "Path"])
def test_pickle_roundtrip_data_objects(tmp_path, as_str):
    rng = np.random.default_rng(12345)
    obj = {
        "array": rng.standard_normal((4, 3)),
        "frame": pd.DataFrame(
            rng.standard_normal((3, 2)),
            columns=["a", "b"],
            index=pd.date_range("2020-01-01", periods=3, freq="D"),
        ),
        "tuple": (1, "two", 3.0),
    }
    path = tmp_path / "obj.pkl"
    save_pickle(obj, str(path) if as_str else path)
    loaded = load_pickle(str(path) if as_str else path)

    assert_allclose(loaded["array"], obj["array"], rtol=0)
    pd.testing.assert_frame_equal(loaded["frame"], obj["frame"])
    assert loaded["tuple"] == obj["tuple"]


@pytest.mark.parametrize("as_str", [True, False], ids=["str", "Path"])
def test_pickle_gz_is_compressed(tmp_path, as_str):
    obj = {"x": np.arange(100.0), "y": ["a", "b"]}
    path = tmp_path / "obj.pkl.gz"
    save_pickle(obj, str(path) if as_str else path)

    raw = path.read_bytes()
    assert raw[:2] == b"\x1f\x8b"
    # Independent of load_pickle
    unpacked = pickle.loads(gzip.decompress(raw))
    assert_equal(unpacked["x"], obj["x"])
    loaded = load_pickle(str(path) if as_str else path)
    assert_equal(loaded["x"], obj["x"])
    assert loaded["y"] == obj["y"]


def test_load_pickle_gz_name_without_gzip_is_deprecated(tmp_path):
    # A pickle that was saved with a .gz name before it was compressed
    path = tmp_path / "old.pkl.gz"
    path.write_bytes(pickle.dumps([1, 2, 3], protocol=-1))
    with pytest.warns(FutureWarning, match="is not gzip compressed"):
        loaded = load_pickle(path)
    assert loaded == [1, 2, 3]


def test_pickle_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_pickle(tmp_path / "missing.pkl")


def _pickle_with_old_module_path(obj, old_module):
    # protocol 2 writes the module of a class as text, so that it can be
    # renamed in the byte stream, as in a file saved by an old version
    data = pickle.dumps(obj, protocol=2)
    assert b"statsmodels.tools._decorators" in data
    return data.replace(b"statsmodels.tools._decorators", old_module)


def test_load_pickle_remaps_renamed_decorators_module():
    # Files from older versions refer to statsmodels.tools.decorators, now
    # statsmodels.tools._decorators
    old_name = b"statsmodels.tools.decorators"
    data = _pickle_with_old_module_path(ResettableCache, old_name)
    assert old_name in data
    # Plain pickle cannot find the old module ...
    with pytest.raises(ModuleNotFoundError):
        pickle.loads(data)
    # ... but load_pickle does
    assert load_pickle(BytesIO(data)) is ResettableCache


def test_load_pickle_remapped_instance():
    cache = ResettableCache(a=1, b=[2.0, 3.0])
    data = _pickle_with_old_module_path(cache, b"statsmodels.tools.decorators")
    loaded = load_pickle(BytesIO(data))
    assert type(loaded) is ResettableCache
    assert loaded == {"a": 1, "b": [2.0, 3.0]}


def test_load_pickle_does_not_remap_other_modules():
    # Names in other modules resolve as before
    data = pickle.dumps(pd.DataFrame, protocol=2)
    assert load_pickle(BytesIO(data)) is pd.DataFrame
    data = pickle.dumps(ResettableCache, protocol=2)
    assert load_pickle(BytesIO(data)) is ResettableCache
