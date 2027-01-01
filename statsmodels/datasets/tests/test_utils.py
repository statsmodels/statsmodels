from statsmodels.compat.pandas import assert_frame_equal
from statsmodels.compat.python import PYTHON_IMPL_WASM

from io import BytesIO
from pathlib import Path
from socket import timeout
import sys
import types
from urllib.error import HTTPError, URLError
import zlib

import numpy as np
from numpy.testing import assert_, assert_allclose, assert_array_equal
import pandas as pd
import pytest

from statsmodels.datasets import check_internet, get_rdataset, utils, webuse

CUR_DIR = Path(__file__).resolve().parent

# urlopen does not wrap the RemoteDisconnected (a ConnectionError) that it
# raises when the server closes the connection without an answer
IGNORED_EXCEPTIONS = (HTTPError, URLError, ConnectionError, UnicodeEncodeError, timeout)
if not PYTHON_IMPL_WASM:
    from ssl import SSLError

    IGNORED_EXCEPTIONS += (SSLError,)

# Since Pyodide 314.0.8, urlopen in Node.js opens a real connection. When the
# server resets it, Pyodide rejects a promise that nothing handles and Node.js
# exits, which ends the whole test run
USES_NETWORK = pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="A reset connection can stop Node.js in Pyodide"
)


@pytest.mark.smoke
@USES_NETWORK
def test_get_rdataset():
    test_url = (
        "https://raw.githubusercontent.com/vincentarelbundock/"
        "Rdatasets/master/csv/datasets/cars.csv"
    )
    internet_available = utils._check_internet(test_url)
    if not internet_available:  # pragma: no cover
        pytest.skip("Unable to retrieve file - skipping test")
    try:
        duncan = get_rdataset("Duncan", "carData", cache=CUR_DIR)
    except IGNORED_EXCEPTIONS:
        pytest.skip("Failed with HTTPError or URLError, these are random")
    assert_(isinstance(duncan, utils.Dataset))
    duncan = get_rdataset("Duncan", "carData", cache=CUR_DIR)
    assert_(duncan.from_cache)


@pytest.mark.smoke
@pytest.mark.thread_unsafe(reason="Disk access")
@USES_NETWORK
def test_get_rdataset_write_read_cache():
    # test writing and reading cache
    try:
        guerry = get_rdataset("Guerry", "HistData", cache=CUR_DIR)
    except IGNORED_EXCEPTIONS:
        pytest.skip("Failed with HTTPError or URLError, these are random")

    assert_(guerry.from_cache is False)
    guerry2 = get_rdataset("Guerry", "HistData", cache=CUR_DIR)
    assert_(guerry2.from_cache is True)
    fn = (
        "raw.githubusercontent.com,vincentarelbundock,Rdatasets,master,csv,"
        "HistData,Guerry-v2.csv.zip"
    )
    Path(CUR_DIR).joinpath(fn).unlink()
    fn = (
        "raw.githubusercontent.com,vincentarelbundock,Rdatasets,master,doc,"
        "HistData,rst,Guerry-v2.rst.zip"
    )
    Path(CUR_DIR).joinpath(fn).unlink()


@pytest.mark.skipif(PYTHON_IMPL_WASM, reason="Pyodide cannot serve a socket")
def test_ignored_exceptions_cover_dropped_connection():
    # A server that closes the connection without an answer makes urlopen raise
    # RemoteDisconnected, which urlopen does not wrap in URLError. The network
    # tests have to skip on it like on any other network error.
    from http.client import RemoteDisconnected
    import socketserver
    import threading
    from urllib.request import ProxyHandler, build_opener

    class DropConnection(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.recv(1024)

    opener = build_opener(ProxyHandler({}))
    with socketserver.TCPServer(("127.0.0.1", 0), DropConnection) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_address[1]}/"
        try:
            with pytest.raises(RemoteDisconnected) as excinfo:
                opener.open(url, timeout=30)
        finally:
            server.shutdown()
            thread.join()
    assert isinstance(excinfo.value, IGNORED_EXCEPTIONS)


# Small files in the layout of the Rdatasets repository, served by a fake
# urlopen so that get_rdataset runs without the network. The decoy rows of
# the index come first, so that a lookup that ignores the Item or the
# Package finds the wrong title.
RDATASETS = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/"
RDATASETS_FILES = {
    "datasets.csv": (
        b'"Package","Item","Title","Rows","Cols"\n'
        b'"other","Duncan","Decoy with the same Item",3,4\n'
        b'"carData","Davis","Decoy in the same Package",3,5\n'
        b'"carData","Duncan","Duncan\'s Occupational Prestige Data",3,4\n'
        b'"datasets","cars","Speed and Stopping Distances of Cars",3,2\n'
        b'"pkg","years","Rows labelled by year",3,1\n'
    ),
    "csv/carData/Duncan.csv": (
        b'"rownames","type","income","education","prestige"\n'
        b'"accountant","prof",62,86,82\n'
        b'"pilot","prof",72,76,83\n'
        b'"architect","prof",75,92,90\n'
    ),
    "csv/datasets/cars.csv": b'"rownames","speed","dist"\n"1",4,2\n"2",4,10\n"3",7,4\n',
    "csv/pkg/years.csv": b'"rownames","value"\n"1951",3\n"1952",5\n"1953",4\n',
    "doc/carData/rst/Duncan.rst": b"Duncan\n======\n\nThe Duncan fixture.\n",
    "doc/datasets/rst/cars.rst": b"cars\n====\n\nThe cars fixture.\n",
    "doc/pkg/rst/years.rst": b"years\n=====\n\nThe years fixture.\n",
}
# The cache file of each Duncan file: the URL without the scheme, "/"
# replaced by ",", "-v2" before the extension and ".zip" appended
DUNCAN_CACHE_FILES = {
    "raw.githubusercontent.com,vincentarelbundock,Rdatasets,master,"
    "csv,carData,Duncan-v2.csv.zip": "csv/carData/Duncan.csv",
    "raw.githubusercontent.com,vincentarelbundock,Rdatasets,master,"
    "datasets-v2.csv.zip": "datasets.csv",
    "raw.githubusercontent.com,vincentarelbundock,Rdatasets,master,"
    "doc,carData,rst,Duncan-v2.rst.zip": "doc/carData/rst/Duncan.rst",
}


class FakeRdatasets:
    """A urlopen that serves RDATASETS_FILES and records the URLs"""

    def __init__(self):
        self.files = dict(RDATASETS_FILES)
        self.requested = []
        self.errors = []

    def __call__(self, url, timeout=None):
        self.requested.append(url)
        if not url.startswith(RDATASETS):
            raise URLError("Only the Rdatasets fixture is available")
        content = self.files.get(url[len(RDATASETS) :])
        if content is None:
            content = HTTPError(url, 404, "Not Found", None, BytesIO())
        if isinstance(content, HTTPError):
            self.errors.append(content)
            raise content
        return BytesIO(content)


@pytest.fixture
def fake_rdatasets(monkeypatch, tmp_path):
    # Every location get_rdataset could write to is in tmp_path
    monkeypatch.setenv("STATSMODELS_DATA", str(tmp_path / "env_data"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    fake = FakeRdatasets()
    monkeypatch.setattr(utils, "urlopen", fake)
    yield fake
    # An HTTPError is also a response that must be closed
    for error in fake.errors:
        error.close()


@pytest.mark.parametrize(
    "dataname, package, columns, index",
    [
        # The row labels 1, ..., n are replaced by a zero-based index
        ("cars", "datasets", {"speed": [4, 4, 7], "dist": [2, 10, 4]}, [0, 1, 2]),
        # Other row labels are kept
        (
            "Duncan",
            "carData",
            {
                "type": ["prof", "prof", "prof"],
                "income": [62, 72, 75],
                "education": [86, 76, 92],
                "prestige": [82, 83, 90],
            },
            ["accountant", "pilot", "architect"],
        ),
        ("years", "pkg", {"value": [3, 5, 4]}, [1951, 1952, 1953]),
    ],
    ids=["one-to-n", "names", "years"],
)
def test_get_rdataset_values(
    fake_rdatasets, tmp_path, dataname, package, columns, index
):
    ds = get_rdataset(dataname, package)
    assert isinstance(ds, utils.Dataset)
    assert ds.package == package
    expected_title = {
        "cars": "Speed and Stopping Distances of Cars",
        "Duncan": "Duncan's Occupational Prestige Data",
        "years": "Rows labelled by year",
    }[dataname]
    assert ds.title == expected_title
    doc_key = f"doc/{package}/rst/{dataname}.rst"
    assert ds.__doc__ == RDATASETS_FILES[doc_key].decode("utf-8")
    assert ds.from_cache is False

    data = ds.data
    assert isinstance(data, pd.DataFrame)
    assert list(data.columns) == list(columns)
    for name, values in columns.items():
        assert data[name].tolist() == values
    assert data.index.tolist() == index
    # A reset index has no name; kept labels keep the column name
    assert data.index.name == (None if dataname == "cars" else "rownames")
    # raw_data is set when every column is numeric
    if dataname == "Duncan":
        assert "raw_data" not in ds
    else:
        assert all(dtype == np.float64 for dtype in ds.raw_data.dtypes)
        assert_allclose(ds.raw_data.to_numpy(), data.to_numpy(float), rtol=1e-15)

    assert fake_rdatasets.requested == [
        f"{RDATASETS}csv/{package}/{dataname}.csv",
        f"{RDATASETS}datasets.csv",
        f"{RDATASETS}doc/{package}/rst/{dataname}.rst",
    ]
    # Without a cache nothing is written
    assert list(tmp_path.iterdir()) == []


def test_get_rdataset_no_cache_downloads_again(fake_rdatasets, tmp_path):
    first = get_rdataset("Duncan", "carData", cache=False)
    second = get_rdataset("Duncan", "carData", cache=False)
    assert first.from_cache is False
    assert second.from_cache is False
    assert_frame_equal(first.data, second.data)
    assert len(fake_rdatasets.requested) == 6
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("kind", ["true", "str", "path", "tilde"])
def test_get_rdataset_cache(fake_rdatasets, tmp_path, kind):
    # cache=True uses STATSMODELS_DATA, a str or Path is the folder to use
    # (created if missing) and "~" is the user's home folder
    cache, folder = {
        "true": (True, tmp_path / "env_data"),
        "str": (str(tmp_path / "str_cache" / "sub"), tmp_path / "str_cache" / "sub"),
        "path": (tmp_path / "path_cache", tmp_path / "path_cache"),
        "tilde": ("~/rcache", tmp_path / "home" / "rcache"),
    }[kind]
    first = get_rdataset("Duncan", "carData", cache=cache)
    assert first.from_cache is False
    assert len(fake_rdatasets.requested) == 3

    written = sorted(p for p in tmp_path.rglob("*") if p.is_file())
    assert written == sorted(folder / name for name in DUNCAN_CACHE_FILES)
    for name, key in DUNCAN_CACHE_FILES.items():
        content = zlib.decompress((folder / name).read_bytes())
        assert content == RDATASETS_FILES[key]

    second = get_rdataset("Duncan", "carData", cache=cache)
    assert second.from_cache is True
    # Nothing is downloaded again
    assert len(fake_rdatasets.requested) == 3
    assert_frame_equal(second.data, first.data)
    assert second.title == first.title
    assert second.__doc__ == first.__doc__


def test_get_rdataset_corrupt_cache_downloaded_again(fake_rdatasets, tmp_path):
    # A cache file that cannot be read, such as one left by an interrupted
    # write, is downloaded again and replaced
    data_file = tmp_path / next(iter(DUNCAN_CACHE_FILES))
    data_file.write_bytes(zlib.compress(RDATASETS_FILES["csv/carData/Duncan.csv"])[:20])
    ds = get_rdataset("Duncan", "carData", cache=tmp_path)
    assert ds.from_cache is False
    assert fake_rdatasets.requested[0] == f"{RDATASETS}csv/carData/Duncan.csv"
    content = zlib.decompress(data_file.read_bytes())
    assert content == RDATASETS_FILES["csv/carData/Duncan.csv"]
    assert ds.data["prestige"].tolist() == [82, 83, 90]


@pytest.mark.parametrize(
    "missing", ["csv/carData/Duncan.csv", "doc/carData/rst/Duncan.rst"]
)
def test_get_rdataset_not_found(fake_rdatasets, missing):
    del fake_rdatasets.files[missing]
    with pytest.raises(ValueError, match="Dataset Duncan was not found") as info:
        get_rdataset("Duncan", "carData")
    assert isinstance(info.value.__cause__, HTTPError)
    assert info.value.__cause__.code == 404


def test_get_rdataset_http_error_propagates(fake_rdatasets):
    # Only a 404 means that the dataset does not exist
    url = f"{RDATASETS}csv/carData/Duncan.csv"
    error = HTTPError(url, 429, "Too Many Requests", None, BytesIO())
    fake_rdatasets.files["csv/carData/Duncan.csv"] = error
    with pytest.raises(HTTPError) as info:
        get_rdataset("Duncan", "carData")
    assert info.value is error


@pytest.mark.parametrize(
    "dataname, package",
    [("Duncan", "datasets"), ("Prestige", "carData")],
    ids=["item-in-other-package", "package-without-item"],
)
def test_get_rdataset_not_in_index(fake_rdatasets, dataname, package):
    # The data file exists, but the index, for example an older cached copy,
    # does not list the Item in the Package
    data = RDATASETS_FILES["csv/carData/Duncan.csv"]
    fake_rdatasets.files[f"csv/{package}/{dataname}.csv"] = data
    msg = f"Item {dataname} from Package {package} was not found"
    with pytest.raises(ValueError, match=msg):
        get_rdataset(dataname, package)


class FakeJsException(Exception):
    """The JsException of pyodide.ffi"""


class FakeXMLHttpRequest:
    """
    The XMLHttpRequest of a browser that serves the files of a FakeRdatasets.

    responses maps a file to the (status, statusText) of an error response or
    to the exception that send raises. A file that is not served is a 404.
    """

    rdatasets = None
    requested = None
    responses = None

    @classmethod
    def new(cls):
        return cls()

    def open(self, method, url, is_async):
        assert method == "GET"
        assert is_async is False
        self.url = url

    def send(self):
        self.requested.append(self.url)
        key = self.url[len(RDATASETS) :]
        response = self.responses.get(key)
        if isinstance(response, Exception):
            raise response
        content = self.rdatasets.files.get(key)
        if response is not None:
            self.status, self.statusText = response
            self.responseText = self.statusText
        elif content is None:
            self.status, self.statusText = 404, "Not Found"
            self.responseText = "404: Not Found"
        else:
            self.status, self.statusText = 200, "OK"
            self.responseText = content.decode("utf-8")


def _fake_pyodide(monkeypatch, **js_globals):
    # Run as in Pyodide, with a js module that has js_globals
    js = types.ModuleType("js")
    for name, value in js_globals.items():
        setattr(js, name, value)
    pyodide = types.ModuleType("pyodide")
    pyodide.ffi = types.ModuleType("pyodide.ffi")
    pyodide.ffi.JsException = FakeJsException
    monkeypatch.setattr(utils, "PYTHON_IMPL_WASM", True)
    monkeypatch.setitem(sys.modules, "js", js)
    monkeypatch.setitem(sys.modules, "pyodide", pyodide)
    monkeypatch.setitem(sys.modules, "pyodide.ffi", pyodide.ffi)


@pytest.fixture
def fake_browser(monkeypatch, fake_rdatasets):
    # Pyodide in a browser, which has XMLHttpRequest
    xmlhttprequest = type(
        "XMLHttpRequest",
        (FakeXMLHttpRequest,),
        {"rdatasets": fake_rdatasets, "requested": [], "responses": {}},
    )
    _fake_pyodide(monkeypatch, XMLHttpRequest=xmlhttprequest)
    return xmlhttprequest


# On WebAssembly, the tests of the real Pyodide are the ones above
FAKE_PYODIDE = pytest.mark.skipif(
    PYTHON_IMPL_WASM, reason="Replaces the js and pyodide modules"
)


@FAKE_PYODIDE
@pytest.mark.parametrize("cache", [False, True], ids=["no-cache", "cache"])
def test_get_rdataset_browser(fake_browser, fake_rdatasets, cache):
    # urlopen cannot connect in a browser, so the files are downloaded with
    # XMLHttpRequest, which decodes the text
    doc = "Duncan\n======\n\nPrestige des métiers, the Duncan fixture.\n"
    fake_rdatasets.files["doc/carData/rst/Duncan.rst"] = doc.encode("utf-8")
    ds = get_rdataset("Duncan", "carData", cache=cache)
    assert ds.from_cache is False
    expected = pd.read_csv(
        BytesIO(RDATASETS_FILES["csv/carData/Duncan.csv"]), index_col=0
    )
    assert_frame_equal(ds.data, expected)
    assert ds.title == "Duncan's Occupational Prestige Data"
    assert ds.__doc__ == doc
    assert fake_browser.requested == [
        f"{RDATASETS}csv/carData/Duncan.csv",
        f"{RDATASETS}datasets.csv",
        f"{RDATASETS}doc/carData/rst/Duncan.rst",
    ]
    assert fake_rdatasets.requested == []
    if cache:
        cached = get_rdataset("Duncan", "carData", cache=True)
        assert cached.from_cache is True
        assert_frame_equal(cached.data, expected)
        assert cached.__doc__ == doc
        assert len(fake_browser.requested) == 3


@FAKE_PYODIDE
@pytest.mark.parametrize(
    "missing", ["csv/carData/Duncan.csv", "doc/carData/rst/Duncan.rst"]
)
def test_get_rdataset_browser_not_found(fake_browser, fake_rdatasets, missing):
    # XMLHttpRequest does not raise for an HTTP error, so a 404 must be
    # read from the status
    del fake_rdatasets.files[missing]
    with pytest.raises(ValueError, match="Dataset Duncan was not found") as info:
        get_rdataset("Duncan", "carData")
    error = info.value.__cause__
    assert isinstance(error, HTTPError)
    assert error.code == 404
    assert error.url == f"{RDATASETS}{missing}"
    assert error.read() == b"404: Not Found"
    error.close()


@FAKE_PYODIDE
def test_get_rdataset_browser_http_error_propagates(fake_browser):
    fake_browser.responses["csv/carData/Duncan.csv"] = (429, "Too Many Requests")
    with pytest.raises(HTTPError, match="HTTP Error 429: Too Many Requests") as info:
        get_rdataset("Duncan", "carData")
    assert info.value.code == 429
    info.value.close()


@FAKE_PYODIDE
def test_get_rdataset_browser_network_error(fake_browser):
    # send raises for an unknown host or a blocked cross-origin request
    error = FakeJsException("NetworkError: Failed to execute 'send'")
    fake_browser.responses["datasets.csv"] = error
    with pytest.raises(URLError, match="NetworkError") as info:
        get_rdataset("Duncan", "carData")
    assert not isinstance(info.value, HTTPError)
    assert info.value.__cause__ is error


@FAKE_PYODIDE
@pytest.mark.parametrize("js", ["node", "no-js-module"])
def test_get_rdataset_wasm_without_browser(fake_rdatasets, monkeypatch, js):
    # Pyodide in Node.js has no XMLHttpRequest and other WebAssembly builds
    # have no js module: urlopen is used there
    _fake_pyodide(monkeypatch)
    if js == "no-js-module":
        monkeypatch.setitem(sys.modules, "js", None)
    ds = get_rdataset("Duncan", "carData")
    assert ds.data["prestige"].tolist() == [82, 83, 90]
    assert len(fake_rdatasets.requested) == 3


@USES_NETWORK
def test_webuse():
    # test copied and adjusted from iolib/tests/test_foreign
    from statsmodels.iolib.tests.results.macrodata import macrodata_result

    res2 = np.array([list(row) for row in macrodata_result])
    base_gh = (
        "https://github.com/statsmodels/statsmodels/raw/main/"
        "statsmodels/datasets/macrodata/"
    )
    internet_available = utils._check_internet(base_gh)
    if not internet_available:  # pragma: no cover
        pytest.skip("Unable to retrieve file - skipping test")
    try:
        res1 = webuse("macrodata", baseurl=base_gh)
    except IGNORED_EXCEPTIONS:
        pytest.skip("Failed with HTTPError or URLError, these are random")
    assert_array_equal(res1, res2)


@pytest.mark.parametrize("as_df", [True, False])
def test_webuse_as_df_deprecated(as_df):
    # as_df has no effect: False returned a record array before 0.10
    import warnings

    from statsmodels.datasets import macrodata

    baseurl = Path(macrodata.__file__).resolve().parent.as_uri() + "/"
    with warnings.catch_warnings():
        # Without as_df, nothing warns
        warnings.simplefilter("error")
        expected = webuse("macrodata", baseurl=baseurl)
    with pytest.warns(FutureWarning, match="as_df has no effect"):
        res = webuse("macrodata", baseurl=baseurl, as_df=as_df)
    assert_frame_equal(res, expected)


@pytest.mark.parametrize(
    "kwargs, url",
    [
        ({"data": "auto"}, "https://www.stata-press.com/data/r11/auto.dta"),
        (
            {"data": "Auto", "baseurl": "https://example.com/Data/"},
            "https://example.com/Data/Auto.dta",
        ),
    ],
)
def test_webuse_url(monkeypatch, kwargs, url):
    # The URL joins baseurl and data with ".dta", keeping their case
    urls = []
    frame = pd.DataFrame({"x": ["a"]})

    def fake_read_stata(address):
        urls.append(address)
        return frame

    monkeypatch.setattr(utils, "read_stata", fake_read_stata)
    assert webuse(**kwargs) is frame
    assert urls == [url]


@pytest.mark.parametrize(
    "kwargs, name",
    [
        ({"data": Path("macrodata")}, "data"),
        ({"data": "macrodata", "baseurl": Path("macrodata")}, "baseurl"),
    ],
)
def test_webuse_not_str(kwargs, name):
    with pytest.raises(TypeError, match=f"{name} must be a string"):
        webuse(**kwargs)


@USES_NETWORK
def test_webuse_pandas():
    # test copied and adjusted from iolib/tests/test_foreign
    from statsmodels.compat.pandas import assert_frame_equal

    from statsmodels.datasets import macrodata

    dta = macrodata.load_pandas().data
    base_gh = (
        "https://github.com/statsmodels/statsmodels/raw/main/"
        "statsmodels/datasets/macrodata/"
    )
    internet_available = utils._check_internet(base_gh)
    if not internet_available:  # pragma: no cover
        pytest.skip("Unable to retrieve file - skipping test")
    try:
        res1 = webuse("macrodata", baseurl=base_gh)
    except IGNORED_EXCEPTIONS:
        pytest.skip("Failed with HTTP Error, these are random")
    res1 = res1.astype(float)
    assert_frame_equal(res1, dta.astype(float))


def test_webuse_file_url():
    # A file URL of the bundled Stata file needs no network
    from statsmodels.datasets import macrodata

    folder = Path(macrodata.__file__).resolve().parent
    res = webuse("macrodata", baseurl=folder.as_uri() + "/")
    expected = macrodata.load_pandas().data
    assert isinstance(res, pd.DataFrame)
    assert list(res.columns) == list(expected.columns)
    assert res.index.tolist() == list(range(203))
    # The Stata file stores the series as float32 (relative precision 6e-8)
    assert_allclose(res.to_numpy(float), expected.to_numpy(), rtol=1e-6)


def test_webuse_baseurl_none_deprecated(tmp_path):
    # None was used as "": data is the path of the file without ".dta"
    frame = pd.DataFrame({"a": [0.0, 1.0, 2.0]})
    frame.to_stata(tmp_path / "local.dta", write_index=False)
    data = (tmp_path / "local").as_uri()
    expected = webuse(data, baseurl="")
    with pytest.warns(FutureWarning, match="baseurl=None is deprecated"):
        res = webuse(data, baseurl=None)
    assert_frame_equal(res, expected)
    assert_array_equal(res["a"], frame["a"])


def test_clear_data_home(tmp_path):
    # clear_data_home is documented to delete the entire data home cache;
    # populate it with a file and confirm the whole directory disappears.
    data_home = utils.get_data_home(str(tmp_path / "sm_data"))
    assert Path(data_home).is_dir()
    (Path(data_home) / "cached_file.csv").write_text("a,b\n1,2\n")
    assert (Path(data_home) / "cached_file.csv").exists()

    utils.clear_data_home(data_home)

    assert not Path(data_home).exists()


def test_clear_data_home_uses_default_when_none(tmp_path, monkeypatch):
    # data_home=None (the default) falls back to get_data_home's own
    # default resolution (env var or ~/statsmodels_data)
    monkeypatch.setenv("STATSMODELS_DATA", str(tmp_path / "env_data_home"))

    data_home = utils.get_data_home(None)
    assert Path(data_home).is_dir()

    utils.clear_data_home(None)

    assert not Path(data_home).exists()


def test_get_data_home_default(tmp_path, monkeypatch):
    # Without STATSMODELS_DATA, the folder statsmodels_data in the user's
    # home folder (HOME, or USERPROFILE on Windows)
    monkeypatch.delenv("STATSMODELS_DATA", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    expected = tmp_path / "statsmodels_data"
    data_home = utils.get_data_home()
    assert isinstance(data_home, str)
    assert Path(data_home) == expected
    assert expected.is_dir()
    # An existing folder is used as it is
    (expected / "cached.zip").write_bytes(b"cached")
    assert utils.get_data_home() == data_home
    assert (expected / "cached.zip").read_bytes() == b"cached"


@pytest.mark.parametrize("kind", ["env", "str", "path", "tilde"])
def test_get_data_home_location(tmp_path, monkeypatch, kind):
    monkeypatch.setenv("STATSMODELS_DATA", str(tmp_path / "env_data"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    data_home, expected = {
        "env": (None, tmp_path / "env_data"),
        "str": (str(tmp_path / "a" / "b"), tmp_path / "a" / "b"),
        "path": (tmp_path / "c", tmp_path / "c"),
        "tilde": ("~/sm_data", tmp_path / "home" / "sm_data"),
    }[kind]
    result = utils.get_data_home(data_home)
    assert isinstance(result, str)
    assert Path(result) == expected
    assert expected.is_dir()
    # Only the folder itself is created
    created = sorted(p for p in tmp_path.rglob("*") if p not in expected.parents)
    assert created == [expected]


@pytest.mark.parametrize(
    "url, requested",
    [(None, "https://github.com"), ("https://example.com/", "https://example.com/")],
    ids=["default", "url"],
)
def test_check_internet(monkeypatch, url, requested):
    urls = []

    def fake_urlopen(address):
        urls.append(address)
        return BytesIO(b"")

    monkeypatch.setattr(utils, "urlopen", fake_urlopen)
    assert utils._check_internet(url) is True
    assert urls == [requested]
    # The deprecated public function warns and gives the same answer
    with pytest.warns(FutureWarning, match="check_internet is a helper"):
        assert check_internet(url) is True
    assert urls == [requested, requested]


def test_check_internet_unreachable(monkeypatch):
    def fake_urlopen(address):
        raise URLError("[Errno 11001] getaddrinfo failed")

    monkeypatch.setattr(utils, "urlopen", fake_urlopen)
    assert utils._check_internet() is False
    with pytest.warns(FutureWarning, match="check_internet is a helper") as record:
        assert check_internet() is False
    # The warning points at the caller
    assert record[0].filename == __file__


@pytest.fixture
def http_server(monkeypatch):
    """The URL of a local server that answers with the status in the path"""
    from http.server import BaseHTTPRequestHandler, HTTPServer
    import threading

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            body = b"x" * 100
            self.send_response(int(self.path.split("/")[1]))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    monkeypatch.setenv("no_proxy", "127.0.0.1")
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        yield f"http://127.0.0.1:{server.server_address[1]}"
        server.shutdown()
        thread.join()


@pytest.mark.skipif(PYTHON_IMPL_WASM, reason="Pyodide cannot serve a socket")
@pytest.mark.thread_unsafe(reason="Records the warnings of the garbage collector")
@pytest.mark.parametrize(
    "func, status",
    [
        ("urlopen_cached", 200),
        ("urlopen_cached", 404),
        ("urlopen_cached", 503),
        ("check_internet", 200),
        ("check_internet", 503),
        ("webuse", 503),
    ],
)
def test_downloads_are_closed(http_server, func, status):
    # A response that is not closed gives a ResourceWarning when it is
    # collected, which can fail an unrelated test. An HTTPError is a response.
    import gc
    import warnings

    url = f"{http_server}/{status}/"
    gc.collect()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always", ResourceWarning)
        if func == "check_internet":
            assert utils._check_internet(url) is (status == 200)
        elif func == "urlopen_cached" and status == 200:
            assert utils._urlopen_cached(url, None) == (b"x" * 100, False)
        else:
            download = {
                "urlopen_cached": lambda: utils._urlopen_cached(url, None),
                "webuse": lambda: webuse("macrodata", baseurl=url),
            }[func]
            with pytest.raises(HTTPError, match=str(status)) as info:
                download()
            assert info.value.code == status
            assert info.value.fp.closed
            del info
        gc.collect()
    leaked = [str(w.message) for w in record if w.category is ResourceWarning]
    assert leaked == []


def test_dataset_attributes_are_keys():
    ds = utils.Dataset(title="A title", endog_name="y")
    assert ds["title"] == ds.title == "A title"
    assert ds["endog_name"] == ds.endog_name == "y"
    ds.package = "pkg"
    assert ds["package"] == "pkg"
    ds["from_cache"] = True
    assert ds.from_cache is True
    assert sorted(ds) == ["endog_name", "from_cache", "package", "title"]
    # No data, so no raw_data
    assert "raw_data" not in ds


@pytest.mark.parametrize(
    "data, numeric",
    [
        (pd.DataFrame({"a": [1, 2, 3], "b": [0.5, -1.25, 4.0]}), True),
        (pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}), False),
    ],
    ids=["numeric", "text"],
)
def test_dataset_raw_data(data, numeric):
    # raw_data is a float copy of data when every column can be cast to float
    ds = utils.Dataset(data=data, names=list(data.columns))
    assert ds.data is data
    if numeric:
        assert ds["raw_data"] is ds.raw_data
        assert list(ds.raw_data.columns) == ["a", "b"]
        assert all(dtype == np.float64 for dtype in ds.raw_data.dtypes)
        expected = [[1.0, 0.5], [2.0, -1.25], [3.0, 4.0]]
        assert_allclose(ds.raw_data.to_numpy(), expected, rtol=1e-15)
        # data keeps its integer column
        assert data["a"].dtype.kind == "i"
    else:
        assert "raw_data" not in ds
        assert not hasattr(ds, "raw_data")


def test_strip_column_names():
    df = pd.DataFrame([[1, 2, 3, 4]], columns=["'both'", "'left", "right'", "none"])
    out = utils.strip_column_names(df)
    # The column names are changed in place
    assert out is df
    assert list(df.columns) == ["both", "left", "right", "none"]
    assert df.iloc[0].tolist() == [1, 2, 3, 4]


@pytest.mark.parametrize(
    "sep",
    # A regular expression, such as the whitespace separator of the anes96
    # and spector loaders, needs the python engine
    [",", ";", r"\s"],
    ids=["comma", "semicolon", "whitespace-regex"],
)
@pytest.mark.parametrize("as_path", [False, True], ids=["str", "Path"])
def test_load_csv(tmp_path, sep, as_path):
    text = "a,b,c\n1,0.5,x\n3,-1.25,y\n".replace(",", " " if sep == r"\s" else sep)
    (tmp_path / "fixture.csv").write_bytes(text.encode("utf-8"))
    # The CSV file is found next to base_file, which need not exist
    base_file = tmp_path / "data.py"
    data = utils.load_csv(base_file if as_path else str(base_file), "fixture.csv", sep)
    assert list(data.columns) == ["a", "b", "c"]
    assert data["a"].tolist() == [1, 3]
    assert_allclose(data["b"], [0.5, -1.25], rtol=1e-15)
    assert data["c"].tolist() == ["x", "y"]


@pytest.mark.parametrize("convert_float", [False, True])
def test_load_csv_convert_float(tmp_path, convert_float):
    (tmp_path / "fixture.csv").write_bytes(b"a,b\n1,2\n3,4\n")
    data = utils.load_csv(
        str(tmp_path / "data.py"), "fixture.csv", convert_float=convert_float
    )
    assert list(data.columns) == ["a", "b"]
    kind = "f" if convert_float else "i"
    assert [dtype.kind for dtype in data.dtypes] == [kind, kind]
    assert_allclose(data.to_numpy(float), [[1.0, 2.0], [3.0, 4.0]], rtol=1e-15)


def _process_pandas_data():
    rng = np.random.default_rng(20261126)
    return pd.DataFrame(rng.standard_normal((10, 4)), columns=["a", "b", "c", "d"])


@pytest.mark.parametrize(
    "endog_idx",
    [1, np.int64(1), np.int32(1), np.array(1)],
    ids=["int", "int64", "int32", "0d-array"],
)
@pytest.mark.parametrize(
    "exog_idx, exog_names",
    [(None, ["a", "c", "d"]), ([3, 0], ["d", "a"])],
    ids=["exog-None", "exog-list"],
)
def test_process_pandas_int_like_endog_idx(endog_idx, exog_idx, exog_names):
    # A NumPy integer is a column position, as a Python int is
    data = _process_pandas_data()
    dataset = utils.process_pandas(data, endog_idx=endog_idx, exog_idx=exog_idx)
    assert dataset.endog_name == "b"
    pd.testing.assert_series_equal(dataset.endog, data["b"])
    assert dataset.exog_name == exog_names
    pd.testing.assert_frame_equal(dataset.exog, data[exog_names])


@pytest.mark.parametrize("endog_idx", [True, np.True_], ids=["True", "np.True_"])
def test_process_pandas_bool_endog_idx(endog_idx):
    # A bool is not a column position: True selected the column at position 1
    data = _process_pandas_data()
    with pytest.raises(KeyError):
        utils.process_pandas(data, endog_idx=endog_idx)


@pytest.mark.parametrize("index_idx", [None, 3])
@pytest.mark.parametrize("endog_idx", [0, ["a"]], ids=["int", "list"])
def test_process_pandas_int_exog_idx(endog_idx, index_idx):
    # An int exog_idx raised AttributeError: 'Series' object has no
    # attribute 'columns'. It selects one column, kept as a DataFrame.
    data = pd.DataFrame(np.arange(12.0).reshape(3, 4), columns=list("abcd"))
    ds = utils.process_pandas(
        data, endog_idx=endog_idx, exog_idx=1, index_idx=index_idx
    )
    expected = data[["b"]].copy()
    if index_idx is not None:
        expected.index = pd.Index(data["d"])
    assert_frame_equal(ds.exog, expected)
    assert ds.exog_name == ["b"]


@pytest.mark.parametrize("index_idx", [None, 2], ids=["index-None", "index-2"])
@pytest.mark.parametrize(
    "exog_idx, exog_names",
    [
        (None, ["a", "c", "d"]),
        ([3, 0], ["d", "a"]),
        (2, ["c"]),
        (np.array(2), ["c"]),
    ],
    ids=["exog-None", "exog-list", "exog-int", "exog-0d-array"],
)
def test_process_pandas_str_endog_idx(exog_idx, exog_names, index_idx):
    # A str selects one column as a Series, as its position does. It raised
    # AttributeError: 'Series' object has no attribute 'columns'. Both select
    # exog in the same way; a 0-d array exog_idx with an int endog_idx raised
    # an AttributeError on pandas < 3
    data = _process_pandas_data()
    dataset = utils.process_pandas(
        data, endog_idx="b", exog_idx=exog_idx, index_idx=index_idx
    )
    by_position = utils.process_pandas(
        data, endog_idx=1, exog_idx=exog_idx, index_idx=index_idx
    )
    assert dataset.endog_name == by_position.endog_name == "b"
    assert dataset.exog_name == by_position.exog_name == exog_names
    pd.testing.assert_series_equal(dataset.endog, by_position.endog)
    pd.testing.assert_frame_equal(dataset.exog, by_position.exog)
    if index_idx is None:
        pd.testing.assert_series_equal(dataset.endog, data["b"])
        pd.testing.assert_frame_equal(dataset.exog, data[exog_names])


@pytest.mark.parametrize(
    "endog_idx",
    [
        [1, 2],
        np.array([1, 2]),
        [np.int64(1), np.array(2)],
        range(1, 3),
        pd.Index([1, 2]),
    ],
    ids=["list", "array", "numpy-ints", "range", "index"],
)
@pytest.mark.parametrize("exog_idx", [None, [3, 0]], ids=["exog-None", "exog-list"])
def test_process_pandas_int_sequence_endog_idx(endog_idx, exog_idx):
    # Integers in a sequence are column positions, as an int and exog_idx
    # are. They were passed to .loc as labels, which raised a KeyError for
    # str column names. The labels of the same columns are the reference.
    data = _process_pandas_data()
    dataset = utils.process_pandas(data, endog_idx=endog_idx, exog_idx=exog_idx)
    by_label = utils.process_pandas(data, endog_idx=["b", "c"], exog_idx=exog_idx)
    assert dataset.endog_name == by_label.endog_name == ["b", "c"]
    pd.testing.assert_frame_equal(dataset.endog, data[["b", "c"]])
    exog_names = ["a", "d"] if exog_idx is None else ["d", "a"]
    assert dataset.exog_name == by_label.exog_name == exog_names
    pd.testing.assert_frame_equal(dataset.exog, data[exog_names])


@pytest.mark.parametrize("position", [0, 3, -1])
def test_process_pandas_one_position_list_matches_int(position):
    # [k] selects the same column as k, as a DataFrame
    data = _process_pandas_data()
    scalar = utils.process_pandas(data, endog_idx=position)
    listed = utils.process_pandas(data, endog_idx=[position])
    assert listed.endog_name == [scalar.endog_name]
    pd.testing.assert_frame_equal(listed.endog, scalar.endog.to_frame())
    pd.testing.assert_frame_equal(listed.exog, scalar.exog)


def test_process_pandas_int_sequence_endog_idx_int_columns():
    # With integer column names that differ from their positions, 0 was the
    # column at position 0 but [0] was the column named 0
    data = pd.DataFrame(np.arange(12.0).reshape(4, 3), columns=[2, 0, 1])
    scalar = utils.process_pandas(data, endog_idx=0)
    listed = utils.process_pandas(data, endog_idx=[0])
    assert scalar.endog_name == 2
    assert listed.endog_name == [2]
    pd.testing.assert_series_equal(listed.endog[2], scalar.endog)
    assert listed.exog_name == scalar.exog_name == [0, 1]


@pytest.mark.parametrize(
    "make_idx",
    [
        lambda: ["b", "c"],
        lambda: np.array(["b", "c"]),
        lambda: pd.Index(["b", "c"]),
        lambda: iter(["b", "c"]),
        lambda: [False, True, True, False],
    ],
    ids=["list", "array", "index", "iterator", "bool-mask"],
)
def test_process_pandas_label_sequence_endog_idx(make_idx):
    # A sequence that does not hold only integers, such as the labels that
    # star98 passes, selects by label, as before
    data = _process_pandas_data()
    dataset = utils.process_pandas(data, endog_idx=make_idx())
    assert dataset.endog_name == ["b", "c"]
    pd.testing.assert_frame_equal(dataset.endog, data[["b", "c"]])
    assert dataset.exog_name == ["a", "d"]


def test_process_pandas_int_sequence_endog_idx_out_of_range():
    # A position past the last column raises an IndexError, as an int does.
    # It raised a KeyError for a missing label.
    data = _process_pandas_data()
    with pytest.raises(IndexError):
        utils.process_pandas(data, endog_idx=4)
    with pytest.raises(IndexError):
        utils.process_pandas(data, endog_idx=[0, 4])
