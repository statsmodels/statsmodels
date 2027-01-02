from statsmodels.compat.pandas import PD_LT_3_1_0
from statsmodels.compat.python import PYTHON_IMPL_WASM, lrange

from io import BytesIO, StringIO
from os import environ
from pathlib import Path
import shutil
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import urlopen
import warnings

import numpy as np
from pandas import Index, read_csv, read_stata

from statsmodels.tools._validation import is_int_like, string_like
from statsmodels.tools.sm_exceptions import _stacklevel_outside_statsmodels


def webuse(data, baseurl="https://www.stata-press.com/data/r11/", as_df=None):
    """
    Download and return an example dataset from Stata.

    Parameters
    ----------
    data : str
        Name of dataset to fetch.
    baseurl : str, optional
        The base URL to the stata datasets.

        .. deprecated:: 0.16.0

           ``baseurl=None`` gives a ``FutureWarning`` and is used as ``""``.
           It will raise a ``TypeError`` in statsmodels 0.18.
    as_df : bool, optional
        Has no effect, a DataFrame is always returned.

        .. deprecated:: 0.16.0

           ``as_df`` is ignored, and passing it warns. It will be removed
           after statsmodels 0.18 is released.

    Returns
    -------
    dta : DataFrame
        A DataFrame containing the Stata dataset.

    Examples
    --------
    >>> from statsmodels.datasets import webuse
    >>> dta = webuse('auto')  # doctest: +SKIP

    Notes
    -----
    Make sure baseurl has trailing forward slash. Does not do any
    error checking in response URLs.
    """
    data = string_like(data, "data", lower=False)
    if baseurl is None:
        warnings.warn(
            "baseurl=None is deprecated and will raise a TypeError in "
            'statsmodels 0.18. It is used as "", so data is the full path or '
            'URL of the file without ".dta". Pass baseurl="" for this, or '
            "leave baseurl out to use the Stata Press site.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
        baseurl = ""
    baseurl = string_like(baseurl, "baseurl", lower=False)
    if as_df is not None:
        warnings.warn(
            "as_df has no effect, webuse always returns a DataFrame. It is "
            "deprecated and will be removed after statsmodels 0.18 is "
            "released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    url = urljoin(baseurl, data+".dta")
    try:
        return read_stata(url)
    except HTTPError as err:
        # An HTTPError is also an open response
        err.close()
        raise


class Dataset(dict):
    """
    Container for a statsmodels dataset.

    A dict subclass whose keys are also exposed as attributes. Instances
    are constructed by dataset loading functions such as `process_pandas`
    and `get_rdataset`, which determine which keys/attributes are set.
    Attributes that are not set are not defined: a univariate dataset, for
    example, has no ``exog`` attribute. Datasets returned by
    ``load_pandas`` functions typically define ``data``, ``endog``,
    ``exog``, ``names``, ``endog_name`` and ``exog_name``; datasets
    returned by `get_rdataset` define ``data``, ``title``, ``package`` and
    ``from_cache``. When ``data`` can be cast to float, a ``raw_data``
    attribute holding that numeric version is set automatically.

    Parameters
    ----------
    **kw
        Keyword arguments used to populate the dataset's keys and
        attributes.
    """

    def __init__(self, **kw):
        # define some default attributes, so pylint can find them
        self.endog = None
        self.exog = None
        self.data = None
        self.names = None

        dict.__init__(self, kw)
        self.__dict__ = self
        # Some datasets have string variables. If you want a raw_data
        # attribute you must create this in the dataset's load function.
        try:  # some datasets have string variables
            self.raw_data = self.data.astype(float)
        except Exception:
            # Some datasets will not have raw data
            pass

    def __repr__(self):
        return str(self.__class__)


def process_pandas(data, endog_idx=0, exog_idx=None, index_idx=None):
    """
    Split a DataFrame into a Dataset with endog and exog components.

    Parameters
    ----------
    data : DataFrame
        The full dataset, with variables as columns.
    endog_idx : int, str, or array_like, optional
        The column index (or indices) of the endogenous variable(s), as
        positions. A str is the label of a single column, and an array_like
        that does not hold only integers holds column labels.

        .. versionchanged:: 0.16.0

           A NumPy integer is a column position, as an int is. A bool is
           not: True was the column at position 1. A str selects the column
           with that label as a Series, as an int does. It raised an
           AttributeError. An array_like of integers holds column positions,
           as an int and ``exog_idx`` do. It was used as column labels, so
           ``[0, 1]`` raised a KeyError for a DataFrame with str column
           names, and for integer column names that differ from their
           positions, ``[0]`` selected a different column from ``0``.
    exog_idx : int, list of int, or ndarray, optional
        The column index (or indices) of the exogenous variable(s), as
        positions. If None, all columns other than `endog_idx` are used.

        .. versionchanged:: 0.16.0

           An int selects a single column, and ``exog`` is a DataFrame with
           that column. It raised an AttributeError.
    index_idx : int, optional
        The column index to use as the index of `data`, `endog` and
        `exog`. If None, the existing index is preserved.

    Returns
    -------
    Dataset
        A `Dataset` instance with ``data``, ``names``, ``endog``,
        ``exog``, ``endog_name`` and ``exog_name`` attributes.
    """
    names = data.columns

    if is_int_like(endog_idx, strict=True):
        endog_name = names[int(endog_idx)]
        endog = data[endog_name].copy()
    else:
        key = endog_idx
        # A tuple is a single label for MultiIndex columns
        if np.iterable(endog_idx) and not isinstance(endog_idx, (str, bytes, tuple)):
            values = list(endog_idx)
            if values and all(is_int_like(v, strict=True) for v in values):
                # Integers are column positions, as an int and exog_idx are.
                # They were passed to .loc as labels.
                key = names[[int(v) for v in values]]
            elif iter(endog_idx) is endog_idx:
                # list() consumed an iterator
                key = values
        endog = data.loc[:, key].copy()
        # A single label, such as a str, selects a Series
        endog_name = endog.name if endog.ndim == 1 else list(endog.columns)
    if exog_idx is None:
        exog = data.drop(endog_name if endog.ndim == 2 else [endog_name], axis=1)
    elif is_int_like(exog_idx, strict=True):
        # pandas < 3 cannot index with a 0-d array
        exog = data[names[int(exog_idx)]].copy()
    else:
        exog = data[names[exog_idx]].copy()
    if exog.ndim == 1:
        # An int exog_idx selects a Series; exog is always a DataFrame
        exog = exog.to_frame()

    if index_idx is not None:  # NOTE: will have to be improved for dates
        index = Index(data.iloc[:, index_idx])
        endog.index = index
        exog.index = index.copy()
        data = data.set_index(names[index_idx])

    exog_name = list(exog.columns)
    dataset = Dataset(data=data, names=list(names), endog=endog,
                      exog=exog, endog_name=endog_name, exog_name=exog_name)
    return dataset


def _maybe_reset_index(data):
    """
    All the Rdatasets have the integer row.labels from R if there is no
    real index. Strip this for a zero-based index

    Parameters
    ----------
    data : DataFrame
        The data to check and possibly reindex.

    Returns
    -------
    DataFrame
        The data with a zero-based index if the original index was the
        integer row labels from R.
    """
    if data.index.equals(Index(lrange(1, len(data) + 1))):
        data = data.reset_index(drop=True)
    return data


def _get_cache(cache):
    if cache is False:
        # do not do any caching or load from cache
        cache = None
    elif cache is True:  # use default dir for cache
        cache = get_data_home(None)
    else:
        cache = get_data_home(cache)
    return cache


def _cache_it(data, cache_path):
    import zlib
    with Path(cache_path).open("wb") as zf:
        zf.write(zlib.compress(data))


def _open_cache(cache_path):
    import zlib

    # return as bytes object encoded in utf-8 for cross-compat of cached
    with Path(cache_path).open("rb") as zf:
        return zlib.decompress(zf.read())


def _browser_xmlhttprequest():
    """
    Return the XMLHttpRequest of the browser that runs Pyodide, if any.

    In a browser, for example in JupyterLite, urlopen cannot open a
    connection, but XMLHttpRequest can. Pyodide in Node.js has no
    XMLHttpRequest and other WebAssembly builds have no js module, so None is
    returned there and outside WebAssembly.
    """
    if not PYTHON_IMPL_WASM:
        return None
    try:
        import js
    except ImportError:
        return None
    return getattr(js, "XMLHttpRequest", None)


def _xmlhttprequest_read(xmlhttprequest, url):
    """
    Download a text file with a synchronous XMLHttpRequest.

    Every file that get_rdataset downloads is text, which XMLHttpRequest
    decodes. The text is returned encoded as UTF-8, and errors are raised as
    urlopen raises them.
    """
    from pyodide.ffi import JsException

    request = xmlhttprequest.new()
    request.open("GET", url, False)
    try:
        request.send()
    except JsException as err:
        # A network error, such as an unknown host or a blocked cross-origin
        # request
        raise URLError(str(err)) from err
    data = request.responseText.encode("utf-8")
    if not 200 <= request.status < 300:
        raise HTTPError(url, request.status, request.statusText, None, BytesIO(data))
    return data


def _urlopen_cached(url, cache):
    """
    Tries to load data from cache location otherwise downloads it. If it
    downloads the data and cache is not None then it will put the downloaded
    data in the cache path.

    Parameters
    ----------
    url : str
        The url to download the data from.
    cache : str or None
        The path of the cache directory. If None, no caching is used.

    Returns
    -------
    data : bytes
        The raw downloaded (or cached) data.
    from_cache : bool
        Whether the data was retrieved from the cache.
    """
    from_cache = False
    if cache is not None:
        file_name = url.split("://")[-1].replace("/", ",")
        # Every URL ends in an extension (.csv or .rst); -v2 goes before it
        file_name = file_name.split(".")
        file_name[-2] += "-v2"
        file_name = ".".join(file_name) + ".zip"
        cache_path = Path(cache) / file_name
        try:
            data = _open_cache(cache_path)
            from_cache = True
        except Exception:
            # Hit this if not in cache
            pass

    # not using the cache or did not find it in cache
    if not from_cache:
        xmlhttprequest = _browser_xmlhttprequest()
        if xmlhttprequest is not None:
            data = _xmlhttprequest_read(xmlhttprequest, url)
        else:
            try:
                with urlopen(url, timeout=3) as response:
                    data = response.read()
            except HTTPError as err:
                # An HTTPError is also an open response
                err.close()
                raise

        if cache is not None:  # then put it in the cache
            _cache_it(data, cache_path)
    return data, from_cache


def _get_data(base_url, dataname, cache, extension="csv"):
    url = base_url + (dataname + ".%s") % extension
    try:
        data, from_cache = _urlopen_cached(url, cache)
    except HTTPError as err:
        if "404" in str(err):
            raise ValueError(f"Dataset {dataname} was not found.") from err
        else:
            raise err

    data = data.decode("utf-8", "strict")
    return StringIO(data), from_cache


def _get_dataset_meta(dataname, package, cache):
    # get the index, you'll probably want this cached because you have
    # to download info about all the data to get info about any of the data...
    index_url = ("https://raw.githubusercontent.com/vincentarelbundock/"
                 "Rdatasets/master/datasets.csv")
    data, _ = _urlopen_cached(index_url, cache)
    data = data.decode("utf-8", "strict")
    index = read_csv(StringIO(data))
    idx = np.logical_and(index.Item == dataname, index.Package == package)
    if not idx.any():
        raise ValueError(
            f"Item {dataname} from Package {package} was not found. Check "
            f"the CSV file at {index_url} to verify the Item and Package."
        )
    dataset_meta = index.loc[idx]
    return dataset_meta["Title"].iloc[0]


def get_rdataset(dataname, package="datasets", cache=False):
    """download and return R dataset

    Parameters
    ----------
    dataname : str
        The name of the dataset you want to download
    package : str, optional
        The package in which the dataset is found. The default is the core
        'datasets' package.
    cache : bool, str, or Path, optional
        If True, will download this data into the STATSMODELS_DATA folder.
        The default location is a folder called statsmodels_data in the
        user home folder. Otherwise, you can specify a path to a folder to
        use for caching the data. The '~' symbol is expanded to the user
        home folder, and the folder is created if it does not exist. If
        False, the data will not be cached.

    Returns
    -------
    dataset : Dataset
        A `statsmodels.datasets.utils.Dataset` instance. This object has
        attributes:

        * data - A pandas DataFrame containing the data
        * raw_data - ``data`` cast to float, only if every column can be cast
        * title - The dataset title
        * package - The package from which the data came
        * from_cache - Whether or not cached data was retrieved
        * __doc__ - The verbatim R documentation.

    Raises
    ------
    ValueError
        If the data or the documentation of the dataset is not found (an
        HTTP 404 error), or if the index of the available datasets does not
        list `dataname` in `package`.
    urllib.error.HTTPError
        If downloading a file fails with any other HTTP error.

    Notes
    -----
    If the row labels of the data are the integers 1, 2, ..., n, they are
    replaced by a zero-based index. Other row labels, such as names, are
    kept as the index. The caching facilities are dumb. That
    is, no download dates, e-tags, or otherwise identifying information
    is checked to see if the data should be downloaded again or not. If the
    dataset is in the cache, it's used.

    In Pyodide in a browser, for example in JupyterLite, the files are
    downloaded with the browser's XMLHttpRequest, since ``urlopen`` cannot
    open a connection there.

    .. versionchanged:: 0.16.0

       get_rdataset works in Pyodide in a browser.
    """
    # NOTE: use raw github bc html site might not be most up to date
    data_base_url = ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
                     "master/csv/"+package+"/")
    docs_base_url = ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
                     "master/doc/"+package+"/rst/")
    cache = _get_cache(cache)
    data, from_cache = _get_data(data_base_url, dataname, cache)
    data = read_csv(data, index_col=0)
    data = _maybe_reset_index(data)

    title = _get_dataset_meta(dataname, package, cache)
    doc, _ = _get_data(docs_base_url, dataname, cache, "rst")

    return Dataset(data=data, __doc__=doc.read(), package=package, title=title,
                   from_cache=from_cache)

# The below function were taken from sklearn


def get_data_home(data_home=None):
    """
    Return the path of the statsmodels data dir.

    This folder is used by some large dataset loaders to avoid
    downloading the data several times.

    By default the data dir is set to a folder named 'statsmodels_data'
    in the user home folder.

    Alternatively, it can be set by the 'STATSMODELS_DATA' environment
    variable or programmatically by giving an explicit folder path. The
    '~' symbol is expanded to the user home folder.

    If the folder does not already exist, it is automatically created.

    Parameters
    ----------
    data_home : str or Path, optional
        The path to the statsmodels data dir. If not given, the value of
        the 'STATSMODELS_DATA' environment variable, or a default location
        in the user home folder, is used.

    Returns
    -------
    str
        The path of the statsmodels data dir.
    """
    if data_home is None:
        data_home = environ.get(
            "STATSMODELS_DATA", str(Path("~") / "statsmodels_data")
        )
    data_home = str(Path(data_home).expanduser())
    if not Path(data_home).exists():
        Path(data_home).mkdir(parents=True)
    return data_home


def clear_data_home(data_home=None):
    """
    Delete all the content of the data home cache

    Parameters
    ----------
    data_home : str or Path, optional
        The path to the statsmodels data dir. If not given, the value of
        the 'STATSMODELS_DATA' environment variable, or a default location
        in the user home folder, is used.
    """
    data_home = get_data_home(data_home)
    shutil.rmtree(data_home)


def check_internet(url=None):
    """
    Check if internet is available

    .. deprecated:: 0.16.0

       ``check_internet`` is a helper of the statsmodels test suite. It will
       be removed after statsmodels 0.18 is released. Open the url with
       `urllib.request.urlopen` instead.

    Parameters
    ----------
    url : str, optional
        The url to test. If not given, defaults to https://github.com.

    Returns
    -------
    bool
        True if the url could be reached, False otherwise.
    """
    warnings.warn(
        "check_internet is a helper of the statsmodels test suite. It is "
        "deprecated and will be removed after statsmodels 0.18 is released. "
        "Open the url with urllib.request.urlopen instead.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    return _check_internet(url)


def _check_internet(url=None):
    """
    Check if internet is available

    Parameters
    ----------
    url : str, optional
        The url to test. If not given, defaults to https://github.com.

    Returns
    -------
    bool
        True if the url could be reached, False otherwise.
    """
    url = "https://github.com" if url is None else url
    try:
        with urlopen(url):
            return True
    except HTTPError as err:
        # An HTTPError is also an open response
        err.close()
        return False
    except URLError:
        return False


def strip_column_names(df):
    """
    Remove leading and trailing single quotes

    Parameters
    ----------
    df : DataFrame
        DataFrame to process

    Returns
    -------
    df : DataFrame
        DataFrame with stripped column names

    Notes
    -----
    In-place modification
    """
    columns = []
    for c in df:
        if c.startswith("'") and c.endswith("'"):
            c = c[1:-1]
        elif c.startswith("'"):
            c = c[1:]
        elif c.endswith("'"):
            c = c[:-1]
        columns.append(c)
    df.columns = columns
    return df


def load_csv(base_file, csv_name, sep=",", convert_float=False):
    """
    Standard simple csv loader

    Parameters
    ----------
    base_file : str or Path
        The path of the file requesting the data, typically ``__file__``.
        The CSV file is assumed to live in the same directory.
    csv_name : str
        The name of the CSV file to load.
    sep : str, optional
        The delimiter used to separate fields in the CSV file. A delimiter
        other than "," is read with the python engine of `pandas.read_csv`,
        so it can be a regular expression such as ``r"\\s"``.
    convert_float : bool, optional
        If True, convert all columns to float.

    Returns
    -------
    DataFrame
        The data read from the CSV file.
    """
    filepath = Path(base_file).resolve().parent
    filename = filepath / csv_name
    engine = "python" if sep != "," else "c"
    kwargs = {"float_precision": "high"} if (engine == "c" and PD_LT_3_1_0) else {}
    data = read_csv(filename, sep=sep, engine=engine, **kwargs)
    if convert_float:
        data = data.astype(float)
    return data
