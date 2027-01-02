"""
Run x12/x13-arima specs in a subprocess and curry results back into Python

Notes
-----
Many of the functions are called x12. However, they are also intended to work
for x13. If this is not the case, it's a bug.
"""
import datetime as dt
import io
import os
from pathlib import Path
import re
import subprocess
import tempfile
from warnings import warn

import numpy as np
import pandas as pd

from statsmodels.tools.sm_exceptions import (
    IOWarning,
    X13Error,
    X13NotFoundError,
    X13Warning,
    _stacklevel_outside_statsmodels,
)
from statsmodels.tools.tools import Bunch

__all__ = ["x13_arima_analysis", "x13_arima_select_order"]

BINARY_NAMES = ("x13as", "x12a", "x13as_ascii", "x13as_html")
BINARY_NAMES += tuple(f"{name}.exe" for name in BINARY_NAMES)  # windows


class _freq_to_period:
    def __getitem__(self, key):
        # Business month and quarter frequencies, such as BME and BQE-DEC, are
        # monthly and quarterly
        key = key.removeprefix("B")
        if key.startswith("M"):
            return 12
        elif key.startswith("Q"):
            return 4
        elif key.startswith("W"):
            return 52


_freq_to_period = _freq_to_period()

_period_to_freq = {12: "M", 4: "Q"}
_log_to_x12 = {True: "log", False: "none", None: "auto"}


def _bool_to_yes_no(x):
    return "yes" if x else "no"


def _find_x12(x12path=None, prefer_x13=True):
    """
    Locate the x12 or x13 binary

    If x12path is not given, the directory in the environmental variable
    X13PATH, or in X12PATH if X13PATH is not set, is searched (X12PATH first
    if prefer_x13 is False). If neither is set, the binary must be on the
    PATH. If prefer_x13 is False and no binary is found, the search of
    prefer_x13=True follows. A binary is found if it can be run without
    arguments and exits with status 0, as X-13 does.

    Parameters
    ----------
    x12path : str or Path, optional
        The path to the x12 or x13 binary, or to the directory containing
        it. A binary named by x12path is tried before the other binaries in
        its directory. If None, the X12PATH or X13PATH environmental
        variable is used.
    prefer_x13 : bool, optional
        Only used if x12path is None. If True, search X13PATH before X12PATH
        and x13as before x12a. If False, search X12PATH before X13PATH and
        x12a before the x13as binaries.

    Returns
    -------
    Path or bool
        The full path to the located binary, or False if none was found.
    """
    _binary_names = BINARY_NAMES
    if x12path is not None:
        x12path = os.fspath(x12path)
    # Windows file names are not case sensitive, and shutil.which gives the
    # extension in the case used by PATHEXT (.EXE)
    if x12path is not None and x12path.lower().endswith(_binary_names):
        # remove binary from path if path is not a directory
        if not Path(x12path).is_dir():
            # the named binary first, then the others in its directory
            _binary_names = (Path(x12path).name, *_binary_names)
            x12path = Path(x12path).parent

    search_x12 = x12path is None and not prefer_x13
    if search_x12:  # search for x12 first
        # x12a, then the x13as binaries in the usual order
        _binary_names = sorted(_binary_names, key=lambda name: not name.startswith("x12a"))
        x12path = os.getenv("X12PATH", "")
        if not x12path:
            x12path = os.getenv("X13PATH", "")
    elif x12path is None:
        x12path = os.getenv("X13PATH", "")
        if not x12path:
            x12path = os.getenv("X12PATH", "")

    for binary in _binary_names:
        x12 = Path(x12path).joinpath(binary)
        try:
            # The output is not read, so it must not go to a pipe: a binary
            # that prints more than the pipe holds would wait forever
            subprocess.check_call(
                x12, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            return x12
        except (OSError, subprocess.CalledProcessError):
            # not there, cannot be run, or exits with an error status: try
            # the next name
            pass

    if search_x12:
        # The search of prefer_x13=True, which was used before prefer_x13 was
        # honoured, so that a binary found then is still found
        return _find_x12(prefer_x13=True)
    return False


def _check_x12(x12path=None, prefer_x13=True):
    x12path = _find_x12(x12path, prefer_x13)
    if not x12path:
        raise X13NotFoundError(
            "x12a and x13as not found on path. Give the "
            "path, put them on PATH, or set the "
            "X12PATH or X13PATH environmental variable."
        )
    return x12path


def _clean_order(order):
    """
    Takes something like (1 1 0)(0 1 1) and returns an arma order, sarma
    order tuple. Also accepts (1 1 0) and returns arma order and (0, 0, 0)

    Parameters
    ----------
    order : str
        The regular and, optionally, seasonal ARMA order as returned by
        X12/X13, e.g., ``"(1 1 0)(0 1 1)"`` or ``"(1 1 0)"``.

    Returns
    -------
    order : tuple of int
        The regular ARMA order.
    sorder : tuple of int
        The seasonal ARMA order. (0, 0, 0) if not given in `order`.
    """
    order = re.findall(r"\([0-9 ]*?\)", order)

    def clean(x):
        return tuple(map(int, re.sub("[()]", "", x).split(" ")))

    if len(order) > 1:
        order, sorder = map(clean, order)
    else:
        order = clean(order[0])
        sorder = (0, 0, 0)

    return order, sorder


def run_spec(x12path, specpath, outname=None, meta=None, datameta=None):
    """
    Run X-12/X-13 on a spec file

    Parameters
    ----------
    x12path : str or Path
        The path to the X-12/X-13 binary.
    specpath : str
        The path to the spec file, without its .spc extension.
    outname : str, optional
        The path of the output files, without an extension. If None, the
        output files are written next to the spec file.
    meta : bool, optional
        Whether ``specpath`` is a metafile, passed to X-12/X-13 as
        ``"-m " + specpath``.

        .. deprecated:: 0.16.0
           ``meta`` is deprecated and will be removed after statsmodels
           0.18 is released. X-13ARIMA-SEATS does not accept the option and
           the file name as a single argument.
    datameta : bool, optional
        Whether ``specpath`` is a data metafile, passed to X-12/X-13 as
        ``"-d " + specpath``.

        .. deprecated:: 0.16.0
           ``datameta`` is deprecated and will be removed after statsmodels
           0.18 is released. X-13ARIMA-SEATS does not accept the option and
           the file name as a single argument.

    Returns
    -------
    subprocess.Popen
        The process, with stdout and stderr in the pipe ``stdout``.
    """
    if meta is not None or datameta is not None:
        warn(
            "The meta and datameta arguments of run_spec are deprecated and "
            "will be removed after statsmodels 0.18 is released.",
            FutureWarning,
            stacklevel=_stacklevel_outside_statsmodels(),
        )
    if meta and datameta:
        raise ValueError("Cannot specify both meta and datameta.")
    if meta:
        args = [x12path, "-m " + specpath]
    elif datameta:
        args = [x12path, "-d " + specpath]
    else:
        args = [x12path, specpath]

    if outname:
        args += [outname]

    return subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def _make_automdl_options(maxorder, maxdiff, diff):
    options = "\n"
    options += f"maxorder = ({maxorder[0]} {maxorder[1]})\n"
    if maxdiff is not None:  # maxdiff always takes precedence
        options += f"maxdiff = ({maxdiff[0]} {maxdiff[1]})\n"
    elif diff is not None:
        options += f"diff = ({diff[0]} {diff[1]})\n"
    else:
        raise ValueError("diff must be given if maxdiff is None")
    return options


def _make_var_names(exog):
    # A DataFrame with a column called "name" also has a name attribute
    if hasattr(exog, "columns"):
        var_names = exog.columns
    elif hasattr(exog, "name"):
        var_names = [exog.name]
    else:
        raise ValueError("exog is not a Series or DataFrame or is unnamed.")
    try:
        var_names = " ".join(var_names)
    except TypeError:  # cannot have names that are numbers, pandas default
        from statsmodels.base.data import _make_exog_names

        if exog.ndim == 1:
            var_names = "x1"
        else:
            var_names = " ".join(_make_exog_names(np.asarray(exog)))
    return var_names


def _make_regression_options(trading, exog):
    if not trading and exog is None:  # start regression spec
        return ""

    reg_spec = "regression{\n"
    if trading:
        reg_spec += "    variables = (td)\n"
    if exog is not None:
        var_names = _make_var_names(exog)
        reg_spec += f"    user = ({var_names})\n"
        reg_spec += "    data = ({})\n".format(
            "\n".join(map(str, exog.values.ravel().tolist()))
        )

    reg_spec += "}\n"  # close out regression spec
    return reg_spec


def _make_forecast_options(forecast_periods):
    if forecast_periods is None:
        return ""
    forecast_spec = "forecast{\n"
    forecast_spec += f"maxlead = ({forecast_periods})\n}}\n"
    return forecast_spec


def _check_errors(errors, rawspec_text):
    errors = errors[errors.find("spc:") + 4 :].strip()
    if errors and "ERROR" in errors:
        if rawspec_text is not None:
            warn(
                "User-provided rawspec file has errors. Please check.",
                stacklevel=_stacklevel_outside_statsmodels(),
            )
        raise X13Error(errors)
    elif errors and "WARNING" in errors:
        warn(errors, X13Warning, stacklevel=_stacklevel_outside_statsmodels())


def _convert_out_to_series(x, dates, name):
    """
    Convert x to a Series where x is a string in the format given by
    x-13arima-seats output

    Parameters
    ----------
    x : str
        The tab-delimited string containing the x-13arima-seats output.
    dates : array_like
        The index to use for the resulting Series.
    name : str
        The name to give to the resulting Series.

    Returns
    -------
    Series
        The parsed series, indexed by `dates`.
    """
    from io import StringIO

    from pandas import read_csv

    out = read_csv(StringIO(x), skiprows=2, header=None, sep="\t", engine="python")
    return out.set_axis(dates).rename(columns={1: name})[name]


def _locale_encoding():
    # the encoding of open() when none is given, UTF-8 in the UTF-8 mode
    return io.text_encoding(None)


def _read_locale_rawspec(rawspec, decode_err):
    """
    Read a rawspec file that is not UTF-8 with the locale encoding

    Parameters
    ----------
    rawspec : str
        The name of the file.
    decode_err : UnicodeDecodeError
        The error raised when the file was read as UTF-8.

    Returns
    -------
    str
        The text of the file.

    Raises
    ------
    ValueError
        If the locale encoding does not decode the file either.
    """
    msg = (
        f"The rawspec file {rawspec} could not be decoded. Spec files must be "
        "encoded as UTF-8."
    )
    try:
        with Path(rawspec).open(encoding=_locale_encoding()) as fin:
            text = fin.read()
    except UnicodeDecodeError:
        raise ValueError(msg) from decode_err
    # A single byte codec "decodes" UTF-16, with null characters
    if "\x00" in text:
        raise ValueError(msg) from decode_err
    warn(
        f"The rawspec file {rawspec} is not valid UTF-8. Reading it with the "
        "locale encoding is deprecated and will raise a ValueError in "
        "statsmodels 0.18. Save the file as UTF-8.",
        FutureWarning,
        stacklevel=_stacklevel_outside_statsmodels(),
    )
    return text


def _open_and_read(fname):
    # opens a file, reads it, and make sure it's closed. Files are UTF-8; a byte
    # order mark, which some Windows editors add to spec files, is dropped.
    with Path(fname).open(encoding="utf-8-sig") as fin:
        fout = fin.read()
    return fout


class Spec:
    @property
    def spec_name(self):
        return self.__class__.__name__.replace("Spec", "")

    def create_spec(self, **kwargs):
        spec = """{name} {{
        {options}
        }}
        """
        return spec.format(name=self.spec_name, options=self.options)

    def set_options(self, **kwargs):
        options = ""
        for key, value in kwargs.items():
            options += f"{key}={value}\n"
            self.__dict__.update({key: value})
        self.options = options


class SeriesSpec(Spec):
    """
    Parameters for building a X12/X13 series spec

    Parameters
    ----------
    data : array_like
        The data to use in the spec.
    name : str, optional
        The name of the series.
    appendbcst : bool, optional
        Whether or not to append the backcasts to the series.
    appendfcst : bool, optional
        Whether or not to append the forecasts to the series.
    comptype : str, optional
        The type of composite series.
    compwt : int, optional
        The weight for the composite series.
    decimals : int, optional
        The number of decimals to use in the output.
    modelspan : tuple, optional
        The span of the data to use for modeling.
    period : int, optional
        The period of the series, 12 for monthly, 4 for quarterly.
    precision : int, optional
        The precision to use in the output.
    to_print : tuple, optional
        Optional list of tables to print.
    to_save : tuple, optional
        Optional list of tables to save.
    span : tuple, optional
        The span of the data to use.
    start : tuple, optional
        The start date, as a (year, period) tuple.
    title : str, optional
        The title of the series.
    series_type : str, optional
        The type of the series.
    divpower : int, optional
        The power of 10 by which the data are divided.
    missingcode : int, optional
        The code that identifies a missing observation.
    missingval : int, optional
        The value substituted for missing observations.

    Notes
    -----
    Rarely used arguments

    saveprecision
    trimzero
    """

    def __init__(
        self,
        data,
        name="Unnamed Series",
        appendbcst=False,
        appendfcst=False,
        comptype=None,
        compwt=1,
        decimals=0,
        modelspan=(),
        period=12,
        precision=0,
        to_print=(),
        to_save=(),
        span=(),
        start=(1, 1),
        title="",
        series_type=None,
        divpower=None,
        missingcode=-99999,
        missingval=1000000000,
    ):
        appendbcst, appendfcst = map(
            _bool_to_yes_no,
            [
                appendbcst,
                appendfcst,
            ],
        )

        series_name = f'"{name[:64]}"'  # trim to 64 characters
        title = f'"{title[:79]}"'  # trim to 79 characters
        self.set_options(
            data=data,
            appendbcst=appendbcst,
            appendfcst=appendfcst,
            period=period,
            start=start,
            title=title,
            name=series_name,
        )


def pandas_to_series_spec(x):
    # from statsmodels.tools.data import _check_period_index
    # check_period_index(x)
    if hasattr(x, "columns"):  # convert to series
        if len(x.columns) > 1:
            raise ValueError("Does not handle DataFrame with more than one column")
        x = x[x.columns[0]]

    index = x.index
    if isinstance(index, pd.PeriodIndex) and len(index):
        # only the start is passed on, the values are read as consecutive
        consecutive = pd.period_range(index[0], periods=len(index), freq=index.freq)
        if not index.equals(consecutive):
            raise ValueError(
                "The PeriodIndex of endog must have consecutive periods, without "
                "gaps or duplicates and in increasing order."
            )

    data = "({})".format("\n".join(map(str, x.values.tolist())))

    # get periodicity
    # get start / first data
    # give it a title
    try:
        period = _freq_to_period[x.index.freqstr]
    except (AttributeError, ValueError):
        from statsmodels.compat.pandas import infer_freq

        freq = infer_freq(x.index)
        if freq is None:
            raise ValueError(
                "The frequency of the index of endog could not be inferred. Use "
                "an index with a monthly or quarterly frequency, such as a "
                "PeriodIndex, or pass the values with start and freq."
            ) from None
        period = _freq_to_period[freq]
    start_date = x.index[0]
    if isinstance(start_date, dt.date):
        # datetime.date and datetime.datetime in an object index have no quarter
        start_date = pd.Timestamp(start_date)
    if period == 12:
        year, stperiod = start_date.year, start_date.month
    elif period == 4:
        year, stperiod = start_date.year, start_date.quarter
    else:
        raise ValueError(
            "Only monthly and quarterly periods are supported."
            " Please report or send a pull request if you want "
            "this extended."
        )

    name = str(x.name or "Unnamed Series")
    series_spec = SeriesSpec(
        data=data, name=name, period=period, title=name, start=f"{year}.{stperiod}"
    )
    return series_spec


def x13_arima_analysis(
    endog,
    maxorder=(2, 1),
    maxdiff=(2, 1),
    diff=None,
    exog=None,
    log=None,
    outlier=True,
    trading=False,
    forecast_periods=None,
    retspec=False,
    speconly=False,
    start=None,
    freq=None,
    rawspec=None,
    print_stdout=False,
    x12path=None,
    prefer_x13=True,
    log_diagnostics=False,
    tempdir=None,
):
    """
    Perform x13-arima analysis for monthly or quarterly data

    Parameters
    ----------
    endog : array_like, Series, or DataFrame
        The monthly or quarterly series to model. It is best to use a pandas
        object with a DatetimeIndex or PeriodIndex. However, you can pass a
        1-dimensional array-like object. If your object does not have a dates
        index then ``start`` and ``freq`` are not optional. A DataFrame must
        have a single column.
    maxorder : tuple of int, optional
        The maximum order of the regular and seasonal ARMA polynomials to
        examine during the model identification. The order for the regular
        polynomial must be greater than zero and no larger than 4. The
        order for the seasonal polynomial may be 1 or 2.
    maxdiff : tuple of int or None, optional
        The maximum orders for regular and seasonal differencing in the
        automatic differencing procedure. Acceptable inputs for regular
        differencing are 1 and 2. The maximum order for seasonal differencing
        is 1. If ``diff`` is specified then ``maxdiff`` should be None.
        Otherwise, ``diff`` will be ignored. See also ``diff``.
    diff : tuple of int, optional
        Fixes the orders of differencing for the regular and seasonal
        differencing. Regular differencing may be 0, 1, or 2. Seasonal
        differencing may be 0 or 1. ``maxdiff`` must be None, otherwise
        ``diff`` is ignored.
    exog : Series or DataFrame, optional
        Exogenous variables, used as user-defined regression variables. The
        values are read in order from the first observation of ``endog``; the
        index is not used. As X12/X13 forecasts the series, the values must
        also cover the forecast horizon: ``forecast_periods`` observations
        after the end of ``endog``, or one year if ``forecast_periods`` is
        None. The variables are named by the Series name or the DataFrame
        columns; names that are not str are replaced by x1, x2, ...

        .. versionchanged:: 0.16.0

           The columns of a DataFrame that has a column called "name" are
           used as the names of the variables. They used to be replaced by
           x1, x2, ...
    log : bool or None, optional
        If None, it is automatically determined whether to log the series or
        not. If False, logs are not taken. If True, logs are taken.
    outlier : bool, optional
        Whether or not outliers are tested for and corrected, if detected.
    trading : bool, optional
        Whether or not trading day regressors (the X12/X13 ``td`` variables)
        are included in the regression model.
    forecast_periods : int, optional
        Number of forecasts produced. If None, X12/X13 forecasts one year.
        The forecasts extend the series for the seasonal adjustment and are
        included in ``results``. They are not returned as a series.
    retspec : bool, optional
        Whether to return the created specification file. Can be useful for
        debugging.
    speconly : bool, optional
        Whether to create the specification file and then return it without
        performing the analysis. Can be useful for debugging.

        .. versionchanged:: 0.16.0

           The X12/X13 binary is not needed. It was looked up first, and
           X13NotFoundError was raised if it was not found.
    start : str or datetime, optional
        Must be given if ``endog`` does not have date information in its index.
        Anything accepted by pandas.DatetimeIndex for the start value.
    freq : str or DateOffset, optional
        Must be given if ``endog`` does not have date information in its
        index. Anything accepted by pandas.DatetimeIndex for the freq value.
    rawspec : str or Path, optional
        As this wrapper does not provide all the available parameter
        options, users can provide a full spec file instead.
        A str that contains ``{`` is used as the spec. Any other str, or a
        Path, is the name of a spec file, which must be encoded as UTF-8.
        The other options for the spec file (``maxorder``, ``maxdiff``,
        ``log``, ``outlier``, ``trading`` and ``forecast_periods``) are
        ignored, and ``diff`` and ``exog`` raise a ValueError. ``start``
        and ``freq`` give the dates of array_like input, as without a
        spec.
        Series data and required output formats (``x11{save=(d11 d12 d13)}``)
        are spliced into spec file before it is passed to x12/x13. The spec
        must contain a series spec, which can be empty (``series{}``), but
        not its ``data``, ``file`` or ``format`` arguments. See
        ``statsmodels/tsa/tests/test_x13.py`` for examples.

        .. versionchanged:: 0.16.0

           A backslash in the name of ``endog`` is copied into the series
           spec as it is. It used to be read as a regular expression escape,
           which changed the name or raised an error.

        .. deprecated:: 0.16.0

           A file that is not UTF-8 and that the locale encoding decodes is
           still read, with a ``FutureWarning``. It will raise a ValueError in
           statsmodels 0.18.
    print_stdout : bool, optional
        The stdout from X12/X13 is suppressed. To print it out, set this
        to True.
    x12path : str or Path, optional
        The path to the x12 or x13 binary, or to the directory that contains
        it. The binary must be named x13as, x12a, x13as_ascii or x13as_html
        (with .exe on Windows). If None, the program will attempt to find
        x13as or x12a in the directory given by X13PATH or X12PATH,
        depending on the value of prefer_x13, or on the PATH if neither
        environment variable is set.

        .. versionchanged:: 0.16.0

           A binary named by ``x12path`` is used. The binaries in its
           directory were tried in the order x13as, x12a, x13as_ascii,
           x13as_html, so that another binary in the directory was used if
           it came first. If the named binary cannot be run, the others
           are tried, as before.
    prefer_x13 : bool, optional
        If True, will look for x13as first and will fallback to the X13PATH
        environmental variable. If False, will look for x12a first and will
        fallback to the X12PATH environmental variable. If x12path points
        to the path for the X12/X13 binary, it does nothing.

        .. versionchanged:: 0.16.0

           ``prefer_x13`` is used. It was ignored, so that X13PATH was
           searched before X12PATH, and x13as before x12a, also if
           ``prefer_x13`` was False. If no binary is found with
           ``prefer_x13=False``, the search of ``prefer_x13=True`` follows.
    log_diagnostics : bool, optional
        If True, returns D8 F-Test, M07, and Q diagnostics from the X13
        savelog.
    tempdir : str or Path, optional
        The path to where temporary files are created by the function.
        If None, files are created in the default temporary file location.
        The files, including those written by X-12/X-13, are removed again
        when the function returns.

    Returns
    -------
    X13ArimaAnalysisResult or str
        If ``speconly`` is True, the created specification file is returned
        as a string. Otherwise, an object containing the listed attributes
        is returned.

        - observed : pandas.Series or pandas.DataFrame
          The original ``endog``, or a Series indexed by the dates built from
          ``start`` and ``freq`` if ``endog`` is not a pandas object.
        - results : str
          The full output from the X12/X13 run.
        - seasadj : pandas.Series
          The final seasonally adjusted ``endog`` (table D 11), with the index
          of ``observed``.
        - trend : pandas.Series
          The trend-cycle component of ``endog`` (table D 12).
        - irregular : pandas.Series
          The final irregular component of ``endog`` (table D 13), which is
          ``seasadj / trend`` for a multiplicative and ``seasadj - trend``
          for an additive decomposition.
        - stdout : bytes
          The captured stdout produced by x12/x13.
        - spec : str, optional
          Returned if ``retspec`` is True.
        - x13_diagnostic : dict
          The F-test for stable seasonality of table D 8 (key "F-D8") and
          the M7 ("M07") and Q ("Q") statistics as float if
          ``log_diagnostics`` is True. Otherwise, the three keys map to the
          str "Log diagnostics not retrieved.".

    Notes
    -----
    This works by creating a specification file, writing it to a temporary
    directory, invoking X12/X13 in a subprocess, and reading the output
    back in.

    .. versionchanged:: 0.16.0

       An endog with a PeriodIndex that has gaps, duplicates or is not in
       increasing order raises a ValueError. The values were dated as if they
       were consecutive.
    """
    is_pandas = isinstance(endog, (pd.DataFrame, pd.Series))
    # Index types that can hold dates keep their index, as before. Others, such
    # as a RangeIndex, cannot give the period and the start of the series.
    has_dates = is_pandas and endog.index.inferred_type in (
        "datetime64",
        "datetime",
        "date",
        "period",
        "categorical",
    )
    if not has_dates:
        if start is None or freq is None:
            raise ValueError(
                "start and freq cannot be none if endog is not a pandas object "
                "with dates in its index"
            )
        idx = pd.date_range(start=start, periods=len(endog), freq=freq)
        endog = endog.set_axis(idx) if is_pandas else pd.Series(endog, index=idx)

    spec_obj = pandas_to_series_spec(endog)
    spec = spec_obj.create_spec()

    if rawspec is None:

        spec += f"transform{{function={_log_to_x12[log]}}}\n"
        if outlier:
            spec += "outlier{}\n"
        options = _make_automdl_options(maxorder, maxdiff, diff)
        spec += f"automdl{{{options}}}\n"
        spec += _make_regression_options(trading, exog)
        spec += _make_forecast_options(forecast_periods)
        spec += "x11{ save=(d11 d12 d13) \n savelog=(fd8 m7 q)}"

    # if specfile string (or path) is passed
    else:

        if diff is not None or exog is not None:

            raise ValueError(
                "other arguments not allowed for diff and exog "
                "when rawspec is specified"
            )

        rawspec_text = None

        # rawspec is documented as str or Path
        rawspec = os.fspath(rawspec)
        if "{" in rawspec:
            rawspec_text = rawspec
        else:
            try:
                rawspec_text = _open_and_read(rawspec)
            except UnicodeDecodeError as decode_err:
                rawspec_text = _read_locale_rawspec(rawspec, decode_err)
            except Exception as os_err:
                raise ValueError(
                    "rawspec argument provided but not valid path or spec string"
                ) from os_err

        # merge series {} properties created above into raw spec file. A
        # function is used as the replacement, so that backslashes in the
        # series spec (in the name of endog) are not read as escapes.
        series_spec = spec.replace("}\n", "")
        spec = re.sub(
            r"series\s*\{\s*",
            lambda match: series_spec,
            rawspec_text,
            flags=re.IGNORECASE,
        )
        spec_outputs = re.search(
            r"x1[123]\s?\{[^}]*save\s*=\s*\(", spec, flags=re.DOTALL | re.IGNORECASE
        )
        spec_x_block = re.search(r"x1[123]\s?\{", spec, flags=re.DOTALL | re.IGNORECASE)

        # merge in expected types of output
        # (d11=final seasonally adjusted series)
        # (d12=final trend cycle)
        # (d13=final irregular component)
        if spec_outputs:
            pos = spec_outputs.span()[1]
            spec = spec[:pos] + " d11 d12 d13 " + spec[pos:]
        elif spec_x_block:
            pos = spec_x_block.span()[1]
            spec = spec[:pos] + "\nsave=(d11 d12 d13)\n" + spec[pos:]
        else:
            spec = spec + "\nx11 {save=(d11 d12 d13)}"

    if speconly:
        return spec

    x12path = _check_x12(x12path, prefer_x13)

    # write it to a tempfile
    with (
        tempfile.NamedTemporaryFile(
            delete=False, suffix=".spc", dir=tempdir
        ) as ftempin,
        tempfile.NamedTemporaryFile(delete=False, dir=tempdir) as ftempout,
    ):
        try:
            ftempin.write(spec.encode("utf8"))
            ftempin.close()
            ftempout.close()
            # call x12 arima
            with run_spec(x12path, ftempin.name[:-4], ftempout.name) as p:
                stdout, _ = p.communicate()
            if print_stdout:
                print(stdout.decode(errors="backslashreplace"))
            # check for errors
            errors = _open_and_read(ftempout.name + ".err")
            _check_errors(errors, rawspec)

            # read in results
            results = _open_and_read(ftempout.name + ".out")
            seasadj = _open_and_read(ftempout.name + ".d11")
            trend = _open_and_read(ftempout.name + ".d12")
            irregular = _open_and_read(ftempout.name + ".d13")

            if log_diagnostics:
                # read f8d m7 and q diagnostics from log
                x13_logs = _open_and_read(ftempout.name + ".log")
                x13_diagnostic = {
                    "F-D8": float(re.search(r"D8 table\s*:\s*([\d.]+)", x13_logs).group(1)),
                    "M07": float(re.search(r"M07\s*:\s*([\d.]+)", x13_logs).group(1)),
                    "Q": float(re.search(r"Q\s*:\s*([\d.]+)", x13_logs).group(1)),
                }
            else:
                x13_diagnostic = {
                    "F-D8": "Log diagnostics not retrieved.",
                    "M07": "Log diagnostics not retrieved.",
                    "Q": "Log diagnostics not retrieved.",
                }

        finally:
            # x12/x13 writes its output next to the output file, using the name
            # of the output file followed by an extension
            outpath = Path(ftempout.name)
            for path in (
                Path(ftempin.name),
                outpath,
                *outpath.parent.glob(outpath.name + ".*"),
            ):
                try:  # sometimes this gives a permission denied error?
                    #   not sure why. no process should have these open
                    path.unlink()
                except OSError:
                    if path.exists():
                        warn(
                            f"Failed to delete resource {path}",
                            IOWarning,
                            stacklevel=_stacklevel_outside_statsmodels()
                        )

    seasadj = _convert_out_to_series(seasadj, endog.index, "seasadj")
    trend = _convert_out_to_series(trend, endog.index, "trend")
    irregular = _convert_out_to_series(irregular, endog.index, "irregular")

    # NOTE: there is not likely anything in stdout that's not in results
    #       so may be safe to just suppress and remove it
    if not retspec:
        res = X13ArimaAnalysisResult(
            observed=endog,
            results=results,
            seasadj=seasadj,
            trend=trend,
            irregular=irregular,
            stdout=stdout,
            x13_diagnostic=x13_diagnostic,
        )
    else:
        res = X13ArimaAnalysisResult(
            observed=endog,
            results=results,
            seasadj=seasadj,
            trend=trend,
            irregular=irregular,
            stdout=stdout,
            spec=spec,
            x13_diagnostic=x13_diagnostic,
        )
    return res


def x13_arima_select_order(
    endog,
    maxorder=(2, 1),
    maxdiff=(2, 1),
    diff=None,
    exog=None,
    log=None,
    outlier=True,
    trading=False,
    forecast_periods=None,
    start=None,
    freq=None,
    print_stdout=False,
    x12path=None,
    prefer_x13=True,
    tempdir=None,
):
    """
    Perform automatic seasonal ARIMA order identification using x12/x13 ARIMA

    Parameters
    ----------
    endog : array_like, Series, or DataFrame
        The monthly or quarterly series to model. It is best to use a pandas
        object with a DatetimeIndex or PeriodIndex. However, you can pass a
        1-dimensional array-like object. If your object does not have a dates
        index then ``start`` and ``freq`` are not optional. A DataFrame must
        have a single column.
    maxorder : tuple of int, optional
        The maximum order of the regular and seasonal ARMA polynomials to
        examine during the model identification. The order for the regular
        polynomial must be greater than zero and no larger than 4. The
        order for the seasonal polynomial may be 1 or 2.
    maxdiff : tuple of int or None, optional
        The maximum orders for regular and seasonal differencing in the
        automatic differencing procedure. Acceptable inputs for regular
        differencing are 1 and 2. The maximum order for seasonal differencing
        is 1. If ``diff`` is specified then ``maxdiff`` should be None.
        Otherwise, ``diff`` will be ignored. See also ``diff``.
    diff : tuple of int, optional
        Fixes the orders of differencing for the regular and seasonal
        differencing. Regular differencing may be 0, 1, or 2. Seasonal
        differencing may be 0 or 1. ``maxdiff`` must be None, otherwise
        ``diff`` is ignored.
    exog : Series or DataFrame, optional
        Exogenous variables, used as user-defined regression variables. The
        values are read in order from the first observation of ``endog``; the
        index is not used. As X12/X13 forecasts the series, the values must
        also cover the forecast horizon: ``forecast_periods`` observations
        after the end of ``endog``, or one year if ``forecast_periods`` is
        None. The variables are named by the Series name or the DataFrame
        columns; names that are not str are replaced by x1, x2, ...

        .. versionchanged:: 0.16.0

           The columns of a DataFrame that has a column called "name" are
           used as the names of the variables. They used to be replaced by
           x1, x2, ...
    log : bool or None, optional
        If None, it is automatically determined whether to log the series or
        not. If False, logs are not taken. If True, logs are taken.
    outlier : bool, optional
        Whether or not outliers are tested for and corrected, if detected.
    trading : bool, optional
        Whether or not trading day regressors (the X12/X13 ``td`` variables)
        are included in the regression model.
    forecast_periods : int, optional
        Number of forecasts produced. If None, X12/X13 forecasts one year.
        The forecasts are included in ``results``.
    start : str or datetime, optional
        Must be given if ``endog`` does not have date information in its index.
        Anything accepted by pandas.DatetimeIndex for the start value.
    freq : str or DateOffset, optional
        Must be given if ``endog`` does not have date information in its
        index. Anything accepted by pandas.DatetimeIndex for the freq value.
    print_stdout : bool, optional
        The stdout from X12/X13 is suppressed. To print it out, set this
        to True.
    x12path : str or Path, optional
        The path to the x12 or x13 binary, or to the directory that contains
        it. The binary must be named x13as, x12a, x13as_ascii or x13as_html
        (with .exe on Windows). If None, the program will attempt to find
        x13as or x12a in the directory given by X13PATH or X12PATH,
        depending on the value of prefer_x13, or on the PATH if neither
        environment variable is set.

        .. versionchanged:: 0.16.0

           A binary named by ``x12path`` is used. The binaries in its
           directory were tried in the order x13as, x12a, x13as_ascii,
           x13as_html, so that another binary in the directory was used if
           it came first. If the named binary cannot be run, the others
           are tried, as before.
    prefer_x13 : bool, optional
        If True, will look for x13as first and will fallback to the X13PATH
        environmental variable. If False, will look for x12a first and will
        fallback to the X12PATH environmental variable. If x12path points
        to the path for the X12/X13 binary, it does nothing.

        .. versionchanged:: 0.16.0

           ``prefer_x13`` is used. It was ignored, so that X13PATH was
           searched before X12PATH, and x13as before x12a, also if
           ``prefer_x13`` was False. If no binary is found with
           ``prefer_x13=False``, the search of ``prefer_x13=True`` follows.
    tempdir : str or Path, optional
        The path to where temporary files are created by the function.
        If None, files are created in the default temporary file location.
        The files, including those written by X-12/X-13, are removed again
        when the function returns.

    Returns
    -------
    Bunch
        A bunch object containing the listed attributes.

        - order : tuple of int
          The regular order (p, d, q) of the selected model.
        - sorder : tuple of int
          The seasonal order (P, D, Q) of the selected model, (0, 0, 0) for a
          nonseasonal model.
        - include_mean : bool
          Whether the selected model includes a mean (constant).
        - results : str
          The full results from the X12/X13 analysis.
        - stdout : bytes
          The captured stdout from the X12/X13 analysis.

    Notes
    -----
    This works by creating a specification file, writing it to a temporary
    directory, invoking X12/X13 in a subprocess, and reading the output back
    in.
    """
    results = x13_arima_analysis(
        endog,
        x12path=x12path,
        exog=exog,
        log=log,
        outlier=outlier,
        trading=trading,
        forecast_periods=forecast_periods,
        maxorder=maxorder,
        maxdiff=maxdiff,
        diff=diff,
        start=start,
        freq=freq,
        prefer_x13=prefer_x13,
        tempdir=tempdir,
        print_stdout=print_stdout,
    )
    model = re.search("(?<=Final automatic model choice : ).*", results.results)
    order = model.group()
    if re.search("Mean is not significant", results.results):
        include_mean = False
    elif re.search("Constant", results.results):
        include_mean = True
    else:
        include_mean = False
    order, sorder = _clean_order(order)
    res = Bunch(
        order=order,
        sorder=sorder,
        include_mean=include_mean,
        results=results.results,
        stdout=results.stdout,
    )
    return res


class X13ArimaAnalysisResult:
    """
    Results of x13_arima_analysis

    Attributes
    ----------
    observed : Series or DataFrame
        The original ``endog``, or a Series indexed by the dates built from
        ``start`` and ``freq`` if ``endog`` is not a pandas object.
    results : str
        The full output from the X12/X13 run.
    seasadj : Series
        The final seasonally adjusted series (table D 11).
    trend : Series
        The trend-cycle component (table D 12).
    irregular : Series
        The final irregular component (table D 13).
    stdout : bytes
        The captured stdout produced by x12/x13.
    spec : str
        The specification file. Only set if ``retspec`` is True.
    x13_diagnostic : dict
        The F-D8, M07 and Q diagnostics, see ``log_diagnostics``.

    See Also
    --------
    x13_arima_analysis
        Creates these results.
    """

    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def plot(self):
        """
        Plot the observed series and its components

        Returns
        -------
        Figure
            A figure with four subplots that share the x-axis: ``observed``,
            ``seasadj``, ``trend`` and ``irregular``.
        """
        from statsmodels.graphics.utils import _import_mpl

        plt = _import_mpl()
        fig, axes = plt.subplots(4, 1, sharex=True)
        self.observed.plot(ax=axes[0], legend=False)
        axes[0].set_ylabel("Observed")
        self.seasadj.plot(ax=axes[1], legend=False)
        axes[1].set_ylabel("Seas. Adjusted")
        self.trend.plot(ax=axes[2], legend=False)
        axes[2].set_ylabel("Trend")
        self.irregular.plot(ax=axes[3], legend=False)
        axes[3].set_ylabel("Irregular")

        fig.tight_layout()
        return fig
