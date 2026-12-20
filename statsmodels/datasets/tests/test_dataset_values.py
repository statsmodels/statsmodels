"""
Tests of the bundled datasets: their layout against the documented metadata
and their values against an independent source.

The sources are, in order of preference, the raw data in ``<name>/src``
(parsed here), another file with the same data, published values, and the
same data in R packages (sums stored next to the R call that computed
them). A dataset without an independent source has its values pinned, so
that a change of its CSV file fails a test.

Most sums are pairs: the column sum and the sum weighted by the 1-based row
position, which also changes when rows are shifted or swapped.
"""

import importlib
import inspect
from pathlib import Path
import re
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pandas as pd
import pytest

import statsmodels.datasets

DATASETS_DIR = Path(statsmodels.datasets.__file__).resolve().parent

_FUNCTIONS = {
    "check_internet",
    "clear_data_home",
    "get_data_home",
    "get_rdataset",
    "test",
    "webuse",
}
# elec_equip is included whether or not statsmodels.datasets exports it
DATASETS = sorted(
    {name for name in statsmodels.datasets.__all__ if name not in _FUNCTIONS}
    | {"elec_equip"}
)


def _load(name, loader="load"):
    module = importlib.import_module("statsmodels.datasets." + name)
    return getattr(module, loader)()


def _src(name, file_name):
    return DATASETS_DIR / name / "src" / file_name


def _sums(values):
    """Column sums and column sums weighted by the 1-based row position"""
    values = np.asarray(values, dtype=float)
    position = np.arange(1, values.shape[0] + 1, dtype=float)
    if values.ndim == 2:
        position = position[:, None]
    return np.nansum(values, axis=0), np.nansum(position * values, axis=0)


def _assert_sums(values, total, weighted, rtol=1e-12):
    actual_total, actual_weighted = _sums(values)
    assert_allclose(actual_total, total, rtol=rtol)
    assert_allclose(actual_weighted, weighted, rtol=rtol)


# nobs and nvars are the numbers in NOTE. nvars counts the index of data
# where NOTE lists it as a variable (china_smoking, co2, elec_equip and
# statecrime). index is "range" for a RangeIndex, a name for an index of
# labels, or (first date, last date, freq of the dates, freq of the index).
# The columns are float64, except those listed in "integer" (int64) and
# "text" (strings).
LAYOUT = {
    "anes96": {
        "nobs": 944,
        "nvars": 11,
        "columns": ["popul", "TVnews", "selfLR", "ClinLR", "DoleLR", "PID",
                    "age", "educ", "income", "vote", "logpopul"],
        "endog": "PID",
        "exog": ["logpopul", "selfLR", "age", "educ", "income"],
    },
    "cancer": {
        "nobs": 301,
        "nvars": 2,
        "columns": ["cancer", "population"],
        "endog": "cancer",
        "exog": ["population"],
    },
    "ccard": {
        "nobs": 72,
        "nvars": 5,
        "columns": ["AVGEXP", "AGE", "INCOME", "INCOMESQ", "OWNRENT"],
        "endog": "AVGEXP",
        "exog": ["AGE", "INCOME", "INCOMESQ", "OWNRENT"],
    },
    "china_smoking": {
        "nobs": 8,
        "nvars": 5,
        "integer": ["smoking_yes_cancer_yes", "smoking_yes_cancer_no",
                    "smoking_no_cancer_yes", "smoking_no_cancer_no"],
        "columns": ["smoking_yes_cancer_yes", "smoking_yes_cancer_no",
                    "smoking_no_cancer_yes", "smoking_no_cancer_no"],
        "index": "Location",
    },
    "co2": {
        "nobs": 2284,
        "nvars": 2,
        "columns": ["co2"],
        "index": ("1958-03-29", "2001-12-29", "W-SAT", "W-SAT"),
    },
    "committee": {
        "nobs": 20,
        "nvars": 6,
        "columns": ["BILLS104", "SIZE", "SUBS", "STAFF", "PRESTIGE",
                    "BILLS103"],
        "endog": "BILLS104",
        "exog": ["SIZE", "SUBS", "STAFF", "PRESTIGE", "BILLS103"],
    },
    "copper": {
        "nobs": 25,
        "nvars": 6,
        "columns": ["WORLDCONSUMPTION", "COPPERPRICE", "INCOMEINDEX",
                    "ALUMPRICE", "INVENTORYINDEX", "TIME"],
        "endog": "WORLDCONSUMPTION",
        "exog": ["COPPERPRICE", "INCOMEINDEX", "ALUMPRICE", "INVENTORYINDEX",
                 "TIME"],
    },
    "cpunish": {
        "nobs": 17,
        "nvars": 7,
        "columns": ["EXECUTIONS", "INCOME", "PERPOVERTY", "PERBLACK",
                    "VC100k96", "SOUTH", "DEGREE"],
        "endog": "EXECUTIONS",
        "exog": ["INCOME", "PERPOVERTY", "PERBLACK", "VC100k96", "SOUTH",
                 "DEGREE"],
    },
    "danish_data": {
        "nobs": 55,
        "nvars": 5,
        "columns": ["lrm", "lry", "lpy", "ibo", "ide"],
        "index": ("1974-01-01", "1987-07-01", "QS-JAN", "QS-JAN"),
    },
    "elec_equip": {
        "nobs": 257,
        "nvars": 2,
        "columns": ["STS.M.I7.W.TOVT.NS0016.4.000"],
        "index": ("1995-01-01", "2016-05-01", "MS", None),
    },
    "elnino": {
        "nobs": 61,
        "nvars": 13,
        "columns": ["YEAR", "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL",
                    "AUG", "SEP", "OCT", "NOV", "DEC"],
    },
    "engel": {
        "nobs": 235,
        "nvars": 2,
        "columns": ["income", "foodexp"],
        "endog": "income",
        "exog": ["foodexp"],
    },
    "fair": {
        "nobs": 6366,
        "nvars": 9,
        "columns": ["rate_marriage", "age", "yrs_married", "children",
                    "religious", "educ", "occupation", "occupation_husb",
                    "affairs"],
        "endog": "affairs",
        "exog": ["rate_marriage", "age", "yrs_married", "children",
                 "religious", "educ", "occupation", "occupation_husb"],
    },
    "fair_pt": {
        "nobs": 601,
        "nvars": 11,
        "columns": ["identifier", "constant", "sex", "age", "nmarried",
                    "nchildren", "religious", "education", "occupation",
                    "rate_marriage", "naffairs"],
        "endog": "naffairs",
        "exog": ["sex", "age", "nmarried", "nchildren", "religious",
                 "education", "occupation", "rate_marriage"],
    },
    "fertility": {
        "nobs": 219,
        "nvars": 58,
        "text": ["Country Name", "Country Code", "Indicator Name",
                 "Indicator Code"],
        "columns": (["Country Name", "Country Code", "Indicator Name",
                     "Indicator Code"]
                    + [str(year) for year in range(1960, 2014)]),
    },
    "grunfeld": {
        "nobs": 220,
        "nvars": 5,
        "text": ["firm"],
        "columns": ["invest", "value", "capital", "firm", "year"],
        "endog": "invest",
        "exog": ["value", "capital", "firm", "year"],
    },
    "heart": {
        "nobs": 69,
        "nvars": 3,
        "columns": ["survival", "censors", "age"],
        "endog": "survival",
        "exog": "age",
    },
    "interest_inflation": {
        "nobs": 107,
        "nvars": 4,
        "columns": ["year", "quarter", "Dp", "R"],
    },
    "longley": {
        "nobs": 16,
        "nvars": 7,
        "columns": ["TOTEMP", "GNPDEFL", "GNP", "UNEMP", "ARMED", "POP",
                    "YEAR"],
        "endog": "TOTEMP",
        "exog": ["GNPDEFL", "GNP", "UNEMP", "ARMED", "POP", "YEAR"],
    },
    "macrodata": {
        "nobs": 203,
        "nvars": 14,
        "columns": ["year", "quarter", "realgdp", "realcons", "realinv",
                    "realgovt", "realdpi", "cpi", "m1", "tbilrate", "unemp",
                    "pop", "infl", "realint"],
    },
    "modechoice": {
        "nobs": 840,
        "nvars": 9,
        "columns": ["individual", "mode", "choice", "ttme", "invc", "invt",
                    "gc", "hinc", "psize"],
        "endog": "choice",
        "exog": ["ttme", "invc", "invt", "gc", "hinc", "psize"],
    },
    "nile": {
        "nobs": 100,
        "nvars": 2,
        "columns": ["year", "volume"],
        "endog": "volume",
    },
    "randhie": {
        "nobs": 20190,
        "nvars": 10,
        "integer": ["mdvis", "idp", "hlthg", "hlthf", "hlthp"],
        "columns": ["mdvis", "lncoins", "idp", "lpi", "fmde", "physlm",
                    "disea", "hlthg", "hlthf", "hlthp"],
        "endog": "mdvis",
        "exog": ["lncoins", "idp", "lpi", "fmde", "physlm", "disea", "hlthg",
                 "hlthf", "hlthp"],
    },
    "scotland": {
        "nobs": 32,
        "nvars": 8,
        "columns": ["YES", "COUTAX", "UNEMPF", "MOR", "ACT", "GDP", "AGE",
                    "COUTAX_FEMALEUNEMP"],
        "endog": "YES",
        "exog": ["COUTAX", "UNEMPF", "MOR", "ACT", "GDP", "AGE",
                 "COUTAX_FEMALEUNEMP"],
    },
    "spector": {
        "nobs": 32,
        "nvars": 4,
        "columns": ["GPA", "TUCE", "PSI", "GRADE"],
        "endog": "GRADE",
        "exog": ["GPA", "TUCE", "PSI"],
    },
    "stackloss": {
        "nobs": 21,
        "nvars": 4,
        "columns": ["STACKLOSS", "AIRFLOW", "WATERTEMP", "ACIDCONC"],
        "endog": "STACKLOSS",
        "exog": ["AIRFLOW", "WATERTEMP", "ACIDCONC"],
    },
    "star98": {
        "nobs": 303,
        "nvars": 22,
        "columns": ["NABOVE", "NBELOW", "LOWINC", "PERASIAN", "PERBLACK",
                    "PERHISP", "PERMINTE", "AVYRSEXP", "AVSALK", "PERSPENK",
                    "PTRATIO", "PCTAF", "PCTCHRT", "PCTYRRND",
                    "PERMINTE_AVYRSEXP", "PERMINTE_AVSAL", "AVYRSEXP_AVSAL",
                    "PERSPEN_PTRATIO", "PERSPEN_PCTAF", "PTRATIO_PCTAF",
                    "PERMINTE_AVYRSEXP_AVSAL", "PERSPEN_PTRATIO_PCTAF"],
        "endog": ["NABOVE", "NBELOW"],
        "exog": ["LOWINC", "PERASIAN", "PERBLACK", "PERHISP", "PERMINTE",
                 "AVYRSEXP", "AVSALK", "PERSPENK", "PTRATIO", "PCTAF",
                 "PCTCHRT", "PCTYRRND", "PERMINTE_AVYRSEXP", "PERMINTE_AVSAL",
                 "AVYRSEXP_AVSAL", "PERSPEN_PTRATIO", "PERSPEN_PCTAF",
                 "PTRATIO_PCTAF", "PERMINTE_AVYRSEXP_AVSAL",
                 "PERSPEN_PTRATIO_PCTAF"],
    },
    "statecrime": {
        "nobs": 51,
        "nvars": 8,
        "columns": ["violent", "murder", "hs_grad", "poverty", "single",
                    "white", "urban"],
        "index": "state",
        "endog": "murder",
        "exog": ["urban", "poverty", "hs_grad", "single"],
    },
    "strikes": {
        "nobs": 62,
        "nvars": 2,
        "columns": ["duration", "iprod"],
        "endog": "duration",
        "exog": ["iprod"],
    },
    "sunspots": {
        "nobs": 309,
        "nvars": 2,
        "columns": ["YEAR", "SUNACTIVITY"],
        "endog": "SUNACTIVITY",
    },
}


def test_layout_covers_all_datasets():
    assert sorted(LAYOUT) == DATASETS


@pytest.mark.parametrize("loader", ["load", "load_pandas"])
@pytest.mark.parametrize("name", DATASETS)
def test_layout(name, loader):
    layout = LAYOUT[name]
    ds = _load(name, loader)
    data = ds.data
    assert data.shape == (layout["nobs"], len(layout["columns"]))
    assert list(data.columns) == layout["columns"]
    if "names" in ds:
        # A list of the columns, after the index name for co2 and statecrime
        assert isinstance(ds.names, list)
        assert ds.names[-len(layout["columns"]):] == layout["columns"]
    integer = layout.get("integer", [])
    text = layout.get("text", [])
    for column in data:
        if column in text:
            assert not pd.api.types.is_numeric_dtype(data[column])
        else:
            dtype = np.int64 if column in integer else np.float64
            assert data[column].dtype == dtype

    index = layout.get("index", "range")
    if index == "range":
        assert isinstance(data.index, pd.RangeIndex)
        assert_array_equal(data.index, np.arange(layout["nobs"]))
    elif isinstance(index, str):
        assert data.index.name == index
        assert data.index.is_unique
    else:
        first, last, freq, index_freq = index
        dates = pd.date_range(first, periods=layout["nobs"], freq=freq)
        assert dates[-1] == pd.Timestamp(last)
        assert_array_equal(
            data.index.to_numpy().astype("datetime64[D]"),
            dates.to_numpy().astype("datetime64[D]"),
        )
        assert data.index.freqstr == index_freq

    endog = layout.get("endog")
    if endog is None:
        assert "endog" not in ds
        assert "exog" not in ds
        return
    if name == "engel":
        # Reading them warns, test_engel_endog_exog checks them
        return
    assert ds.endog_name == endog
    if name == "nile":
        # The values of nile's endog are not checked here
        assert ds.endog.name == endog
    elif name == "sunspots":
        assert_allclose(ds.endog, data[endog], rtol=1e-12)
        assert_allclose(ds.endog.index, data["YEAR"], rtol=1e-12)
    elif isinstance(endog, list):
        pd.testing.assert_frame_equal(ds.endog, data[endog])
    else:
        pd.testing.assert_series_equal(ds.endog, data[endog])

    exog = layout.get("exog")
    if exog is None:
        assert "exog" not in ds
    elif isinstance(exog, str):
        # heart's exog is the age column only, censors is a separate attribute
        assert ds.exog_name == exog
        pd.testing.assert_series_equal(ds.exog, data[exog])
        pd.testing.assert_series_equal(ds.censors, data["censors"])
    else:
        assert ds.exog_name == exog
        pd.testing.assert_frame_equal(ds.exog, data[exog])


def _note_count(note, what):
    match = re.search(rf"number of {what}\W+(\d[\d,]*)", note, re.IGNORECASE)
    assert match is not None, f"NOTE has no number of {what}"
    return int(match.group(1).replace(",", ""))


@pytest.mark.parametrize("name", DATASETS)
def test_metadata(name):
    module = importlib.import_module("statsmodels.datasets." + name)
    for attr in ("COPYRIGHT", "TITLE", "SOURCE", "DESCRSHORT", "DESCRLONG"):
        value = getattr(module, attr)
        assert isinstance(value, str)
        assert value.strip()
    assert _note_count(module.NOTE, "observations") == LAYOUT[name]["nobs"]
    assert _note_count(module.NOTE, "variables") == LAYOUT[name]["nvars"]
    # Every column of data is named in NOTE
    columns = LAYOUT[name]["columns"]
    if name == "fertility":
        columns = columns[:4]
    elif name == "elnino":
        columns = ["YEAR", "JAN - DEC"]
    for column in columns:
        assert re.search(rf"(?<![\w.]){re.escape(column)}(?![\w.])", module.NOTE)


def _documented_attributes(func):
    doc = inspect.getdoc(func)
    returns = doc.split("Returns\n-------\n", 1)[1]
    returns = re.split(r"\n\w[\w ]*\n-+\n", returns, maxsplit=1)[0]
    return set(re.findall(r"``(\w+)``", returns))


@pytest.mark.parametrize("loader", ["load", "load_pandas"])
@pytest.mark.parametrize("name", DATASETS)
def test_documented_attributes(name, loader):
    # The docstrings list the attributes of the returned Dataset, except
    # raw_data, which Dataset sets whenever data can be cast to float
    module = importlib.import_module("statsmodels.datasets." + name)
    func = getattr(module, loader)
    ds = func()
    assert _documented_attributes(func) == set(ds) - {"raw_data"}


def _check_anes96(ds):
    # src/anes96.csv is the space-separated source, with one more column
    src = pd.read_csv(_src("anes96", "anes96.csv"), sep=" ")
    columns = LAYOUT["anes96"]["columns"][:-1]
    assert_allclose(ds.data[columns], src[columns], rtol=1e-12)
    assert_allclose(ds.data["logpopul"], np.log(src["popul"] + 0.1), rtol=1e-12)


def _check_cancer(ds):
    # No independent source. Pinned values of cancer.csv.
    data = ds.data
    assert (data["cancer"] >= 0).all()
    assert (data["cancer"] < data["population"]).all()
    _assert_sums(data, [11997.0, 3397705.0], [2773595.0, 790633136.0])


def _check_ccard(ds):
    # The accepted applications with a positive expenditure in src/ccard.csv
    src = pd.read_csv(_src("ccard", "ccard.csv"))
    src = src[(src["Acc"] == 1) & (src["Avgexp"] > 0)]
    columns = ["Avgexp", "Age", "Income", "Ownrent"]
    expected = src[columns].to_numpy()
    actual = ds.data[["AVGEXP", "AGE", "INCOME", "OWNRENT"]]
    assert_allclose(actual, expected, rtol=1e-12)
    assert_allclose(ds.data["INCOMESQ"], src["Income"] ** 2, rtol=1e-12)


def _check_china_smoking(ds):
    # Liu, Z. (1992), Int. J. Epidemiol. 21, 197-201, abstract: 4081 lung
    # cancer cases, 4338 controls and a Mantel-Haenszel summary odds ratio
    # of smoking of 2.17
    counts = ds.data.to_numpy(dtype=float)
    smoker_case, smoker_control, nonsmoker_case, nonsmoker_control = counts.T
    assert_allclose((smoker_case + nonsmoker_case).sum(), 4081, rtol=1e-12)
    assert_allclose((smoker_control + nonsmoker_control).sum(), 4338, rtol=1e-12)
    total = counts.sum(1)
    odds_ratio = (
        (smoker_case * nonsmoker_control / total).sum()
        / (smoker_control * nonsmoker_case / total).sum()
    )
    # The published odds ratio has two decimals
    assert_allclose(odds_ratio, 2.17, atol=0.005)
    # The counts of each city have no independent source. Pinned values of
    # china_smoking.csv.
    _assert_sums(counts, [2930, 2359, 1151, 1979], [9975, 8286, 3551, 6205])
    pd.testing.assert_frame_equal(ds.raw_data.set_index("Location"), ds.data)
    assert ds.title == "Smoking and lung cancer in Chinese regions"


def _check_co2(ds):
    # src/maunaloa_c.dat lists the weeks with a measurement, dated YYMMDD
    lines = _src("co2", "maunaloa_c.dat").read_text().splitlines()
    rows = [line.split() for line in lines if line.startswith("MLO")]
    dates = pd.to_datetime(
        [("19" if int(row[1][:2]) >= 58 else "20") + row[1] for row in rows],
        format="%Y%m%d",
    )
    values = np.array([float(row[4]) for row in rows])
    co2 = ds.data["co2"]
    assert_allclose(co2.loc[dates], values, rtol=1e-12)
    # The other weeks are missing
    assert co2.notna().sum() == len(rows) == 2225
    assert co2.drop(dates).isna().all()
    # The loader dates the weeks from the first date of the CSV file
    raw = pd.read_csv(DATASETS_DIR / "co2" / "co2.csv")
    assert_array_equal(
        pd.to_datetime(raw["date"].astype(str), format="%Y%m%d").to_numpy(),
        co2.index.to_numpy().astype("datetime64[ns]"),
    )
    assert ds.names == ["date", "co2"]


def _check_committee(ds):
    src = pd.read_csv(_src("committee", "committee.dat"), sep=r"\s+")
    assert_allclose(ds.data, src[list(ds.data.columns)], rtol=1e-12)


def _check_copper(ds):
    src = pd.read_csv(_src("copper", "copper.dat"), sep=r"\s+")
    columns = [column for column in ds.data if column != "INVENTORYINDEX"]
    assert_allclose(ds.data[columns], src[columns], rtol=1e-12)
    # copper.csv rounds the five decimals of the source to two
    assert_allclose(
        ds.data["INVENTORYINDEX"], src["INVENTORYINDEX"], rtol=0, atol=0.005
    )


def _check_cpunish(ds):
    src = pd.read_csv(_src("cpunish", "cpunish.dat"), sep=r"\s+")
    columns = ["EXECUTIONS", "INCOME", "PERPOVERTY", "PERBLACK", "VC100k96",
               "SOUTH"]
    assert_allclose(ds.data[columns], src[columns], rtol=1e-12)
    # DEGREE is the share of the education counts with a degree, rounded to
    # two decimals
    education = src.iloc[:, 7:]
    degree = (
        education[["AADEGREE", "BACHELORS", "GRAD/PROF"]].sum(axis=1)
        / education.sum(axis=1)
    )
    assert_allclose(ds.data["DEGREE"], degree, rtol=0, atol=0.005)
    # 74 executions in 17 states in 1997 (Bureau of Justice Statistics,
    # Capital Punishment 1997)
    assert_allclose(ds.data["EXECUTIONS"].sum(), 74, rtol=1e-12)


def _check_danish_data(ds):
    # R: data("denmark", package="urca"); for each of LRM, LRY, LPY, IBO,
    # IDE: sum(x) and sum(seq_along(x) * x)
    _assert_sums(
        ds.data,
        [646.49237749999998, 327.38134389200002, 0.52416292799999997,
         8.5995922, 4.9734219399999997],
        [18192.267004699999, 9214.6734977640008, 301.294188491,
         230.02508499999999, 137.17921688999999],
    )


def _check_elec_equip(ds):
    # No independent source. Pinned values of elec_equip.csv.
    _assert_sums(ds.data, [25847.67], [3438767.63])


def _check_elnino(ds):
    # src/elnino.dat has one row per month; the dataset is the NINO1+2 column
    src = pd.read_csv(_src("elnino", "elnino.dat"), sep=r"\s+")
    wide = src.pivot(index="YR", columns="MON", values="NINO1+2").loc[1950:2010]
    assert_allclose(ds.data.iloc[:, 1:], wide, rtol=1e-12)
    assert_allclose(ds.data["YEAR"], wide.index, rtol=1e-12)


def _check_engel(ds):
    # R: data("engel", package="quantreg"); for income and foodexp:
    # sum(x) and sum(seq_along(x) * x)
    _assert_sums(
        ds.data,
        [230881.16533838297, 146675.27615863856],
        [27584652.674491119, 17483629.647697385],
    )


@pytest.mark.parametrize("access", ["attribute", "key"])
@pytest.mark.parametrize("loader", ["load", "load_pandas"])
def test_engel_endog_exog(loader, access):
    # endog is income and exog foodexp, the reverse of the Engel curve.
    # Reading them warns, as they will be swapped after statsmodels 0.18.
    ds = _load("engel", loader)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data = ds.data
        assert ds["data"] is data
        assert ds.names == ["income", "foodexp"]
        pd.testing.assert_frame_equal(ds.raw_data, data)
        assert sorted(ds) == ["data", "endog", "endog_name", "exog",
                              "exog_name", "names", "raw_data"]
    endog = LAYOUT["engel"]["endog"]
    exog = LAYOUT["engel"]["exog"]
    expected = {
        "endog": data[endog],
        "exog": data[exog],
        "endog_name": endog,
        "exog_name": exog,
    }
    match = "After statsmodels 0.18 is released, endog will be foodexp"
    for key, value in expected.items():
        with pytest.warns(FutureWarning, match=match) as record:
            actual = getattr(ds, key) if access == "attribute" else ds[key]
        # One warning, which points at the caller
        assert len(record) == 1
        assert record[0].filename == __file__
        if key == "endog":
            pd.testing.assert_series_equal(actual, value)
        elif key == "exog":
            pd.testing.assert_frame_equal(actual, value)
        else:
            assert actual == value


def _check_fair(ds):
    # The RB data of src/1978ADAT.asc. Its columns are identifier, constant,
    # v1 - v6, not used, v7, v8, yRB, not used and not used.
    lines = _src("fair", "1978ADAT.asc").read_text().splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("BEGIN RB"))
    last = next(i for i, line in enumerate(lines) if line.startswith("END OF RB"))
    rb = np.array(
        [line.split() for line in lines[first + 1:last] if line.strip()],
        dtype=float,
    )
    assert_allclose(ds.data, rb[:, [2, 3, 4, 5, 6, 7, 9, 10, 11]], rtol=1e-12)


def _check_fair_pt(ds):
    # The PT data of fair/src/1978ADAT.asc. Its columns are identifier, not
    # used, constant, z1 - z6, not used, z7, z8, yPT, not used and not used.
    lines = _src("fair", "1978ADAT.asc").read_text().splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("BEGIN PT"))
    last = next(i for i, line in enumerate(lines) if line.startswith("END OF PT"))
    pt = np.array(
        [line.split() for line in lines[first + 1:last] if line.strip()],
        dtype=float,
    )
    columns = [0, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12]
    assert_allclose(ds.data, pt[:, columns], rtol=1e-12)
    # R: data("Affairs", package="AER"); for the row names (identifier) and
    # affairs, gender == "male", age, yearsmarried, children == "yes",
    # religiousness, education, occupation and rating:
    # sum(x) and sum(seq_along(x) * x)
    names = ["identifier", "naffairs", "sex", "age", "nmarried", "nchildren",
             "religious", "education", "occupation", "rate_marriage"]
    _assert_sums(
        ds.data[names],
        [636893, 875, 286, 19525, 4914.795, 430, 1873, 9716, 2521, 2363],
        [232927662, 461647, 87132, 5912083.5, 1541901.205, 135289, 549609,
         2911072, 745717, 688836],
    )
    assert_allclose(ds.data["constant"], 1.0, rtol=1e-12)


def _check_fertility(ds):
    # No independent source. Pinned values of fertility.csv.
    data = ds.data
    assert data["Country Code"].is_unique
    assert data["Country Code"].str.fullmatch("[A-Z]{3}").all()
    assert (data["Indicator Code"] == "SP.DYN.TFRT.IN").all()
    rates = data.iloc[:, 4:].to_numpy(dtype=float)
    observed = np.isfinite(rates)
    assert observed.sum() == 10284
    assert ((rates[observed] > 0.8) & (rates[observed] < 9.3)).all()
    total, weighted = _sums(rates)
    assert_allclose(total.sum(), 42975.819, rtol=1e-12)
    assert_allclose(weighted.sum(), 4915958.422, rtol=1e-12)


_GRUNFELD_FIRMS = [
    "General Motors", "US Steel", "General Electric", "Chrysler",
    "Atlantic Refining", "IBM", "Union Oil", "Westinghouse", "Goodyear",
    "Diamond Match", "American Steel",
]


def _check_grunfeld(ds):
    # src/grunfeld.csv
    src = pd.read_csv(_src("grunfeld", "grunfeld.csv"))
    numeric = ["invest", "value", "capital", "year"]
    assert_allclose(ds.data[numeric], src[numeric], rtol=1e-12)
    assert (ds.data["firm"] == src["firm"]).all()
    # R: data("Grunfeld", package="AER"); for invest, value, capital, year:
    # sum(x) and sum(seq_along(x) * x); unique(as.character(Grunfeld$firm))
    _assert_sums(
        ds.data[numeric],
        [29328.618000000002, 217487.117, 56563.879000000001, 427790],
        [1330191.1130000001, 10559956.923, 4585560.2929999996, 47278110],
    )
    assert list(ds.data["firm"].unique()) == _GRUNFELD_FIRMS
    assert_array_equal(ds.data["firm"], np.repeat(_GRUNFELD_FIRMS, 20))
    assert_allclose(ds.data["year"], np.tile(np.arange(1935, 1955), 11))
    expected = sorted("firm_" + firm for firm in _GRUNFELD_FIRMS)
    assert list(ds.raw_data.columns) == numeric[:3] + ["year"] + expected
    assert_allclose(ds.raw_data[expected].sum(axis=1), 1.0, rtol=1e-12)


def _check_heart(ds):
    # The 69 transplant patients of the Stanford heart transplant data.
    # R: library(survival); tx <- jasa[jasa$transplant == 1, ]
    #    surv <- as.numeric(tx$fu.date - tx$tx.date)
    #    age <- round(as.numeric(tx$tx.date - tx$birth.dt) / 365.25, 1)
    # and sum(x), sum(seq_along(x) * x) of surv, tx$fustat and age.
    # surv is 0 for the 23rd patient, whose survival is 1 day here, so
    # 1 and 23 are added to the sums of surv.
    _assert_sums(
        ds.data[["survival", "censors", "age"]],
        [25998 + 1, 45, 3183.3000000000002],
        [757453 + 23, 1313, 107738.3],
    )


def _check_interest_inflation(ds):
    # E6_jmulti.csv is the data file of JMulTi
    jmulti = pd.read_csv(
        DATASETS_DIR / "interest_inflation" / "E6_jmulti.csv",
        sep=r"\s+",
        header=None,
    )
    assert_allclose(ds.data[["Dp", "R"]], jmulti, rtol=1e-12)
    # 1972Q2 - 1998Q4
    quarters = 4 * ds.data["year"] + ds.data["quarter"] - 1
    assert_allclose(quarters, 4 * 1972 + 1 + np.arange(107), rtol=1e-12)


def _check_longley(ds):
    # R: datasets::longley; for each column: sum(x) and sum(seq_along(x) * x).
    # longley in R has Employed, GNP and Population in thousands and
    # Unemployed and Armed.Forces in tens of what they are here.
    r_total = np.array([1045.0720000000001, 1626.9000000000001,
                        6203.1750000000002, 5109.3000000000002,
                        4170.6999999999998, 1878.7839999999999, 31272])
    r_weighted = np.array([9126.7260000000006, 14592.5, 59791.656000000003,
                           47888.599999999999, 37524.599999999999,
                           16463.424999999999, 266152])
    scale = np.array([1000, 1, 1000, 10, 10, 1000, 1])
    _assert_sums(ds.data, scale * r_total, scale * r_weighted)


# Sums of macrodata computed from src/macrodata.xls (not from macrodata.csv):
# the series of its sheet "Quarterly" for 1959Q1 - 2009Q3; cpi, m1 and pop
# (in millions) the values of its sheet "Monthly" for the first month of the
# next quarter; tbilrate the mean of the monthly rates of the months two to
# four of the quarter, rounded to two decimals.
_MACRODATA_XLS_SUMS = {
    "realgdp": (1465897.8960000002, 187079921.968),
    "realcons": (979534.5, 126818450.2),
    "realinv": (205611.364, 27515373.861999996),
    "realgovt": (134655.714, 15175288.193),
    "realdpi": (1078039.8, 138324920.20000002),
    "cpi": (21330.385, 2894392.1789999995),
    "m1": (135589.30000000002, 19091413.8),
    "pop": (48664.003, 5406277.197),
    "tbilrate": (1078.2900000000002, 104204.12),
}


def _check_macrodata(ds):
    data = ds.data
    # macrodata.dta stores the series in single precision
    dta = pd.read_stata(DATASETS_DIR / "macrodata" / "macrodata.dta")
    assert list(dta.columns) == list(data.columns)
    assert_allclose(data, dta.to_numpy(dtype=float), rtol=1e-7)

    columns = list(_MACRODATA_XLS_SUMS)
    total, weighted = zip(*_MACRODATA_XLS_SUMS.values(), strict=True)
    _assert_sums(data[columns], total, weighted)

    # src/unemp.csv has the quarterly unemployment rate
    lines = _src("macrodata", "unemp.csv").read_text().splitlines()
    rows = [line.split(",") for line in lines if line.startswith("LNS14000000Q")]
    assert [row[1] + row[2] for row in rows[:: len(rows) - 1]] == [
        "1959Q01",
        "2009Q03",
    ]
    assert_allclose(data["unemp"], [float(row[3]) for row in rows], rtol=1e-12)

    quarters = 4 * data["year"] + data["quarter"] - 1
    assert_allclose(quarters, 4 * 1959 + np.arange(203), rtol=1e-12)
    # infl and realint are rounded to two decimals. 1959Q1 has no previous
    # quarter; its values are checked against macrodata.dta above.
    infl = 400 * np.diff(np.log(data["cpi"].to_numpy()))
    assert_allclose(data["infl"].iloc[1:], infl, rtol=0, atol=0.005)
    realint = data["tbilrate"].iloc[1:] - infl
    assert_allclose(data["realint"].iloc[1:], realint, rtol=0, atol=0.01)


def _check_modechoice(ds):
    src = pd.read_csv(_src("modechoice", "TableF18-2.csv"))
    columns = ["choice", "ttme", "invc", "invt", "gc", "hinc", "psize"]
    assert_allclose(ds.data[columns], src, rtol=1e-12)
    # Four modes for each of 210 individuals, one of them chosen
    assert_allclose(ds.data["individual"], np.repeat(np.arange(1, 211), 4))
    assert_allclose(ds.data["mode"], np.tile(np.arange(1, 5), 210))
    assert_allclose(ds.data.groupby("individual")["choice"].sum(), 1.0)


def _check_nile(ds):
    # R: datasets::Nile; sum(Nile), sum(seq_along(Nile) * Nile); 1871 - 1970
    _assert_sums(ds.data["volume"], 91935, 4416548)
    assert_allclose(ds.data["year"], np.arange(1871, 1971), rtol=1e-12)


def _check_randhie(ds):
    columns = ["mdvis", "idp", "lpi", "fmde", "physlm", "disea", "hlthg",
               "hlthf", "hlthp"]
    src = pd.read_csv(_src("randhie", "randhie.csv"), usecols=columns + ["coins"])
    assert_allclose(ds.data[columns], src[columns], rtol=1e-12)
    # randhie.csv has six significant digits of lncoins
    assert_allclose(ds.data["lncoins"], np.log(src["coins"] + 1), rtol=1e-6)


def _check_scotland(ds):
    # The source names YES Var.42
    src = pd.read_csv(_src("scotland", "scotvote.csv"), sep=r"\s+")
    columns = ["Var.42", "CouncilTax", "PerClaimantFemale", "StdMortalityRatio",
               "Active", "GDP", "Percentage5to15"]
    assert_allclose(ds.data.iloc[:, :7], src[columns], rtol=1e-12)
    interaction = src["CouncilTax"] * src["PerClaimantFemale"]
    assert_allclose(ds.data["COUTAX_FEMALEUNEMP"], interaction, rtol=1e-12)


def _check_spector(ds):
    # No raw source. The Logit log-likelihood at the Stata 11 estimates
    # (statsmodels/discrete/tests/results/results_discrete.py, Spector.logit)
    # depends on every value. Stata stored GPA in single precision.
    params = np.array([2.82611297201, 0.0951576702557, 2.37868772835,
                       -13.0213483201])
    gpa = ds.data["GPA"].to_numpy().astype(np.float32).astype(float)
    exog = np.column_stack([gpa, ds.data[["TUCE", "PSI"]], np.ones(32)])
    index = exog @ params
    grade = ds.data["GRADE"].to_numpy()
    llf = np.sum(grade * index - np.log1p(np.exp(index)))
    assert_allclose(llf, -12.8896334653335, rtol=1e-12)
    _assert_sums(ds.data, [99.75, 702.0, 14.0, 11.0], [1654.06, 11751.0, 357.0, 240.0])


def _check_stackloss(ds):
    # R: datasets::stackloss; for stack.loss, Air.Flow, Water.Temp,
    # Acid.Conc.: sum(x) and sum(seq_along(x) * x)
    _assert_sums(ds.data, [368, 1269, 443, 1812], [3024, 13167, 4572, 19649])


def _check_star98(ds):
    # src/star.bi.dat has the district code, the 12 regressors in the order
    # of data (salary and spending in dollars) and four counts, of which the
    # last two are the number of students and the number above the median
    bi = pd.read_csv(_src("star98", "star.bi.dat"), sep=r"\s+", header=None)
    data = ds.data
    assert_allclose(data["NABOVE"], bi[16], rtol=1e-12)
    assert_allclose(data["NBELOW"], bi[15] - bi[16], rtol=1e-12)
    regressors = bi.iloc[:, 1:13].to_numpy()
    regressors[:, 6:8] /= 1000
    # star.bi.dat has seven significant digits
    assert_allclose(data.iloc[:, 2:14], regressors, rtol=1e-5)
    products = {
        "PERMINTE_AVYRSEXP": ["PERMINTE", "AVYRSEXP"],
        "PERMINTE_AVSAL": ["PERMINTE", "AVSALK"],
        "AVYRSEXP_AVSAL": ["AVYRSEXP", "AVSALK"],
        "PERSPEN_PTRATIO": ["PERSPENK", "PTRATIO"],
        "PERSPEN_PCTAF": ["PERSPENK", "PCTAF"],
        "PTRATIO_PCTAF": ["PTRATIO", "PCTAF"],
        "PERMINTE_AVYRSEXP_AVSAL": ["PERMINTE", "AVYRSEXP", "AVSALK"],
        "PERSPEN_PTRATIO_PCTAF": ["PERSPENK", "PTRATIO", "PCTAF"],
    }
    for name, factors in products.items():
        # star98.csv has eight significant digits
        assert_allclose(data[name], data[factors].prod(axis=1), rtol=1e-6)
    # The digits of star98.csv beyond those of the source. Pinned values.
    _assert_sums(
        data,
        [108418.0, 159193.0, 12547.192715, 1786.589627, 1707.952694,
         10422.618139, 4452.508287, 4318.924178, 17767.99828, 1309.053781,
         6806.66779, 10190.069556, 356.300387, 3518.40728, 63332.666248,
         266633.90449, 254434.6062, 29177.61401, 44612.42941, 226475.9978,
         3813335.7392, 982813.0926],
        [16713143.0, 23587176.0, 1883268.76151, 245565.297012,
         228462.661635, 1534274.263657, 611908.460832, 654023.285027,
         2693858.19157, 196592.462305, 1036018.33375, 1516620.48533,
         54630.117478, 588703.658604, 8679133.493312, 36532715.07351,
         38415218.7818, 4389452.24098, 6568805.63918, 33696696.2123,
         520593664.0948, 144703992.5672],
    )


def _check_statecrime(ds):
    # No independent source. Pinned values of statecrime.csv.
    assert len(ds.data.index) == 51
    _assert_sums(
        ds.data,
        [20985.6, 249.9, 4430.8, 706.6, 1284.5, 3976.4, 3094.18],
        [494953.9, 5879.3, 115497.4, 18183.7, 32317.4, 106833.7, 77084.8],
    )


def _check_strikes(ds):
    # R: data("StrikeDuration", package="AER"); for duration and uoutput:
    # sum(x) and sum(seq_along(x) * x). The 36th duration is 3 there, which
    # its documentation says is Greene's value, and 2 in Kennan (1985) and
    # here, so 1 and 36 are subtracted from the sums of duration.
    _assert_sums(
        ds.data,
        [2646 - 1, 0.68342999999999998],
        [77002 - 36, 28.894720000000003],
    )
    # iprod is constant within each of the nine years
    assert ds.data["iprod"].nunique() == 9


def _check_sunspots(ds):
    src = pd.read_csv(_src("sunspots", "sunspots_yearly.dat"), sep=r"\s+", header=None)
    assert_allclose(ds.data, src, rtol=1e-12)
    assert_allclose(ds.data["YEAR"], np.arange(1700, 2009), rtol=1e-12)


_CHECKS = {
    name[len("_check_"):]: func
    for name, func in globals().items()
    if name.startswith("_check_")
}


def test_checks_cover_all_datasets():
    assert sorted(_CHECKS) == DATASETS


@pytest.mark.parametrize("name", DATASETS)
def test_values(name):
    _CHECKS[name](_load(name))


def test_template_data(tmp_path, monkeypatch):
    # A new dataset starts as a copy of template_data.py next to its CSV
    # file. Pointing __file__ of the template at tmp_path runs its loaders
    # on a CSV file there.
    from statsmodels.datasets import template_data

    data = pd.DataFrame(
        {"y": [1.0, 2.0, 4.0], "x1": [3.0, 5.0, 7.0], "x2": [0.5, 0.25, 0.0]}
    )
    data.to_csv(tmp_path / "DatasetName.csv", index=False)
    monkeypatch.setattr(template_data, "__file__", str(tmp_path / "data.py"))
    for loader in (template_data.load, template_data.load_pandas):
        ds = loader()
        pd.testing.assert_frame_equal(ds.data, data)
        assert ds.names == ["y", "x1", "x2"]
        assert ds.endog_name == "y"
        assert ds.exog_name == ["x1", "x2"]
        pd.testing.assert_series_equal(ds.endog, data["y"])
        pd.testing.assert_frame_equal(ds.exog, data[["x1", "x2"]])
        assert _documented_attributes(loader) == set(ds) - {"raw_data"}
    for attr in ("COPYRIGHT", "TITLE", "SOURCE", "DESCRSHORT", "DESCRLONG"):
        assert getattr(template_data, attr).strip()
    for what in ("observations", "variables"):
        assert f"Number of {what}:" in template_data.NOTE
