import datetime as dt

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest
import scipy.stats

from statsmodels.iolib.table import SimpleTable
from statsmodels.stats import descriptivestats
from statsmodels.stats.descriptivestats import (
    PERCENTILES,
    Description,
    describe,
    nancount,
    nankurtosis,
    nanpercentile,
    nanptp,
    nanskewness,
    nanuss,
    sign_test,
)

pytestmark = [
    pytest.mark.filterwarnings(
        "ignore::DeprecationWarning:statsmodels.stats.descriptivestats"
    ),
    # scipy.stats.mode warns for an empty column in SciPy 1.14 and later
    pytest.mark.filterwarnings("error:One or more sample arguments is too small"),
]


@pytest.fixture
def df():
    a = np.random.RandomState(0).standard_normal(100)
    b = pd.Series(np.arange(100) % 10, dtype="category")
    return pd.DataFrame({"a": a, "b": b})


def test_sign_test_no_observation_differs_from_mu0():
    # When every observation ties with mu0 it is discarded, leaving no
    # observations, so the test is undefined. This used to surface as an
    # opaque "n must be an integer not less than 1" error raised from
    # scipy's binomtest rather than explaining the cause.
    with pytest.raises(ValueError, match="no observation differs from"):
        sign_test([5.0, 5.0, 5.0], mu0=5.0)

    # an empty sample hits the same degenerate case
    with pytest.raises(ValueError, match="no observation differs from"):
        sign_test([], mu0=0.0)


def test_sign_test_2d():
    x = [7.8, 6.6, 6.5, 7.4, 7.3, 7.0, 6.4, 7.1, 6.7, 7.6, 6.8]
    # a single column is the sample, as in test_sign_test (R's SIGN.test)
    for samp in [np.array(x)[:, None], pd.DataFrame({"x": x})]:
        M, p = sign_test(samp, mu0=6.5)
        assert_equal(M, 4)
        assert_almost_equal(p, 0.02148, 5)
    # several columns were pooled into one sample
    x2 = np.column_stack([x, x[::-1]])
    for samp in [x2, x2.T, x2[:, :, None], x2[:, None, :]]:
        with pytest.raises(ValueError, match="samp must be 1d or a 2d array"):
            sign_test(samp, mu0=6.5)


@pytest.mark.parametrize(
    "convert_mu0",
    [lambda m: m[:, None], lambda m: pd.DataFrame(m[:, None])],
    ids=["column", "frame"],
)
@pytest.mark.parametrize(
    "convert_samp",
    [lambda x: x, lambda x: x[:, None], lambda x: pd.DataFrame(x[:, None])],
    ids=["1d", "column", "frame"],
)
def test_sign_test_column_mu0(convert_samp, convert_mu0):
    # A column of mu0 has one value for each observation. It was broadcast to
    # an nobs by nobs comparison.
    rng = np.random.default_rng(5121)
    x = rng.standard_normal(30)
    mu0 = x + rng.standard_normal(30) + 0.5
    expected = sign_test(x - mu0)
    assert_equal(sign_test(convert_samp(x), mu0=convert_mu0(mu0)), expected)


def test_sign_test_column_mu0_wrong_length():
    with pytest.raises(ValueError, match="broadcast"):
        sign_test(np.arange(5.0), mu0=np.ones((3, 1)))


def test_sign_test():
    x = [7.8, 6.6, 6.5, 7.4, 7.3, 7.0, 6.4, 7.1, 6.7, 7.6, 6.8]
    M, p = sign_test(x, mu0=6.5)
    # from R SIGN.test(x, md=6.5)
    # from R
    assert_almost_equal(p, 0.02148, 5)
    # not from R, we use a different convention
    assert_equal(M, 4)


@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize(
    "func, reference",
    [
        (nancount, lambda v: v.shape[0]),
        (nanptp, lambda v: v.max() - v.min()),
        (nanuss, lambda v: (v**2).sum()),
        (nanpercentile, lambda v: np.percentile(v, PERCENTILES)),
        (nanskewness, scipy.stats.skew),
        # scipy's default, the excess kurtosis. Description's "kurtosis" is
        # the standardized 4th moment (not excess) instead.
        (nankurtosis, scipy.stats.kurtosis),
    ],
    ids=["count", "ptp", "uss", "percentile", "skewness", "kurtosis"],
)
def test_nan_helpers(func, reference, axis):
    x = np.random.default_rng(4170).standard_normal((12, 5))
    x[[0, 3, 3, 8, 11], [1, 1, 4, 2, 0]] = np.nan
    lines = x.T if axis == 0 else x
    expected = np.array([reference(line[~np.isnan(line)]) for line in lines])
    # nanpercentile puts the percentiles first
    expected = np.moveaxis(expected, 0, -1)
    # deprecated, but still working
    match = rf"{func.__name__} is deprecated and will be removed in statsmodels"
    with pytest.warns(FutureWarning, match=match):
        res = func(x, axis=axis)
    assert_allclose(np.asarray(res), expected, rtol=1e-12)


def test_deprecated_constants():
    match = r"QUANTILES is deprecated and will be removed in statsmodels 0\.18"
    with pytest.warns(FutureWarning, match=match):
        quantiles = descriptivestats.QUANTILES
    expected = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
    assert_allclose(quantiles, expected, rtol=1e-15)
    with pytest.warns(FutureWarning, match="MISSING is deprecated"):
        from statsmodels.stats.descriptivestats import MISSING
    keys = ["obs", "mean", "std", "max", "min", "ptp", "var", "skew", "uss"]
    assert list(MISSING) == keys + ["kurtosis", "percentiles"]
    x = np.array([[1.0, 2.0], [np.nan, 5.0], [4.0, -1.0]])
    assert_allclose(MISSING["mean"](x, axis=0), [2.5, 2.0], rtol=1e-15)
    with pytest.warns(FutureWarning, match="nanptp is deprecated"):
        assert_allclose(MISSING["ptp"](x), [3.0, 6.0], rtol=1e-15)
    with pytest.raises(AttributeError, match="has no attribute 'NOT_A_NAME'"):
        descriptivestats.NOT_A_NAME  # noqa: B018


def test_describe_removed():
    # Describe raised NotImplementedError since 0.14.0 and is removed.
    # Description and describe replace it.
    import statsmodels.stats.api as sms

    with pytest.raises(AttributeError, match="has no attribute 'Describe'"):
        descriptivestats.Describe  # noqa: B018
    assert "Describe" not in sms.__all__
    assert not hasattr(sms, "Describe")

data1 = np.array(
    [(1, 2, "a", "aa"), (2, 3, "b", "bb"), (2, 4, "b", "cc")],
    dtype=[
        ("alpha", float),
        ("beta", int),
        ("gamma", "|S1"),
        ("delta", "|S2"),
    ],
)
data2 = np.array([(1, 2), (2, 3), (2, 4)], dtype=[("alpha", float), ("beta", float)])


def test_description_exceptions():
    df = pd.DataFrame(
        {"a": np.empty(100), "b": pd.Series(np.arange(100) % 10)},
        dtype="category",
    )
    with pytest.raises(ValueError):
        Description(df, stats=["unknown"])
    with pytest.raises(ValueError):
        Description(df, alpha=-0.3)
    with pytest.raises(ValueError):
        Description(df, percentiles=[0, 100])
    with pytest.raises(ValueError):
        Description(df, percentiles=[10, 20, 30, 10])
    with pytest.raises(ValueError):
        Description(df, ntop=-3)
    with pytest.raises(ValueError):
        Description(df, numeric=False, categorical=False)


def test_description_error_messages():
    # "numericand categorical" and "top must be a non-negative integer" for
    # ntop = 0
    match = "Selecting numeric and categorical results in an empty DataFrame"
    with pytest.raises(ValueError, match=match):
        Description(pd.Series(list("abcab")))
    cat = pd.Series(list("abcab"), dtype="category")
    with pytest.raises(ValueError, match="ntop must be a positive integer"):
        Description(cat, ntop=0)


def test_description_basic(df):
    res = Description(df)
    assert isinstance(res.frame, pd.DataFrame)
    assert isinstance(res.numeric, pd.DataFrame)
    assert isinstance(res.categorical, pd.DataFrame)
    assert isinstance(res.summary(), SimpleTable)
    assert isinstance(res.summary().as_text(), str)
    assert "Descriptive" in str(res)

    res = Description(df.a)
    assert isinstance(res.frame, pd.DataFrame)
    assert isinstance(res.numeric, pd.DataFrame)
    assert isinstance(res.categorical, pd.DataFrame)
    assert isinstance(res.summary(), SimpleTable)
    assert isinstance(res.summary().as_text(), str)
    assert "Descriptive" in str(res)

    # the frame is computed when it is first used
    res = Description(df.b)
    assert isinstance(res.frame, pd.DataFrame)
    assert isinstance(res.numeric, pd.DataFrame)
    assert isinstance(res.categorical, pd.DataFrame)
    assert isinstance(res.summary(), SimpleTable)
    assert isinstance(res.summary().as_text(), str)
    assert "Descriptive" in str(res)


def test_description_closed_form():
    # Deviations from the mean 3 are -2, -1, -1, 0, 4, so the central moments
    # with divisor 5 are m2 = 22 / 5, m3 = 54 / 5 and m4 = 274 / 5
    x = pd.Series([1.0, 2.0, 2.0, 3.0, 7.0, np.nan])
    res = Description(x).frame[0]
    m2, m3, m4 = 22 / 5, 54 / 5, 274 / 5
    skew = m3 / m2**1.5
    kurt = m4 / m2**2
    std = np.sqrt(22 / 4)
    expected = {
        "nobs": 6,
        "missing": 1,
        "mean": 3.0,
        "std_err": std / np.sqrt(5),
        "upper_ci": 3.0 + 1.959963984540054 * std / np.sqrt(5),
        "lower_ci": 3.0 - 1.959963984540054 * std / np.sqrt(5),
        "std": std,
        "iqr": 1.0,
        "iqr_normal": 1.0 / 1.3489795003921634,
        "mad": 8 / 5,
        "mad_normal": 8 / 5 / np.sqrt(2 / np.pi),
        "coef_var": std / 3.0,
        "range": 6.0,
        "max": 7.0,
        "min": 1.0,
        "skew": skew,
        "kurtosis": kurt,
        "jarque_bera": 5 / 6 * (skew**2 + (kurt - 3) ** 2 / 4),
        "mode": 2.0,
        "mode_freq": 2 / 5,
        "median": 2.0,
        "25%": 2.0,
        "75%": 3.0,
        # linear interpolation between the order statistics 3 and 7
        "90%": 3.0 + 0.6 * 4.0,
    }
    for key, value in expected.items():
        assert_allclose(res[key], value, rtol=1e-12, err_msg=key)
    jb_pval = np.exp(-expected["jarque_bera"] / 2)  # chi2(2) survival function
    assert_allclose(res["jarque_bera_pval"], jb_pval, rtol=1e-12)


@pytest.mark.parametrize("use_t", [False, True])
def test_description_numeric_reference(use_t):
    rng = np.random.default_rng(91827)
    # the Poisson column has ties, so that its mode is not its minimum
    data = pd.DataFrame(
        {
            "normal": rng.standard_normal(40),
            "poisson": rng.poisson(3.0, size=40).astype(float),
        }
    )
    data.iloc[[3, 17, 29], 0] = np.nan
    data.iloc[[5], 1] = np.nan
    alpha = 0.1
    res = Description(data, alpha=alpha, use_t=use_t).frame
    for col in data:
        v = data[col].dropna().to_numpy()
        n = v.shape[0]
        mean = v.mean()
        std = v.std(ddof=1)
        q75, q25 = np.percentile(v, [75, 25])
        mad = np.abs(v - mean).mean()
        if use_t:
            q = scipy.stats.t.ppf(1 - alpha / 2, n - 1)
        else:
            q = scipy.stats.norm.ppf(1 - alpha / 2)
        jb = scipy.stats.jarque_bera(v)
        values, counts = np.unique(v, return_counts=True)
        expected = {
            "nobs": 40,
            "missing": 40 - n,
            "mean": mean,
            "std_err": scipy.stats.sem(v),
            "upper_ci": mean + q * std / np.sqrt(n),
            "lower_ci": mean - q * std / np.sqrt(n),
            "std": std,
            "iqr": q75 - q25,
            "iqr_normal": (q75 - q25) / (2 * scipy.stats.norm.ppf(0.75)),
            "mad": mad,
            "mad_normal": mad * np.sqrt(np.pi / 2),
            "coef_var": std / mean,
            "range": np.ptp(v),
            "max": v.max(),
            "min": v.min(),
            "skew": scipy.stats.skew(v),
            "kurtosis": scipy.stats.kurtosis(v, fisher=False),
            "jarque_bera": jb[0],
            "jarque_bera_pval": jb[1],
            "mode": values[np.argmax(counts)],
            "mode_freq": counts.max() / n,
            "median": np.median(v),
        }
        for pct in PERCENTILES:
            expected[f"{pct}%"] = np.percentile(v, pct)
        assert list(res.index) == list(expected)
        assert_allclose(res[col].astype(float), list(expected.values()),
                        rtol=1e-10, err_msg=col)


def test_odd_percentiles(df):
    percentiles = np.linspace(7.0, 93.0, 13)
    res = Description(df, percentiles=percentiles)
    stats = [
        "nobs",
        "missing",
        "mean",
        "std_err",
        "upper_ci",
        "lower_ci",
        "std",
        "iqr",
        "iqr_normal",
        "mad",
        "mad_normal",
        "coef_var",
        "range",
        "max",
        "min",
        "skew",
        "kurtosis",
        "jarque_bera",
        "jarque_bera_pval",
        "mode",
        "mode_freq",
        "median",
        "distinct",
        "top_1",
        "top_2",
        "top_3",
        "top_4",
        "top_5",
        "freq_1",
        "freq_2",
        "freq_3",
        "freq_4",
        "freq_5",
        "7.0%",
        "14.2%",
        "21.3%",
        "28.5%",
        "35.7%",
        "42.8%",
        "50.0%",
        "57.2%",
        "64.3%",
        "71.5%",
        "78.7%",
        "85.8%",
        "93.0%",
    ]
    assert_equal(res.frame.index.tolist(), stats)


@pytest.mark.parametrize(
    "percentiles, labels",
    [
        ([29, 50], ["29%", "50%"]),
        ([12.5, 50], ["12.5%", "50.0%"]),
        ([1.25, 2.5], ["1.25%", "2.50%"]),
        ([33.3, 66.7], ["33.3%", "66.7%"]),
        ([10, 10.04], ["10.00%", "10.04%"]),
        ([100 / 3, 50], ["33.3%", "50.0%"]),
        ([100 / 3, 33.34], ["33.33%", "33.34%"]),
        ([99.9, 99.99, 99.999], ["99.900%", "99.990%", "99.999%"]),
        ([12.3456, 50], ["12.3456%", "50.0000%"]),
        ([99.99999, 50], ["50.00000%", "99.99999%"]),
        ([1e-5, 50], ["0.00001%", "50.00000%"]),
    ],
)
def test_percentile_labels(percentiles, labels):
    res = Description(pd.Series(np.arange(100.0)), percentiles=percentiles)
    assert_equal(res.frame.index[-len(labels) :].tolist(), labels)


@pytest.mark.parametrize("numeric", [True, False])
@pytest.mark.parametrize("percentiles", [[np.nan], [np.nan, 50.0]])
def test_percentiles_nan(percentiles, numeric):
    # NaN passed the range check. For data without a numeric column nothing
    # else rejected it, and the search for labels then never ended.
    if numeric:
        data = pd.Series(np.arange(10.0))
    else:
        data = pd.DataFrame({"c": pd.Series(list("abcab")).astype("category")})
    with pytest.raises(ValueError, match="strictly between 0 and 100"):
        Description(data, percentiles=percentiles)


@pytest.mark.parametrize(
    "data, kwargs, match",
    [
        (pd.Series(np.arange(5.0)), {"numeric": False}, "Selecting categorical"),
        (
            pd.Series(list("abcab"), dtype="category"),
            {"categorical": False},
            "Selecting numeric",
        ),
        # object columns are neither numeric nor categorical
        (pd.Series(list("abcab")), {}, "results in an empty DataFrame"),
    ],
    ids=["numeric-false", "categorical-false", "object"],
)
def test_description_no_columns_selected(data, kwargs, match):
    with pytest.raises(ValueError, match=match):
        Description(data, **kwargs)


@pytest.mark.parametrize("dtype", [bool, "boolean"])
def test_description_bool_columns(dtype):
    # bool columns are 0/1 numeric data. They were dropped, and data with only
    # bool columns raised.
    x = np.arange(40) % 3 == 0
    data = pd.DataFrame({"a": x, "b": ~x}, dtype=dtype)
    expected = Description(data.astype(float)).frame
    pd.testing.assert_frame_equal(Description(data).frame, expected)
    assert (data.dtypes == dtype).all()
    data["c"] = np.linspace(0.0, 1.0, 40)
    res = Description(data).frame
    assert list(res.columns) == ["a", "b", "c"]
    assert_allclose(res.loc["mean", "a"], x.mean(), rtol=1e-14)


def test_large_ntop(df):
    res = Description(df, ntop=15)
    assert "top_15" in res.frame.index


@pytest.mark.parametrize("kind", ["timestamp", "interval", "tuple"])
def test_summary_categories_not_numbers(kind):
    # summary formatted every value that is not a str as a number, so that
    # categories such as Timestamps, Intervals (pd.cut) or tuples raised
    if kind == "timestamp":
        dates = ["2000-01-02", "2000-01-01", "2000-01-02"]
        data = pd.Series(pd.to_datetime(dates)).astype("category")
    elif kind == "interval":
        data = pd.cut(pd.Series([1.0, 5.0, 2.0]), [0, 3, 6])
    else:
        data = pd.Series([("a", 1), ("b", 2), ("a", 1)]).astype("category")
    res = Description(data)
    lines = str(res).splitlines()
    top_1 = next(line for line in lines if line.startswith("top_1"))
    assert top_1.split(None, 1)[1].strip() == str(res.frame.loc["top_1", 0])
    freq_1 = next(line for line in lines if line.startswith("freq_1"))
    assert freq_1.split()[1] == "0.6667"


def test_summary_bool_categories():
    # bool categories were printed as numbers, 1 and 0
    data = pd.DataFrame(
        {
            "a": pd.Series([True, False, True, None], dtype="category"),
            "b": pd.Series([False, True, False, False], dtype="boolean").astype(
                "category"
            ),
        }
    )
    res = Description(data)
    assert res.frame.loc["top_1", "a"] is True
    rows = {}
    for line in str(res).splitlines():
        words = line.split()
        if words and words[0] in ("nobs", "top_1", "top_2", "freq_1"):
            rows[words[0]] = words[1:]
    assert rows["nobs"] == ["4", "4"]
    assert rows["top_1"] == ["True", "False"]
    assert rows["top_2"] == ["False", "True"]
    assert rows["freq_1"] == ["0.6667", "0.75"]


def test_categorical_ntop_freq_length():
    # The categorical `freq` rows used a hardcoded 5 instead of `ntop`, so a
    # categorical column with at least `ntop` distinct values raised a
    # ValueError ("Length of values (5) does not match length of index") for
    # any ntop != 5.
    s = pd.Series(list("aabbccddee")).astype("category")  # 5 distinct values
    res = Description(pd.DataFrame({"x": s}), ntop=3)
    assert "freq_1" in res.frame.index
    for i in range(1, 4):
        assert f"freq_{i}" in res.frame.index
    # frequencies are relative; each of the 5 categories occurs 2/10 of the time
    assert res.frame.loc["freq_1", "x"] == pytest.approx(0.2)


def test_description_categorical_values():
    # counts 3, 2 and 1 among the 6 non-missing values
    data = pd.Series(list("bcabab") + [None], dtype="category")
    res = Description(data, ntop=4).frame[0]
    assert res["nobs"] == 7
    assert res["missing"] == 1
    assert res["distinct"] == 3
    assert list(res[[f"top_{i}" for i in range(1, 5)]]) == ["b", "a", "c", None]
    freq = res[[f"freq_{i}" for i in range(1, 5)]].astype(float)
    assert_allclose(freq, [3 / 6, 2 / 6, 1 / 6, np.nan], rtol=1e-14)


def test_use_t(df):
    res = Description(df)
    res_t = Description(df, use_t=True)
    assert res_t.frame.a.lower_ci < res.frame.a.lower_ci
    assert res_t.frame.a.upper_ci > res.frame.a.upper_ci


@pytest.mark.parametrize("percentiles", [False, True])
def test_description_stats_order(percentiles):
    # The rows follow the order in stats. Numeric data without "percentiles"
    # kept the default order.
    x = pd.Series([1.0, 2.0, 2.0, 3.0, 7.0])
    stats = ["std", "max", "mode", "mean", "ci", "missing"]
    pct = ["percentiles"] if percentiles else []
    res = Description(x, stats=stats + pct, percentiles=[25, 75])
    index = ["std", "max", "mode", "mode_freq", "mean", "upper_ci", "lower_ci"]
    index += ["missing"] + (["25%", "75%"] if percentiles else [])
    std = np.sqrt(22 / 4)
    half = scipy.stats.norm.ppf(0.975) * std / np.sqrt(5)
    expected = [std, 7.0, 2.0, 2 / 5, 3.0, 3.0 + half, 3.0 - half, 0.0]
    expected += [2.0, 3.0] if percentiles else []
    for frame in [res.frame, res.numeric]:
        assert list(frame.index) == index
        np.testing.assert_allclose(frame[0].astype(float), expected, rtol=1e-13)


SPECIAL = (
    ("ci", ("lower_ci", "upper_ci")),
    ("jarque_bera", ("jarque_bera", "jarque_bera_pval")),
    ("mode", ("mode", "mode_freq")),
    ("top", tuple([f"top_{i}" for i in range(1, 6)])),
    ("freq", tuple([f"freq_{i}" for i in range(1, 6)])),
)


@pytest.mark.parametrize("stat", SPECIAL, ids=[s[0] for s in SPECIAL])
def test_special_stats(df, stat):
    all_stats = list(Description.default_statistics)
    all_stats.remove(stat[0])
    res = Description(df, stats=all_stats)
    for val in stat[1]:
        assert val not in res.frame.index


def test_description_without_percentiles():
    x = pd.Series([1.0, 2.0, 2.0, 3.0, 7.0])
    res = Description(x, stats=["missing", "mean", "std"]).frame
    assert list(res.index) == ["missing", "mean", "std"]
    assert_allclose(res[0], [0.0, 3.0, np.sqrt(22 / 4)], rtol=1e-14)


def test_description_stats_str():
    # A str is a single statistic. "mean" was iterated by character and
    # raised "m, e, a, n are not known statistics".
    x = pd.Series([1.0, 2.0, 2.0, 3.0, 7.0])
    res = Description(x, stats="mean").frame
    assert list(res.index) == ["mean"]
    assert_allclose(res[0], [3.0], rtol=1e-14)
    pd.testing.assert_frame_equal(describe(x, "ci"), describe(x, ["ci"]))
    assert list(describe(x, "ci").index) == ["upper_ci", "lower_ci"]
    cat = pd.Series(list("abcab"), dtype="category")
    pd.testing.assert_frame_equal(describe(cat, "top", ntop=2),
                                  describe(cat, ["top"], ntop=2))
    with pytest.raises(ValueError, match=r"^means are not known statistics"):
        Description(x, stats="means")


def test_empty_columns(df):
    # Do not modify original df
    df_orig = df.copy()
    df = df_orig.copy()
    df["c"] = np.nan
    res = Description(df)
    dropped = res.frame.c.dropna()
    assert dropped.shape[0] == 2
    assert "missing" in dropped
    assert "nobs" in dropped

    df = df_orig.copy()
    df["c"] = np.nan
    res = Description(df.c)
    dropped = res.frame.dropna()
    assert dropped.shape[0] == 2


def test_description_unused_categories():
    # Unused categories were counted as distinct and listed among the top
    # categories with a frequency of 0 (nan if every value is missing)
    data = pd.DataFrame(
        {
            "x": pd.Categorical(list("babcab"), categories=list("dcba")),
            "y": pd.Categorical([None] * 6, categories=["a"]),
        }
    )
    res = Description(data, ntop=4).frame
    top = [f"top_{i}" for i in range(1, 5)]
    freq = [f"freq_{i}" for i in range(1, 5)]
    assert res.loc["distinct", "x"] == 3
    assert list(res.loc[top, "x"]) == ["b", "a", "c", None]
    np.testing.assert_allclose(
        res.loc[freq, "x"].astype(float), [3 / 6, 2 / 6, 1 / 6, np.nan], rtol=1e-14
    )
    assert res.loc["distinct", "y"] == 0
    assert list(res.loc[top, "y"]) == [None] * 4
    assert res.loc[freq, "y"].isna().all()
    # the same as for the categoricals without the unused categories
    used = data.apply(lambda c: c.cat.remove_unused_categories())
    pd.testing.assert_frame_equal(res, Description(used, ntop=4).frame)


@pytest.mark.parametrize(
    "data",
    [
        pd.DataFrame({"a": pd.Series([], dtype="float64")}),
        pd.DataFrame({"a": pd.Series([], dtype="category")}),
        pd.DataFrame(
            {
                "a": pd.Series([], dtype="float64"),
                "b": pd.Series([], dtype="category"),
            }
        ),
    ],
    ids=["numeric", "categorical", "mixed"],
)
def test_empty_rows(data):
    # GH#9891: describe on a 0-row input used to raise an unhelpful error
    # from deep inside pandas/numpy (ValueError for numeric columns, KeyError
    # for categorical ones) instead of returning an empty/NaN summary.
    res = describe(data)
    assert isinstance(res, pd.DataFrame)
    assert list(res.columns) == list(data.columns)
    # No observations in any column
    assert (res.loc["nobs"] == 0).all()
    assert (res.loc["missing"] == 0).all()
    # Undefined numeric statistics are NaN rather than raising
    if "a" in data.select_dtypes("number").columns:
        assert np.isnan(res.loc["mean", "a"])
        assert np.isnan(res.loc["std", "a"])
    # Description.frame agrees with the describe convenience wrapper
    pd.testing.assert_frame_equal(res, Description(data).frame)


def test_description_categorical_array_like():
    # array_like data was converted to float to check its dimension, so a
    # pandas Categorical raised "could not convert string to float"
    cat = pd.Categorical(list("bcabab"))
    res = describe(cat)
    pd.testing.assert_frame_equal(res, describe(pd.Series(cat)))
    assert res.loc["distinct", 0] == 3
    assert list(res.loc[["top_1", "top_2", "top_3"], 0]) == ["b", "a", "c"]
    # strings are neither numeric nor categorical
    with pytest.raises(ValueError, match="results in an empty DataFrame"):
        describe(["a", "b", "a"])


@pytest.mark.skipif(not hasattr(pd, "NA"), reason="Must support NA")
def test_extension_types(df):
    # Do not modify original df
    df = df.copy()
    df["c"] = pd.Series(np.arange(100.0))
    df["d"] = pd.Series(np.arange(100), dtype=pd.Int64Dtype())
    df.loc[df.index[::2], "c"] = np.nan
    df.loc[df.index[::2], "d"] = pd.NA
    res = Description(df)
    np.testing.assert_allclose(res.frame.c, res.frame.d)


def test_extension_types_no_missing():
    x = np.arange(20) % 7
    df = pd.DataFrame({"int": pd.Series(x, dtype="Int64"), "float": x * 1.0})
    res = Description(df).frame.astype(float)
    assert_allclose(res["int"], res["float"], rtol=1e-14)
    assert_allclose(res.loc["mean", "int"], x.mean(), rtol=1e-14)


def test_std_err(df):
    """
    Test the standard error of the mean matches result from scipy.stats.sem
    """
    np.testing.assert_allclose(
        Description(df["a"]).frame.loc["std_err"], scipy.stats.sem(df["a"])
    )


def test_std_err_float32():
    # float32 data raised a TypeError with pandas 3, which does not set the
    # double standard errors in the float32 standard deviations
    x = np.random.default_rng(1218).standard_normal(50).astype(np.float32)
    res = Description(x).frame
    # pandas computes the standard deviation of float32 data in float32
    assert_allclose(
        res.loc["std_err"].to_numpy(dtype=float),
        scipy.stats.sem(x.astype(np.float64)),
        rtol=1e-5,
    )


@pytest.mark.parametrize(
    "form", ["ndarray", "list", "tuple", "int", "column", "2d", "2d-list"]
)
def test_description_array_like(form):
    # array_like input is described as the Series or DataFrame it converts to
    rng = np.random.default_rng(2718)
    x = rng.standard_normal(20)
    x2 = rng.standard_normal((20, 2))
    ints = rng.integers(0, 10, size=20)
    data, expected = {
        "ndarray": (x, pd.Series(x)),
        "list": (list(x), pd.Series(x)),
        "tuple": (tuple(x), pd.Series(x)),
        "int": (ints, pd.Series(ints)),
        "column": (x[:, None], pd.DataFrame(x[:, None])),
        "2d": (x2, pd.DataFrame(x2)),
        "2d-list": (x2.tolist(), pd.DataFrame(x2)),
    }[form]
    pd.testing.assert_frame_equal(describe(data), describe(expected))


def test_describe(df):
    pd.testing.assert_frame_equal(describe(df), Description(df).frame)


@pytest.mark.parametrize(
    "convert",
    [
        lambda x: x[None, :],
        lambda x: x[None, :].tolist(),
        lambda x: pd.DataFrame(x[None, :]),
    ],
    ids=["array", "list", "frame"],
)
@pytest.mark.parametrize("mu0", [6.5, np.full((1, 11), 6.5), np.full(11, 6.5)])
def test_sign_test_single_row_warns(convert, mu0):
    x = np.array([7.8, 6.6, 6.5, 7.4, 7.3, 7.0, 6.4, 7.1, 6.7, 7.6, 6.8])
    with pytest.warns(FutureWarning, match="will raise a ValueError"):
        M, p = sign_test(convert(x), mu0=mu0)
    assert_equal((M, p), sign_test(x, mu0=6.5))


def test_sign_test_single_row_column_mu0_raises():
    # a column of mu0 values is not paired with a row
    x = np.arange(5.0)
    with pytest.raises(ValueError, match="samp must be 1d or a 2d array"):
        sign_test(x[None, :], mu0=x[:, None])


_DAYS = np.arange(-4, 16)
_DATES = np.datetime64("2020-01-10") + _DAYS.astype("timedelta64[D]")


@pytest.mark.parametrize(
    "samp, mu0",
    [
        (_DATES, np.datetime64("2020-01-10")),
        (_DATES, dt.date(2020, 1, 10)),
        (pd.Series(_DATES), pd.Timestamp("2020-01-10")),
        (_DATES, np.full(20, np.datetime64("2020-01-10"))),
        (_DAYS.astype("timedelta64[D]"), np.timedelta64(0, "D")),
        (pd.Series(_DAYS.astype("timedelta64[s]")), pd.Timedelta(0)),
        (_DAYS.astype("timedelta64[s]")[None, :], np.timedelta64(0, "s")),
    ],
)
def test_sign_test_datetime_warns(samp, mu0):
    with pytest.warns(FutureWarning) as record:
        M, p = sign_test(samp, mu0=mu0)
    assert any("will raise a TypeError" in str(w.message) for w in record)
    assert_equal((M, p), sign_test(_DAYS, mu0=0))
