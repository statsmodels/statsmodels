from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy.stats import chi2

from statsmodels import option_context
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.duration.survfunc import (
    CumIncidenceRight,
    SurvfuncRight,
    plot_survfunc,
    survdiff,
)
from statsmodels.tools.sm_exceptions import LabelMatchingWarning

try:
    import matplotlib.pyplot as plt
except ImportError:
    pass


"""
library(survival)
ti1 = c(3, 1, 2, 3, 2, 1, 5, 3)
st1 = c(0, 1, 1, 1, 0, 0, 1, 0)
ti2 = c(1, 1, 2, 3, 7, 1, 5, 3, 9)
st2 = c(0, 1, 0, 0, 1, 0, 1, 0, 1)

ti = c(ti1, ti2)
st = c(st1, st2)
ix = c(rep(1, length(ti1)), rep(2, length(ti2)))
sd = survdiff(Surv(ti, st) ~ ix)
"""

ti1 = np.r_[3, 1, 2, 3, 2, 1, 5, 3]
st1 = np.r_[0, 1, 1, 1, 0, 0, 1, 0]
times1 = np.r_[1, 2, 3, 5]
surv_prob1 = np.r_[0.8750000, 0.7291667, 0.5468750, 0.0000000]
surv_prob_se1 = np.r_[0.1169268, 0.1649762, 0.2005800, np.nan]
n_risk1 = np.r_[8, 6, 4, 1]
n_events1 = np.r_[1.0, 1.0, 1.0, 1.0]

ti2 = np.r_[1, 1, 2, 3, 7, 1, 5, 3, 9]
st2 = np.r_[0, 1, 0, 0, 1, 0, 1, 0, 1]
times2 = np.r_[1, 5, 7, 9]
surv_prob2 = np.r_[0.8888889, 0.5925926, 0.2962963, 0.0000000]
surv_prob_se2 = np.r_[0.1047566, 0.2518034, 0.2444320, np.nan]
n_risk2 = np.r_[9, 3, 2, 1]
n_events2 = np.r_[1.0, 1.0, 1.0, 1.0]

cur_dir = Path(__file__).resolve().parent
fp = Path(cur_dir).joinpath("results", "bmt.csv")
bmt = pd.read_csv(fp)


@pytest.fixture(scope="module")
def r_results():
    # Written by results/generate_results_survfunc.R
    res = pd.read_csv(cur_dir / "results" / "survfunc_r.csv")
    return {name: g["value"].to_numpy() for name, g in res.groupby("name")}


def test_survfunc1():
    # Test where all times have at least 1 event.

    sr = SurvfuncRight(ti1, st1)
    assert_allclose(sr.surv_prob, surv_prob1, atol=1e-5, rtol=1e-5)
    assert_allclose(sr.surv_prob_se, surv_prob_se1, atol=1e-5, rtol=1e-5)
    assert_allclose(sr.surv_times, times1)
    assert_allclose(sr.n_risk, n_risk1)
    assert_allclose(sr.n_events, n_events1)

    df = sr.summary()
    assert list(df.index) == list(sr.surv_times)
    assert_allclose(df["Surv prob"].values, sr.surv_prob)
    assert_allclose(df["Surv prob SE"].values, sr.surv_prob_se)
    assert_allclose(df["num at risk"].values, sr.n_risk)
    assert_allclose(df["num events"].values, sr.n_events)

    # quantile(p): first time where the survival curve drops below 1-p.
    # The curve is 0.875, 0.7292, 0.5469, 0 at the times 1, 2, 3, 5.
    for p, expected in {0.1: 1, 0.2: 2, 0.4: 3, 0.5: 5, 0.9: 5}.items():
        assert sr.quantile(p) == expected

    # p beyond the lowest observed survival probability: no such time
    p_beyond = 1 - sr.surv_prob.min() + 0.01
    assert np.isnan(sr.quantile(p_beyond))


def test_survfunc2():
    # Test where some times have no events.

    sr = SurvfuncRight(ti2, st2)
    assert_allclose(sr.surv_prob, surv_prob2, atol=1e-5, rtol=1e-5)
    assert_allclose(sr.surv_prob_se, surv_prob_se2, atol=1e-5, rtol=1e-5)
    assert_allclose(sr.surv_times, times2)
    assert_allclose(sr.n_risk, n_risk2)
    assert_allclose(sr.n_events, n_events2)


def test_api():
    import statsmodels.api as sm
    from statsmodels.duration import api
    from statsmodels.duration.hazard_regression import PHReg

    assert api.PHReg is PHReg
    assert sm.PHReg is PHReg
    assert api.SurvfuncRight is SurvfuncRight
    assert sm.SurvfuncRight is SurvfuncRight
    assert api.CumIncidenceRight is CumIncidenceRight
    assert api.survdiff is survdiff
    assert sorted(api.__all__) == [
        "CumIncidenceRight", "PHReg", "SurvfuncRight", "survdiff"
    ]


_x3 = np.arange(6.0).reshape(3, 2)


@pytest.mark.parametrize(
    "cls, args, kwds, match",
    [
        (SurvfuncRight, ([1, 2, 3], [1, 0]), {}, "time and status"),
        (CumIncidenceRight, ([1, 2, 3], [1, 0]), {}, "time and status"),
        (SurvfuncRight, ([1, 2, 3], [1, 0, 1]), {"entry": [0, 0]}, "same length"),
        (
            SurvfuncRight,
            (np.r_[1, 2, 3], np.r_[1, 0, 1]),
            {"entry": np.r_[0, 2, 1]},
            "Entry times must not occur on or after",
        ),
        (
            SurvfuncRight,
            ([1, 2, 3], [1, 0, 1]),
            {"freq_weights": [1, 2]},
            "weights, time and status",
        ),
        (
            CumIncidenceRight,
            ([1, 2, 3], [1, 0, 2]),
            {"freq_weights": [1, 2]},
            "weights, time and status",
        ),
        (SurvfuncRight, ([1, 2], [1, 0]), {"exog": _x3}, "the rows of exog"),
        (
            SurvfuncRight,
            ([1, 2, 3], [1, 0, 1]),
            {"exog": _x3, "entry": [0, 0, 0]},
            "exog and entry cannot both",
        ),
        (SurvfuncRight, ([1, 2, 3], [1, 0, 1]), {"kernel": "gauss"}, "kernel"),
        (CumIncidenceRight, ([1, 2, 3], [1, 0, 2]), {"kernel": "gauss"}, "kernel"),
    ],
)
def test_invalid_arguments(cls, args, kwds, match):
    with pytest.raises(ValueError, match=match):
        cls(*args, **kwds)


def test_survdiff_basic():

    # Constants taken from R, code above
    ti = np.concatenate((ti1, ti2))
    st = np.concatenate((st1, st2))
    groups = np.ones(len(ti))
    groups[0 : len(ti1)] = 0
    z, p = survdiff(ti, st, groups)
    assert_allclose(z, 2.14673, atol=1e-4, rtol=1e-4)
    assert_allclose(p, 0.14287, atol=1e-4, rtol=1e-4)


def test_survdiff_invalid_weight_type():
    ti = np.concatenate((ti1, ti2))
    st = np.concatenate((st1, st2))
    groups = np.r_[np.zeros(len(ti1)), np.ones(len(ti2))]
    with pytest.raises(ValueError, match="requires specification of fh_p"):
        survdiff(ti, st, groups, weight_type="fh")
    with pytest.raises(ValueError, match="weight_type must be one of"):
        survdiff(ti, st, groups, weight_type="peto")
    for weight_type in [1, False, b"gb"]:
        with pytest.raises(TypeError, match="weight_type must be a string"):
            survdiff(ti, st, groups, weight_type=weight_type)
    # weight_type is not case sensitive
    z, p = survdiff(ti, st, groups, weight_type="GB")
    assert_allclose([z, p], survdiff(ti, st, groups, weight_type="gb"), rtol=1e-12)


def test_simultaneous_cb():

    # Reference values: Klein and Moeschberger (2003), eqs. 4.4.4-4.4.5,
    # n = 38, k = 1.3581; they agree with the Hall-Wellner helper
    # functions of the R package km.ci at k = 1.3581.

    df = bmt.loc[bmt["Group"] == "ALL", :]
    sf = SurvfuncRight(df["T"], df["Status"])
    lcb1, ucb1 = sf.simultaneous_cb(transform="log")
    lcb2, ucb2 = sf.simultaneous_cb(transform="arcsin")

    ti = sf.surv_times.tolist()
    ix = [ti.index(x) for x in (110, 122, 129, 172)]
    assert_allclose(lcb1[ix], np.r_[0.4631510444, 0.4435539365, 0.4288155411, 0.4120798226])
    assert_allclose(ucb1[ix], np.r_[0.9299736078, 0.8916180109, 0.8711562469, 0.8500641135])

    assert_allclose(lcb2[ix], np.r_[0.5384788593, 0.4965766434, 0.47442075, 0.4517477403])
    assert_allclose(ucb2[ix], np.r_[0.9579692632, 0.9190485398, 0.8979194877, 0.8760606392])

    with pytest.raises(ValueError, match="method"):
        sf.simultaneous_cb(method="not-a-method")
    with pytest.raises(ValueError, match="transform"):
        sf.simultaneous_cb(transform="not-a-transform")


def test_simultaneous_cb_uses_total_sample_size():
    # Hall-Wellner band: the factor n**(-1/2) * (1 + n * sigma_S**2(t)) uses
    # the total sample size n.  Using the number at risk instead makes the
    # band too wide early and too narrow in the tail (about 87% simultaneous
    # coverage instead of 95% for n=100 uncensored exponential data).
    df = bmt.loc[bmt["Group"] == "ALL", :]
    sf = SurvfuncRight(df["T"], df["Status"])
    ix = sf.surv_times.tolist().index(466)
    lcb, ucb = sf.simultaneous_cb(transform="log")
    assert_allclose([lcb[ix], ucb[ix]], [0.2404046938, 0.6655467336], rtol=1e-7)
    lcb, ucb = sf.simultaneous_cb(transform="arcsin")
    assert_allclose([lcb[ix], ucb[ix]], [0.2545953816, 0.6855519801], rtol=1e-7)
    # The critical value of the band is only available for alpha = 0.05
    with pytest.raises(ValueError, match=r"alpha must be set to 0\.05"):
        sf.simultaneous_cb(alpha=0.1)


@pytest.mark.parametrize("transform", ["log", "arcsin"])
def test_simultaneous_cb_freq_weights_equal_expanded_data(transform):
    rng = np.random.default_rng(10649)
    time = rng.integers(1, 30, size=40).astype(np.float64)
    status = rng.integers(0, 2, size=40)
    status[:5] = 1
    weights = rng.integers(1, 5, size=40)
    # np.repeat needs counts that cast safely to intp (int32 on Pyodide)
    counts = weights.astype(np.intp)

    sf_w = SurvfuncRight(time, status, freq_weights=weights)
    sf_x = SurvfuncRight(np.repeat(time, counts), np.repeat(status, counts))
    assert_allclose(sf_w.surv_times, sf_x.surv_times)

    lcb_w, ucb_w = sf_w.simultaneous_cb(transform=transform)
    lcb_x, ucb_x = sf_x.simultaneous_cb(transform=transform)
    assert_allclose(lcb_w, lcb_x, rtol=1e-12, atol=1e-14)
    assert_allclose(ucb_w, ucb_x, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("n", [8, 10, 12, 18, 24])
def test_quantile_exact_tie_does_not_depend_on_rounding(n):
    # n uncensored distinct times 1..n: S(n/2) is exactly 1/2, so the first
    # time with S(t) < 1/2 (strict, as documented) is n/2 + 1.  Before the
    # fix, rounding of exp(cumsum(log(...))) returned n/2 for n = 12 and 18.
    tm = np.arange(1, n + 1, dtype=float)
    sf = SurvfuncRight(tm, np.ones(n))
    assert sf.quantile(0.5) == n / 2 + 1
    if n % 4 == 0:
        assert sf.quantile(0.25) == n / 4 + 1
        assert sf.quantile(0.75) == 3 * n / 4 + 1
    # duplicating every subject leaves the curve unchanged
    sf2 = SurvfuncRight(np.repeat(tm, 2), np.ones(2 * n))
    assert sf2.quantile(0.5) == sf.quantile(0.5)


# The expected values below are the first event time with S(t) < 1 - p,
# computed with exact rational arithmetic (fractions.Fraction) for the
# Kaplan-Meier product, and checked by hand as described in the comments.
# The estimate is exactly 1 - p at the event time before the expected time.
# In R, quantile(survfit(...), p, conf.int=FALSE) (survival 3.8-6) returns the
# midpoint of the two times at an exact tie, which is not used here.
tie_cases = {
    # Events at 1, ..., 6 with 12, ..., 7 at risk: S(6) = 6/12 = 1/2.
    # S(8) = 1/2 * 4/5 = 2/5.  S(3) = 9/12 = 3/4 and S(4) = 8/12.
    "censored-p50": (
        np.arange(1.0, 13.0),
        [1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1],
        None,
        0.5,
        8,
    ),
    "censored-p25": (
        np.arange(1.0, 13.0),
        [1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1],
        None,
        0.25,
        4,
    ),
    # 8 at risk at time 1: S(1) = 7/8.  At time 2, 7 at risk with 3 events:
    # S(2) = 7/8 * 4/7 = 1/2.  At time 3, 4 at risk: S(3) = 1/2 * 3/4 = 3/8.
    "weighted": ([1.0, 2.0, 3.0, 4.0], [1, 1, 1, 1], [1, 3, 1, 3], 0.5, 3),
    # S(t) = (10 - t) / 10 and 1 - p = 1/10 for p = 0.9
    "decimal-p": (np.arange(1.0, 11.0), np.ones(10), None, 0.9, 10),
    # S(1) = 1/2 and the single later observation is censored: the curve
    # equals 1 - p but never gets below it.
    "never-below": ([1.0, 2.0], [1, 0], None, 0.5, np.nan),
}


@pytest.mark.parametrize("case", list(tie_cases))
def test_quantile_exact_tie_censoring_weights(case):
    time, status, weights, p, expected = tie_cases[case]
    sf = SurvfuncRight(time, status, freq_weights=weights)
    q = sf.quantile(p)
    if np.isnan(expected):
        assert np.isnan(q)
    else:
        assert q == expected


@pytest.mark.parametrize("method", ["cloglog", "linear", "log", "logit", "asinsqrt"])
def test_quantile_ci_empty(method):
    # 90 of 100 fail at time 1, the others are censored at time 2, so the
    # survival function is 0.1 with standard error sqrt(0.1 * 0.9 / 100) =
    # 0.03 after time 1. The median is 1, but no survival probability is
    # within 1.96 standard errors of 0.5, so the confidence interval of the
    # median, which inverts these tests, is empty.
    time = np.r_[np.ones(90), np.full(10, 2.0)]
    status = np.r_[np.ones(90), np.zeros(10)]
    sf = SurvfuncRight(time, status)
    assert_allclose(sf.surv_prob, [0.1], rtol=1e-12)
    assert_allclose(sf.surv_prob_se, [0.03], rtol=1e-12)
    assert_allclose(sf.quantile(0.5), 1.0, rtol=1e-12)
    lb, ub = sf.quantile_ci(0.5, method=method)
    assert np.isnan(lb)
    assert np.isnan(ub)
    # The interval for the 0.9 quantile contains the only failure time and
    # is unbounded above
    lb, ub = sf.quantile_ci(0.9, method=method)
    assert_allclose(lb, 1.0, rtol=1e-12)
    assert np.isposinf(ub)


def test_bmt():
    # All tests against SAS
    # Results taken from here:
    # http://support.sas.com/documentation/cdl/en/statug/68162/HTML/default/viewer.htm#statug_lifetest_details03.htm

    # Confidence intervals for 25% percentile of the survival
    # distribution (for "ALL" subjects), taken from the SAS web site
    cb = {
        "linear": [107, 276],
        "cloglog": [86, 230],
        "log": [107, 332],
        "asinsqrt": [104, 276],
        "logit": [104, 230],
    }

    dfa = bmt[bmt.Group == "ALL"]

    cur_dir = Path(__file__).resolve().parent
    fp = Path(cur_dir).joinpath("results", "bmt_results.csv")
    rslt = pd.read_csv(fp)

    sf = SurvfuncRight(dfa["T"].values, dfa.Status.values)

    assert_allclose(sf.surv_times, rslt.t)
    assert_allclose(sf.surv_prob, rslt.s, atol=1e-4, rtol=1e-4)
    assert_allclose(sf.surv_prob_se, rslt.se, atol=1e-4, rtol=1e-4)

    for method in "linear", "cloglog", "log", "logit", "asinsqrt":
        lcb, ucb = sf.quantile_ci(0.25, method=method)
        assert_allclose(cb[method], np.r_[lcb, ucb])

    with pytest.raises(ValueError, match="method"):
        sf.quantile_ci(0.25, method="not-a-method")


def test_survdiff():
    # Results come from R survival and survMisc packages (survMisc is
    # used for non G-rho family tests but does not seem to support
    # stratification)

    full_df = bmt.copy()
    df = bmt[bmt.Group != "ALL"].copy()

    # Not stratified
    stat, p = survdiff(df["T"], df.Status, df.Group)
    assert_allclose(stat, 13.44556, atol=1e-4, rtol=1e-4)
    stat, p = survdiff(df["T"], df.Status, df.Group, weight_type="gb")
    assert_allclose(stat, 15.38787, atol=1e-4, rtol=1e-4)
    stat, p = survdiff(df["T"], df.Status, df.Group, weight_type="tw")
    assert_allclose(stat, 14.98382, atol=1e-4, rtol=1e-4)
    stat, p = survdiff(df["T"], df.Status, df.Group, weight_type="fh", fh_p=0.5)
    assert_allclose(stat, 14.46866, atol=1e-4, rtol=1e-4)
    stat, p = survdiff(df["T"], df.Status, df.Group, weight_type="fh", fh_p=1)
    assert_allclose(stat, 14.84500, atol=1e-4, rtol=1e-4)

    # Not stratified, >2 groups
    stat, p = survdiff(
        full_df["T"], full_df.Status, full_df.Group, weight_type="fh", fh_p=1
    )
    assert_allclose(stat, 15.67247, atol=1e-4, rtol=1e-4)

    # 5 strata
    strata = np.arange(df.shape[0]) % 5
    df["strata"] = strata
    stat, p = survdiff(df["T"], df.Status, df.Group, strata=df.strata)
    assert_allclose(stat, 11.97799, atol=1e-4, rtol=1e-4)
    stat, p = survdiff(
        df["T"], df.Status, df.Group, strata=df.strata, weight_type="fh", fh_p=0.5
    )
    assert_allclose(stat, 12.6257, atol=1e-4, rtol=1e-4)
    stat, p = survdiff(
        df["T"], df.Status, df.Group, strata=df.strata, weight_type="fh", fh_p=1
    )
    assert_allclose(stat, 12.73565, atol=1e-4, rtol=1e-4)

    # 5 strata, >2 groups
    full_strata = np.arange(full_df.shape[0]) % 5
    full_df["strata"] = full_strata
    stat, p = survdiff(
        full_df["T"],
        full_df.Status,
        full_df.Group,
        strata=full_df.strata,
        weight_type="fh",
        fh_p=0.5,
    )
    assert_allclose(stat, 13.56793, atol=1e-4, rtol=1e-4)

    # 8 strata
    df["strata"] = np.arange(df.shape[0]) % 8
    stat, p = survdiff(df["T"], df.Status, df.Group, strata=df.strata)
    assert_allclose(stat, 12.12631, atol=1e-4, rtol=1e-4)
    stat, p = survdiff(
        df["T"], df.Status, df.Group, strata=df.strata, weight_type="fh", fh_p=0.5
    )
    assert_allclose(stat, 12.9633, atol=1e-4, rtol=1e-4)
    stat, p = survdiff(
        df["T"], df.Status, df.Group, strata=df.strata, weight_type="fh", fh_p=1
    )
    assert_allclose(stat, 13.35259, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("kind", ["datetime", "timedelta", "tz-aware"])
@pytest.mark.parametrize("use_strata", [False, True])
def test_survdiff_dates_and_durations_entry(kind, use_strata):
    # Times and entry times as dates or durations give the result of the
    # times in days. Dates with entry times raised a DTypePromotionError.
    rng = np.random.default_rng(1)
    days = np.floor(1000 * rng.exponential(size=40)).astype(int) + 2
    entry_days = days // 10
    status = (rng.uniform(size=40) < 0.8).astype(float)
    group = np.repeat([0, 1], 20)
    strata = np.tile([0, 1], 20) if use_strata else None

    def convert(values):
        if kind == "timedelta":
            return pd.to_timedelta(values, unit="D")
        tz = "UTC" if kind == "tz-aware" else None
        dates = pd.Timestamp("2020-01-01", tz=tz) + pd.to_timedelta(values, unit="D")
        return pd.Series(dates)

    expected = survdiff(days, status, group, strata=strata, entry=entry_days)
    result = survdiff(
        convert(days), status, group, strata=strata, entry=convert(entry_days)
    )
    assert_allclose(result, expected, rtol=1e-12)


def _fh_logrank_by_hand(time, status, group, entry, fh_p):
    # Two-group Fleming-Harrington statistic computed from the risk sets
    # entry < t <= time at each event time t. The weight is the pooled
    # Kaplan-Meier estimate with delayed entry just before t to the power fh_p.
    if entry is None:
        entry = np.zeros(len(time))
    oe, var, surv = 0.0, 0.0, 1.0
    for t in np.unique(time[status == 1]):
        at_risk = (entry < t) & (t <= time)
        n, n1 = at_risk.sum(), (at_risk & (group == 1)).sum()
        fail = (time == t) & (status == 1)
        d, d1 = fail.sum(), (fail & (group == 1)).sum()
        w = surv**fh_p
        # A risk set of one subject has no variance and is not used
        if n > 1:
            oe += w * (d1 - n1 * d / n)
            var += w**2 * n1 * (n - n1) * d * (n - d) / (n**2 * (n - 1))
        surv *= 1 - d / n
    return oe**2 / var


def _fh_entry_random_data():
    rng = np.random.default_rng(11381)
    nobs = 40
    time = rng.integers(2, 15, size=nobs).astype(np.float64)
    status = (rng.uniform(size=nobs) < 0.7).astype(int)
    group = rng.integers(0, 2, size=nobs)
    entry = np.where(rng.uniform(size=nobs) < 0.5, 0, np.floor(time * 0.6))
    return time, status, group, entry


fh_entry_data = {
    # The data of test_survdiff_entry_2
    "entry_2": (
        np.r_[5, 3, 4, 2, 5, 4, 6, 7, 5, 9],
        np.r_[1, 1, 0, 1, 1, 0, 1, 1, 0, 0],
        np.r_[0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        np.r_[1, 2, 2, 1, 3, 3, 5, 4, 2, 5],
    ),
    # Tied times and entry times equal to event and censoring times
    "random": _fh_entry_random_data(),
    # Everyone at risk fails at the last time, so that the pooled survival
    # function is 0 there
    "last_event": (
        np.r_[3, 1, 2, 3, 2, 1, 5, 3, 4],
        np.r_[0, 1, 1, 1, 0, 0, 1, 0, 1],
        np.r_[0, 0, 0, 0, 1, 1, 1, 1, 1],
        np.r_[0, 0, 1, 2, 0, 0.5, 1, 0, 2],
    ),
}


@pytest.mark.parametrize("data", list(fh_entry_data))
@pytest.mark.parametrize("use_entry", [False, True])
@pytest.mark.parametrize("fh_p", [0, 0.5, 1, 2])
def test_survdiff_fh_entry(data, use_entry, fh_p):
    # With entry times the pooled risk set is empty at the first entry time,
    # which made the Fleming-Harrington weights NaN. The weights are the pooled
    # survival function with delayed entry, so the statistic changes with fh_p.
    time, status, group, entry = fh_entry_data[data]
    entry = entry if use_entry else None
    expected = _fh_logrank_by_hand(time, status, group, entry, fh_p)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stat, pvalue = survdiff(
            time, status, group, weight_type="fh", fh_p=fh_p, entry=entry
        )
    assert_allclose(stat, expected, rtol=1e-12)
    assert_allclose(pvalue, chi2.sf(expected, 1), rtol=1e-10)
    if fh_p == 0:
        # equal weights, the logrank test
        assert_allclose(stat, survdiff(time, status, group, entry=entry)[0])
    if data == "entry_2" and use_entry:
        # Stata: stset time, failure(status) entry(entry); sts test group
        assert_allclose(survdiff(time, status, group, entry=entry)[0], 3.0)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_km(close_figures):

    sr1 = SurvfuncRight(ti1, st1)
    sr2 = SurvfuncRight(ti2, st2)

    fig = plot_survfunc(sr1)

    fig = plot_survfunc(sr2)

    fig = plot_survfunc([sr1, sr2])

    # Plot the SAS BMT data
    gb = bmt.groupby("Group")
    sv = []
    for g in gb:
        s0 = SurvfuncRight(g[1]["T"], g[1]["Status"], title=g[0])
        sv.append(s0)
    fig = plot_survfunc(sv)
    ax = fig.get_axes()[0]
    ax.set_position([0.1, 0.1, 0.64, 0.8])
    ha, lb = ax.get_legend_handles_labels()
    fig.legend(
        [ha[k] for k in (0, 2, 4)], [lb[k] for k in (0, 2, 4)], loc="center right"
    )
    assert lb == [f"{g}{s}" for g in ("ALL", "AML-High Risk", "AML-Low Risk")
                  for s in ("", " points")]

    # Simultaneous CB for BMT data
    ii = bmt.Group == "ALL"
    sf = SurvfuncRight(bmt.loc[ii, "T"], bmt.loc[ii, "Status"])
    fig = sf.plot()
    ax = fig.get_axes()[0]
    ax.set_position([0.1, 0.1, 0.64, 0.8])
    ha, lb = ax.get_legend_handles_labels()
    lcb, ucb = sf.simultaneous_cb(transform="log")
    plt.fill_between(sf.surv_times, lcb, ucb, color="lightgrey")
    lcb, ucb = sf.simultaneous_cb(transform="arcsin")
    plt.plot(sf.surv_times, lcb, color="darkgrey")
    plt.plot(sf.surv_times, ucb, color="darkgrey")
    plt.plot(sf.surv_times, sf.surv_prob - 2 * sf.surv_prob_se, color="red")
    plt.plot(sf.surv_times, sf.surv_prob + 2 * sf.surv_prob_se, color="red")
    plt.xlim(100, 600)


@pytest.mark.thread_unsafe(reason="Uses matplotlib")
@pytest.mark.matplotlib
def test_plot_survfunc_labels_and_data(close_figures):
    # Survivor functions without a title are labeled "Group k". The drawn
    # step functions are the Kaplan-Meier estimates, computed by hand, from
    # 1 at time 0, extended to the last time if it is censored. The censoring
    # times are drawn at the value of the estimate just before them.
    sr1 = SurvfuncRight(ti1, st1)
    sr2 = SurvfuncRight(ti2, st2, title="B")
    sr3 = SurvfuncRight([1, 2, 3], [1, 0, 0])
    fig = plot_survfunc([sr1, sr2, sr3])
    ax = fig.get_axes()[0]
    _, labels = ax.get_legend_handles_labels()
    assert labels == [
        f"{g}{s}" for g in ("Group 1", "B", "Group 3") for s in ("", " points")
    ]
    expected = [
        ([0, 1, 2, 3, 5], [1, 7 / 8, 35 / 48, 35 / 64, 0]),
        ([1, 2, 3], [1, 7 / 8, 35 / 48]),
        ([0, 1, 5, 7, 9], [1, 8 / 9, 16 / 27, 8 / 27, 0]),
        ([1, 2, 3], [1, 8 / 9, 8 / 9]),
        ([0, 1, 3], [1, 2 / 3, 2 / 3]),
        ([2, 3], [2 / 3, 2 / 3]),
    ]
    assert len(ax.lines) == len(expected)
    for line, (x, y) in zip(ax.lines, expected, strict=True):
        assert_allclose(line.get_xdata(), x, rtol=1e-12)
        assert_allclose(line.get_ydata(), y, rtol=1e-12)
    assert ax.lines[0].get_drawstyle() == "steps-post"

    fig = plot_survfunc(sr1)
    _, labels = fig.get_axes()[0].get_legend_handles_labels()
    assert labels == ["Group 1", "Group 1 points"]


def test_weights1():
    # tm = c(1, 3, 5, 6, 7, 8, 8, 9, 3, 4, 1, 3, 2)
    # st = c(1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0)
    # wt = c(1, 2, 3, 2, 3, 1, 2, 1, 1, 2, 2, 3, 1)
    # library(survival)  # 3.5.8
    # sf = survfit(Surv(tm, st) ~ 1, weights=wt, robust=FALSE)
    # summary(sf)$std.err  # the same with the rows repeated by wt

    tm = np.r_[1, 3, 5, 6, 7, 8, 8, 9, 3, 4, 1, 3, 2]
    st = np.r_[1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 1, 0]
    wt = np.r_[1, 2, 3, 2, 3, 1, 2, 1, 1, 2, 2, 3, 1]

    sf = SurvfuncRight(tm, st, freq_weights=wt)
    assert_allclose(sf.surv_times, np.r_[1, 3, 6, 7, 9])
    assert_allclose(sf.surv_prob, np.r_[0.875, 0.65625, 0.51041667, 0.29166667, 0.0])
    assert_allclose(
        sf.surv_prob_se,
        np.r_[0.0675077156, 0.0986975731, 0.1190103850, 0.1172151459, np.nan],
        rtol=1e-8,
    )


def test_weights2():
    # tm = c(1, 3, 5, 6, 7, 2, 4, 6, 8, 10)
    # st = c(1, 1, 0, 1, 1, 1, 1, 0, 1, 1)
    # wt = c(1, 1, 1, 1, 1, 2, 2, 2, 2, 2)
    # library(survival)  # 3.5.8
    # sf = survfit(Surv(tm, st) ~ 1, weights=wt, robust=FALSE)
    # summary(sf)$std.err

    tm = np.r_[1, 3, 5, 6, 7, 2, 4, 6, 8, 10]
    st = np.r_[1, 1, 0, 1, 1, 1, 1, 0, 1, 1]
    wt = np.r_[1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
    tm0 = np.r_[1, 3, 5, 6, 7, 2, 4, 6, 8, 10, 2, 4, 6, 8, 10]
    st0 = np.r_[1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1]

    sf0 = SurvfuncRight(tm, st, freq_weights=wt)
    sf1 = SurvfuncRight(tm0, st0)

    assert_allclose(sf0.surv_times, sf1.surv_times)
    assert_allclose(sf0.surv_prob, sf1.surv_prob)

    assert_allclose(
        sf0.surv_prob_se,
        np.r_[
            0.0644061189,
            0.1032795559,
            0.1141798451,
            0.1264911064,
            0.1310415011,
            0.1407480018,
            0.1264021361,
            np.nan,
        ],
        rtol=1e-8,
    )
    assert_allclose(sf0.surv_prob_se, sf1.surv_prob_se, rtol=1e-12)


# Frequency weights: R reference.  The weighted fit equals the fit of the data
# with each row repeated by its weight, in R and here.
#
# library(survival)  # 3.5.8
# time <- c(2, 3, 3, 5, 6, 6, 7, 8, 9, 10, 11, 12, 12, 14, 15, 17, 18, 20,
#           22, 25)
# status <- c(1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0)
# w <- c(2, 1, 3, 1, 2, 1, 2, 3, 1, 2, 1, 2, 1, 3, 2, 1, 1, 2, 1, 1)
# entry <- c(0, 0, 0.5, 0, 1.5, 0, 0.5, 3.5, 0, 2.5, 4.5, 0, 1.5, 5.5, 3.5,
#            0, 7.5, 9.5, 0.5, 11.5)
# i <- rep(seq_along(time), w)
# f <- survfit(Surv(time[i], status[i]) ~ 1)
# # or survfit(Surv(time, status) ~ 1, weights = w, robust = FALSE)
# # with entry: Surv(entry[i], time[i], status[i])
# s <- summary(f, censored = FALSE)
# sprintf("%.10f", s$surv); sprintf("%.10f", s$std.err)
# for (ct in c("log-log", "plain", "log", "logit", "arcsin")) {
#   print(quantile(update(f, conf.type = ct), c(0.25, 0.5, 0.75)))
# }
wtime = np.r_[2, 3, 3, 5, 6, 6, 7, 8, 9, 10, 11, 12, 12, 14, 15, 17, 18, 20, 22, 25]
wstatus = np.r_[1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0]
wweights = np.r_[2, 1, 3, 1, 2, 1, 2, 3, 1, 2, 1, 2, 1, 3, 2, 1, 1, 2, 1, 1]
wentry = np.r_[
    0, 0, 0.5, 0, 1.5, 0, 0.5, 3.5, 0, 2.5, 4.5, 0, 1.5, 5.5, 3.5, 0, 7.5, 9.5, 0.5, 11.5
]
weighted_r = {
    False: {
        "surv_prob": [
            0.9393939394, 0.9090909091, 0.8754208754, 0.7744107744, 0.6637806638,
            0.6269039602, 0.5851103629, 0.4597295708, 0.3447971781, 0.2873309818,
            0.1436654909,
        ],
        "surv_prob_se": [
            0.0415360253, 0.0500438075, 0.0584293724, 0.0753670271, 0.0875788968,
            0.0901434895, 0.0933208170, 0.0974349435, 0.1014577632, 0.0995005380,
            0.0873786735,
        ],
        # (lower, upper) for p = 0.25, 0.5, 0.75; R gives NA for inf
        "cloglog": [(3, 11), (8, 17), (15, np.inf)],
        "linear": [(6, 12), (8, 17), (15, np.inf)],
        "log": [(6, 12), (9, 20), (15, np.inf)],
        "logit": [(5, 11), (8, 20), (15, np.inf)],
        "asinsqrt": [(5, 12), (8, 17), (15, np.inf)],
    },
    True: {
        "surv_prob": [
            0.8888888889, 0.8395061728, 0.7975308642, 0.6887766554, 0.5739805462,
            0.5357151765, 0.4974498067, 0.3908534196, 0.2931400647, 0.2442833872,
            0.1221416936,
        ],
        "surv_prob_se": [
            0.0740740741, 0.0848375643, 0.0903852578, 0.0974589292, 0.1012748651,
            0.1014951199, 0.1012020671, 0.0964300195, 0.0938669725, 0.0900438876,
            0.0758724176,
        ],
        "cloglog": [(2, 8), (6, 15), (12, np.inf)],
        "linear": [(2, 9), (6, 15), (12, np.inf)],
        "log": [(3, 11), (8, 20), (12, np.inf)],
        "logit": [(2, 9), (6, 17), (12, np.inf)],
        "asinsqrt": [(2, 9), (6, 15), (12, np.inf)],
    },
}


METHODS = ("cloglog", "linear", "log", "logit", "asinsqrt")


@pytest.mark.parametrize("use_entry", [False, True])
@pytest.mark.parametrize("method", METHODS)
def test_freq_weights_r(use_entry, method):
    entry = wentry if use_entry else None
    sf = SurvfuncRight(wtime, wstatus, entry=entry, freq_weights=wweights)
    expected = weighted_r[use_entry]
    assert_allclose(sf.surv_times, [2, 3, 5, 6, 8, 9, 11, 12, 15, 17, 20])
    # R prints 10 digits and the smallest probability is 0.14
    assert_allclose(sf.surv_prob, expected["surv_prob"], rtol=1e-9)
    assert_allclose(sf.surv_prob_se, expected["surv_prob_se"], rtol=1e-8)
    for p, ci in zip((0.25, 0.5, 0.75), expected[method], strict=True):
        assert_allclose(sf.quantile_ci(p, method=method), ci)


def _weighted_data(use_entry):
    rng = np.random.default_rng(3271)
    nobs = 50
    time = rng.integers(1, 30, size=nobs).astype(np.float64)
    status = rng.integers(0, 2, size=nobs)
    status[:5] = 1
    weights = rng.integers(1, 5, size=nobs)
    entry = None
    if use_entry:
        entry = np.where(rng.uniform(size=nobs) < 0.5, 0, rng.uniform(0, time))
    return time, status, weights, entry


def _repeated_rows(time, status, weights, entry):
    # np.repeat needs counts that cast safely to intp (int32 on Pyodide)
    counts = weights.astype(np.intp)
    entry = None if entry is None else np.repeat(entry, counts)
    return np.repeat(time, counts), np.repeat(status, counts), entry


@pytest.mark.parametrize("use_entry", [False, True])
def test_freq_weights_equal_repeated_rows(use_entry):
    time, status, weights, entry = _weighted_data(use_entry)
    sf_w = SurvfuncRight(time, status, entry=entry, freq_weights=weights)
    time_x, status_x, entry_x = _repeated_rows(time, status, weights, entry)
    sf_x = SurvfuncRight(time_x, status_x, entry=entry_x)
    assert_allclose(sf_w.surv_times, sf_x.surv_times)
    assert_allclose(sf_w.surv_prob, sf_x.surv_prob, rtol=1e-12)
    assert_allclose(sf_w.surv_prob_se, sf_x.surv_prob_se, rtol=1e-12)
    assert_allclose(sf_w.summary().values, sf_x.summary().values, rtol=1e-12)


@pytest.mark.parametrize("use_entry", [False, True])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("p", [0.25, 0.5, 0.75])
def test_freq_weights_quantile_ci_equal_repeated_rows(use_entry, method, p):
    time, status, weights, entry = _weighted_data(use_entry)
    sf_w = SurvfuncRight(time, status, entry=entry, freq_weights=weights)
    time_x, status_x, entry_x = _repeated_rows(time, status, weights, entry)
    sf_x = SurvfuncRight(time_x, status_x, entry=entry_x)
    assert_allclose(
        sf_w.quantile_ci(p, method=method), sf_x.quantile_ci(p, method=method)
    )


@pytest.mark.parametrize("use_entry", [False, True])
def test_freq_weights_of_one_surv_prob_se(use_entry):
    time, status, _, entry = _weighted_data(use_entry)
    sf_1 = SurvfuncRight(time, status, entry=entry, freq_weights=np.ones(len(time)))
    sf_0 = SurvfuncRight(time, status, entry=entry)
    assert_allclose(sf_1.surv_prob_se, sf_0.surv_prob_se, rtol=1e-12)


@pytest.mark.parametrize("use_entry", [False, True])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("p", [0.25, 0.5, 0.75])
def test_freq_weights_of_one_quantile_ci(use_entry, method, p):
    time, status, _, entry = _weighted_data(use_entry)
    sf_1 = SurvfuncRight(time, status, entry=entry, freq_weights=np.ones(len(time)))
    sf_0 = SurvfuncRight(time, status, entry=entry)
    assert_allclose(
        sf_1.quantile_ci(p, method=method), sf_0.quantile_ci(p, method=method)
    )


def test_incidence():
    # Check estimates in R:
    # ftime = c(1, 1, 2, 4, 4, 4, 6, 6, 7, 8, 9, 9, 9, 1, 2, 2, 4, 4)
    # fstat = c(1, 1, 1, 2, 2, 2, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    # cuminc(ftime, fstat)
    #
    # The standard errors agree with Stata, not with R (cmprisk
    # package), which uses a different SE formula from Aalen (1978)
    #
    # To check with Stata:
    # stset ftime failure(fstat==1)
    # stcompet ci=ci, compet1(2)

    ftime = np.r_[1, 1, 2, 4, 4, 4, 6, 6, 7, 8, 9, 9, 9, 1, 2, 2, 4, 4]
    fstat = np.r_[1, 1, 1, 2, 2, 2, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    ci = CumIncidenceRight(ftime, fstat)

    cinc = [
        np.array(
            [
                0.11111111,
                0.17037037,
                0.17037037,
                0.17037037,
                0.17037037,
                0.17037037,
                0.17037037,
            ]
        ),
        np.array(
            [0.0, 0.0, 0.20740741, 0.20740741, 0.20740741, 0.20740741, 0.20740741]
        ),
        np.array([0.0, 0.0, 0.0, 0.17777778, 0.26666667, 0.26666667, 0.26666667]),
    ]
    assert_allclose(cinc[0], ci.cinc[0])
    assert_allclose(cinc[1], ci.cinc[1])
    assert_allclose(cinc[2], ci.cinc[2])

    cinc_se = [
        np.array(
            [
                0.07407407,
                0.08976251,
                0.08976251,
                0.08976251,
                0.08976251,
                0.08976251,
                0.08976251,
            ]
        ),
        np.array(
            [0.0, 0.0, 0.10610391, 0.10610391, 0.10610391, 0.10610391, 0.10610391]
        ),
        np.array([0.0, 0.0, 0.0, 0.11196147, 0.12787781, 0.12787781, 0.12787781]),
    ]
    assert_allclose(cinc_se[0], ci.cinc_se[0])
    assert_allclose(cinc_se[1], ci.cinc_se[1])
    assert_allclose(cinc_se[2], ci.cinc_se[2])

    # Simple check for frequency weights
    weights = np.ones(len(ftime))
    ciw = CumIncidenceRight(ftime, fstat, freq_weights=weights)
    assert_allclose(ci.cinc[0], ciw.cinc[0])
    assert_allclose(ci.cinc[1], ciw.cinc[1])
    assert_allclose(ci.cinc[2], ciw.cinc[2])


def _cuminc_by_hand(time, status):
    # The cumulative incidence functions and the standard errors of Marubini
    # and Valsecchi (1995) at each unique time t, summing over the times
    # t_j <= t. The Greenwood terms are multiplied by (I(t) - I(t_j))**2 and
    # are zero for t_j = t, also where everyone at risk fails.
    utime = np.unique(time)
    n = np.array([(time >= t).sum() for t in utime])
    causes = range(1, status.max() + 1)
    d = np.array([[np.sum((time == t) & (status == k)) for t in utime] for k in causes])
    da = d.sum(0)
    surv_before = np.r_[1, np.cumprod(1 - da / n)[:-1]]
    cinc = np.cumsum(surv_before * d / n, axis=1)
    se = np.zeros_like(cinc)
    for k in range(len(causes)):
        for i in range(len(utime)):
            var = 0.0
            for j in range(i + 1):
                diff = cinc[k, i] - cinc[k, j]
                if j < i:
                    var += diff**2 * da[j] / (n[j] * (n[j] - da[j]))
                var += surv_before[j] ** 2 * d[k, j] * (n[j] - d[k, j]) / n[j] ** 3
                var -= 2 * diff * surv_before[j] * d[k, j] / n[j] ** 2
            se[k, i] = np.sqrt(var)
    return utime, cinc, se


@pytest.mark.parametrize("last", ["censored", "event", "tied_events"])
def test_incidence_se_last_time(last):
    # If everyone at risk fails at the last time, the standard errors were NaN
    # there, with warnings about a division by zero. The data of
    # test_incidence, whose standard errors agree with Stata, and the same data
    # with one or two events after the last time.
    ftime = np.r_[1, 1, 2, 4, 4, 4, 6, 6, 7, 8, 9, 9, 9, 1, 2, 2, 4, 4]
    fstat = np.r_[1, 1, 1, 2, 2, 2, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    if last == "event":
        ftime, fstat = np.r_[ftime, 10], np.r_[fstat, 2]
    elif last == "tied_events":
        ftime, fstat = np.r_[ftime, 10, 10], np.r_[fstat, 1, 3]
    utime, cinc, se = _cuminc_by_hand(ftime, fstat)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ci = CumIncidenceRight(ftime, fstat)
    assert_allclose(ci.times, utime)
    assert_allclose(ci.cinc, cinc, rtol=1e-12)
    assert np.all(np.isfinite(se))
    assert_allclose(ci.cinc_se, se, rtol=1e-10)
    if last == "censored":
        # Stata, see test_incidence
        assert_allclose(se[:, -1], [0.08976251, 0.10610391, 0.12787781], rtol=1e-6)


def test_survfunc_entry_1():
    # times = c(1, 3, 3, 5, 5, 7, 7, 8, 8, 9, 10, 10)
    # status = c(1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1)
    # entry = c(0, 1, 1, 2, 2, 2, 3, 4, 4, 4, 4, 0)
    # sv = Surv(entry, times, event=status)
    # sdf = survfit(coxph(sv ~ 1), type='kaplan-meier')

    times = np.r_[1, 3, 3, 5, 5, 7, 7, 8, 8, 9, 10, 10]
    status = np.r_[1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1]
    entry = np.r_[0, 1, 1, 2, 2, 2, 3, 4, 4, 4, 4, 0]

    sf = SurvfuncRight(times, status, entry=entry)

    assert_allclose(sf.n_risk, np.r_[2, 6, 9, 7, 5, 3, 2])
    assert_allclose(sf.surv_times, np.r_[1, 3, 5, 7, 8, 9, 10])
    assert_allclose(
        sf.surv_prob,
        np.r_[0.5000, 0.4167, 0.3241, 0.2778, 0.2222, 0.1481, 0.0741],
        atol=1e-4,
    )
    assert_allclose(
        sf.surv_prob_se,
        np.r_[0.3536, 0.3043, 0.2436, 0.2132, 0.1776, 0.1330, 0.0846],
        atol=1e-4,
    )


def test_survfunc_entry_2():
    # entry = 0 is equivalent to no entry time

    times = np.r_[1, 3, 3, 5, 5, 7, 7, 8, 8, 9, 10, 10]
    status = np.r_[1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1]
    entry = np.r_[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]

    sf = SurvfuncRight(times, status, entry=entry)
    sf0 = SurvfuncRight(times, status)

    assert_allclose(sf.n_risk, sf0.n_risk)
    assert_allclose(sf.surv_times, sf0.surv_times)
    assert_allclose(sf.surv_prob, sf0.surv_prob)
    assert_allclose(sf.surv_prob_se, sf0.surv_prob_se)


@pytest.mark.parametrize("container", [list, tuple])
def test_survfunc_array_like_inputs(container):
    # The arguments were checked before they were converted to arrays. An
    # exog list raised AttributeError, and with lists the check of the entry
    # times compared the lists, not their elements, so that an entry time
    # after the event time was not detected.
    times = np.r_[1, 3, 3, 5, 5, 7, 7, 8, 8, 9, 10, 10]
    status = np.r_[1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1]
    entry = np.r_[0, 1, 1, 2, 2, 2, 3, 4, 4, 4, 4, 0]
    sf = SurvfuncRight(container(times), container(status), entry=container(entry))
    # R, see test_survfunc_entry_1
    assert_allclose(sf.n_risk, np.r_[2, 6, 9, 7, 5, 3, 2])
    for name, value in [("time", times), ("status", status), ("entry", entry)]:
        assert isinstance(getattr(sf, name), np.ndarray)
        assert_allclose(getattr(sf, name), value)

    bad = entry.copy()
    bad[0] = 2
    with pytest.raises(ValueError, match="Entry times must not occur"):
        SurvfuncRight(container(times), container(status), entry=container(bad))

    rng = np.random.default_rng(671)
    x = rng.normal(size=(len(times), 2))
    sf = SurvfuncRight(times, status, exog=x)
    sf_x = SurvfuncRight(times, status, exog=container(map(container, x)))
    assert_allclose(sf_x.surv_prob, sf.surv_prob, rtol=1e-12)
    assert_allclose(sf_x.exog, x)
    with pytest.raises(ValueError, match="the rows of exog"):
        SurvfuncRight(times, status, exog=container(map(container, x[:-1])))


@pytest.mark.parametrize(
    "dtypes", [{"x": "float64", "d": "bool"}, {"x": "Int64", "d": "boolean"}]
)
def test_survfunc_exog_mixed_dtypes(dtypes):
    # A DataFrame exog whose columns have different dtypes became an object
    # array, and the proportional hazards regressions raised a TypeError
    rng = np.random.default_rng(3405)
    nobs = 50
    time = rng.exponential(size=nobs)
    status = (rng.random(nobs) < 0.8).astype(float)
    x = pd.DataFrame(
        {"x": rng.integers(-3, 4, size=nobs), "d": rng.random(nobs) < 0.5}
    )
    expected = SurvfuncRight(time, status, exog=x.astype(float))
    result = SurvfuncRight(time, status, exog=x.astype(dtypes))
    assert result.exog.dtype == np.float64
    assert_allclose(result.exog, x.to_numpy(dtype=float))
    assert_allclose(result.surv_times, expected.surv_times, rtol=1e-12)
    assert_allclose(result.surv_prob, expected.surv_prob, rtol=1e-12)


def test_survfunc_entry_3():
    # times = c(1, 2, 5, 6, 6, 6, 6, 6, 9)
    # status = c(0, 0, 1, 1, 1, 0, 1, 1, 0)
    # entry = c(0, 1, 1, 2, 2, 2, 3, 4, 4)
    # sv = Surv(entry, times, event=status)
    # sdf = survfit(coxph(sv ~ 1), type='kaplan-meier')

    times = np.r_[1, 2, 5, 6, 6, 6, 6, 6, 9]
    status = np.r_[0, 0, 1, 1, 1, 0, 1, 1, 0]
    entry = np.r_[0, 1, 1, 2, 2, 2, 3, 4, 4]

    sf = SurvfuncRight(times, status, entry=entry)

    assert_allclose(sf.n_risk, np.r_[7, 6])
    assert_allclose(sf.surv_times, np.r_[5, 6])
    assert_allclose(sf.surv_prob, np.r_[0.857143, 0.285714], atol=1e-5)
    assert_allclose(sf.surv_prob_se, np.r_[0.13226, 0.170747], atol=1e-5)


def test_freq_weights_entry_all_at_risk_fail():
    # Everyone at risk fails at the last time. With fractional weights and
    # entry times the size of the risk set is a difference of cumulative sums
    # that is not exactly the number of deaths, which left a standard error of
    # 0 there instead of NaN.
    # R 4.6.2, survival 3.8-12:
    # entry <- c(0, 0, 0.5, 1.0, 1.5, 0, 2.0, 2.5)
    # time <- c(3, 4, 5, 6, 7, 8, 9, 10)
    # w <- c(1.3, 0.7, 2.2, 1.1, 0.6, 1.9, 0.8, 1.4)
    # f <- survfit(Surv(entry, time, rep(1, 8)) ~ 1, weights = w, robust = FALSE)
    # s <- summary(f, censored = FALSE)
    # sprintf("%.12f", s$surv); sprintf("%.12f", s$std.err)
    entry = np.r_[0, 0, 0.5, 1.0, 1.5, 0, 2.0, 2.5]
    time = np.r_[3, 4, 5, 6, 7, 8, 9, 10.0]
    weights = np.r_[1.3, 0.7, 2.2, 1.1, 0.6, 1.9, 0.8, 1.4]
    surv_prob = [0.87, 0.80, 0.58, 0.47, 0.41, 0.22, 0.14]
    surv_prob_se = [
        0.106348483769, 0.126491106407, 0.156076904121, 0.157829021412,
        0.155531347323, 0.130996183151, 0.109726933795,
    ]

    sf = SurvfuncRight(time, np.ones(8), entry=entry, freq_weights=weights)
    assert_allclose(sf.surv_times, time)
    assert_allclose(sf.surv_prob[:-1], surv_prob, rtol=1e-12)
    assert_allclose(sf.surv_prob_se[:-1], surv_prob_se, rtol=1e-9)
    # The probability is set to 0, and the standard error to NaN as R does,
    # whenever everyone at risk fails
    assert sf.surv_prob[-1] == 0
    assert np.isnan(sf.surv_prob_se[-1])


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e9])
def test_freq_weights_entry_all_at_risk_fail_scale(scale):
    # The rounding error of the risk set is relative to the size of the
    # weights, so the same must hold for weights of any size. Every data
    # set has events only and fractional weights.
    for seed in range(20):
        rng = np.random.default_rng(seed)
        nobs = 12
        entry = rng.uniform(0, 1, nobs)
        time = entry + rng.uniform(0.1, 2, nobs)
        weights = scale * rng.uniform(0.5, 3, nobs)
        sf = SurvfuncRight(time, np.ones(nobs), entry=entry, freq_weights=weights)
        assert sf.surv_prob[-1] == 0
        assert np.isnan(sf.surv_prob_se[-1])
        assert np.all(sf.surv_prob[:-1] > 0)
        assert np.all(np.isfinite(sf.surv_prob_se[:-1]))


def test_freq_weights_almost_all_at_risk_fail():
    # One subject of weight 1 stays at risk after a group of weight 1e6 fails,
    # so the survival probability is small but not zero and has a standard
    # error. rtol: 1 - d / n loses about six digits of the probability.
    sf = SurvfuncRight([1.0, 2.0], [1, 1], freq_weights=[1e6, 1])
    surv = 1 / (1e6 + 1)
    se = surv * np.sqrt(1e6 / ((1e6 + 1) * 1))
    assert_allclose(sf.surv_prob, [surv, 0], rtol=1e-8)
    assert_allclose(sf.surv_prob_se[0], se, rtol=1e-8)
    assert np.isnan(sf.surv_prob_se[1])


def test_survdiff_entry_1():
    # entry times = 0 is equivalent to no entry times
    ti = np.r_[1, 3, 4, 2, 5, 4, 6, 7, 5, 9]
    st = np.r_[1, 1, 0, 1, 1, 0, 1, 1, 0, 0]
    gr = np.r_[0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    entry = np.r_[0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    z1, p1 = survdiff(ti, st, gr, entry=entry)
    z2, p2 = survdiff(ti, st, gr)
    assert_allclose(z1, z2)
    assert_allclose(p1, p2)


def test_survdiff_entry_2():
    # Tests against Stata:
    #
    # stset time, failure(status) entry(entry)
    # sts test group, logrank

    ti = np.r_[5, 3, 4, 2, 5, 4, 6, 7, 5, 9]
    st = np.r_[1, 1, 0, 1, 1, 0, 1, 1, 0, 0]
    gr = np.r_[0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    entry = np.r_[1, 2, 2, 1, 3, 3, 5, 4, 2, 5]

    # Check with no entry times
    z, p = survdiff(ti, st, gr)
    assert_allclose(z, 6.694424)
    assert_allclose(p, 0.00967149)

    # Check with entry times
    z, p = survdiff(ti, st, gr, entry=entry)
    assert_allclose(z, 3.0)
    assert_allclose(p, 0.083264516)


def test_survdiff_entry_3():
    # Tests against Stata:
    #
    # stset time, failure(status) entry(entry)
    # sts test group, logrank

    ti = np.r_[2, 1, 5, 8, 7, 8, 8, 9, 4, 9]
    st = np.r_[1, 1, 1, 1, 1, 0, 1, 0, 0, 0]
    gr = np.r_[0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    entry = np.r_[1, 1, 2, 2, 3, 3, 2, 1, 2, 0]

    # Check with no entry times
    z, p = survdiff(ti, st, gr)
    assert_allclose(z, 6.9543024)
    assert_allclose(p, 0.008361789)

    # Check with entry times
    z, p = survdiff(ti, st, gr, entry=entry)
    assert_allclose(z, 6.75082959)
    assert_allclose(p, 0.00937041)


def _strata_entry_data():
    # Distinct times, so that the logrank test equals the score test of a Cox
    # model with Breslow ties
    rng = np.random.default_rng(1218)
    n = 120
    group = rng.integers(0, 3, n)
    strata = rng.integers(0, 3, n)
    time = rng.exponential(1.0 + 0.5 * group + 0.3 * strata)
    entry = time * rng.uniform(0, 0.7, n)
    status = (rng.uniform(size=n) < 0.8).astype(float)
    return time, status, group, strata, entry


@pytest.mark.parametrize("container", [np.asarray, list, pd.Series])
def test_survdiff_strata_entry(container):
    # Each stratum uses the entry times of its own subjects. The stratified
    # logrank test is the score test at zero of a stratified PHReg with
    # Breslow ties; survival::coxph with Surv(entry, time, status) and
    # strata() gives the same statistic, 0.564572205717
    time, status, group, strata, entry = _strata_entry_data()
    chisq, pvalue = survdiff(
        time, status, group, strata=strata, entry=container(entry)
    )
    dummies = (group[:, None] == np.arange(1, 3)).astype(float)
    mod = PHReg(
        time, dummies, status=status, entry=entry, strata=strata, ties="breslow"
    )
    score = mod.score(np.zeros(2))
    expected = score @ np.linalg.solve(-mod.hessian(np.zeros(2)), score)
    assert_allclose(chisq, expected, rtol=1e-10)
    assert_allclose(pvalue, chi2.sf(expected, 2), rtol=1e-10)


@pytest.mark.parametrize("weight_type", [None, "gb", "tw", "fh"])
def test_survdiff_strata_entry_all_at_risk(weight_type):
    # Entry times before all event times leave every risk set unchanged
    time, status, group, strata, _ = _strata_entry_data()
    kwargs = {"fh_p": 0.5} if weight_type == "fh" else {}
    actual = survdiff(
        time,
        status,
        group,
        weight_type=weight_type,
        strata=strata,
        entry=np.zeros_like(time),
        **kwargs,
    )
    expected = survdiff(
        time, status, group, weight_type=weight_type, strata=strata, **kwargs
    )
    assert_allclose(actual, expected, rtol=1e-10)


def test_incidence2():
    # Check that the cumulative incidence functions for all competing
    # risks sum to the complementary survival function.

    rs = np.random.RandomState(2423)
    n = 200
    time = -np.log(rs.uniform(size=n))
    status = rs.randint(0, 3, size=n)
    ii = np.argsort(time)
    time = time[ii]
    status = status[ii]
    ci = CumIncidenceRight(time, status)
    statusa = 1 * (status >= 1)
    sf = SurvfuncRight(time, statusa)
    x = 1 - sf.surv_prob
    y = (ci.cinc[0] + ci.cinc[1])[np.flatnonzero(statusa)]
    assert_allclose(x, y)


def test_incidence_freq_weights_equal_repeated_rows():
    rng = np.random.default_rng(823)
    n = 30
    time = rng.integers(1, 12, n).astype(float)
    status = rng.integers(0, 3, n)
    weights = rng.integers(1, 4, n)
    counts = weights.astype(np.intp)
    # The last time is censored, a failure gives warnings (NaN standard errors)
    time[-1], status[-1] = 20.0, 0
    ci = CumIncidenceRight(time, status, freq_weights=weights)
    ci_r = CumIncidenceRight(np.repeat(time, counts), np.repeat(status, counts))
    assert_allclose(ci.times, ci_r.times)
    for k in range(2):
        assert_allclose(ci.cinc[k], ci_r.cinc[k], rtol=1e-12)
    # The standard errors are not available with frequency weights
    assert ci.cinc_se is None


def test_kernel_survfunc1():
    # Regression test
    n = 100
    rs = np.random.RandomState(3434)
    x = rs.normal(size=(n, 3))
    time = rs.uniform(size=n)
    status = rs.randint(0, 2, size=n)

    result = SurvfuncRight(time, status, exog=x)

    timex = np.r_[0.30721103, 0.0515439, 0.69246897, 0.16446079, 0.31308528]
    sprob = np.r_[0.98948277, 0.98162275, 0.97129237, 0.96044668, 0.95030368]

    assert_allclose(result.time[0:5], timex)
    assert_allclose(result.surv_prob[0:5], sprob)

    # The frequency weights are normalized, so equal weights do not change
    # the estimate
    result_w = SurvfuncRight(time, status, exog=x, freq_weights=np.full(n, 3.0))
    assert_allclose(result_w.surv_prob, result.surv_prob, rtol=1e-12)


def test_kernel_survfunc2():
    # Check that when bandwidth is very large, the kernel procedure
    # agrees with standard KM. (Note: the results do not agree
    # perfectly when there are tied times).

    n = 100
    rs = np.random.RandomState(3434)
    x = rs.normal(size=(n, 3))
    time = rs.uniform(0, 10, size=n)
    status = rs.randint(0, 2, size=n)

    resultkm = SurvfuncRight(time, status)
    result = SurvfuncRight(time, status, exog=x, bw_factor=10000)

    assert_allclose(resultkm.surv_times, result.surv_times)
    assert_allclose(resultkm.surv_prob, result.surv_prob, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dimred", [False, True])
def test_kernel_tied_times_large_bandwidth(dimred):
    # With a very large bandwidth all kernel weights are equal, so that the
    # kernel estimates are the Kaplan-Meier and cumulative incidence
    # estimates, also with tied times. Before, the number at risk at a tied
    # time only included the last of the tied observations, so that the
    # cumulative incidence exceeded 1, and the factors of the local survival
    # functions depended on the order of the tied observations.
    rng = np.random.default_rng(859)
    n = 100
    x = rng.normal(size=(n, 3))
    time = rng.integers(0, 10, size=n).astype(float)
    status = rng.integers(0, 3, size=n)

    ci = CumIncidenceRight(time, status)
    ci_k = CumIncidenceRight(time, status, exog=x, bw_factor=1e6, dimred=dimred)
    assert_allclose(ci_k.times, ci.times)
    for k in 0, 1:
        assert_allclose(ci_k.cinc[k], ci.cinc[k], rtol=1e-7)

    status1 = (status > 0).astype(float)
    sf = SurvfuncRight(time, status1)
    sf_k = SurvfuncRight(time, status1, exog=x, bw_factor=1e6)
    assert_allclose(sf_k.surv_times, sf.surv_times)
    assert_allclose(sf_k.surv_prob, sf.surv_prob, rtol=1e-7)


def _product_kernel_weights(scores, bw_factor):
    # Product Gaussian kernel exp(-|z_i - z_j|**2 / h**2) of the standardized
    # predictors, h = bw_factor * n**(-1/(4 + d)): row i holds the weights
    # of all observations for the local estimate at observation i
    n, d = scores.shape
    z = (scores - scores.mean(0)) / scores.std(0)
    h = bw_factor * n ** (-1 / (4 + d))
    dist2 = ((z[:, None, :] - z[None, :, :]) ** 2).sum(2)
    return np.exp(-dist2 / h**2)


def _risk_scores(time, status, x):
    # The linear predictors of the proportional hazards regressions of the
    # events and of the censoring
    from statsmodels.duration.hazard_regression import PHReg

    lp_e = PHReg(time, x, status).fit().predict().predicted_values
    lp_c = PHReg(time, x, 1 - status).fit().predict().predicted_values
    return np.column_stack([lp_e, lp_c])


@pytest.mark.parametrize("bw_factor", [1.0, 2.5])
@pytest.mark.parametrize("weighted", [False, True])
def test_kernel_survfunc_product_hand_computed(bw_factor, weighted):
    # Zeng (2004), section 2, step 5, with a product kernel:
    # S(t) = sum_i w_i prod_{j: Y_j <= t, R_j = 1}
    #        (1 - K_ij / sum_{m: Y_m >= Y_j} K_im) / sum_i w_i
    # computed term by term. The frequency weights only weight the average
    # of the local estimates.
    rng = np.random.default_rng(5313)
    n = 30
    x = rng.normal(size=(n, 2))
    time = rng.exponential(np.exp(-0.5 * x[:, 0]))
    status = (rng.uniform(size=n) < 0.7).astype(float)
    # The last time is censored: if it is an event, the local estimates are
    # clipped at 1e-12 instead of 0
    status[np.argmax(time)] = 0
    weights = rng.integers(1, 4, size=n).astype(float) if weighted else None

    kd = _product_kernel_weights(_risk_scores(time, status, x), bw_factor)
    event_times = np.sort(time[status == 1])
    local = np.ones((n, len(event_times)))
    for i in range(n):
        surv = 1.0
        for k, t in enumerate(event_times):
            j = np.flatnonzero(time == t)[0]
            surv *= 1 - kd[i, j] / kd[i, time >= t].sum()
            local[i, k] = surv
    w = np.ones(n) if weights is None else weights
    expected = (w[:, None] * local).sum(0) / w.sum()

    sf = SurvfuncRight(
        time, status, exog=x, bw_factor=bw_factor, kernel="product",
        freq_weights=weights,
    )
    assert_allclose(sf.surv_times, event_times)
    assert_allclose(sf.surv_prob, expected, rtol=1e-10)
    # The sum kernel, the default, gives another estimate
    sf_sum = SurvfuncRight(
        time, status, exog=x, bw_factor=bw_factor, freq_weights=weights
    )
    assert np.max(np.abs(sf_sum.surv_prob - expected)) > 1e-3


@pytest.mark.parametrize("dimred", [False, True])
def test_kernel_cumincidence_product_hand_computed(dimred):
    # The local estimate at observation i is the cumulative incidence
    # sum_{t_l <= t} S_i(t_l-) d_ik(t_l) / n_i(t_l), with S_i the local
    # Kaplan-Meier estimate of all causes and the kernel-weighted numbers
    # of events of cause k, d_ik, and at risk, n_i. Once n_i drops below 1
    # the local estimate is kept constant. The estimate is the average of
    # the local estimates. The kernel uses the standardized risk scores of
    # all-cause events and of censoring, or the standardized columns of
    # exog. Before, it used the risk scores of the first cause and of
    # censoring or any other cause, for all causes.
    rng = np.random.default_rng(2071)
    n = 40
    x = rng.normal(size=(n, 3))
    time = rng.exponential(np.exp(-0.5 * x[:, 0]))
    status = rng.integers(0, 3, size=n)
    status[np.argmax(time)] = 0

    if dimred:
        scores = _risk_scores(time, (status >= 1).astype(float), x)
    else:
        scores = x
    kd = _product_kernel_weights(scores, 1.0)
    utime = np.sort(time)
    expected = np.zeros((2, n))
    n_carried = 0
    for i in range(n):
        surv, cinc, carry = 1.0, np.zeros(2), False
        for j, t in enumerate(utime):
            n_risk = kd[i, time >= t].sum()
            carry = carry or n_risk < 1
            events = kd[i] * (time == t)
            if not carry:
                d_k = np.array([events[status == k].sum() for k in (1, 2)])
                cinc += surv * d_k / n_risk
            surv *= 1 - events[status > 0].sum() / n_risk
            expected[:, j] += cinc / n
        n_carried += carry
    # With the product kernel the weighted number at risk drops below 1
    assert n_carried > n // 2

    ci = CumIncidenceRight(time, status, exog=x, dimred=dimred, kernel="product")
    assert_allclose(ci.times, utime)
    for k in range(2):
        assert_allclose(ci.cinc[k], expected[k], rtol=1e-10)
    ci_sum = CumIncidenceRight(time, status, exog=x, dimred=dimred)
    assert np.max(np.abs(ci_sum.cinc[0] - expected[0])) > 1e-3


@pytest.mark.parametrize("kernel", ["sum", "product"])
@pytest.mark.parametrize("n_causes", [1, 2, 3])
def test_kernel_cumincidence_dimred_scores(n_causes, kernel):
    # With dimred, the kernel uses the standardized risk scores of all-cause
    # events and of censoring for every cause, so the estimate is the one
    # without dimred on these two scores. With one cause these are the
    # scores used before, and the estimate is unchanged. The rows are
    # sorted by time, as in the estimator, so that the regressions are the
    # same.
    rng = np.random.default_rng(3317)
    n = 80
    x = rng.normal(size=(n, 3))
    time = rng.exponential(np.exp(-0.5 * x[:, 0]))
    order = np.argsort(time)
    x, time = x[order], time[order]
    status = rng.integers(0, n_causes + 1, size=n)

    scores = _risk_scores(time, (status >= 1).astype(float), x)
    scores = scores - scores.mean(0)
    scores = scores / scores.std(0)
    ci = CumIncidenceRight(time, status, exog=x, kernel=kernel)
    ci_scores = CumIncidenceRight(
        time, status, exog=scores, kernel=kernel, dimred=False
    )
    assert len(ci.cinc) == n_causes
    for k in range(n_causes):
        assert_allclose(ci.cinc[k], ci_scores.cinc[k], rtol=1e-10)


def test_kernel_cumincidence_sum_all_cause():
    # The local cumulative incidences of all causes sum to 1 minus the local
    # all-cause survival function, as long as no weighted number at risk
    # is below 1, after which the local cumulative incidences are kept
    # constant. With the product kernel the local all-cause survival
    # functions are those of SurvfuncRight for the all-cause events, which
    # uses the same two risk scores, so the identity holds for the
    # averages. The two estimators fit the regressions on differently
    # ordered rows, which changes the results at the rounding level.
    rng = np.random.default_rng(8712)
    n = 100
    x = rng.normal(size=(n, 2))
    time = rng.exponential(np.exp(-0.5 * x[:, 0] + 0.5 * x[:, 1]))
    status = rng.integers(0, 3, size=n)
    all_cause = (status >= 1).astype(float)
    bw_factor = 4.0

    ci = CumIncidenceRight(time, status, exog=x, kernel="product", bw_factor=bw_factor)
    sf = SurvfuncRight(time, all_cause, exog=x, kernel="product", bw_factor=bw_factor)
    kd = _product_kernel_weights(_risk_scores(time, all_cause, x), bw_factor)
    min_n_risk = np.array([kd[:, time >= t].sum(1).min() for t in sf.surv_times])
    defined = min_n_risk >= 1
    assert defined.sum() >= 20

    total = sum(ci.cinc)[np.searchsorted(ci.times, sf.surv_times)]
    assert_allclose(total[defined], 1 - sf.surv_prob[defined], rtol=1e-8)


@pytest.mark.parametrize("kernel", ["sum", "product"])
def test_kernel_survfunc_dependent_censoring(kernel):
    # The failure times have hazard exp(x0) and the censoring times hazard
    # 0.7 * exp(2 * x0 + 0.5 * x1), so the censoring depends on the failure
    # times through x0, and the Kaplan-Meier estimate is too large. The
    # marginal survival function is S(t) = E[exp(-t * exp(x0))], x0 standard
    # normal, here by Gauss-Hermite quadrature. Over 20 seeds the largest
    # error of either kernel estimate at these times was 0.056 (standard
    # deviation about 0.02), and the largest error of Kaplan-Meier was at
    # least 0.087. The tolerance is absolute: these are probabilities.
    grid = np.array([0.25, 0.5, 1.0])
    gh_x, gh_w = np.polynomial.hermite_e.hermegauss(60)
    truth = [(gh_w * np.exp(-t * np.exp(gh_x))).sum() / gh_w.sum() for t in grid]

    rng = np.random.default_rng(11)
    n = 1000
    x = rng.standard_normal((n, 2))
    fail = rng.exponential(np.exp(-x[:, 0]))
    cens = rng.exponential(np.exp(-2 * x[:, 0] - 0.5 * x[:, 1]) / 0.7)
    time = np.minimum(fail, cens)
    status = (fail <= cens).astype(float)

    def at_grid(sf):
        return sf.surv_prob[np.searchsorted(sf.surv_times, grid, side="right") - 1]

    # Far from a point, the kernel weights of the unstandardized scores
    # underflow to 0, so that the weighted numbers at risk and of failures
    # are 0. The hazard is 0 there; before, 0 / 0 gave a RuntimeWarning.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        sf = SurvfuncRight(time, status, exog=x, kernel=kernel)
    assert_allclose(at_grid(sf), truth, rtol=0, atol=0.06)
    # The estimates of statsmodels 0.15, to the precision of the fitted
    # regressions
    before = {
        "sum": [0.726339994269486, 0.563075390134713, 0.391673242727242],
        "product": [0.728757814417583, 0.586991553392754, 0.383836228963661],
    }
    assert_allclose(at_grid(sf), before[kernel], rtol=1e-7)
    km = SurvfuncRight(time, status)
    assert np.max(np.abs(at_grid(km) - truth)) > 0.08


def test_kernel_cumincidence_dependent_censoring():
    # Two causes with hazards 0.6 * exp(x0) and 0.5 * exp(-1.5 * x1), and
    # censoring with hazard 0.5 * exp(1.5 * x1), x0 and x1 independent
    # standard normal, so the censoring depends on the times of cause 2
    # through x1. The hazard of censoring or cause 2 is symmetric in x1, so
    # the risk score of "censoring or any cause but the first", which the
    # kernel used before, hardly depends on x1, and the estimate of cause 2
    # was too large. The true cumulative incidence of cause k is
    # E[hk / (h1 + h2) * (1 - exp(-(h1 + h2) * t))], here by Gauss-Hermite
    # quadrature. The test averages the estimates of 4 samples of 600
    # (about 35% censored). Over 15 seeds, the error of this average for
    # cause 2 at these times had mean 0.002 and 0.014 and standard deviation
    # 0.013 and 0.012 (largest 0.026 and 0.037); with the scores used before,
    # mean 0.041 and 0.066, standard deviation 0.016 and 0.015. The
    # tolerance is absolute: these are probabilities.
    grid = np.array([0.8, 1.5])
    gh_x, gh_w = np.polynomial.hermite_e.hermegauss(60)
    gh_w = gh_w / gh_w.sum()
    h1 = 0.6 * np.exp(gh_x)[:, None]
    h2 = 0.5 * np.exp(-1.5 * gh_x)[None, :]
    weight = gh_w[:, None] * gh_w[None, :] * h2 / (h1 + h2)
    truth = [(weight * (1 - np.exp(-(h1 + h2) * t))).sum() for t in grid]

    rng = np.random.default_rng(20261219)
    n, n_samples = 600, 4
    cinc2 = np.zeros(2)
    cinc2_aj = np.zeros(2)
    for _ in range(n_samples):
        x = rng.standard_normal((n, 2))
        fail1 = rng.exponential(np.exp(-x[:, 0]) / 0.6)
        fail2 = rng.exponential(np.exp(1.5 * x[:, 1]) / 0.5)
        cens = rng.exponential(np.exp(-1.5 * x[:, 1]) / 0.5)
        fail = np.minimum(fail1, fail2)
        time = np.minimum(fail, cens)
        status = np.where(fail <= cens, np.where(fail1 <= fail2, 1, 2), 0)

        ci = CumIncidenceRight(time, status, exog=x)
        idx = np.searchsorted(ci.times, grid, side="right") - 1
        cinc2 += ci.cinc[1][idx] / n_samples
        # The estimate without exog
        aj = CumIncidenceRight(time, status)
        idx = np.searchsorted(aj.times, grid, side="right") - 1
        cinc2_aj += aj.cinc[1][idx] / n_samples
    assert_allclose(cinc2, truth, rtol=0, atol=0.045)
    assert np.max(cinc2_aj - truth) > 0.06


@pytest.mark.parametrize("dimred", [False, True])
def test_kernel_cumincidence_unscaled_exog(dimred):
    # With covariates on very different scales, the kernel weights of the sum
    # kernel underflow to 0 far from a point, so that the weighted numbers at
    # risk and of failures are 0 at some times. The hazard there is 0, and
    # the local estimate is kept constant once the weighted number at risk is
    # below 1. Before, 0 / 0 gave RuntimeWarnings. The values are those of
    # statsmodels before the change; with dimred they depend on the fitted
    # regressions.
    rng = np.random.default_rng(20261219)
    n = 1000
    x = rng.standard_normal((n, 3)) * np.array([1.0, 5.0, 20.0])
    fail = rng.exponential(np.exp(-0.3 * x[:, 0]))
    cens = rng.exponential(2 * np.exp(-0.05 * x[:, 2]))
    time = np.minimum(fail, cens)
    status = (fail <= cens).astype(float)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        ci = CumIncidenceRight(time, status, exog=x, dimred=dimred)
    grid = np.array([0.1, 0.5, 1.0, 2.0, 4.0])
    cinc = ci.cinc[0][np.searchsorted(ci.times, grid, side="right") - 1]
    if dimred:
        expected = [0.0851470913764947, 0.379844771895896, 0.614708141639851,
                    0.851236934151806, 0.948072849904229]
    else:
        expected = [0.0861398476116177, 0.379110473270620, 0.613939928114585,
                    0.853139623016955, 0.941054268522051]
    assert_allclose(cinc, expected, rtol=1e-7 if dimred else 1e-10)


@pytest.mark.smoke
def test_kernel_survfunc3():
    # cases with tied times

    n = 100
    rs = np.random.RandomState(3434)
    x = rs.normal(size=(n, 3))
    time = rs.randint(0, 10, size=n)
    status = rs.randint(0, 2, size=n)
    sf = SurvfuncRight(time, status, exog=x, bw_factor=10000)
    # the standard errors and the risk set are not available, and not an integer
    for attr in ("surv_prob_se", "n_risk", "n_events"):
        assert np.isnan(getattr(sf, attr)).all()
    SurvfuncRight(time, status, exog=x, bw_factor=np.r_[10000, 10000])


@pytest.mark.parametrize("estimator", ["survfunc", "cuminc", "cuminc-nodimred"])
def test_kernel_freq_weights_row_order(estimator):
    # The kernel estimators sort the observations by time. The frequency
    # weights were not sorted with them, so that each weight was applied to
    # another observation unless the times were already sorted. The estimate
    # must not depend on the order of the rows.
    rng = np.random.default_rng(2894)
    n = 60
    x = rng.normal(size=(n, 2))
    time = rng.exponential(np.exp(-0.5 * x[:, 0]))
    status = (rng.uniform(size=n) < 0.7).astype(int)
    weights = rng.integers(1, 5, size=n).astype(np.float64)

    def fit(ix, freq_weights):
        if estimator == "survfunc":
            sf = SurvfuncRight(
                time[ix], status[ix], exog=x[ix], freq_weights=freq_weights
            )
            return sf.surv_times, [sf.surv_prob]
        cause = status * (1 + (x[:, 1] > 0))
        ci = CumIncidenceRight(
            time[ix],
            cause[ix],
            exog=x[ix],
            freq_weights=freq_weights,
            dimred=estimator == "cuminc",
        )
        return ci.times, ci.cinc

    ordered = np.argsort(time)
    times, est = fit(ordered, weights[ordered])
    for ix in (np.arange(n), rng.permutation(n), ordered[::-1]):
        times_ix, est_ix = fit(ix, weights[ix])
        assert_allclose(times_ix, times)
        for a, b in zip(est_ix, est, strict=True):
            assert_allclose(a, b, rtol=1e-10)
    # the weights change the estimate
    _, est_unweighted = fit(ordered, None)
    assert np.max(np.abs(est_unweighted[0] - est[0])) > 1e-3


def test_kernel_cumincidence1():
    # Check that when the bandwidth is very large, the kernel
    # procedure agrees with standard cumulative incidence
    # calculations. (Note: the results do not agree perfectly when
    # there are tied times).

    n = 100
    rs = np.random.RandomState(3434)
    x = rs.normal(size=(n, 3))
    time = rs.uniform(0, 10, size=n)
    status = rs.randint(0, 3, size=n)

    result1 = CumIncidenceRight(time, status)

    for dimred in False, True:
        result2 = CumIncidenceRight(
            time, status, exog=x, bw_factor=10000, dimred=dimred
        )

        assert_allclose(result1.times, result2.times)
        for k in 0, 1:
            assert_allclose(result1.cinc[k], result2.cinc[k], rtol=1e-5)

        # The frequency weights are normalized, so equal weights do not
        # change the estimate
        result3 = CumIncidenceRight(
            time, status, exog=x, bw_factor=10000, dimred=dimred,
            freq_weights=np.full(n, 3.0),
        )
        for k in 0, 1:
            assert_allclose(result3.cinc[k], result2.cinc[k], rtol=1e-12)


def test_kernel_cumincidence_separated_groups():
    # Two groups whose covariates are so far apart that the kernel weight of
    # an observation of the other group is about 1e-129. The local estimates
    # are the cumulative incidence functions of the own group, which are kept
    # constant after the last time of the group, where the weighted number at
    # risk is less than 1. The estimate is the average over the observations.
    rng = np.random.default_rng(918)
    n = 20
    time = np.r_[rng.uniform(0, 5, n), rng.uniform(0, 10, n)]
    status = rng.integers(0, 3, 2 * n)
    status[[0, 1, n, n + 1]] = [1, 2, 1, 2]
    # The last time of each group is censored, as above
    status[np.argmax(time[:n])] = 0
    status[n + np.argmax(time[n:])] = 0
    x = np.r_[np.zeros(n), np.full(n, 5.0)][:, None]
    ci = CumIncidenceRight(time, status, exog=x, dimred=False)
    assert_allclose(ci.times, np.unique(time))

    expected = np.zeros((2, len(ci.times)))
    for ix in (slice(0, n), slice(n, 2 * n)):
        ci_g = CumIncidenceRight(time[ix], status[ix])
        # The step functions of the group at all times
        pos = np.searchsorted(ci_g.times, ci.times, side="right") - 1
        for k in range(2):
            cinc = np.r_[0, ci_g.cinc[k]][pos + 1]
            expected[k] += cinc / 2
    for k in range(2):
        assert_allclose(ci.cinc[k], expected[k], rtol=1e-10)


@pytest.mark.smoke
def test_kernel_cumincidence2():
    # cases with tied times

    n = 100
    rs = np.random.RandomState(3434)
    x = rs.normal(size=(n, 3))
    time = rs.randint(0, 10, size=n)
    status = rs.randint(0, 3, size=n)
    CumIncidenceRight(time, status, exog=x, bw_factor=10000)


@pytest.mark.parametrize("dtype", [np.uint8, bool])
def test_kernel_cumincidence_integer_exog(dtype):
    # The sum kernel of dimred=False takes differences of the exog rows,
    # which wrapped around for unsigned integers (giving nan) and raised for
    # bool, so exog is converted to double
    rng = np.random.default_rng(12267)
    nobs = 40
    time = rng.integers(1, 20, size=nobs).astype(float)
    status = rng.integers(0, 3, size=nobs)
    x = rng.integers(0, 2, size=(nobs, 2))
    expected = CumIncidenceRight(time, status, exog=x.astype(float), dimred=False)
    result = CumIncidenceRight(time, status, exog=x.astype(dtype), dimred=False)
    assert len(result.cinc) == 2
    for k in range(2):
        assert_allclose(result.cinc[k], expected.cinc[k], rtol=1e-12)


@pytest.mark.parametrize("value", [np.nan, np.inf])
@pytest.mark.parametrize("container", [np.asarray, list, pd.DataFrame])
@pytest.mark.parametrize(
    "estimator, kwds",
    [
        ("cuminc", {"dimred": True}),
        ("cuminc", {"dimred": True, "kernel": "product"}),
        ("cuminc", {"dimred": False}),
        ("cuminc", {"dimred": False, "kernel": "product"}),
        ("survfunc", {}),
        ("survfunc", {"kernel": "product"}),
    ],
)
def test_kernel_exog_missing_raises(estimator, kwds, container, value):
    # The proportional hazards regressions dropped the rows with NaN, so that
    # their risk scores did not match the times: dimred=True raised an
    # unclear ValueError and SurvfuncRight an IndexError. dimred=False
    # returned NaN cumulative incidences, or 0 with the product kernel.
    rng = np.random.default_rng(20261220)
    n = 60
    time = rng.exponential(1, n)
    status = rng.integers(0, 3, n)
    x = rng.standard_normal((n, 2))
    x[5, 1] = value
    exog = container(x.tolist() if container is list else x)
    with pytest.raises(ValueError, match="exog contains NaN or infinite"):
        if estimator == "cuminc":
            CumIncidenceRight(time, status, exog=exog, **kwds)
        else:
            SurvfuncRight(time, (status > 0).astype(float), exog=exog, **kwds)


# Labelled inputs. The other inputs are paired with time by position, with a
# LabelMatchingWarning where matching their index to the index of time
# changes the result, and matched with the option future.match_labels on.
LABEL_INDEX = pd.Index([f"r{i}" for i in range(30)])
LABEL_PERM = np.random.default_rng(1221).permutation(30)


def _survival_label_data():
    rng = np.random.default_rng(20261221)
    time = np.round(rng.exponential(1.0, 30), 2) + 0.01
    # Entry times before the times of both observations they are paired with
    inverse = np.argsort(LABEL_PERM)
    return {
        "time": time,
        "status": (rng.uniform(size=30) < 0.7).astype(float),
        "entry": 0.9 * np.minimum(time, time[inverse]),
        "freq_weights": rng.integers(1, 4, 30).astype(float),
        "exog": rng.standard_normal((30, 2)),
        "group": np.tile([0, 1], 15),
        "strata": np.repeat([0, 1], 15),
        "cause": np.tile([1.0, 2.0, 0.0], 10),
    }


def _survfunc_sites():
    return {
        "SurvfuncRight status": (
            lambda d: SurvfuncRight(d["time"], d["status"]).surv_prob,
            "status",
        ),
        "SurvfuncRight entry": (
            lambda d: SurvfuncRight(d["time"], d["status"], entry=d["entry"]).surv_prob,
            "entry",
        ),
        "SurvfuncRight freq_weights": (
            lambda d: SurvfuncRight(
                d["time"], d["status"], freq_weights=d["freq_weights"]
            ).surv_prob,
            "freq_weights",
        ),
        "SurvfuncRight exog": (
            lambda d: SurvfuncRight(d["time"], d["status"], exog=d["exog"]).surv_prob,
            "exog",
        ),
        "survdiff group": (
            lambda d: np.array(survdiff(d["time"], d["status"], d["group"])),
            "group",
        ),
        "survdiff strata": (
            lambda d: np.array(
                survdiff(d["time"], d["status"], d["group"], strata=d["strata"])
            ),
            "strata",
        ),
        "CumIncidenceRight status": (
            lambda d: np.concatenate(CumIncidenceRight(d["time"], d["cause"]).cinc),
            "cause",
        ),
    }


def _survival_labelled(data, name, index, second=None):
    out = dict(data)
    out["time"] = pd.Series(data["time"], index=index)
    value = data[name]
    second = index if second is None else second
    if value.ndim == 2:
        out[name] = pd.DataFrame(value, index=second)
    else:
        out[name] = pd.Series(value, index=second)
    return out


@pytest.mark.parametrize("default", [False, True], ids=["labels", "default index"])
@pytest.mark.parametrize("site", list(_survfunc_sites()))
def test_labels_reordered(site, default):
    func, name = _survfunc_sites()[site]
    data = _survival_label_data()
    index = None if default else LABEL_INDEX
    labelled = _survival_labelled(data, name, index)
    labelled[name] = labelled[name].iloc[LABEL_PERM]
    positional = dict(data)
    positional[name] = data[name][LABEL_PERM]
    expected_off = func(positional)
    func_name = site.split()[0]
    with pytest.warns(LabelMatchingWarning, match=f"{func_name} pairs") as rec:
        actual = func(labelled)
    found = [w for w in rec if issubclass(w.category, LabelMatchingWarning)]
    assert [w.filename for w in found] == [__file__]
    assert_allclose(actual, expected_off, rtol=1e-12)
    with option_context("future.match_labels", True):
        actual = func(labelled)
    expected = func(data)
    assert_allclose(actual, expected, rtol=1e-12)
    if name != "entry":
        # The numbers at risk depend on the entry times, not on how they are
        # paired with the times
        assert not np.allclose(expected_off, expected)


@pytest.mark.parametrize("site", list(_survfunc_sites()))
def test_labels_different(site):
    func, name = _survfunc_sites()[site]
    data = _survival_label_data()
    other = pd.Index([f"s{i}" for i in range(30)])
    labelled = _survival_labelled(data, name, LABEL_INDEX, other)
    with pytest.warns(LabelMatchingWarning, match="different labels"):
        actual = func(labelled)
    assert_allclose(actual, func(data), rtol=1e-12)
    with option_context("future.match_labels", True):
        with pytest.raises(ValueError, match="different labels"):
            func(labelled)


@pytest.mark.parametrize("option", [False, True])
@pytest.mark.parametrize("case", ["identical", "default index", "array"])
@pytest.mark.parametrize("site", list(_survfunc_sites()))
def test_labels_unchanged(site, case, option):
    func, name = _survfunc_sites()[site]
    data = _survival_label_data()
    if case == "identical":
        labelled = _survival_labelled(data, name, LABEL_INDEX)
    elif case == "default index":
        labelled = _survival_labelled(data, name, LABEL_INDEX, pd.RangeIndex(30))
    else:
        labelled = dict(data)
        labelled["time"] = pd.Series(data["time"], index=LABEL_INDEX)
    with option_context("future.match_labels", option), warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        actual = func(labelled)
    assert_allclose(actual, func(data), rtol=1e-12)


@pytest.mark.parametrize("weight_type", ["lr", "gb", "tw", "fh"])
@pytest.mark.parametrize("design", ["none", "strata", "entry", "strata_entry"])
def test_survdiff_three_groups_r(r_results, weight_type, design):
    # R survival: the tests are built from coxph.detail at beta = 0. The
    # logrank test is also the one of survdiff, the others of survMisc::comp.
    nobs = len(bmt)
    time = bmt["T"].to_numpy()
    kwds = {}
    if "strata" in design:
        kwds["strata"] = np.arange(nobs) % 3
    if "entry" in design:
        kwds["entry"] = np.where(np.arange(nobs) % 2 == 0, 0, time // 3)
    if weight_type != "lr":
        kwds["weight_type"] = weight_type
    if weight_type == "fh":
        kwds["fh_p"] = 0.5
    res = survdiff(time, bmt["Status"], bmt["Group"], **kwds)
    assert_allclose(res, r_results[f"{design}_{weight_type}"], rtol=1e-10)
    if design == "none" and weight_type in ("gb", "tw"):
        comp = r_results["comp"][["gb", "tw"].index(weight_type)]
        assert_allclose(res[0], comp, rtol=1e-10)
    if design == "strata" and weight_type in ("lr", "fh"):
        assert_allclose(res, r_results[f"survdiff_strata_{weight_type}"], rtol=1e-10)


def test_quantile_r(r_results):
    # R survival::quantile.survfit. The survival function is not equal to
    # 1 - p at any of these p.
    p = [0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6]
    df = bmt.loc[bmt["Group"] == "ALL"]
    sf = SurvfuncRight(df["T"], df["Status"])
    assert_allclose([sf.quantile(q) for q in p], r_results["quantile"])

    nobs = len(bmt)
    time = bmt["T"].to_numpy()
    entry = np.where(np.arange(nobs) % 2 == 0, 0, time // 3)
    sf = SurvfuncRight(time, bmt["Status"], entry=entry)
    assert_allclose([sf.quantile(q) for q in p[:5]], r_results["quantile_entry"])
    sf = SurvfuncRight(time, bmt["Status"], freq_weights=1 + np.arange(nobs) % 3)
    assert_allclose([sf.quantile(q) for q in p[:5]], r_results["quantile_weights"])


def test_quantile_exact_tie_r(r_results):
    # S(6) = 1/2: R returns the midpoint of the event times 6 and 7, and
    # statsmodels the later one
    sf = SurvfuncRight(np.arange(1.0, 13), np.ones(12))
    q = sf.quantile(0.5)
    assert_allclose((q - 1 + q) / 2, r_results["quantile_tie"][0], rtol=1e-12)


@pytest.mark.parametrize("entry", [False, True])
def test_simultaneous_cb_r(r_results, entry):
    # Complete band of R km.ci::km.ci(method="loghall"), which uses the same
    # critical value 1.3581 for these data. It leaves out the last time.
    time = np.arange(1.0, 101)
    status = time % 7 != 0
    entry = np.where(time % 3 == 0, time // 2, 0) if entry else None
    name = "band_full" if entry is None else "band_entry"
    sf = SurvfuncRight(time, status.astype(float), entry=entry)
    lcb, ucb = sf.simultaneous_cb()
    ix = np.isin(sf.surv_times, r_results[f"{name}_time"])
    assert ix.sum() == len(ix) - 1
    assert_allclose(lcb[ix], r_results[f"{name}_lower"], rtol=1e-10)
    assert_allclose(ucb[ix], r_results[f"{name}_upper"], rtol=1e-10)


def test_simultaneous_cb_critical_value_r(r_results):
    # For the bmt ALL group km.ci uses the critical value 1.3364, for the
    # range of times of the band, and statsmodels always 1.3581. On the scale
    # of log(log(ucb) / log(S)) the width is proportional to the critical
    # value.
    df = bmt.loc[bmt["Group"] == "ALL"]
    sf = SurvfuncRight(df["T"], df["Status"])
    ix = np.isin(sf.surv_times, r_results["band_bmt_time"])
    log_surv = np.log(sf.surv_prob[ix])
    for limit, name in zip(sf.simultaneous_cb(), ("lower", "upper"), strict=True):
        width = np.log(np.log(limit[ix]) / log_surv) * 1.3364 / 1.3581
        expected = r_results[f"band_bmt_{name}"]
        assert_allclose(np.exp(log_surv * np.exp(width)), expected, rtol=1e-10)


def test_cumincidence_freq_weights_r(r_results):
    # R survival::survfit with a multi-state outcome and case weights
    nobs = len(bmt)
    status = bmt["Status"].to_numpy()
    cause = np.where(status == 0, 0, 1 + (np.arange(1, nobs + 1) % 3 == 0))
    weights = 1 + np.arange(nobs) % 4
    ci = CumIncidenceRight(bmt["T"], cause, freq_weights=weights)
    assert_allclose(ci.times, r_results["cinc_time"])
    assert_allclose(ci.cinc[0], r_results["cinc_1"], rtol=1e-12)
    assert_allclose(ci.cinc[1], r_results["cinc_2"], rtol=1e-12)


@pytest.mark.parametrize("bw_factor", [1, 2])
@pytest.mark.parametrize("kernel", ["sum", "product"])
def test_kernel_estimates_r(r_results, kernel, bw_factor):
    # The local estimates are from R survival::survfit with the kernel weights
    # as case weights, and the risk scores from survival::coxph
    data = np.loadtxt(cur_dir / "results" / "survival_data_50_2.csv")
    time, status, exog = data[:, 0], data[:, 1], data[:, 3:]
    nobs = len(time)
    kwds = {"exog": exog, "kernel": kernel, "bw_factor": bw_factor}
    name = f"{kernel}_{bw_factor}"

    sf = SurvfuncRight(time, status, **kwds)
    assert_allclose(sf.surv_times, r_results["ksurv_time"])
    assert_allclose(sf.surv_prob, r_results[f"ksurv_{name}"], rtol=1e-9)
    # The weights are only used to average the local estimates
    sf = SurvfuncRight(time, status, freq_weights=1 + np.arange(nobs) % 3, **kwds)
    assert_allclose(sf.surv_prob, r_results[f"ksurv_{name}_fw"], rtol=1e-9)

    cause = np.where(status == 0, 0, 1 + (np.arange(1, nobs + 1) % 3 == 0))
    for dimred, label in ((True, "dimred"), (False, "exog")):
        ci = CumIncidenceRight(time, cause, dimred=dimred, **kwds)
        assert_allclose(ci.times, r_results["kcinc_time"])
        expected = r_results[f"kcinc_{label}_{name}"]
        assert_allclose(np.concatenate(ci.cinc), expected, rtol=1e-9, atol=1e-14)
