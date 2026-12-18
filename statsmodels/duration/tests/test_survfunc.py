from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy.stats import chi2

from statsmodels.duration.survfunc import (
    CumIncidenceRight,
    SurvfuncRight,
    plot_survfunc,
    survdiff,
)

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
    with pytest.raises(ValueError, match="weight_type not implemented"):
        survdiff(ti, st, groups, weight_type="peto")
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


@pytest.mark.parametrize("as_list", [False, True])
def test_survdiff_strata_entry_reported_repro(as_list):
    # Maintainer-reported R reference (review 7290813429); R was NOT run
    # locally. R ``coxph`` with exact ties gives chisq = 0.72 = 18/25 and
    # p = 0.396143909152074 for this example, matching to 1e-15. Stylized
    # call (the exact call text was not supplied):
    #   coxph(Surv(entry, time, status) ~ group + strata(strata), ties="exact")
    time = np.array([2, 4, 3, 5, 3, 5, 4, 6])
    status = np.ones(8, dtype=int)
    group = np.array([0, 0, 1, 1] * 2)
    strata = np.repeat([0, 1], 4)
    entry = np.array([0, 1, 1, 2, 0, 2, 1, 3])
    if as_list:
        time, status, group, strata, entry = map(
            list, (time, status, group, strata, entry)
        )

    oe, variance, _, _ = _direct_survdiff_oracle(
        time, status, group, strata=strata, entry=entry
    )
    _assert_survdiff_oracle(oe, [-1.0])
    _assert_survdiff_oracle(variance, [[25 / 18]])
    stat, pvalue = survdiff(time, status, group, strata=strata, entry=entry)
    _assert_survdiff_oracle(stat, 18 / 25)
    _assert_survdiff_oracle(pvalue, 0.396143909152074)


@pytest.fixture
def survdiff_strata_entry_data():
    time = np.array([1.0, 2.0, 3.0, 1.0, 3.0, 1.0, 2.0, 3.0, 4.0])
    status = np.array([1, 1, 1, 0, 0, 1, 1, 1, 0])
    group = np.array([0, 0, 0, 1, 1, 1, 1, 0, 1])
    strata = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1])
    entry = np.array([0.0, 1.5, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0])
    return time, status, group, strata, entry


def _direct_survdiff_oracle(
    time, status, group, strata=None, entry=None, weight_type=None
):
    """Compute O-E and covariance directly, without survdiff or _survdiff."""
    if weight_type not in (None, "gb", "tw"):
        raise ValueError("oracle supports None, 'gb' and 'tw'")
    time = np.asarray(time)
    status = np.asarray(status)
    group = np.asarray(group)
    entry = None if entry is None else np.asarray(entry)
    if strata is None:
        strata = np.zeros(len(time), dtype=int)
    else:
        strata = np.asarray(strata)

    groups = np.unique(group)
    dfs = len(groups) - 1
    oe_total = np.zeros(dfs)
    var_total = np.zeros((dfs, dfs))
    for stratum in np.unique(strata):
        in_stratum = strata == stratum
        event_times = np.unique(time[in_stratum & (status != 0)])
        for event_time in event_times:
            if entry is None:
                at_risk = in_stratum & (time >= event_time)
            else:
                at_risk = (
                    in_stratum & (entry < event_time) & (time >= event_time)
                )
            events = in_stratum & (time == event_time)
            n_by_group = np.array(
                [np.sum(at_risk & (group == g)) for g in groups]
            )
            d_by_group = np.array(
                [np.sum(status[events & (group == g)]) for g in groups]
            )
            n_risk = n_by_group.sum()
            n_events = d_by_group.sum()
            if n_risk <= 1:
                continue

            proportions = n_by_group[1:] / n_risk
            oe = d_by_group[1:] - n_events * proportions
            factor = n_events * (n_risk - n_events) / (n_risk - 1)
            covariance = factor * (
                np.diag(proportions) - np.outer(proportions, proportions)
            )
            if weight_type == "gb":
                weight = n_risk
            elif weight_type == "tw":
                weight = np.sqrt(n_risk)
            else:
                weight = 1.0
            oe_total += weight * oe
            var_total += weight**2 * covariance

    chisq = float(oe_total @ np.linalg.solve(var_total, oe_total))
    pvalue = float(chi2.sf(chisq, dfs))
    return oe_total, var_total, chisq, pvalue


def _assert_survdiff_oracle(actual, expected):
    # Zero absolute tolerance keeps rational references strict; the relative
    # tolerance allows for floating-point summation order.
    assert_allclose(actual, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("weight_type", [None, "gb", "tw"])
@pytest.mark.parametrize("as_list", [False, True])
def test_survdiff_strata_entry_weights(
    survdiff_strata_entry_data, weight_type, as_list
):
    time, status, group, strata, entry = survdiff_strata_entry_data
    if as_list:
        time, status, group, strata, entry = map(
            list, (time, status, group, strata, entry)
        )
    _, _, expected_stat, expected_pvalue = _direct_survdiff_oracle(
        time, status, group, strata=strata, entry=entry,
        weight_type=weight_type,
    )

    stat, pvalue = survdiff(
        time, status, group, strata=strata, entry=entry,
        weight_type=weight_type,
    )
    assert np.isfinite(stat)
    _assert_survdiff_oracle(stat, expected_stat)
    _assert_survdiff_oracle(pvalue, expected_pvalue)


@pytest.mark.parametrize("weight_type", [None, "gb", "tw"])
def test_survdiff_strata_no_entry_control(
    survdiff_strata_entry_data, weight_type
):
    time, status, group, strata, _ = survdiff_strata_entry_data
    _, _, expected_stat, expected_pvalue = _direct_survdiff_oracle(
        time, status, group, strata=strata, weight_type=weight_type
    )
    stat, pvalue = survdiff(
        time, status, group, strata=strata, weight_type=weight_type
    )
    _assert_survdiff_oracle(stat, expected_stat)
    _assert_survdiff_oracle(pvalue, expected_pvalue)


@pytest.mark.parametrize("weight_type", [None, "gb", "tw"])
def test_survdiff_no_strata_entry_control(
    survdiff_strata_entry_data, weight_type
):
    time, status, group, _, entry = survdiff_strata_entry_data
    _, _, expected_stat, expected_pvalue = _direct_survdiff_oracle(
        time, status, group, entry=entry, weight_type=weight_type
    )
    stat, pvalue = survdiff(
        time, status, group, entry=entry, weight_type=weight_type
    )
    _assert_survdiff_oracle(stat, expected_stat)
    _assert_survdiff_oracle(pvalue, expected_pvalue)


@pytest.mark.parametrize("stratified", [False, True])
def test_survdiff_entry_input_containers(stratified):
    # ``entry`` is converted to an array once, alongside time/status/group,
    # so plain lists work with and without strata. Before that move the
    # unstratified list case raised TypeError at ``entry[ii]``.
    time = np.array([2, 4, 3, 5, 3, 5, 4, 6])
    status = np.ones(8, dtype=int)
    group = np.array([0, 0, 1, 1] * 2)
    strata = np.repeat([0, 1], 4)
    entry = np.array([0, 1, 1, 2, 0, 2, 1, 3])
    kw = {"strata": strata} if stratified else {}
    kw_list = {"strata": strata.tolist()} if stratified else {}

    expected = survdiff(time, status, group, entry=entry, **kw)
    as_list = survdiff(
        time.tolist(), status.tolist(), group.tolist(),
        entry=entry.tolist(), **kw_list,
    )
    _assert_survdiff_oracle(as_list, expected)
    _, _, oracle_stat, oracle_p = _direct_survdiff_oracle(
        time, status, group, strata=strata if stratified else None, entry=entry
    )
    _assert_survdiff_oracle(expected[0], oracle_stat)
    _assert_survdiff_oracle(expected[1], oracle_p)

    # ``entry=None`` remains a distinct, legal control.
    no_entry = survdiff(time, status, group, entry=None, **kw)
    assert not np.isclose(no_entry[0], expected[0])


@pytest.mark.parametrize("weight_type", [None, "gb", "tw"])
def test_survdiff_strata_entry_censoring_and_ties(weight_type):
    # Event/censor ties occur at 2 and 3.  Entries equal to an event time
    # (2 and 4) must be excluded from that event's risk set.  The statistic
    # is nonzero (1 for weight_type=None) so the test checks more than
    # "nothing raises".
    time = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0])
    status = np.array([0, 0, 0, 1, 0, 1, 1, 1])
    group = np.array([0, 0, 0, 0, 0, 1, 1, 1])
    strata = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    entry = np.array([0.0, 0.0, 2.0, 2.0, 0.0, 0.0, 4.0, 4.0])
    _, _, expected_stat, expected_pvalue = _direct_survdiff_oracle(
        time, status, group, strata=strata, entry=entry,
        weight_type=weight_type,
    )
    assert expected_stat != 0

    stat, pvalue = survdiff(
        time, status, group, strata=strata, entry=entry,
        weight_type=weight_type,
    )
    _assert_survdiff_oracle(stat, expected_stat)
    _assert_survdiff_oracle(pvalue, expected_pvalue)

    # Delayed entry must actually change the risk sets: dropping it gives a
    # different statistic for the default logrank weights.
    if weight_type is None:
        _, _, no_entry_stat, _ = _direct_survdiff_oracle(
            time, status, group, strata=strata, entry=None
        )
        _assert_survdiff_oracle(stat, 1.0)
        assert not np.isclose(stat, no_entry_stat)


@pytest.mark.parametrize("as_list", [False, True])
def test_survdiff_strata_entry_reorder(survdiff_strata_entry_data, as_list):
    time, status, group, strata, entry = survdiff_strata_entry_data
    orders = [
        np.arange(len(time))[::-1],
        np.array([0, 3, 6, 1, 4, 7, 2, 5, 8]),
    ]
    # Reverse the sorted order of both stratum and group labels.  Changing
    # the reference group changes the sign of O-E, but not the statistic.
    group = np.array([11, -5])[group]
    strata = np.array(["z", "a"])[strata]
    for order in orders:
        data = [value[order] for value in (time, status, group, strata, entry)]
        if as_list:
            data = [value.tolist() for value in data]
        t, s, g, h, e = data
        _, _, expected_stat, expected_pvalue = _direct_survdiff_oracle(
            t, s, g, strata=h, entry=e
        )
        stat, pvalue = survdiff(t, s, g, strata=h, entry=e)
        _assert_survdiff_oracle(stat, 18 / 25)
        _assert_survdiff_oracle(stat, expected_stat)
        _assert_survdiff_oracle(pvalue, expected_pvalue)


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
