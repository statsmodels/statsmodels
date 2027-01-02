"""
Labelled inputs of the diagnostic, multivariate, contingency table,
correlation, sandwich covariance and knockoff functions

See docs/source/labelled_inputs.rst. These functions pair their inputs by
position. With the option future.match_labels off they keep doing so and warn
where matching by label would differ; with the option on they match by label.
"""

import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest

from statsmodels import option_context
from statsmodels.regression.linear_model import OLS
from statsmodels.stats import (
    contingency_tables as ct,
    correlation_tools,
    diagnostic,
    knockoff_regeffects,
    multivariate,
    sandwich_covariance as sw,
)
from statsmodels.stats._knockoff import RegressionFDR
from statsmodels.stats.inter_rater import cohens_kappa
from statsmodels.stats.moment_helpers import corr2cov
from statsmodels.stats.multivariate_tools import cancorr, cc_ranktest, cc_stats
from statsmodels.stats.oaxaca import OaxacaBlinder
from statsmodels.tools.sm_exceptions import LabelMatchingWarning

OPTION = "future.match_labels"
RNG = np.random.default_rng(20261221)
N = 16
LABELS = [f"r{i}" for i in RNG.permutation(N)]
OTHER = [f"u{i}" for i in range(N)]
PERM = RNG.permutation(N)
X1 = RNG.standard_normal(N)
X2 = RNG.standard_normal(N)
EXOG = np.column_stack([np.ones(N), X1, X2])
Y = 1 + X1 - 0.5 * X2 + RNG.standard_normal(N) * (1 + np.abs(X1))
RESID = OLS(Y, EXOG).fit().resid


def _flat(res):
    if isinstance(res, (tuple, list)):
        return np.hstack([_flat(r) for r in res])
    return np.ravel(np.asarray(res, dtype=float))


def _pandas(values, index=None):
    # a Series or DataFrame with the rows labelled
    if values.ndim == 1:
        return pd.Series(values, index=index)
    return pd.DataFrame(values, index=index)


def _cases(a, b, reference_first, labels=None, other=None, perm=None):
    """
    Labelled versions of the inputs a and b, paired along their rows

    Each case holds x, y, the values paired by position, the values paired by
    label (None: raises), and whether the option off warns. With
    reference_first, the rows of the first input are the reference, otherwise
    the first labels that are not a default index.
    """
    n = a.shape[0]
    labels = LABELS[:n] if labels is None else labels
    other = OTHER[:n] if other is None else other
    perm = PERM if perm is None else perm
    x = _pandas(a, labels)
    y = _pandas(b, labels)
    shuffled = (a, b) if reference_first else (a[perm], b[perm])
    return {
        "identical": (x, y, (a, b), (a, b), False),
        "reordered": (x, y.iloc[perm], (a, b[perm]), (a, b), True),
        "different": (x, y.set_axis(other), (a, b), None, True),
        "default index": (x, y.reset_index(drop=True), (a, b), (a, b), False),
        "default first": (x.reset_index(drop=True), y, (a, b), (a, b), False),
        "shuffled default": (
            _pandas(a),
            _pandas(b[perm], perm),
            (a, b[perm]),
            shuffled,
            True,
        ),
        "ndarray": (x, b, (a, b), (a, b), False),
        "arrays": (a, b, (a, b), (a, b), False),
    }


def _check(func, case, match_labels):
    x, y, by_position, by_label, warns = case
    if match_labels:
        with option_context(OPTION, True):
            if by_label is None:
                with pytest.raises(ValueError, match="different labels"):
                    func(x, y)
                return
            with warnings.catch_warnings():
                warnings.simplefilter("error", LabelMatchingWarning)
                result = func(x, y)
        expected = func(*by_label)
    else:
        if warns:
            with pytest.warns(LabelMatchingWarning, match="pairs labelled") as rec:
                result = func(x, y)
            assert all(r.filename == __file__ for r in rec)
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("error", LabelMatchingWarning)
                result = func(x, y)
        expected = func(*by_position)
    assert_allclose(_flat(result), _flat(expected), rtol=1e-12, atol=1e-14)


def _model(x):
    # OLS with the rows of x, a Series of the outcome
    exog = pd.DataFrame(EXOG, index=x.index) if isinstance(x, pd.Series) else EXOG
    return OLS(x, exog).fit()


GROUPS = np.repeat(np.arange(4), 4)[PERM]
TIME = np.tile(np.arange(4), 4)
LOC = np.linspace(0, 1, N)


# two sets of variables, and a design with a column of two groups
XVARS = EXOG[:, 1:]
YVARS = np.column_stack([Y, X1 + RNG.standard_normal(N)])
OAXACA_EXOG = np.column_stack([EXOG, np.tile([0.0, 1.0], N // 2)])


def _cc_stats(x, y):
    res = cc_stats(x, y, return_object=True)
    return res.ccorr, res.wilks_lambda


def _oaxaca(x, y):
    return OaxacaBlinder(x, y, 3).three_fold().params


def _fdr(x, y):
    return RegressionFDR(x, y, knockoff_regeffects.CorrelationEffects(), rng=0).stats


# name: (function of the pair, first values, second values, first input is
# the reference)
ROW_SITES = {
    "het_breuschpagan": (diagnostic.het_breuschpagan, RESID, EXOG, False),
    "het_white": (
        lambda x, y: diagnostic.het_white(
            x, y[:, :2] if isinstance(y, np.ndarray) else y.iloc[:, :2]
        ),
        RESID,
        EXOG,
        False,
    ),
    "het_goldfeldquandt": (
        lambda x, y: diagnostic.het_goldfeldquandt(x, y, result_object=True)[:2],
        Y,
        EXOG,
        False,
    ),
    "spec_white": (diagnostic.spec_white, RESID, EXOG, False),
    "linear_lm": (lambda x, y: diagnostic.linear_lm(x, y)[:2], RESID, EXOG, False),
    "pesaran_timmermann": (
        lambda x, y: diagnostic.pesaran_timmermann(x, y)[:2],
        Y - 1.5,
        X1,
        False,
    ),
    "kernel_covariance": (
        lambda x, y: correlation_tools.kernel_covariance(x, y, GROUPS)(
            np.r_[0.4], np.r_[0.6]
        ),
        EXOG[:, 1:],
        LOC,
        False,
    ),
    "RegressionFDR": (_fdr, Y, EXOG[:, 1:], False),
    "cancorr": (cancorr, XVARS, YVARS, False),
    "cc_ranktest": (lambda x, y: cc_ranktest(x, y)[:2], XVARS, YVARS, False),
    "cc_stats": (_cc_stats, XVARS, YVARS, False),
    "OaxacaBlinder": (_oaxaca, Y, OAXACA_EXOG, False),
    "cov_cluster": (lambda x, y: sw.cov_cluster(_model(x), y), Y, GROUPS, True),
    "cov_cluster_2groups": (
        lambda x, y: sw.cov_cluster_2groups(_model(x), y, TIME)[0],
        Y,
        GROUPS,
        True,
    ),
    "cov_cluster_2groups group2": (
        lambda x, y: sw.cov_cluster_2groups(_model(x), GROUPS, y)[0],
        Y,
        TIME,
        True,
    ),
    "cov_nw_groupsum": (
        lambda x, y: sw.cov_nw_groupsum(_model(x), 1, y),
        Y,
        TIME,
        True,
    ),
}
CASES = list(_cases(Y, Y, True))


@pytest.mark.parametrize("match_labels", [False, True])
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("site", list(ROW_SITES))
def test_rows(site, case, match_labels):
    func, a, b, reference_first = ROW_SITES[site]
    _check(func, _cases(a, b, reference_first)[case], match_labels)


# The variables (the columns of data) are paired. The cases are those of the
# rows, transposed: the inputs are given to the functions transposed.
K = 4
VARS = ["v2", "v4", "v1", "v3"]
VPERM = np.array([2, 0, 3, 1])
DATA = RNG.standard_normal((30, K)) + np.arange(K)
DATA2 = RNG.standard_normal((25, K)) + 0.5 * np.arange(K)
MEAN = DATA.mean(0)
COV = np.cov(DATA, rowvar=False)
CONTRAST = np.array([[1.0, -1.0, 0.0, 0.0], [0.0, 1.0, 0.0, -1.0]])


def _t(v):
    return v.T if np.ndim(v) == 2 else v


COLUMN_SITES = {
    "test_mvmean": (
        lambda x, y: multivariate.test_mvmean(_t(x), y)[:2],
        DATA.T,
        MEAN + 0.3 * np.arange(K),
        False,
    ),
    "test_mvmean_2indep": (
        lambda x, y: multivariate.test_mvmean_2indep(_t(x), _t(y))[:2],
        DATA.T,
        DATA2.T,
        False,
    ),
    "confint_mvmean": (
        lambda x, y: multivariate.confint_mvmean(_t(x), _t(y))[:2],
        DATA.T,
        CONTRAST.T,
        False,
    ),
    "confint_mvmean 1-d": (
        lambda x, y: multivariate.confint_mvmean(_t(x), y)[:2],
        DATA.T,
        CONTRAST[0],
        False,
    ),
    "confint_mvmean_fromstats": (
        lambda x, y: multivariate.confint_mvmean_fromstats(x, COV, 30, _t(y), ddof=1)[
            :2
        ],
        MEAN,
        CONTRAST.T,
        False,
    ),
}
VCASES = list(_cases(MEAN, MEAN, True, VARS, ["w1", "w2", "w3", "w4"], VPERM))


@pytest.mark.parametrize("match_labels", [False, True])
@pytest.mark.parametrize("case", VCASES)
@pytest.mark.parametrize("site", list(COLUMN_SITES))
def test_columns(site, case, match_labels):
    func, a, b, reference_first = COLUMN_SITES[site]
    cases = _cases(a, b, reference_first, VARS, ["w1", "w2", "w3", "w4"], VPERM)
    _check(func, cases[case], match_labels)


def test_mvmean_scalar_series():
    # a Series with one value is a scalar, without labels to match
    data = pd.DataFrame(DATA, columns=VARS)
    with warnings.catch_warnings():
        warnings.simplefilter("error", LabelMatchingWarning)
        res = multivariate.test_mvmean(data, pd.Series([1.0], index=["mu"]))
    assert_allclose(res[:2], multivariate.test_mvmean(DATA, 1.0)[:2], rtol=1e-13)


def _square(values, labels, order=None):
    frame = pd.DataFrame(values, index=labels, columns=labels)
    return frame if order is None else frame.iloc[order, order]


COV_NULL = np.diag(np.diag(COV)) + 0.2


@pytest.mark.parametrize("match_labels", [False, True])
@pytest.mark.parametrize(
    "case", ["identical", "reordered", "different", "default", "arrays"]
)
@pytest.mark.parametrize("site", ["test_cov", "test_cov_oneway"])
def test_square(site, case, match_labels):
    # covariance matrices are paired on both axes
    labels = {"identical": VARS, "reordered": VARS, "default": None}
    first = _square(COV, VARS) if case != "arrays" else COV
    if case == "reordered":
        second = _square(COV_NULL, VARS, VPERM)
        by_label = COV_NULL
        by_position = COV_NULL[np.ix_(VPERM, VPERM)]
    elif case == "different":
        second = _square(COV_NULL, ["w1", "w2", "w3", "w4"])
        by_label, by_position = None, COV_NULL
    elif case == "arrays":
        second = by_label = by_position = COV_NULL
    else:
        second = _square(COV_NULL, labels[case])
        if case == "default":
            second = pd.DataFrame(COV_NULL)
        by_label = by_position = COV_NULL
    if site == "test_cov":

        def func(x, y):
            return multivariate.test_cov(x, 30, y)[:2]

    else:

        def func(x, y):
            return multivariate.test_cov_oneway([x, y], [30, 25])[:2]

    warns = case in ("reordered", "different")
    _check(
        func,
        (
            first,
            second,
            (COV, by_position),
            None if by_label is None else (COV, by_label),
            warns,
        ),
        match_labels,
    )


@pytest.mark.parametrize("match_labels", [False, True])
@pytest.mark.parametrize("case", ["identical", "reordered", "different", "arrays"])
def test_corr2cov(case, match_labels):
    # std is paired with the columns of corr
    std = np.arange(1.0, 5.0)
    corr = np.eye(4) * 0.5 + 0.5
    first = _square(corr, VARS) if case != "arrays" else corr
    second = pd.Series(std, index=VARS) if case != "arrays" else std
    by_position = by_label = std
    if case == "reordered":
        second = second.iloc[VPERM]
        by_position = std[VPERM]
    elif case == "different":
        second = second.set_axis(["w1", "w2", "w3", "w4"])
        by_label = None
    _check(
        corr2cov,
        (
            first,
            second,
            (corr, by_position),
            None if by_label is None else (corr, by_label),
            case in ("reordered", "different"),
        ),
        match_labels,
    )


CATS = ["low", "mid", "high"]
KAPPA_TABLE = np.array([[20.0, 5.0, 1.0], [4.0, 15.0, 6.0], [2.0, 3.0, 18.0]])
KORDER = np.array([2, 0, 1])


@pytest.mark.parametrize("match_labels", [False, True])
@pytest.mark.parametrize(
    "case", ["identical", "reordered", "different", "default columns", "array"]
)
@pytest.mark.parametrize("weighted", [False, True])
def test_cohens_kappa(case, weighted, match_labels):
    # the columns, the categories of the second rater, are paired with the
    # rows, and weights with the categories
    columns = {
        "identical": CATS,
        "reordered": [CATS[i] for i in KORDER],
        "different": ["a", "b", "c"],
        "default columns": None,
    }
    if case == "array":
        table = KAPPA_TABLE
    else:
        values = KAPPA_TABLE[:, KORDER] if case == "reordered" else KAPPA_TABLE
        table = pd.DataFrame(values, index=CATS, columns=columns[case])
    by_position = (
        KAPPA_TABLE[:, KORDER] if case == "reordered" else KAPPA_TABLE,
        None,
    )
    by_label = None if case == "different" else (KAPPA_TABLE, None)
    weights = None
    if weighted:
        weights = np.array([0.0, 1.0, 3.0])

    def func(x, w):
        res = cohens_kappa(x, weights=weights, wt="linear" if weighted else None)
        return res.kappa, res.var_kappa

    warns = case in ("reordered", "different")
    _check(func, (table, None, by_position, by_label, warns), match_labels)


@pytest.mark.parametrize("match_labels", [False, True])
@pytest.mark.parametrize("case", ["identical", "reordered", "different", "array"])
def test_cohens_kappa_weights(case, match_labels):
    table = pd.DataFrame(KAPPA_TABLE, index=CATS, columns=CATS)
    scores = np.array([0.0, 1.0, 3.0])
    weights = {
        "identical": pd.Series(scores, index=CATS),
        "reordered": pd.Series(scores[KORDER], index=[CATS[i] for i in KORDER]),
        "different": pd.Series(scores, index=["a", "b", "c"]),
        "array": scores,
    }[case]
    by_position = scores[KORDER] if case == "reordered" else scores
    by_label = None if case == "different" else scores

    def func(x, w):
        res = cohens_kappa(x, weights=w, wt="linear")
        return res.kappa, res.var_kappa

    warns = case in ("reordered", "different")
    _check(
        func,
        (
            table,
            weights,
            (KAPPA_TABLE, by_position),
            None if by_label is None else (KAPPA_TABLE, by_label),
            warns,
        ),
        match_labels,
    )


ORD_TABLE = np.array([[10.0, 6.0, 3.0], [5.0, 9.0, 8.0], [2.0, 6.0, 12.0]])


@pytest.mark.parametrize("match_labels", [False, True])
@pytest.mark.parametrize("case", ["identical", "reordered", "different", "array"])
@pytest.mark.parametrize("which", ["row_scores", "col_scores"])
def test_ordinal_association_scores(which, case, match_labels):
    table = ct.Table(pd.DataFrame(ORD_TABLE, index=CATS, columns=CATS))
    scores = np.array([1.0, 2.0, 4.0])
    labelled = {
        "identical": pd.Series(scores, index=CATS),
        "reordered": pd.Series(scores[KORDER], index=[CATS[i] for i in KORDER]),
        "different": pd.Series(scores, index=["a", "b", "c"]),
        "array": scores,
    }[case]
    by_position = scores[KORDER] if case == "reordered" else scores
    by_label = None if case == "different" else scores

    def func(x, s):
        res = x.test_ordinal_association(**{which: s})
        return res.statistic, res.zscore

    warns = case in ("reordered", "different")
    _check(
        func,
        (
            table,
            labelled,
            (table, by_position),
            None if by_label is None else (table, by_label),
            warns,
        ),
        match_labels,
    )


STRATA = [
    np.array([[10.0, 5.0], [3.0, 12.0]]),
    np.array([[8.0, 7.0], [4.0, 9.0]]),
    np.array([[6.0, 2.0], [5.0, 11.0]]),
]


@pytest.mark.parametrize("match_labels", [False, True])
@pytest.mark.parametrize(
    "case", ["identical", "rows reordered", "columns reordered", "different", "array"]
)
def test_stratified_table(case, match_labels):
    rows, cols = ["exposed", "unexposed"], ["case", "control"]
    tables = [pd.DataFrame(t, index=rows, columns=cols) for t in STRATA]
    by_position = list(STRATA)
    by_label = list(STRATA)
    if case == "rows reordered":
        tables[1] = tables[1].iloc[::-1]
        by_position[1] = STRATA[1][::-1]
    elif case == "columns reordered":
        tables[2] = tables[2].iloc[:, ::-1]
        by_position[2] = STRATA[2][:, ::-1]
    elif case == "different":
        tables[1] = tables[1].set_axis(["yes", "no"], axis=1)
        by_label = None
    elif case == "array":
        tables[1] = STRATA[1]

    def func(x, _):
        st = ct.StratifiedTable(x)
        return st.oddsratio_pooled, st.test_equal_odds().statistic

    warns = case in ("rows reordered", "columns reordered", "different")
    _check(
        func,
        (tables, None, (by_position, None), by_label and (by_label, None), warns),
        match_labels,
    )
