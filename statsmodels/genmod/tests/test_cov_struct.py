"""
Tests of the GEE dependence structures in statsmodels.genmod.cov_struct.

Most of the older tests of the dependence structures are in test_gee.py.
The tests here reach each structure through a GEE fit and compare the
estimated dependence parameters with the moment estimators computed
directly from the Pearson residuals, or with a second structure that must
give the same fit.
"""

from datetime import date, timedelta
from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy.linalg import toeplitz
from scipy.optimize import minimize_scalar

from statsmodels.genmod import cov_struct
from statsmodels.genmod.families import Binomial, Gaussian, Poisson
import statsmodels.genmod.generalized_estimating_equations as gee
from statsmodels.tools.sm_exceptions import NotImplementedWarning, OutputWarning

# The dependence parameters are updated one iteration before the mean
# parameters converge.  A tight ctol makes the difference between the
# parameters at the last update and the reported parameters negligible,
# so that the moment estimators can be recomputed at the reported
# parameters.
CTOL = 1e-10

# The ordinal data have four levels, the nominal data three.
CATEGORICAL_DATA = {
    gee.OrdinalGEE: "gee_ordinal_1.csv",
    gee.NominalGEE: "gee_nominal_1.csv",
}


def _cluster_data(seed, sizes, rho=0.4):
    # Gaussian data with an exchangeable cluster effect and clusters of the
    # given sizes.
    rng = np.random.default_rng(seed)
    sizes = np.asarray(sizes, dtype=np.intp)
    groups = np.repeat(np.arange(len(sizes)), sizes)
    n = len(groups)
    exog = np.column_stack((np.ones(n), rng.standard_normal(n)))
    u = np.repeat(rng.standard_normal(len(sizes)), sizes)
    endog = exog @ [1.0, 0.5] + np.sqrt(rho) * u
    endog += np.sqrt(1 - rho) * rng.standard_normal(n)
    return endog, exog, groups


def _pearson_resid(model, params):
    # Pearson residuals (without the scale) for each cluster, in the order
    # of model.group_labels, computed from the model data.
    mean = model.family.link.inverse(model.exog @ np.asarray(params))
    resid = (model.endog - mean) / np.sqrt(model.family.variance(mean))
    return [resid[model.group_indices[lb]] for lb in model.group_labels]


def _load_categorical(fname):
    # Column 0: groups, column 1: endog, the others: exog.  The first 80 of
    # the 200 clusters keep the fits fast.
    path = Path(__file__).resolve().parent / "results" / fname
    data = pd.read_csv(path, header=None).to_numpy()
    data = data[data[:, 0] < 80]
    return data[:, 1], data[:, 2:], data[:, 0]


def _global_odds_ratio(endog_type):
    # GlobalOddsRatio("nominal") is deprecated
    if endog_type.lower() == "nominal":
        with pytest.warns(FutureWarning, match=r'GlobalOddsRatio\("nominal"\)'):
            return cov_struct.GlobalOddsRatio(endog_type)
    return cov_struct.GlobalOddsRatio(endog_type)


def _fitted_structures():
    # One fitted model for each dependence structure.  The unstructured
    # correlation is estimated from complete clusters, so that it is
    # positive definite.
    out = {}
    unbalanced = [4, 3, 5, 4, 3, 4] * 5
    for name, make_cs, sizes in [
        ("independence", lambda nest: cov_struct.Independence(), unbalanced),
        ("exchangeable", lambda nest: cov_struct.Exchangeable(), unbalanced),
        ("ar_grid", lambda nest: cov_struct.Autoregressive(grid=True), unbalanced),
        ("ar_nogrid", lambda nest: cov_struct.Autoregressive(grid=False), unbalanced),
        (
            "stationary_grid",
            lambda nest: cov_struct.Stationary(max_lag=2, grid=True),
            unbalanced,
        ),
        (
            "stationary_nogrid",
            lambda nest: cov_struct.Stationary(max_lag=2, grid=False),
            unbalanced,
        ),
        ("unstructured", lambda nest: cov_struct.Unstructured(), [4] * 30),
        ("nested", lambda nest: cov_struct.Nested(), unbalanced),
        ("equivalence", lambda nest: cov_struct.Equivalence(labels=nest), unbalanced),
    ]:
        endog, exog, groups = _cluster_data(9876, sizes)
        time = np.concatenate([np.arange(k) for k in sizes]).astype(np.intp)
        nest = (time >= 2).astype(np.intp)
        model = gee.GEE(
            endog, exog, groups, time=time, dep_data=nest, cov_struct=make_cs(nest)
        )
        out[name] = model, model.fit()

    for kind, klass, cs_ind in [
        ("ordinal", gee.OrdinalGEE, cov_struct.OrdinalIndependence()),
        ("nominal", gee.NominalGEE, cov_struct.NominalIndependence()),
    ]:
        endog, exog, groups = _load_categorical(CATEGORICAL_DATA[klass])
        model = klass(endog, exog, groups, cov_struct=cs_ind)
        out[f"{kind}_ind"] = model, model.fit()
        gor = _global_odds_ratio(kind)
        model = klass(endog, exog, groups, cov_struct=gor)
        out[f"gor_{kind}"] = model, model.fit(start_params=out[f"{kind}_ind"][1].params)
    return out


@pytest.fixture(scope="module")
def fitted_structures():
    return _fitted_structures()


@pytest.mark.parametrize(
    "name",
    [
        "independence",
        "exchangeable",
        "ar_grid",
        "ar_nogrid",
        "stationary_grid",
        "stationary_nogrid",
        "unstructured",
        "nested",
        "equivalence",
        "gor_ordinal",
        "ordinal_ind",
        "gor_nominal",
        "nominal_ind",
    ],
)
def test_covariance_matrix_solve(fitted_structures, name):
    # covariance_matrix_solve must solve the system defined by
    # covariance_matrix, scaled by the standard deviations when
    # covariance_matrix returns a correlation matrix.
    model, result = fitted_structures[name]
    cs = result.cov_struct
    rng = np.random.default_rng(123)
    for i in range(model.num_group):
        expval, _ = model.cached_means[i]
        stdev = np.sqrt(model.family.variance(expval))
        cmat, is_cor = cs.covariance_matrix(expval.copy(), i)
        if is_cor:
            cmat = cmat * np.outer(stdev, stdev)
        rhs = [rng.standard_normal(len(expval)), rng.standard_normal((len(expval), 2))]
        soln = cs.covariance_matrix_solve(expval, i, stdev, rhs)
        for x, y in zip(rhs, soln, strict=True):
            assert_allclose(y, np.linalg.solve(cmat, x), rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("time", [None, "float"])
def test_unstructured_requires_integer_time(time):
    endog, exog, groups = _cluster_data(12, [3] * 6)
    if time == "float":
        time = np.tile(np.arange(3.0), 6)
    with pytest.raises(ValueError, match="must have integer dtype"):
        gee.GEE(endog, exog, groups, time=time, cov_struct=cov_struct.Unstructured())


def _nested_reference(model, params, nest):
    # Least squares regression of the products of Pearson residuals of all
    # within-cluster pairs on indicators of the number of shared nesting
    # levels, clipped at zero.
    resid = _pearson_resid(model, params)
    nest = np.asarray(nest).reshape(len(model.endog), -1)
    prods, design = [], []
    for lb, r in zip(model.group_labels, resid, strict=True):
        lab = nest[model.group_indices[lb]]
        for j in range(len(r)):
            for k in range(j):
                nshared = np.sum(lab[j] == lab[k])
                prods.append(r[j] * r[k])
                design.append([1.0] + [float(nshared > q) for q in range(lab.shape[1])])
    coef = np.linalg.lstsq(np.asarray(design), np.asarray(prods), rcond=None)[0]
    scale = sum(np.sum(r**2) for r in resid) / (len(model.endog) - len(params))
    return np.clip(coef, 0, np.inf), scale


@pytest.mark.parametrize("ndim", [1, 2])
def test_nested_moment_estimator(ndim):
    # Clusters with two nested levels below the cluster; a 1-d dep_data is
    # one level of nesting, like a single column.  The inner level has no
    # effect, and with this seed its estimated variance component is
    # negative and clipped at 0.
    rng = np.random.default_rng(1)
    ngrp, m = 40, 6
    groups = np.repeat(np.arange(ngrp), m)
    sub = np.tile([0, 0, 0, 1, 1, 1], ngrp)
    subsub = np.tile([0, 0, 1, 2, 2, 3], ngrp)
    n = ngrp * m
    exog = np.column_stack((np.ones(n), rng.standard_normal(n)))
    endog = (
        exog @ [1.0, -0.5]
        + np.repeat(rng.standard_normal(ngrp), m)
        + 0.7 * rng.standard_normal(2 * ngrp)[np.repeat(np.arange(2 * ngrp), 3)]
        + rng.standard_normal(n)
    )
    nest = sub if ndim == 1 else np.column_stack((sub, subsub))

    model = gee.GEE(endog, exog, groups, dep_data=nest, cov_struct=cov_struct.Nested())
    result = model.fit(ctol=CTOL)
    vcomp, scale = _nested_reference(model, result.params, nest)
    if ndim == 2:
        assert vcomp[2] <= 0
    assert_allclose(result.cov_struct.dep_params, vcomp, rtol=1e-6)

    smry = result.cov_struct.summary()
    names = ["Groups"] + [f"Component {k + 1:d}:" for k in range(nest.ndim)]
    assert list(smry.index) == names + ["Residual"]
    assert_allclose(smry["Variance"], np.r_[vcomp, scale - vcomp.sum()], rtol=1e-6)

    if ndim == 1:
        # The same fit as a single column
        model2 = gee.GEE(
            endog, exog, groups, dep_data=nest[:, None], cov_struct=cov_struct.Nested()
        )
        result2 = model2.fit(ctol=CTOL)
        assert_allclose(result2.params, result.params, rtol=1e-10)
        assert_allclose(result2.cov_struct.dep_params, vcomp, rtol=1e-6)


@pytest.mark.parametrize(
    "make_cs, rtol",
    [
        (lambda labels: cov_struct.Nested(), 1e-10),
        # The dependence estimate is only as accurate as Brent's method, whose
        # relative tolerance is 1.48e-8
        (lambda labels: cov_struct.Autoregressive(grid=False), 1e-6),
        (lambda labels: cov_struct.Autoregressive(grid=True), 1e-10),
        (lambda labels: cov_struct.Equivalence(labels=labels), 1e-10),
    ],
    ids=["nested", "ar_nogrid", "ar_grid", "equivalence"],
)
def test_weights_not_implemented(make_cs, rtol):
    # These structures ignore the weights in the dependence estimate.  Unit
    # weights must give the unweighted fit.
    endog, exog, groups = _cluster_data(777, [4] * 10)
    labels = np.tile([0, 0, 1, 1], 10)
    kwds = {"dep_data": labels}
    model1 = gee.GEE(endog, exog, groups, cov_struct=make_cs(labels), **kwds)
    result1 = model1.fit()
    weights = np.ones(len(endog))
    with pytest.warns(NotImplementedWarning, match="weights not implemented"):
        result2 = gee.GEE(
            endog, exog, groups, weights=weights, cov_struct=make_cs(labels), **kwds
        ).fit()
    assert_allclose(result2.params, result1.params, rtol=rtol)
    dp1 = result1.cov_struct.dep_params
    dp2 = result2.cov_struct.dep_params
    if isinstance(dp1, dict):
        keys = sorted(dp1)
        assert sorted(dp2) == keys
        dp1 = [dp1[k] for k in keys]
        dp2 = [dp2[k] for k in keys]
    assert_allclose(dp2, dp1, rtol=rtol)


WEIGHTED_STRUCTURES = {
    "exchangeable": (cov_struct.Exchangeable, [4, 3, 5, 4, 3, 4] * 5),
    # complete clusters, so that the correlation is positive definite
    "unstructured": (cov_struct.Unstructured, [4] * 30),
}


@pytest.mark.parametrize("name", ["exchangeable", "unstructured"])
def test_weights_replicate_clusters(name):
    # Weights that are constant within each cluster are frequency weights of
    # the clusters: the fit equals the fit of the data with each cluster
    # repeated as often as its weight.  ddof_scale=0 so that the degrees of
    # freedom do not depend on the number of observations.
    klass, sizes = WEIGHTED_STRUCTURES[name]
    endog, exog, groups = _cluster_data(4096, sizes)
    time = np.concatenate([np.arange(m) for m in sizes])
    cluster_weights = np.random.default_rng(17).integers(1, 4, len(sizes))
    weights = cluster_weights[groups].astype(np.float64)
    result1 = gee.GEE(
        endog, exog, groups, time=time, weights=weights, cov_struct=klass()
    ).fit(ddof_scale=0, ctol=CTOL)

    # the repeat counts must be intp (int64 raises on 32-bit Pyodide)
    reps = np.repeat(np.arange(len(sizes)), cluster_weights.astype(np.intp))
    idx = np.concatenate([np.flatnonzero(groups == g) for g in reps])
    groups2 = np.repeat(np.arange(len(reps)), np.asarray(sizes)[reps])
    result2 = gee.GEE(
        endog[idx], exog[idx], groups2, time=time[idx], cov_struct=klass()
    ).fit(ddof_scale=0, ctol=CTOL)
    assert_allclose(result1.params, result2.params, rtol=1e-8)
    assert_allclose(
        result1.cov_struct.dep_params, result2.cov_struct.dep_params, rtol=1e-8
    )


@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("name", ["exchangeable", "unstructured"])
def test_weights_vary_within_clusters(name, weighted):
    # The squared Pearson residual of an observation has its weight w_j, and
    # the product of the Pearson residuals of a pair the weight
    # sqrt(w_j * w_k).  Every fifth observation is dropped, so that the
    # observed times differ between the clusters.
    klass, sizes = WEIGHTED_STRUCTURES[name]
    endog, exog, groups = _cluster_data(8192, sizes)
    time = np.concatenate([np.arange(m) for m in sizes])
    keep = np.arange(len(endog)) % 5 != 4
    endog, exog, groups, time = endog[keep], exog[keep], groups[keep], time[keep]
    weights = np.random.default_rng(23).uniform(0.5, 2, len(endog))
    model = gee.GEE(
        endog,
        exog,
        groups,
        time=time,
        weights=weights if weighted else None,
        cov_struct=klass(),
    )
    result = model.fit(ddof_scale=0, ctol=CTOL)

    resid = _pearson_resid(model, result.params)
    if not weighted:
        weights = np.ones(len(endog))
    wts = [weights[model.group_indices[lb]] for lb in model.group_labels]
    tms = [time[model.group_indices[lb]] for lb in model.group_labels]
    q = max(sizes)
    num, den = np.zeros((q, q)), np.zeros((q, q))
    for r, w, t in zip(resid, wts, tms, strict=True):
        sw = np.sqrt(w)
        num[np.ix_(t, t)] += np.outer(sw * r, sw * r)
        den[np.ix_(t, t)] += np.outer(sw, sw)
    if name == "exchangeable":
        offdiag = ~np.eye(q, dtype=bool)
        var = np.trace(num) / np.trace(den)
        expected = num[offdiag].sum() / den[offdiag].sum() / var
    else:
        cov = num / den
        expected = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
    assert_allclose(result.cov_struct.dep_params, expected, rtol=1e-6)


@pytest.mark.parametrize(
    "klass, kwds",
    [(cov_struct.Stationary, {"max_lag": 2}), (cov_struct.Autoregressive, {})],
)
def test_grid_default_warns(klass, kwds):
    # grid=None behaves as grid=False and warns that the default changes.
    endog, exog, groups = _cluster_data(31, [4, 3, 5] * 6)
    with pytest.warns(FutureWarning, match="grid=True will become default"):
        cs = klass(**kwds)
    assert cs.grid is False
    result1 = gee.GEE(endog, exog, groups, cov_struct=cs).fit()
    result2 = gee.GEE(endog, exog, groups, cov_struct=klass(grid=False, **kwds)).fit()
    # Autoregressive estimates the dependence parameter with Brent's method
    # (relative tolerance 1.5e-8), so the two fits can differ by about 1e-8
    # where rounding is not reproducible: they differed by 3e-9 on macOS
    # arm64. grid=True changes the estimates by more than 1e-4.
    assert_allclose(result1.params, result2.params, rtol=1e-6)
    assert_allclose(
        result1.cov_struct.dep_params, result2.cov_struct.dep_params, rtol=1e-6
    )


@pytest.mark.parametrize("min_size, max_lag", [(1, 3), (2, 3), (2, 6)])
def test_stationary_grid_short_clusters(min_size, max_lag):
    # Clusters with no more than max_lag observations.  The autocorrelation
    # at each lag is the mean, over the clusters with a pair at that lag, of
    # the within-cluster mean product of the Pearson residuals at that lag,
    # divided by the same mean at lag 0.  No cluster has a pair at lag 6.
    sizes = [min_size, 4, 3, 5, 2, 6] * 6
    endog, exog, groups = _cluster_data(5150, sizes)
    cs = cov_struct.Stationary(max_lag=max_lag, grid=True)
    model = gee.GEE(endog, exog, groups, cov_struct=cs)
    result = model.fit(ctol=CTOL)

    resid = _pearson_resid(model, result.params)
    lag_sum = np.zeros(max_lag + 1)
    lag_n = np.zeros(max_lag + 1, dtype=np.intp)
    for r in resid:
        for d in range(min(max_lag + 1, len(r))):
            lag_sum[d] += np.mean(r[d:] * r[: len(r) - d])
            lag_n[d] += 1
    acf = np.where(lag_n > 0, lag_sum / np.maximum(lag_n, 1), 0)
    acf /= acf[0]
    assert_allclose(cs.dep_params, acf, rtol=1e-6)

    # The working correlation of each cluster is the Toeplitz matrix of the
    # autocorrelations, and the estimate is the generalized least squares
    # estimate with these correlations.
    acf = np.r_[acf, np.zeros(max(sizes))]
    xvx, xvy = 0, 0
    for i, lb in enumerate(model.group_labels):
        ii = model.group_indices[lb]
        vmat = toeplitz(acf[: len(ii)])
        cmat, is_cor = cs.covariance_matrix(result.fittedvalues[ii], i)
        assert is_cor
        assert_allclose(cmat, vmat, rtol=1e-6)
        rhs = (exog[ii], endog[ii])
        soln = cs.covariance_matrix_solve(np.zeros(len(ii)), i, np.ones(len(ii)), rhs)
        for x, y in zip(rhs, soln, strict=True):
            assert_allclose(y, np.linalg.solve(vmat, x), rtol=1e-6)
        xvx = xvx + exog[ii].T @ np.linalg.solve(vmat, exog[ii])
        xvy = xvy + exog[ii].T @ np.linalg.solve(vmat, endog[ii])
    assert_allclose(result.params, np.linalg.solve(xvx, xvy), rtol=1e-7)


def test_stationary_nogrid_moment_estimator():
    # Irregular times, a cluster with a single observation and a cluster
    # whose observations are all further apart than max_lag.  For each lag,
    # the products of Pearson residuals are averaged within each cluster
    # that has a pair at that lag, then over these clusters, and divided by
    # the mean squared Pearson residual.
    max_lag = 2
    times = [
        [0, 1, 2, 4],
        [0, 2, 3],
        [5],
        [0, 3, 6],
        [1, 2, 3, 4, 7],
        [0, 1],
    ] * 6
    sizes = [len(t) for t in times]
    endog, exog, groups = _cluster_data(2468, sizes)
    time = np.concatenate(times).astype(np.intp)
    model = gee.GEE(
        endog,
        exog,
        groups,
        time=time,
        cov_struct=cov_struct.Stationary(max_lag=max_lag, grid=False),
    )
    result = model.fit(ctol=CTOL)

    resid = _pearson_resid(model, result.params)
    tlist = [time[model.group_indices[lb]] for lb in model.group_labels]
    lag_sum = np.zeros(max_lag + 1)
    lag_n = np.zeros(max_lag + 1, dtype=np.intp)
    for r, t in zip(resid, tlist, strict=True):
        for d in range(max_lag + 1):
            prods = [
                r[j] * r[k]
                for j in range(len(r))
                for k in range(j)
                if abs(t[j] - t[k]) == d
            ]
            if prods:
                lag_sum[d] += np.mean(prods)
                lag_n[d] += 1
    msq = np.mean(np.concatenate(resid) ** 2)
    expected = np.where(lag_n > 0, lag_sum / np.maximum(lag_n, 1), 0) / msq
    # No two observations of a cluster share a time, so the lag-0 entry is
    # zero; atol is for that entry.
    assert lag_n[0] == 0
    assert_allclose(result.cov_struct.dep_params, expected, rtol=1e-6, atol=1e-14)

    smry = result.cov_struct.summary()
    assert_allclose(smry["Lag"], np.arange(max_lag + 1))
    assert_allclose(smry["Cov"], expected, rtol=1e-6, atol=1e-14)


@pytest.mark.parametrize("order", ["wave", "shuffled"])
def test_stationary_default_time_rows_not_sorted(order):
    # Without time, the time of an observation is its position among the
    # rows of its cluster, also when the rows are not sorted by cluster:
    # long data sorted by wave, then by subject, or clusters in another
    # order.  The fit is that of the rows sorted by cluster.
    sizes = [4, 3, 5] * 6
    endog, exog, groups = _cluster_data(31, sizes)
    position = np.concatenate([np.arange(s) for s in sizes])
    if order == "wave":
        rows = np.lexsort((groups, position))
    else:
        rng = np.random.default_rng(0)
        rows = np.concatenate(
            [np.flatnonzero(groups == g) for g in rng.permutation(len(sizes))]
        )

    def fit(r):
        cs = cov_struct.Stationary(max_lag=2, grid=False)
        model = gee.GEE(endog[r], exog[r], groups[r], cov_struct=cs)
        return model, model.fit(ctol=CTOL)

    _, ref = fit(np.arange(len(endog)))
    model, result = fit(rows)
    assert_allclose(model.time[:, 0], position[rows])
    assert_allclose(result.params, ref.params, rtol=1e-8)
    # The lag-0 entry is zero (no pair of observations shares a time); atol
    # is for that entry.
    assert_allclose(
        result.cov_struct.dep_params, ref.cov_struct.dep_params, rtol=1e-8, atol=1e-14
    )


def test_autoregressive_grid_moment_estimator():
    # Clusters with a single observation do not contribute to the lag-one
    # autocorrelation of the grid estimator.
    sizes = [1, 4, 3, 1, 5, 2] * 6
    endog, exog, groups = _cluster_data(1357, sizes)
    model = gee.GEE(
        endog, exog, groups, cov_struct=cov_struct.Autoregressive(grid=True)
    )
    result = model.fit(ctol=CTOL)

    lag0 = lag1 = 0.0
    for r in _pearson_resid(model, result.params):
        if len(r) > 1:
            lag1 += np.sum(r[1:] * r[:-1]) / (len(r) - 1)
            lag0 += np.sum(r**2) / len(r)
    assert_allclose(result.cov_struct.dep_params, lag1 / lag0, rtol=1e-6)


@pytest.mark.parametrize("rho", [0.3, 0.8])
@pytest.mark.parametrize("spacing", [1, 2.5])
def test_autoregressive_dist_func(rho, spacing):
    # As in test_autoregressive_bracketing of test_gee.py, each pair
    # contributes a constant times (ratio - a**d)**2, minimized at
    # a**d = ratio.  A distance function that doubles the time difference
    # gives a = ratio**(1 / (2 * spacing)).
    ratio = rho**spacing

    def dist_func(x, y):
        return 2 * np.abs(x - y).sum()

    endog = np.array([1.0, ratio, -1.0, -ratio])
    ar = cov_struct.Autoregressive(dist_func=dist_func, grid=False)
    model = gee.GEE(
        endog,
        np.ones((4, 1)),
        groups=np.repeat([0, 1], 2),
        time=np.tile([0, spacing], 2),
        cov_struct=ar,
    )
    model.fit(scale=1.0)
    assert ar.dist_func is dist_func
    assert_allclose(ar.dep_params, np.sqrt(rho), rtol=1e-7)


@pytest.mark.parametrize("kind", ["increasing", "unsorted", "dist_func"])
def test_autoregressive_nogrid_time_correlation(kind):
    # With grid=False, the working correlation of two observations is
    # dep_params ** distance, with the distance between their times, the
    # distance that dep_params is estimated for.  Irregular times, times
    # not in the order of the rows, a single observation, and equally
    # spaced times ([0, 3, 6]).  For a Gaussian model, the estimate is the
    # generalized least squares estimate with these correlations: the
    # fit stops after a step of the mean parameters, which solves the
    # estimating equations at the last dependence parameter.
    times = [[0, 1, 3, 4], [0, 2, 3], [5], [0, 3, 6], [1, 2, 3, 4, 7], [0, 1]] * 6
    if kind == "unsorted":
        rng = np.random.default_rng(0)
        times = [rng.permutation(t) for t in times]
    sizes = [len(t) for t in times]
    endog, exog, groups = _cluster_data(8642, sizes)
    time = np.concatenate(times).astype(np.float64)
    if kind == "dist_func":
        power = 0.5
    else:
        power = 1.0

    def dist_func(x, y):
        return np.abs(x - y).sum() ** power

    cs = cov_struct.Autoregressive(dist_func=dist_func, grid=False)
    model = gee.GEE(endog, exog, groups, time=time, cov_struct=cs)
    result = model.fit()
    rho = cs.dep_params
    assert 0.1 < rho < 0.9

    rng = np.random.default_rng(1)
    xvx, xvy = 0, 0
    for i, lb in enumerate(model.group_labels):
        ii = model.group_indices[lb]
        vmat = rho ** (np.abs(np.subtract.outer(time[ii], time[ii])) ** power)
        cmat, is_cor = cs.covariance_matrix(result.fittedvalues[ii], i)
        assert is_cor
        assert_allclose(cmat, vmat, rtol=1e-12)
        stdev = rng.uniform(0.5, 2, len(ii))
        rhs = (exog[ii], endog[ii])
        soln = cs.covariance_matrix_solve(np.zeros(len(ii)), i, stdev, rhs)
        cov = vmat * np.outer(stdev, stdev)
        for x, y in zip(rhs, soln, strict=True):
            assert_allclose(y, np.linalg.solve(cov, x), rtol=1e-10)
        xvx = xvx + exog[ii].T @ np.linalg.solve(vmat, exog[ii])
        xvy = xvy + exog[ii].T @ np.linalg.solve(vmat, endog[ii])
    assert_allclose(result.params, np.linalg.solve(xvx, xvy), rtol=1e-10)


@pytest.mark.filterwarnings(
    "error::statsmodels.tools.sm_exceptions.IterationLimitWarning"
)
@pytest.mark.parametrize("unit", [1.0, 1000.0])
def test_autoregressive_nogrid_close_times_independent(unit):
    # Independent observations at uniform times in [0, unit], the closest
    # two 2.6e-4 * unit apart.  The estimate is zero, so that the fit is
    # the independence fit.  With times in [0, 1], the search for dep_params
    # itself alternated between zero and about 1e-11, a correlation of 0.99
    # of the closest pair, and the fit reached the iteration limit.
    rng = np.random.default_rng(57)
    groups = np.repeat(np.arange(20), 5)
    exog = np.column_stack((np.ones(100), rng.standard_normal(100)))
    endog = rng.standard_normal(100)
    time = np.sort(rng.uniform(size=(20, 5)), axis=1).ravel()

    cs = cov_struct.Autoregressive(grid=False)
    model = gee.GEE(endog, exog, groups, time=unit * time, cov_struct=cs)
    result = model.fit()
    assert cs.dep_params == 0
    ind = gee.GEE(endog, exog, groups, cov_struct=cov_struct.Independence()).fit()
    assert_allclose(result.params, ind.params, rtol=1e-10)
    assert_allclose(result.bse, ind.bse, rtol=1e-10)


@pytest.mark.parametrize("seed", [11, 22, 33])
@pytest.mark.parametrize("unit", [1.0, 1 / 64])
def test_autoregressive_nogrid_objective(seed, unit):
    # The estimator regresses each observation on each earlier one in its
    # cluster, with coefficient dep_params ** distance, by least squares
    # with weights from the previous estimate.  Compare the last update of
    # the fit with a direct minimization of this objective over the decay
    # rate -log(dep_params), for irregular times with a decay of 3 per
    # unit of time.  In a unit 64 times as long, the decay is 192 per unit:
    # the search for dep_params itself stopped at 1e-8 and gave zero.
    rng = np.random.default_rng(seed)
    sizes = [4, 3, 5, 4, 2, 6] * 5
    groups = np.repeat(np.arange(len(sizes)), sizes)
    n = len(groups)
    exog = np.column_stack((np.ones(n), rng.standard_normal(n)))
    time = np.concatenate([np.sort(rng.uniform(size=k)) for k in sizes])
    endog = exog @ [1.0, 0.5]
    for g in range(len(sizes)):
        ii = groups == g
        corr = np.exp(-3 * np.abs(np.subtract.outer(time[ii], time[ii])))
        endog[ii] += np.linalg.cholesky(corr) @ rng.standard_normal(ii.sum())
    time = unit * time

    cs = cov_struct.Autoregressive(grid=False)
    model = gee.GEE(endog, exog, groups, time=time, cov_struct=cs)
    result = model.fit()

    # The last update used the mean parameters and the dependence parameter
    # of the iteration before.  The scale of the Pearson residuals does not
    # change the minimizer.
    resid = endog - exog @ result.fit_history["params"][-2]
    dep = result.fit_history["dep_params"][-2]
    pairs = []
    for lb in model.group_labels:
        ii = model.group_indices[lb]
        for j1 in range(len(ii)):
            for j0 in range(j1):
                dist = time[ii[j1]] - time[ii[j0]]
                pairs.append((resid[ii[j1]], resid[ii[j0]], dist))
    r1, r0, dist = np.array(pairs).T
    wts = 1 / (1 - dep ** (2 * dist))

    def objective(log_decay):
        coef = np.exp(-np.exp(log_decay) * dist)
        return np.sum(wts * (r1 - coef * r0) ** 2)

    grid = np.linspace(np.log(0.01 / unit), np.log(1e4 / unit), 2001)
    k = np.argmin([objective(x) for x in grid])
    opt = minimize_scalar(
        objective,
        bounds=(grid[k - 1], grid[k + 1]),
        method="bounded",
        options={"xatol": 1e-10},
    )
    decay = -np.log(cs.dep_params)
    # Brent's method finds the correlation of the closest pair, near one,
    # with a relative tolerance of 1.5e-8, so that the decay is less
    # precise; the objective is flat at the minimum.
    assert_allclose(decay, np.exp(opt.x), rtol=1e-4)
    assert objective(np.log(decay)) <= opt.fun * (1 + 1e-10)


@pytest.mark.parametrize("unit", [2.5, 0.5])
def test_autoregressive_nogrid_time_unit(unit):
    # Times that are the positions 0, 1, 2, ... in another unit give the
    # fit of the positions, with the dependence parameter of one unit of
    # time: the correlation of neighbours is the same.
    sizes = [1, 4, 3, 5, 2, 6] * 6
    endog, exog, groups = _cluster_data(4321, sizes)
    position = np.concatenate([np.arange(k) for k in sizes])

    def fit(time):
        cs = cov_struct.Autoregressive(grid=False)
        model = gee.GEE(endog, exog, groups, time=time, cov_struct=cs)
        return model.fit()

    ref = fit(position)
    result = fit(unit * position)
    rho = ref.cov_struct.dep_params
    assert 0.1 < rho < 0.9
    # Brent's method finds the dependence parameter with a relative
    # tolerance of 1.5e-8.
    assert_allclose(result.cov_struct.dep_params**unit, rho, rtol=1e-6)
    assert_allclose(result.params, ref.params, rtol=1e-6)
    assert_allclose(result.bse, ref.bse, rtol=1e-6)
    # Equally spaced times keep the tridiagonal inverse of the correlation
    # matrix: the generic solver, which records each factorization in
    # cov_adjust, is not used.
    assert ref.cov_struct.cov_adjust == []
    assert result.cov_struct.cov_adjust == []


def test_autoregressive_nogrid_rows_not_sorted():
    # The estimator regresses each observation on those before it in time,
    # so that the rows of each cluster in another order give the fit of the
    # rows sorted by (irregular) time.  The estimator used the order of the
    # rows.
    sizes = [4, 3, 5, 4, 2, 6] * 6
    endog, exog, groups = _cluster_data(1357, sizes)
    rng = np.random.default_rng(97531)
    time = [np.sort(rng.choice(24, size=k, replace=False)) for k in sizes]
    time = np.concatenate(time).astype(np.float64)
    rows = np.concatenate(
        [rng.permutation(np.flatnonzero(groups == g)) for g in range(len(sizes))]
    )

    def fit(r):
        cs = cov_struct.Autoregressive(grid=False)
        model = gee.GEE(endog[r], exog[r], groups[r], time=time[r], cov_struct=cs)
        return model.fit()

    ref = fit(np.arange(len(endog)))
    result = fit(rows)
    rho = ref.cov_struct.dep_params
    assert 0.1 < rho < 0.9
    # Brent's method finds the dependence parameter with a relative
    # tolerance of 1.5e-8, and the order of the rows changes the order of
    # the sums it minimizes.  Using the order of the rows changed rho by 1e-2
    # and params by 4e-4.
    assert_allclose(result.cov_struct.dep_params, rho, rtol=1e-6)
    assert_allclose(result.params, ref.params, rtol=1e-6)
    assert_allclose(result.bse, ref.bse, rtol=1e-6)


@pytest.mark.parametrize("sizes", ["same", "other"])
def test_autoregressive_nogrid_reused(sizes):
    # One instance passed to a second model, for example in analyses of
    # subgroups, gives the fit of a new instance: the estimator uses the
    # distances of the second model's times.  It used those of the first
    # model, which raised for another number of pairs of observations and
    # gave a wrong estimate for the same number.
    rng = np.random.default_rng(2468)

    def data(seed, sizes):
        endog, exog, groups = _cluster_data(seed, sizes)
        times = [np.sort(rng.choice(24, size=k, replace=False)) for k in sizes]
        return endog, exog, groups, np.concatenate(times).astype(np.float64)

    sizes1 = [4, 3, 5, 4, 2, 6] * 6
    sizes2 = sizes1 if sizes == "same" else [3, 5, 2] * 10
    shared = cov_struct.Autoregressive(grid=False)
    endog, exog, groups, time = data(1111, sizes1)
    gee.GEE(endog, exog, groups, time=time, cov_struct=shared).fit()
    endog, exog, groups, time = data(2222, sizes2)
    result = gee.GEE(endog, exog, groups, time=time, cov_struct=shared).fit()
    fresh = cov_struct.Autoregressive(grid=False)
    ref = gee.GEE(endog, exog, groups, time=time, cov_struct=fresh).fit()
    assert 0.1 < fresh.dep_params < 0.9
    # The fits start from different dependence parameters, the first
    # model's and zero; rtol for GEE's stopping rule.
    assert_allclose(shared.dep_params, fresh.dep_params, rtol=1e-6)
    assert_allclose(result.params, ref.params, rtol=1e-6)


def _woolf_pooled_or(tables):
    # Inverse variance weighted mean of the log odds ratios.
    lor = np.array([np.log(t[0, 0] * t[1, 1] / (t[0, 1] * t[1, 0])) for t in tables])
    wts = np.array([1 / np.sum(1 / t) for t in tables])
    return np.exp(np.sum(wts * lor) / np.sum(wts))


def test_global_odds_ratio_pooled_odds_ratio():
    gor = cov_struct.GlobalOddsRatio("ordinal")
    tables = [
        np.array([[10.0, 4.0], [3.0, 12.0]]),
        np.array([[7.0, 9.0], [2.0, 5.0]]),
        np.array([[20.0, 1.0], [6.0, 3.0]]),
    ]
    # The first table alone
    assert_allclose(gor.pooled_odds_ratio(tables[:1]), 120 / 12, rtol=1e-12)
    assert_allclose(gor.pooled_odds_ratio(tables), _woolf_pooled_or(tables), rtol=1e-12)
    # Without tables, the pooled odds ratio is 1 (independence)
    assert_allclose(gor.pooled_odds_ratio([]), 1.0, rtol=1e-15)


def _crude_or_reference(endog, groups, endog_type):
    # Tables of the indicators of all pairs of distinct observations
    # (subjects) in the same cluster, in both orders, for each pair of cut
    # points, pooled over the clusters.
    levels = np.unique(endog)
    ncut = len(levels) - 1
    tables = {}
    for g in np.unique(groups):
        y = endog[groups == g]
        if endog_type == "ordinal":
            ind = y[:, None] > levels[None, :ncut]
        else:
            ind = y[:, None] == levels[None, :ncut]
        ind = ind.astype(np.intp)
        for s in range(len(y)):
            for t in np.flatnonzero(np.arange(len(y)) != s):
                for k1 in range(ncut):
                    for k2 in range(k1 + 1):
                        tab = tables.setdefault((k2, k1), np.zeros((2, 2)))
                        tab[ind[s, k1], ind[t, k2]] += 1
    # Tables with a zero cell have no finite odds ratio
    keys = [ky for ky, tab in tables.items() if np.all(tab > 0)]
    return _woolf_pooled_or([tables[ky] for ky in keys]), keys


@pytest.mark.parametrize(
    "endog_type, klass, klass_ind",
    [
        ("ordinal", gee.OrdinalGEE, cov_struct.OrdinalIndependence),
        ("nominal", gee.NominalGEE, cov_struct.NominalIndependence),
    ],
)
def test_global_odds_ratio(endog_type, klass, klass_ind):
    endog, exog, groups = _load_categorical(CATEGORICAL_DATA[klass])
    result0 = klass(endog, exog, groups, cov_struct=klass_ind()).fit(ctol=CTOL)
    gor = _global_odds_ratio(endog_type)
    model = klass(endog, exog, groups, cov_struct=gor)
    result = model.fit(ctol=CTOL, start_params=result0.params)

    crude, keys = _crude_or_reference(endog, groups, endog_type)
    assert len(keys) == len(gor.cpp[0])
    assert_allclose(gor.crude_or, crude, rtol=1e-12)

    # With the odds ratio held at 1, the observations of different subjects
    # are independent, which is the independence structure.
    result1 = result.sensitivity_params(1.0, 1.0, 1)[0]
    assert_allclose(result1.cov_struct.dep_params, 1.0, rtol=1e-15)
    assert_allclose(result1.params, result0.params, rtol=1e-8)
    assert_allclose(result1.bse, result0.bse, rtol=1e-8)


@pytest.mark.parametrize(
    "endog_type, klass", [("ordinal", gee.OrdinalGEE), ("nominal", gee.NominalGEE)]
)
@pytest.mark.parametrize("swap", [False, True])
def test_global_odds_ratio_pairs_both_orders(endog_type, klass, swap):
    # Binary outcomes in clusters of two subjects: one cluster (1, 0), three
    # (0, 1), three (1, 1) and two (0, 0).  Each pair of subjects enters the
    # table of the single cut point in both orders, so the table has the
    # cells 2 * 2 (both 0), 1 + 3 twice (one of each) and 2 * 3 (both 1),
    # and its odds ratio is 4 * 6 / (4 * 4) = 1.5, also after swapping the
    # rows of the first cluster.  (The indicator is y for ordinal and 1 - y
    # for nominal data, which gives the same odds ratio.)
    pairs = [(1, 0)] + [(0, 1)] * 3 + [(1, 1)] * 3 + [(0, 0)] * 2
    endog = np.array(pairs, dtype=np.float64).ravel()
    if swap:
        endog[:2] = endog[1::-1]
    groups = np.repeat(np.arange(len(pairs)), 2)
    exog = np.linspace(-1, 1, len(endog))[:, None]
    gor = _global_odds_ratio(endog_type)
    klass(endog, exog, groups, cov_struct=gor)
    assert_allclose(gor.crude_or, 1.5, rtol=1e-12)
    assert_allclose(gor.dep_params, 1.5, rtol=1e-12)
    assert_allclose(gor.observed_crude_oddsratio(), 1.5, rtol=1e-12)


@pytest.mark.parametrize("endog_type", ["Ordinal", "NOMINAL"])
def test_global_odds_ratio_endog_type_case(endog_type):
    # endog_type is not case sensitive.  Within a subject, the indicators
    # of an ordinal outcome are nested, those of a nominal outcome are
    # exclusive.
    endog, exog, groups = _load_categorical(CATEGORICAL_DATA[gee.OrdinalGEE])
    out = []
    for name in [endog_type, endog_type.lower()]:
        gor = _global_odds_ratio(name)
        model = gee.OrdinalGEE(endog, exog, groups, cov_struct=gor)
        assert gor.endog_type == endog_type.lower()
        expval = np.linspace(0.6, 0.2, len(model.endog_li[0]))
        out.append(gor.covariance_matrix(expval, 0)[0])
    assert_allclose(out[0], out[1], rtol=1e-15)
    # The first subject's three indicators
    if endog_type == "Ordinal":
        block = np.minimum.outer(expval[:3], expval[:3])
    else:
        block = np.diag(expval[:3])
    assert_allclose(out[0][:3, :3], block - np.outer(expval[:3], expval[:3]), rtol=1e-15)


@pytest.mark.parametrize(
    "endog_type, error", [("ordered", ValueError), ("", ValueError), (None, TypeError)]
)
def test_global_odds_ratio_endog_type_invalid(endog_type, error):
    with pytest.raises(error, match="endog_type must be"):
        cov_struct.GlobalOddsRatio(endog_type)


@pytest.mark.parametrize("endog_type", ["nominal", "NOMINAL"])
def test_global_odds_ratio_nominal_deprecated(endog_type):
    # The global odds ratio is generally not a valid working dependence
    # structure for a nominal response.  "nominal" still gives the fit it
    # gave before (test_global_odds_ratio) and warns at the caller.
    match = r'GlobalOddsRatio\("nominal"\) is deprecated.*NominalIndependence'
    with pytest.warns(FutureWarning, match=match) as record:
        gor = cov_struct.GlobalOddsRatio(endog_type)
    assert gor.endog_type == "nominal"
    assert len(record) == 1
    assert record[0].filename == __file__


def test_global_odds_ratio_ordinal_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gor = cov_struct.GlobalOddsRatio("ordinal")
    assert gor.endog_type == "ordinal"


@pytest.mark.parametrize(
    "endog_type, klass, klass_ind",
    [
        ("ordinal", gee.OrdinalGEE, cov_struct.OrdinalIndependence),
        ("nominal", gee.NominalGEE, cov_struct.NominalIndependence),
    ],
)
def test_global_odds_ratio_row_order(endog_type, klass, klass_ind):
    # The fit does not depend on the order of the rows within the clusters.
    endog, exog, groups = _load_categorical(CATEGORICAL_DATA[klass])
    rng = np.random.default_rng(2468)
    shuffled = np.concatenate(
        [rng.permutation(np.flatnonzero(groups == g)) for g in np.unique(groups)]
    )
    out = []
    for rows in [np.arange(len(endog)), shuffled]:
        y, x, g = endog[rows], exog[rows], groups[rows]
        result0 = klass(y, x, g, cov_struct=klass_ind()).fit(ctol=CTOL)
        gor = _global_odds_ratio(endog_type)
        result = klass(y, x, g, cov_struct=gor).fit(
            ctol=CTOL, start_params=result0.params
        )
        out.append((gor.crude_or, gor.dep_params, result.params, result.bse))
    for ref, shuf in zip(out[0], out[1], strict=True):
        assert_allclose(shuf, ref, rtol=1e-8)


def _plackett_p11(a, b, psi):
    # The probability that two binary indicators with means a and b are both
    # 1 when their odds ratio is psi
    s = 1 + (a + b) * (psi - 1)
    return (s - np.sqrt(s**2 - 4 * psi * (psi - 1) * a * b)) / (2 * (psi - 1))


def test_global_odds_ratio_zero_cell():
    # The highest of four levels occurs at most once in each cluster, so no
    # pair of subjects has both indicators of the highest cut point equal to
    # 1.  The table of that pair of cut points has no finite odds ratio and
    # is left out of the crude and the fitted pooled odds ratios.
    rng = np.random.default_rng(6060)
    ngrp, m = 60, 3
    groups = np.repeat(np.arange(ngrp), m)
    exog = rng.standard_normal((ngrp * m, 1))
    latent = exog[:, 0] + np.repeat(rng.standard_normal(ngrp), m)
    latent += rng.logistic(size=ngrp * m)
    endog = np.digitize(latent, [-1.5, 0.0]).astype(np.float64)
    # The highest level in a random position of every third cluster
    endog[3 * m * np.arange(ngrp // 3) + rng.integers(0, m, ngrp // 3)] = 3

    gor = cov_struct.GlobalOddsRatio("ordinal")
    model = gee.OrdinalGEE(endog, exog, groups, cov_struct=gor)
    result = model.fit(ctol=CTOL)

    crude, keys = _crude_or_reference(endog, groups, "ordinal")
    assert sorted(keys) == sorted(set(gor.cpp[0]) - {(2, 2)})
    assert_allclose(gor.crude_or, crude, rtol=1e-12)

    # At the estimate, the pooled odds ratio of the tables of the fitted
    # joint probabilities of the same pairs of cut points equals the crude
    # odds ratio.
    ncut = 3
    mean = model.family.link.inverse(model.exog @ np.asarray(result.params))
    tables = {ky: np.zeros((2, 2)) for ky in keys}
    for lb in model.group_labels:
        mu = mean[model.group_indices[lb]].reshape(-1, ncut)
        for s in range(len(mu)):
            for t in np.flatnonzero(np.arange(len(mu)) != s):
                for k2, k1 in keys:
                    a, b = mu[s, k1], mu[t, k2]
                    p11 = _plackett_p11(a, b, gor.dep_params)
                    tables[(k2, k1)] += [[1 - a - b + p11, b - p11], [a - p11, p11]]
    fitted = _woolf_pooled_or(list(tables.values()))
    assert_allclose(fitted, gor.crude_or, rtol=1e-6)


def test_equivalence_requires_one_of_pairs_labels():
    with pytest.raises(ValueError, match="requires either"):
        cov_struct.Equivalence()
    with pytest.raises(ValueError, match="accepts only one"):
        cov_struct.Equivalence(pairs={0: {}}, labels=[0, 1])


def _pairs_from_labels(groups, labels):
    # Equivalence classes of the pairs of observations in a cluster, one
    # for each pair of labels, with the variances of each label in a class
    # of their own.  The indices are rows of the data.
    pairs = {}
    for g in np.unique(groups):
        ii = np.flatnonzero(groups == g)
        cl = {}
        for a in ii:
            for b in ii:
                if b > a:
                    continue
                la, lb = max(labels[a], labels[b]), min(labels[a], labels[b])
                key = f"{la}/{lb}/v" if a == b else f"{la}/{lb}"
                j1, j2 = cl.setdefault(key, ([], []))
                j1.append(a)
                j2.append(b)
        pairs[g] = {k: (np.array(v[0]), np.array(v[1])) for k, v in cl.items()}
    return pairs


@pytest.mark.parametrize("return_cov", [False, True])
def test_equivalence_labels(return_cov):
    # Labels that do not occur in every cluster.  The labels define the same
    # classes as the pairs built here by hand.
    rng = np.random.default_rng(97531)
    sizes = [4, 5, 3, 6] * 8
    endog, exog, groups = _cluster_data(8642, sizes)
    labels = rng.integers(0, 3, size=len(endog))
    labels[groups % 4 == 2] = 1  # a single label in some clusters

    model1 = gee.GEE(
        endog,
        exog,
        groups,
        cov_struct=cov_struct.Equivalence(labels=labels, return_cov=return_cov),
    )
    result1 = model1.fit(ctol=CTOL)
    pairs = _pairs_from_labels(groups, labels)
    model2 = gee.GEE(
        endog,
        exog,
        groups,
        cov_struct=cov_struct.Equivalence(pairs=pairs, return_cov=return_cov),
    )
    result2 = model2.fit(ctol=CTOL)
    assert_allclose(result1.params, result2.params, rtol=1e-8)
    dp1 = dict(result1.cov_struct.dep_params)
    dp2 = dict(result2.cov_struct.dep_params)
    assert dp1.keys() == dp2.keys()
    for key, value in dp1.items():
        assert_allclose(value, dp2[key], rtol=1e-8)

    # The moment estimators of the dependence parameters
    resid = np.concatenate(_pearson_resid(model1, result1.params))
    order = np.concatenate([model1.group_indices[lb] for lb in model1.group_labels])
    resid = resid[np.argsort(order)]
    nparams = exog.shape[1]
    for key, value in dp1.items():
        j1 = np.concatenate([pairs[g][key][0] for g in pairs if key in pairs[g]])
        j2 = np.concatenate([pairs[g][key][1] for g in pairs if key in pairs[g]])
        if return_cov:
            expected = np.sum(resid[j1] * resid[j2]) / (len(j1) - nparams)
        elif key.endswith("/v"):
            expected = 1.0
        else:
            expected = np.sum(resid[j1] * resid[j2])
            expected /= np.sqrt(np.sum(resid[j1] ** 2) * np.sum(resid[j2] ** 2))
        assert_allclose(value, expected, rtol=1e-6)


def test_equivalence_initialize_rng_deprecated():
    # rng is not used: the pairs are those of the initialization by GEE
    endog, exog, groups = _cluster_data(99, [4, 3, 5] * 4)
    labels = np.tile([0, 1, 1, 0], 12)[: len(endog)]
    eq1 = cov_struct.Equivalence(labels=labels)
    model = gee.GEE(endog, exog, groups, cov_struct=eq1)
    eq2 = cov_struct.Equivalence(labels=labels)
    with pytest.warns(FutureWarning, match="rng is not used"):
        eq2.initialize(model, rng=0)
    assert eq2.pairs.keys() == eq1.pairs.keys()
    for g, pairs in eq1.pairs.items():
        assert eq2.pairs[g].keys() == pairs.keys()
        for key, (j1, j2) in pairs.items():
            assert_allclose(eq2.pairs[g][key][0], j1, rtol=1e-15)
            assert_allclose(eq2.pairs[g][key][1], j2, rtol=1e-15)


def test_equivalence_single_label_is_exchangeable():
    # With a single label, the two classes are the variances and the
    # covariances of a cluster: the exchangeable structure up to the scale.
    endog, exog, groups = _cluster_data(1122, [4, 5, 3, 6] * 8)
    result1 = gee.GEE(endog, exog, groups, cov_struct=cov_struct.Exchangeable()).fit(
        ctol=CTOL
    )
    eq = cov_struct.Equivalence(labels=np.zeros(len(endog)), return_cov=True)
    result2 = gee.GEE(endog, exog, groups, cov_struct=eq).fit(ctol=CTOL)
    assert_allclose(result2.params, result1.params, rtol=1e-8)
    assert_allclose(result2.bse, result1.bse, rtol=1e-8)
    dp = result2.cov_struct.dep_params
    assert_allclose(
        dp["0.0/0.0"] / dp["0.0/0.0/v"], result1.cov_struct.dep_params, rtol=1e-6
    )


@pytest.mark.parametrize(
    "cov_type", ["robust", "naive", "bias_reduced", "morel_bokossa_neerchal"]
)
@pytest.mark.parametrize(
    "family, scale",
    [(Gaussian(), None), (Poisson(), "X2"), (Poisson(), None), (Binomial(), None)],
    ids=["gaussian", "poisson_x2", "poisson", "binomial"],
)
def test_equivalence_covariance_families(family, scale, cov_type):
    # With one label, the covariance structure is exchangeable, with the
    # variance estimated from the data. The variance function was ignored and
    # the scale entered the naive covariance twice.
    rng = np.random.default_rng(20261231)
    groups = np.repeat(np.arange(30), 4)
    exog = np.column_stack([np.ones(len(groups)), rng.standard_normal(len(groups))])
    eta = exog @ [0.3, 0.5] + np.repeat(rng.standard_normal(30), 4) / 2
    if isinstance(family, Gaussian):
        endog = eta + 3 * rng.standard_normal(len(groups))
    elif isinstance(family, Poisson):
        endog = rng.poisson(np.exp(eta))
    else:
        endog = rng.binomial(1, 1 / (1 + np.exp(-eta)))

    eq = cov_struct.Equivalence(labels=np.zeros(len(groups)), return_cov=True)
    model = gee.GEE(endog, exog, groups, family=family, cov_struct=eq)
    res = model.fit(ctol=CTOL, scale=scale, cov_type=cov_type)
    # the exchangeable correlation uses an estimated scale, as the covariance
    model_ex = gee.GEE(
        endog, exog, groups, family=family, cov_struct=cov_struct.Exchangeable()
    )
    res_ex = model_ex.fit(ctol=CTOL, scale="X2", cov_type=cov_type)
    assert_allclose(res.params, res_ex.params, rtol=1e-6)
    assert_allclose(res.bse, res_ex.bse, rtol=1e-6)


@pytest.mark.parametrize(
    "endog_name, family, params, bse_naive, bse_robust",
    [
        (
            "y_gauss",
            Gaussian(),
            [0.395594297268156, 0.478034608679616, -0.151813872012834],
            [0.192227526565835, 0.152300168192837, 0.33021090627066],
            [0.184464352095329, 0.16114525465489, 0.301244232077984],
        ),
        (
            "y_pois",
            Poisson(),
            [0.638259801471153, 0.516296190658357, -0.351754397020636],
            [0.171743072147389, 0.0907096870247961, 0.192223402375911],
            [0.169557348744129, 0.0453553048075545, 0.13535853637818],
        ),
    ],
    ids=["gaussian", "poisson"],
)
def test_equivalence_covariance_r_gee(
    endog_name, family, params, bse_naive, bse_robust
):
    # R 4.6.2, gee 4.13-30, with d the first 12 clusters of gee_fg_mbn.csv:
    #   gee(y ~ x1 + x2, id = id, data = d, family = family,
    #       corstr = "exchangeable", tol = 1e-14)
    path = Path(__file__).parent / "results" / "gee_fg_mbn.csv"
    data = pd.read_csv(path)
    data = data[data["id"] <= 12]
    exog = np.column_stack([np.ones(len(data)), data[["x1", "x2"]]])
    eq = cov_struct.Equivalence(labels=np.zeros(len(data)), return_cov=True)
    model = gee.GEE(
        data[endog_name], exog, data["id"], family=family, cov_struct=eq
    )
    res = model.fit(ctol=CTOL)
    assert_allclose(res.params, params, rtol=1e-8)
    assert_allclose(res.standard_errors("naive"), bse_naive, rtol=1e-8)
    assert_allclose(res.standard_errors("robust"), bse_robust, rtol=1e-8)


def test_equivalence_mixed_class_warns():
    # A class with both variances and covariances is treated as a variance
    # class, with initial value 1.
    endog, exog, groups = _cluster_data(3, [3] * 4)
    pairs = {}
    for g in range(4):
        b = 3 * g
        pairs[g] = {
            "mixed": (b + np.r_[0, 1, 2, 1], b + np.r_[0, 1, 2, 0]),
            "cov": (b + np.r_[2, 2], b + np.r_[0, 1]),
        }
    with pytest.warns(OutputWarning, match="both variance and covariance"):
        model = gee.GEE(endog, exog, groups, cov_struct=cov_struct.Equivalence(pairs))
    assert list(model.cov_struct.dep_params) == ["mixed"]
    assert_allclose(model.cov_struct.dep_params["mixed"], 1.0, rtol=1e-15)
    # The indices are converted to positions within the cluster.
    for g in range(4):
        assert_allclose(model.cov_struct.pairs[g]["cov"][0], [2, 2])
        assert_allclose(model.cov_struct.pairs[g]["cov"][1], [0, 1])


def _date_dist(x, y):
    return np.abs((x[0] - y[0]) / np.timedelta64(1, "D"))


def _timedelta_dist(x, y):
    return np.abs((x[0] - y[0]) / timedelta(days=1))


def _letter_dist(x, y):
    return float(abs(ord(str(x[0])) - ord(str(y[0]))))


def _ar_fit(time, dist_func):
    rng = np.random.default_rng(9016)
    nclust = 20
    groups = np.repeat(np.arange(nclust), 5)
    exog = np.column_stack((np.ones(5 * nclust), rng.standard_normal(5 * nclust)))
    endog = exog @ [1.0, 0.5] + rng.standard_normal(5 * nclust)
    endog += np.repeat(rng.standard_normal(nclust), 5)
    model = gee.GEE(
        endog,
        exog,
        groups=groups,
        time=np.tile(time, nclust),
        cov_struct=cov_struct.Autoregressive(dist_func=dist_func, grid=False),
    )
    return model.fit()


# days that are not equally spaced
DAYS = [0, 1, 3, 6, 10]


@pytest.mark.parametrize(
    "time, dist_func",
    [
        (np.datetime64("2020-01-01") + np.array(DAYS), _date_dist),
        (
            np.array([date(2020, 1, 1) + timedelta(days=d) for d in DAYS]),
            _timedelta_dist,
        ),
        (np.array([timedelta(days=d) for d in DAYS], dtype=object), _timedelta_dist),
    ],
    ids=["datetime64", "date", "timedelta"],
)
def test_autoregressive_date_time_deprecated(time, dist_func):
    expected = _ar_fit(np.array(DAYS), lambda x, y: np.abs(x - y).sum())
    with pytest.warns(FutureWarning, match="as floats are deprecated"):
        result = _ar_fit(time, dist_func)
    assert_allclose(result.params, expected.params, rtol=1e-10)
    assert_allclose(result.bse, expected.bse, rtol=1e-10)
    assert_allclose(
        result.cov_struct.dep_params, expected.cov_struct.dep_params, rtol=1e-10
    )


@pytest.mark.parametrize("dtype", [str, object])
def test_autoregressive_string_time_raises(dtype):
    # strings are ordered as text, e.g. t10 before t3
    with pytest.raises(ValueError, match="could not convert string"):
        _ar_fit(np.array(list("abcde"), dtype=dtype), _letter_dist)
