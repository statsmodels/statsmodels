"""Test for panel robust covariance estimators after pooled ols
this follows the example from xtscc paper/help

Created on Tue May 22 20:27:57 2012

Author: Josef Perktold
"""

from statsmodels.compat.python import lmap

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal
import pytest

from statsmodels.regression.linear_model import OLS, WLS
import statsmodels.stats.sandwich_covariance as sw
from statsmodels.tools.tools import add_constant

# R 4.6.2, sandwich 3.1.3, with the data of _grunfeld_firms written to a csv
# file (columns firm, year, value, capital, invest):
#   library(sandwich)
#   d <- read.csv("grunfeld200.csv")
#   fm <- lm(invest ~ value + capital, data = d)
#   vcovJK(fm, cluster = ~firm, center = "estimate")  # cluster-crv3
#   vcovJK(fm, cluster = ~firm, center = "mean")  # cluster-jk
#   w <- 1 / d$capital
#   w <- w / mean(w)
#   fw <- lm(invest ~ value + capital, data = d, weights = w)
#   vcovJK(fw, cluster = ~firm, center = "estimate")
#   vcovJK(fw, cluster = ~firm, center = "mean")
# Rows and columns in R's order: (Intercept), value, capital
COV_JK_R = {
    ("ols", "cluster-crv3"): [
        [1211.97157865370514, 0.21734026725564201, -4.48479500388896479],
        [0.21734026725564201, 0.00026017599928057666, -0.00066643541643590664],
        [-4.48479500388896479, -0.00066643541643590664, 0.02170638763151611431],
    ],
    ("ols", "cluster-jk"): [
        [1184.91048888398564, 0.22592458776120891, -4.39717748219606186],
        [0.22592458776120891, 0.00025745288061945190, -0.00069422945187630361],
        [-4.39717748219606186, -0.00069422945187630361, 0.02142270245205979418],
    ],
    ("wls", "cluster-crv3"): [
        [113.926392528373697, -0.055720972888367866, -0.301172121070063969],
        [-0.055720972888367866, 0.00010551811460896029, 0.00051864139062095444],
        [-0.301172121070063969, 0.00051864139062095444, 0.00694238950613396393],
    ],
    ("wls", "cluster-jk"): [
        [113.028438926224084, -0.057007607804561558, -0.296204761176111608],
        [-0.057007607804561558, 0.00010367455676409422, 0.00052575888384728527],
        [-0.296204761176111608, 0.00052575888384728527, 0.00691491073188886009],
    ],
}


def _grunfeld_firms():
    # The first 200 rows, ten firms with 20 years each, as in
    # test_panel_robust_cov; exog is value, capital and the constant
    import statsmodels.datasets.grunfeld as gr

    data = gr.data.load_pandas()
    endog = np.asarray(data.endog[:200], dtype=float)
    exog = np.asarray(data.exog[["value", "capital"]][:200], dtype=float)
    exog = add_constant(exog, prepend=False)
    firm = np.asarray(data.exog["firm"][:200]).astype(str)
    year = np.asarray(data.exog["year"][:200]).astype(int)
    return endog, exog, firm, year


def test_panel_robust_cov():
    import statsmodels.datasets.grunfeld as gr

    from .results.results_panelrobust import results as res_stata

    dtapa = gr.data.load_pandas()
    # Stata example/data seems to miss last firm
    dtapa_endog = dtapa.endog[:200]
    dtapa_exog = dtapa.exog[:200]
    res = OLS(dtapa_endog, add_constant(dtapa_exog[["value", "capital"]],
              prepend=False)).fit()

    # time indicator in range(max Ti)
    time = np.require(dtapa_exog[["year"]], requirements="W")
    time -= time.min()
    time = np.squeeze(time).astype(int)

    # sw.cov_nw_panel requires bounds instead of index
    tidx = [(i*20, 20*(i+1)) for i in range(10)]

    # firm index in range(n_firms)
    firm_names, firm_id = np.unique(np.asarray(dtapa_exog[["firm"]], "S20"),
                                    return_inverse=True)

    # panel newey west standard errors
    cov = sw.cov_nw_panel(res, 0, tidx, use_correction="hac")
    # dropping numpy 1.4 soon
    # np.testing.assert_allclose(cov, res_stata.cov_pnw0_stata, rtol=1e-6)
    assert_almost_equal(cov, res_stata.cov_pnw0_stata, decimal=4)

    cov = sw.cov_nw_panel(res, 1, tidx, use_correction="hac")
    # np.testing.assert_allclose(cov, res_stata.cov_pnw1_stata, rtol=1e-6)
    assert_almost_equal(cov, res_stata.cov_pnw1_stata, decimal=4)

    cov = sw.cov_nw_panel(res, 4, tidx)  # check default
    # np.testing.assert_allclose(cov, res_stata.cov_pnw4_stata, rtol=1e-6)
    assert_almost_equal(cov, res_stata.cov_pnw4_stata, decimal=4)

    # cluster robust standard errors
    cov_clu = sw.cov_cluster(res, firm_id)
    assert_almost_equal(cov_clu, res_stata.cov_clu_stata, decimal=4)

    # cluster robust standard errors, non-int groups
    cov_clu = sw.cov_cluster(res, lmap(str, firm_id))
    assert_almost_equal(cov_clu, res_stata.cov_clu_stata, decimal=4)

    # Driscoll and Kraay panel robust standard errors
    rcov = sw.cov_nw_groupsum(res, 0, time, use_correction=0)
    assert_almost_equal(rcov, res_stata.cov_dk0_stata, decimal=4)

    rcov = sw.cov_nw_groupsum(res, 1, time, use_correction=0)
    assert_almost_equal(rcov, res_stata.cov_dk1_stata, decimal=4)

    rcov = sw.cov_nw_groupsum(res, 4, time)  # check default
    assert_almost_equal(rcov, res_stata.cov_dk4_stata, decimal=4)


@pytest.mark.parametrize("model", ["ols", "wls"])
@pytest.mark.parametrize("crv_type", ["cluster-crv3", "cluster-jk"])
def test_cov_cluster_jackknife(crv_type, model):
    endog, exog, firm, _ = _grunfeld_firms()
    if model == "wls":
        weights = 1 / exog[:, 1]
        weights /= weights.mean()
        res = WLS(endog, exog, weights=weights).fit()
    else:
        weights = np.ones(len(endog))
        res = OLS(endog, exog).fit()

    cov = sw.cov_cluster(res, firm, crv_type=crv_type)
    perm = [1, 2, 0]  # from R's order to the order of exog
    cov_r = np.array(COV_JK_R[(model, crv_type)])[np.ix_(perm, perm)]
    assert_allclose(cov, cov_r, rtol=1e-9)

    # Without the (G - 1) / G correction, the sum of the outer products of
    # the leave-one-firm-out estimates, centered at the full sample estimate
    # (CRV3) or at their mean (jackknife), refitted here with lstsq
    sqrt_w = np.sqrt(weights)
    wexog = exog * sqrt_w[:, None]
    wendog = endog * sqrt_w
    params = np.array(
        [
            np.linalg.lstsq(wexog[firm != g], wendog[firm != g], rcond=None)[0]
            for g in np.unique(firm)
        ]
    )
    center = res.params if crv_type == "cluster-crv3" else params.mean(0)
    dev = params - center
    cov = sw.cov_cluster(res, firm, use_correction=False, crv_type=crv_type)
    assert_allclose(cov, dev.T @ dev, rtol=1e-8)
    assert_allclose(cov * 9 / 10, cov_r, rtol=1e-9)


@pytest.mark.parametrize("model", ["ols", "wls"])
@pytest.mark.parametrize("crv_type", ["cluster-crv3", "cluster-jk"])
def test_cov_cluster_jackknife_units(crv_type, model):
    # In other units of the regressors, here dollars and not millions, the
    # covariance is rescaled. The rank check used X'X and raised
    endog, exog, firm, _ = _grunfeld_firms()
    weights = np.ones(len(endog))
    if model == "wls":
        weights = 1 / exog[:, 1]
        weights /= weights.mean()
    units = np.array([1e6, 1e9, 1.0])
    res = WLS(endog, exog * units, weights=weights).fit()

    cov = sw.cov_cluster(res, firm, crv_type=crv_type)
    perm = [1, 2, 0]  # from R's order to the order of exog
    cov_r = np.array(COV_JK_R[(model, crv_type)])[np.ix_(perm, perm)]
    assert_allclose(cov * np.outer(units, units), cov_r, rtol=1e-9)


@pytest.mark.parametrize("crv_type", ["cluster-crv3", "cluster-jk"])
def test_cov_cluster_jackknife_trend(crv_type):
    # A quadratic trend in the calendar year is of full rank, but raised. The
    # coefficient of year**2 is the same if the year is centered, where the
    # leave-one-firm-out estimates are well conditioned and computed here
    endog, _, firm, year = _grunfeld_firms()
    const = np.ones(len(endog))
    exog = np.column_stack([const, year, year**2])
    res = OLS(endog, exog).fit()

    t = year - year.mean()
    centered = np.column_stack([const, t, t**2])
    params = np.array(
        [
            np.linalg.lstsq(centered[firm != g], endog[firm != g], rcond=None)[0][2]
            for g in np.unique(firm)
        ]
    )
    if crv_type == "cluster-crv3":
        dev = params - np.linalg.lstsq(centered, endog, rcond=None)[0][2]
    else:
        dev = params - params.mean()

    cov = sw.cov_cluster(res, firm, use_correction=False, crv_type=crv_type)
    # the raw design has condition number 1e12
    assert_allclose(cov[2, 2], dev @ dev, rtol=1e-7)


@pytest.mark.parametrize("crv_type", ["cluster", "cluster-crv3", "cluster-jk"])
def test_cov_cluster_group_labels(crv_type):
    # The covariance does not depend on how the clusters are labeled
    endog, exog, firm, _ = _grunfeld_firms()
    res = OLS(endog, exog).fit()
    expected = sw.cov_cluster(res, firm, crv_type=crv_type)
    codes = np.unique(firm, return_inverse=True)[1].ravel()
    for group in (codes, 7 * codes + 3, codes.tolist(), codes.astype(float)):
        cov = sw.cov_cluster(res, group, crv_type=crv_type)
        assert_allclose(cov, expected, rtol=1e-12)


@pytest.mark.parametrize("crv_type", ["cluster", "cluster-crv3", "cluster-jk"])
def test_cov_cluster_group_column(crv_type):
    # A single column of labels is the 1-d group; with the jackknife types
    # an (nobs, 1) group raised an IndexError
    endog, exog, firm, _ = _grunfeld_firms()
    res = OLS(endog, exog).fit()
    expected = sw.cov_cluster(res, firm, crv_type=crv_type)
    # integer labels with the default int dtype are used without recoding
    codes = np.unique(firm, return_inverse=True)[1].ravel().astype(int)
    for group in (firm[:, None], codes[:, None], codes[:, None].tolist()):
        cov = sw.cov_cluster(res, group, crv_type=crv_type)
        assert_allclose(cov, expected, rtol=1e-12)


def test_cov_nw_panel_uniform_kernel_is_cluster():
    # With the uniform kernel and nlags covering all periods of a firm, the
    # panel HAC sums all products within a firm as the cluster robust
    # inner matrix does, and use_correction="cluster" uses the same small
    # sample correction as cov_cluster
    from .results.results_panelrobust import results as res_stata

    endog, exog, firm, _ = _grunfeld_firms()
    res = OLS(endog, exog).fit()
    tidx = [(i * 20, 20 * (i + 1)) for i in range(10)]

    expected = sw.cov_cluster(res, firm)
    assert_almost_equal(expected, res_stata.cov_clu_stata, decimal=4)
    for correction in ("cluster", "clu", "c"):
        cov = sw.cov_nw_panel(
            res, 19, tidx, weights_func=sw.weights_uniform, use_correction=correction
        )
        assert_allclose(cov, expected, rtol=1e-10)

    # nlags=0 without correction is White's HC0
    cov = sw.cov_nw_panel(res, 0, tidx, use_correction=False)
    assert_allclose(cov, res.cov_HC0, rtol=1e-10)


@pytest.mark.parametrize("correction", ["cluster", "clu", "c"])
def test_cov_nw_groupsum_corrections(correction):
    # With nlags=0 Driscoll and Kraay is the cluster robust covariance with
    # the time periods as clusters, also with the same correction. "clu"
    # gave no correction, unlike in cov_nw_panel.
    endog, exog, _, year = _grunfeld_firms()
    res = OLS(endog, exog).fit()
    time = year - year.min()
    cov = sw.cov_nw_groupsum(res, 0, time, use_correction=correction)
    assert_allclose(cov, sw.cov_cluster(res, time), rtol=1e-10)

    # "hac" uses the time series correction nobs / (nobs - k_params)
    cov0 = sw.cov_nw_groupsum(res, 4, time, use_correction=False)
    cov = sw.cov_nw_groupsum(res, 4, time, use_correction="hac")
    assert_allclose(cov, cov0 * 200 / 197, rtol=1e-12)


def _nw_panel_args(func):
    endog, exog, _, year = _grunfeld_firms()
    res = OLS(endog, exog).fit()
    if func == "cov_nw_panel":
        return res, 4, [(i * 20, 20 * (i + 1)) for i in range(10)]
    return res, 4, year - year.min()


@pytest.mark.parametrize("func", ["cov_nw_panel", "cov_nw_groupsum"])
@pytest.mark.parametrize("correction", [True, 1, "HAC", "clusters"])
def test_cov_nw_use_correction_unrecognized(func, correction):
    # Values that are not recognized gave no small sample correction
    # silently; they still do, with a FutureWarning, until statsmodels 0.18.0
    args = _nw_panel_args(func)
    expected = getattr(sw, func)(*args, use_correction=False)
    with pytest.warns(FutureWarning, match="is not recognized and gives no"):
        cov = getattr(sw, func)(*args, use_correction=correction)
    assert_allclose(cov, expected, rtol=1e-13)


@pytest.mark.parametrize("func", ["cov_nw_panel", "cov_nw_groupsum"])
@pytest.mark.parametrize("correction", [False, 0, None, "hac", "c", "clu", "cluster"])
def test_cov_nw_use_correction_recognized(func, correction, recwarn):
    getattr(sw, func)(*_nw_panel_args(func), use_correction=correction)
    assert not [w for w in recwarn if issubclass(w.category, FutureWarning)]


def test_cov_cluster_invalid_crv_type_raises():
    import pytest

    rs = np.random.RandomState(89012)
    exog = add_constant(rs.standard_normal((60, 2)))
    endog = exog @ [1.0, 0.5, -0.5] + rs.standard_normal(60)
    res = OLS(endog, exog).fit()
    group = np.repeat(np.arange(10), 6)

    with pytest.raises(ValueError, match="crv_type"):
        sw.cov_cluster(res, group, crv_type="not-a-crv-type")
    with pytest.raises(NotImplementedError, match="Two-way clustering"):
        sw.cov_cluster_2groups(res, group, group2=group, crv_type="not-a-crv-type")
    # cov_cluster_2groups only supports "cluster", not "cluster-crv3"/"cluster-jk"
    with pytest.raises(NotImplementedError, match="Two-way clustering"):
        sw.cov_cluster_2groups(res, group, group2=group, crv_type="cluster-crv3")


@pytest.mark.parametrize("crv_type", ["cluster-crv3", "cluster-jk"])
def test_cov_cluster_jackknife_raises(crv_type):
    from statsmodels.genmod.generalized_linear_model import GLM

    rng = np.random.default_rng(89014)
    exog = add_constant(rng.standard_normal((60, 2)))
    endog = exog @ [1.0, 0.5, -0.5] + rng.standard_normal(60)
    # integer labels with the default int dtype are used as they are
    group = 10 * np.repeat(np.arange(10, dtype=int), 6)

    # the leave-one-cluster-out refit needs a linear regression model
    res_glm = GLM(endog, exog).fit()
    with pytest.raises(TypeError, match="linear regression model"):
        sw.cov_cluster(res_glm, group, crv_type=crv_type)

    # a regressor that is nonzero only in cluster 30 is not identified
    # without that cluster; the message names the label
    exog_fe = np.column_stack([exog, (group == 30).astype(float)])
    res = OLS(endog, exog_fe).fit()
    with pytest.raises(ValueError, match="removing cluster 30 leaves a rank"):
        sw.cov_cluster(res, group, crv_type=crv_type)


def test_cov_cluster_single_cluster_raises():
    # a single cluster makes the small-sample correction divide by zero and
    # leaves the covariance undefined; every crv_type now raises the same
    # ValueError that only crv_type="cluster-crv3"/"cluster-jk" used to
    import pytest

    rs = np.random.RandomState(89013)
    exog = add_constant(rs.standard_normal((30, 2)))
    endog = exog @ [1.0, 0.5, -0.5] + rs.standard_normal(30)
    res = OLS(endog, exog).fit()
    group = np.ones(30, dtype=int)

    for kwargs in (
        {},
        {"use_correction": False},
        {"crv_type": "cluster-crv3"},
        {"crv_type": "cluster-jk"},
    ):
        with pytest.raises(ValueError, match="at least 2 clusters"):
            sw.cov_cluster(res, group, **kwargs)
