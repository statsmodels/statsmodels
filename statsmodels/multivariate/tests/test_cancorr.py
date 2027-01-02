import json
from pathlib import Path
import re

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal
import pandas as pd
import pytest
from scipy.stats import f as f_dist

from statsmodels.multivariate.cancorr import CanCorr


@pytest.mark.parametrize("swap", [False, True])
def test_corr_test_unequal_dimensions(swap):
    # With 2 variables in one set and 3 in the other, Rao's F approximation of
    # the test that all canonical correlations are 0 is exact:
    # F = (1 - sqrt(L)) / sqrt(L) * (n - q - 2) / q on 2q and 2(n - q - 2)
    # degrees of freedom, with q = 3. The test is symmetric in the two sets.
    y = data_fit.iloc[:, 3:5]
    x = data_fit.iloc[:, :3]
    nobs, q = x.shape
    mod = CanCorr(x, y) if swap else CanCorr(y, x)
    res = mod.corr_test()
    lmd = np.prod(1 - mod.cancorr**2)
    df1, df2 = 2 * q, 2 * (nobs - q - 2)
    f_value = (1 - np.sqrt(lmd)) / np.sqrt(lmd) * df2 / df1
    row = res.stats.loc[0].astype(float)
    assert_allclose(row["Num DF"], df1, rtol=1e-12)
    assert_allclose(row["Den DF"], df2, rtol=1e-12)
    assert_allclose(row["F Value"], f_value, rtol=1e-10)
    assert_allclose(row["Pr > F"], f_dist.sf(f_value, df1, df2), rtol=1e-10)
    # the same test as the multivariate Wilks' lambda
    wilks = res.stats_mv.loc["Wilks' lambda"].astype(float)
    for col in ("Den DF", "F Value", "Pr > F"):
        assert_allclose(row[col], wilks[col], rtol=1e-10)
    # second correlation: 1 and 2 remaining variables, n - 3/2 - (2 + 3)/2
    assert_allclose(float(res.stats.loc[1, "Den DF"]), nobs - 4, rtol=1e-12)


def test_corr_test_single_exog():
    # With one exog variable the test is the F test of the regression of exog
    # on endog. R 4.6.2: summary(lm(y ~ x)), x = data_fit[, 1:3],
    # y = data_fit[, 4]
    mod = CanCorr(data_fit.iloc[:, :3], data_fit.iloc[:, 3])
    row = mod.corr_test().stats.loc[0].astype(float)
    assert_allclose(row["Num DF"], 3, rtol=1e-12)
    assert_allclose(row["Den DF"], 16, rtol=1e-12)
    assert_allclose(row["F Value"], 2.7422321309603066, rtol=1e-10)
    assert_allclose(row["Pr > F"], 0.077418143713180218, rtol=1e-8)


@pytest.mark.parametrize("kind", ["series", "frame", "column", "1d"])
def test_cancorr_single_endog(kind):
    # A single endog variable used to raise. The canonical correlation is the
    # multiple correlation and the test is the regression F test. R 4.6.2:
    # cancor(x, y[, 1, drop = FALSE]) and summary(lm(y ~ x)) with
    # x = data_fit[, 1:3], y = data_fit[, 4]
    x = data_fit.iloc[:, :3]
    y = {
        "series": data_fit.iloc[:, 3],
        "frame": data_fit.iloc[:, [3]],
        "column": data_fit.iloc[:, [3]].to_numpy(),
        "1d": data_fit.iloc[:, 3].to_numpy(),
    }[kind]
    mod = CanCorr(y, x)
    assert_allclose(mod.cancorr, [0.58272766479456806], rtol=1e-10)
    assert mod.endog.shape == (20, 1)
    assert mod.y_cancoef.shape == (1, 1)
    assert mod.x_cancoef.shape == (3, 1)
    # unit-norm canonical variates whose inner product is the correlation
    yc = data_fit.iloc[:, [3]].to_numpy() - data_fit.iloc[:, 3].mean()
    xc = x.to_numpy() - x.to_numpy().mean(0)
    u = xc @ mod.x_cancoef
    v = yc @ mod.y_cancoef
    assert_allclose(u.T @ u, [[1.0]], rtol=1e-12)
    assert_allclose(v.T @ v, [[1.0]], rtol=1e-12)
    assert_allclose(u.T @ v, [[0.58272766479456806]], rtol=1e-10)
    row = mod.corr_test().stats.loc[0].astype(float)
    assert_allclose(row["Wilks' lambda"], 1 - 0.33957153131693008, rtol=1e-10)
    assert_allclose(row["Den DF"], 16, rtol=1e-12)
    assert_allclose(row["F Value"], 2.7422321309603066, rtol=1e-10)


def test_from_formula_deprecated():
    data = data_fit.set_axis(["x1", "x2", "x3", "y1", "y2", "y3"], axis=1)
    # a variable of the calling namespace, found through eval_env
    x3_local = data["x3"].to_numpy()  # noqa: F841
    match = "CanCorr.from_formula is deprecated"
    with pytest.warns(FutureWarning, match=match) as rec:
        mod = CanCorr.from_formula("y1 ~ x1 + x2 + x3_local - 1", data)
    assert len(rec) == 1
    # the warning points at the caller
    assert rec[0].filename == __file__
    assert mod.exog_names == ["x1", "x2", "x3_local"]
    # the multiple correlation of y1 and x1, x2, x3, as in
    # test_cancorr_single_endog
    assert_allclose(mod.cancorr, [0.58272766479456806], rtol=1e-10)
    expected = CanCorr(data["y1"], data[["x1", "x2", "x3"]])
    assert_allclose(mod.x_cancoef, expected.x_cancoef, rtol=1e-10)
    assert_allclose(mod.y_cancoef, expected.y_cancoef, rtol=1e-10)
    # subset and drop_cols
    with pytest.warns(FutureWarning, match=match):
        mod = CanCorr.from_formula(
            "y1 ~ x1 + x2 + x3 - 1", data, subset=data.index[2:17], drop_cols=["x3"]
        )
    expected = CanCorr(data["y1"].iloc[2:17], data[["x1", "x2"]].iloc[2:17])
    assert mod.exog_names == ["x1", "x2"]
    assert_allclose(mod.cancorr, expected.cancorr, rtol=1e-10)
    # An intercept makes exog collinear, and more than one endog is refused
    with pytest.warns(FutureWarning, match=match):
        with pytest.raises(ValueError, match="exog is collinear"):
            CanCorr.from_formula("y1 ~ x1 + x2 + x3", data)
    with pytest.warns(FutureWarning, match=match):
        with pytest.raises(ValueError, match="multiple columns"):
            CanCorr.from_formula("y1 + y2 ~ x1 + x2 + x3 - 1", data)


data_fit =pd.DataFrame([[191, 36, 50,  5, 162,  60],
                         [189, 37, 52,  2, 110,  60],
                         [193, 38, 58, 12, 101, 101],
                         [162, 35, 62, 12, 105,  37],
                         [189, 35, 46, 13, 155,  58],
                         [182, 36, 56,  4, 101,  42],
                         [211, 38, 56,  8, 101,  38],
                         [167, 34, 60,  6, 125,  40],
                         [176, 31, 74, 15, 200,  40],
                         [154, 33, 56, 17, 251, 250],
                         [169, 34, 50, 17, 120,  38],
                         [166, 33, 52, 13, 210, 115],
                         [154, 34, 64, 14, 215, 105],
                         [247, 46, 50,  1,  50,  50],
                         [193, 36, 46,  6,  70,  31],
                         [202, 37, 62, 12, 210, 120],
                         [176, 37, 54,  4,  60,  25],
                         [157, 32, 52, 11, 230,  80],
                         [156, 33, 54, 15, 225,  73],
                         [138, 33, 68,  2, 110,  43]])


# Canonical correlations and coefficients for x = data_fit.iloc[:, :3] and
# y = data_fit.iloc[:, 3:3 + k_y], from R 4.6.2: cancor(x, y). Coefficient
# columns are unique only up to a sign shared by the x and y columns.
CANCOR_REFERENCE = {
    3: {
        "cor": [0.79560815441999200, 0.20055604110712308, 0.07257028621036736],
        "xcoef": [
            [-0.0072047295113582838, -0.0175088955455911591, 0.0017745414119844053],
            [0.1131574009771463690, 0.0845908552116433621, -0.0362554051300625485],
            [-0.0018810519614150673, -0.0073532317639249762, -0.0334332692619467228],
        ],
        "ycoef": [
            [-0.0151675887184586165, -0.01629797157942526262, 0.0562700237978269041],
            [-0.0038647904065390029, 0.00045280824546278727, -0.0045350070119746875],
            [0.0032052977280115137, 0.00475214189357879482, 0.0018737466791234052],
        ],
    },
    2: {
        "cor": [0.68139107352173145, 0.09940496976368382],
        # first 2 of the 3 columns of xcoef
        "xcoef": [
            [-0.0045851476517602616, -0.014602907473629434],
            [0.1001715112588607293, 0.096816656355339092],
            [-0.0001311931905688459, 0.017253775202434762],
        ],
        "ycoef": [
            [-0.0149442374795106126, -0.0585402517259075092],
            [-0.0026743501908799198, 0.0043480976664316126],
        ],
    },
}


@pytest.mark.parametrize("input_type", ["frame", "ndarray", "list"])
@pytest.mark.parametrize("k_y", [2, 3])
def test_cancorr_against_cancor(k_y, input_type):
    ref = CANCOR_REFERENCE[k_y]
    x = data_fit.iloc[:, :3]
    y = data_fit.iloc[:, 3 : 3 + k_y]
    if input_type == "ndarray":
        # integer data
        x, y = x.to_numpy(), y.to_numpy()
    elif input_type == "list":
        x, y = x.to_numpy().tolist(), y.to_numpy().tolist()
    mod = CanCorr(y, x)
    assert isinstance(mod.cancorr, np.ndarray)
    assert_allclose(mod.cancorr, ref["cor"], rtol=1e-10)
    xcoef = np.array(ref["xcoef"])
    ycoef = np.array(ref["ycoef"])
    assert mod.x_cancoef.shape == xcoef.shape
    assert mod.y_cancoef.shape == ycoef.shape
    signs = np.sign(np.sum(mod.x_cancoef * xcoef, axis=0))
    assert_allclose(mod.x_cancoef * signs, xcoef, rtol=1e-8)
    assert_allclose(mod.y_cancoef * signs, ycoef, rtol=1e-8)


def test_cancorr_single_exog():
    # a single exog variable: the canonical correlation is the multiple
    # correlation of exog on endog; R 4.6.2: cancor(x, y[, 1, drop = FALSE])
    x = data_fit.iloc[:, :3]
    y = data_fit.iloc[:, 3]
    mod = CanCorr(x, y)
    assert_allclose(mod.cancorr, [0.58272766479456806], rtol=1e-10)
    assert mod.x_cancoef.shape == (1, 1)
    assert mod.y_cancoef.shape == (3, 1)
    yc = y.to_numpy() - y.mean()
    assert_allclose(np.sum((yc[:, None] * mod.x_cancoef) ** 2), 1.0, rtol=1e-10)


def _cancorr_data(k_y, k_x, nobs=60, seed=0):
    rng = np.random.default_rng(seed)
    common = rng.standard_normal((nobs, 2))
    y = common @ rng.standard_normal((2, k_y)) + rng.standard_normal((nobs, k_y))
    x = common @ rng.standard_normal((2, k_x)) + rng.standard_normal((nobs, k_x))
    return y + 5.0, x - 2.0


@pytest.mark.parametrize("k_y, k_x", [(2, 4), (4, 2), (3, 3)])
def test_cancorr_identities(k_y, k_x):
    y, x = _cancorr_data(k_y, k_x)
    mod = CanCorr(y, x)
    k = min(k_y, k_x)
    yc = y - y.mean(0)
    xc = x - x.mean(0)
    u = xc @ mod.x_cancoef
    v = yc @ mod.y_cancoef
    # rounding set by the conditioning; atol on the scale of the unit
    # diagonal, for the off-diagonal elements that are 0
    assert_allclose(u.T @ u, np.eye(k), rtol=1e-10, atol=1e-10)
    assert_allclose(v.T @ v, np.eye(k), rtol=1e-10, atol=1e-10)
    assert_allclose(u.T @ v, np.diag(mod.cancorr), rtol=1e-10, atol=1e-12)
    # squared canonical correlations: the largest eigenvalues of
    # Sxx^-1 Sxy Syy^-1 Syx
    sxy = xc.T @ yc
    m = np.linalg.solve(xc.T @ xc, sxy) @ np.linalg.solve(yc.T @ yc, sxy.T)
    eigs = np.sort(np.linalg.eigvals(m).real)[::-1][:k]
    assert_allclose(mod.cancorr, np.sqrt(eigs), rtol=1e-10)
    assert np.all(np.diff(mod.cancorr) <= 0)


@pytest.mark.parametrize("k_y, k_x", [(2, 4), (4, 2), (3, 3)])
def test_corr_test_closed_form(k_y, k_x):
    y, x = _cancorr_data(k_y, k_x, seed=1)
    nobs = y.shape[0]
    mod = CanCorr(y, x)
    res = mod.corr_test()
    rho2 = mod.cancorr**2
    k = rho2.shape[0]

    value = res.stats_mv["Value"].astype(float)
    assert_allclose(value["Wilks' lambda"], np.prod(1 - rho2), rtol=1e-12)
    assert_allclose(value["Pillai's trace"], np.sum(rho2), rtol=1e-12)
    assert_allclose(
        value["Hotelling-Lawley trace"], np.sum(rho2 / (1 - rho2)), rtol=1e-12
    )
    assert_allclose(value["Roy's greatest root"], rho2[0] / (1 - rho2[0]), rtol=1e-12)

    stats = res.stats
    assert list(stats.index) == list(range(k))
    assert_allclose(stats["Canonical Correlation"].astype(float), mod.cancorr)
    wilks = [np.prod(1 - rho2[i:]) for i in range(k)]
    assert_allclose(stats["Wilks' lambda"].astype(float), wilks, rtol=1e-12)
    num_df = [(k_y - i) * (k_x - i) for i in range(k)]
    assert_allclose(stats["Num DF"].astype(float), num_df, rtol=1e-12)
    if k_y == k_x:
        # Rao's F approximation for the test that correlations i, i+1, ...
        # are all 0
        for i in range(k):
            p, q = k_y - i, k_x - i
            m = nobs - 1.5 - (k_y + k_x) / 2
            if p**2 + q**2 > 5:
                t = np.sqrt((p**2 * q**2 - 4) / (p**2 + q**2 - 5))
            else:
                t = 1
            df2 = m * t - p * q / 2 + 1
            lmd = wilks[i] ** (1 / t)
            f = (1 - lmd) / lmd * df2 / (p * q)
            row = stats.loc[i].astype(float)
            assert_allclose(row["Den DF"], df2, rtol=1e-12)
            assert_allclose(row["F Value"], f, rtol=1e-10)
            assert_allclose(row["Pr > F"], f_dist.sf(f, p * q, df2), rtol=1e-10)


@pytest.mark.parametrize("which", ["exog", "endog"])
@pytest.mark.parametrize("kind", ["combination", "constant"])
def test_cancorr_collinear(which, kind):
    y, x = _cancorr_data(3, 3, seed=2)
    bad = x if which == "exog" else y
    if kind == "combination":
        bad[:, 2] = bad[:, 0] - 2 * bad[:, 1]
    else:
        # a constant column is 0 once the means are removed
        bad[:, 2] = 1.0
    with pytest.raises(ValueError, match=f"{which} is collinear"):
        CanCorr(y, x)


@pytest.mark.parametrize("scale", [1e-12, 1e-6, 1.0, 1e6, 1e12])
def test_cancorr_collinear_scale_free(scale):
    # The collinearity check did not depend on the scale of the data: with
    # small values it rejected data that are not collinear, with large values
    # it let exactly collinear data through, with wrong results.
    y, x = _cancorr_data(2, 3, seed=4)
    ref = CanCorr(y, x)
    mod = CanCorr(y * scale, x * scale)
    assert_allclose(mod.cancorr, ref.cancorr, rtol=1e-10)
    # coefficient columns are unique up to a sign shared by x and y
    signs = np.sign(np.sum(mod.x_cancoef * ref.x_cancoef, axis=0))
    assert_allclose(mod.x_cancoef * scale * signs, ref.x_cancoef, rtol=1e-8)
    assert_allclose(mod.y_cancoef * scale * signs, ref.y_cancoef, rtol=1e-8)
    x_bad = x.copy()
    x_bad[:, 2] = x_bad[:, 0] - 2 * x_bad[:, 1]
    with pytest.raises(ValueError, match="exog is collinear"):
        CanCorr(y * scale, x_bad * scale)
    y_bad = y.copy()
    y_bad[:, 1] = 3 * y_bad[:, 0]
    with pytest.raises(ValueError, match="endog is collinear"):
        CanCorr(y_bad * scale, x * scale)


def test_cancorr_collinear_mixed_units():
    # columns in very different units are standardized before the check
    y, x = _cancorr_data(2, 3, seed=6)
    ref = CanCorr(y, x)
    units = np.array([1e6, 1e-6, 1.0])
    mod = CanCorr(y, x * units)
    assert_allclose(mod.cancorr, ref.cancorr, rtol=1e-10)
    signs = np.sign(np.sum(mod.x_cancoef * ref.x_cancoef, axis=0))
    assert_allclose(mod.x_cancoef * units[:, None] * signs, ref.x_cancoef, rtol=1e-8)
    # a constant column is collinear also when its demeaned values are
    # rounding errors rather than exact zeros
    x_const = x.copy()
    x_const[:, 2] = 0.1
    assert np.any(x_const[:, 2] - x_const[:, 2].mean() != 0)
    with pytest.raises(ValueError, match="exog is collinear"):
        CanCorr(y, x_const)
    # a small variation around a large level, like a time stamp in seconds,
    # is not constant; the offset costs about 1.7e9 * eps in precision
    offset = CanCorr(y, x + np.array([0.0, 0.0, 1.7e9]))
    assert_allclose(offset.cancorr, ref.cancorr, rtol=1e-5)


def test_cancorr_tolerance():
    y, x = _cancorr_data(2, 3, seed=5)
    noise = np.random.default_rng(5).standard_normal(x.shape[0])
    x[:, 2] = x[:, 0] + x[:, 1] + 1e-5 * noise
    # tolerance is relative to the largest singular value of the demeaned,
    # standardized data
    z = (x - x.mean(0)) / x.std(0)
    s = np.linalg.svd(z, compute_uv=False)
    ratio = s[-1] / s[0]
    mod = CanCorr(y, x, tolerance=ratio / 10)
    assert mod.cancorr.shape == (2,)
    with pytest.raises(ValueError, match="exog is collinear"):
        CanCorr(y, x, tolerance=ratio * 10)
    with pytest.raises(ValueError, match="exog is collinear"):
        CanCorr(y[:, ::-1], x, tolerance=ratio * 10)


def test_cancorr_missing_drop():
    y, x = _cancorr_data(2, 3, seed=3)
    y_nan = y.copy()
    y_nan[4, 1] = np.nan
    mod = CanCorr(y_nan, x, missing="drop")
    keep = np.arange(y.shape[0]) != 4
    expected = CanCorr(y[keep], x[keep])
    assert mod.endog.shape == (y.shape[0] - 1, 2)
    # the dropped rows can reach BLAS with another memory layout: rtol set by
    # the conditioning, atol on the scale of the coefficients for those near 0
    assert_allclose(mod.cancorr, expected.cancorr, rtol=1e-10)
    xcoef = expected.x_cancoef
    atol = 1e-10 * np.max(np.abs(xcoef))
    assert_allclose(mod.x_cancoef, xcoef, rtol=1e-10, atol=atol)


def test_cancorr():
    # Compare results to SAS example:
    # https://support.sas.com/documentation/cdl/en/statug/63347/HTML/default/
    # viewer.htm#statug_cancorr_sect020.htm

    X1 = data_fit.iloc[:, :3]
    Y1 = data_fit.iloc[:, 3:]
    mod = CanCorr(Y1, X1)
    r = mod.corr_test()
    assert_almost_equal(r.stats_mv.loc["Wilks' lambda", "Value"], 0.35039053, decimal=8)
    assert_almost_equal(
        r.stats_mv.loc["Pillai's trace", "Value"], 0.67848151, decimal=8
    )
    assert_almost_equal(
        r.stats_mv.loc["Hotelling-Lawley trace", "Value"], 1.77194146, decimal=8
    )
    assert_almost_equal(
        r.stats_mv.loc["Roy's greatest root", "Value"], 1.72473874, decimal=8
    )
    assert_almost_equal(r.stats_mv.loc["Wilks' lambda", "F Value"], 2.05, decimal=2)
    assert_almost_equal(r.stats_mv.loc["Pillai's trace", "F Value"], 1.56, decimal=2)
    assert_almost_equal(
        r.stats_mv.loc["Hotelling-Lawley trace", "F Value"], 2.64, decimal=2
    )
    assert_almost_equal(
        r.stats_mv.loc["Roy's greatest root", "F Value"], 9.20, decimal=2
    )
    assert_almost_equal(r.stats_mv.loc["Wilks' lambda", "Num DF"], 9, decimal=3)
    assert_almost_equal(r.stats_mv.loc["Pillai's trace", "Num DF"], 9, decimal=3)
    assert_almost_equal(
        r.stats_mv.loc["Hotelling-Lawley trace", "Num DF"], 9, decimal=3
    )
    assert_almost_equal(r.stats_mv.loc["Roy's greatest root", "Num DF"], 3, decimal=3)
    assert_almost_equal(r.stats_mv.loc["Wilks' lambda", "Den DF"], 34.223, decimal=3)
    assert_almost_equal(r.stats_mv.loc["Pillai's trace", "Den DF"], 48, decimal=3)
    assert_almost_equal(
        r.stats_mv.loc["Hotelling-Lawley trace", "Den DF"], 19.053, decimal=3
    )
    assert_almost_equal(r.stats_mv.loc["Roy's greatest root", "Den DF"], 16, decimal=3)
    assert_almost_equal(r.stats_mv.loc["Wilks' lambda", "Pr > F"], 0.0635, decimal=4)
    assert_almost_equal(r.stats_mv.loc["Pillai's trace", "Pr > F"], 0.1551, decimal=4)
    assert_almost_equal(
        r.stats_mv.loc["Hotelling-Lawley trace", "Pr > F"], 0.0357, decimal=4
    )
    assert_almost_equal(
        r.stats_mv.loc["Roy's greatest root", "Pr > F"], 0.0009, decimal=4
    )
    assert_almost_equal(r.stats.loc[0, "Wilks' lambda"], 0.35039053, decimal=8)
    assert_almost_equal(r.stats.loc[1, "Wilks' lambda"], 0.95472266, decimal=8)
    assert_almost_equal(r.stats.loc[2, "Wilks' lambda"], 0.99473355, decimal=8)
    assert_almost_equal(r.stats.loc[0, "F Value"], 2.05, decimal=2)
    assert_almost_equal(r.stats.loc[1, "F Value"], 0.18, decimal=2)
    assert_almost_equal(r.stats.loc[2, "F Value"], 0.08, decimal=2)
    assert_almost_equal(r.stats.loc[0, "Num DF"], 9, decimal=2)
    assert_almost_equal(r.stats.loc[1, "Num DF"], 4, decimal=2)
    assert_almost_equal(r.stats.loc[2, "Num DF"], 1, decimal=2)
    assert_almost_equal(r.stats.loc[0, "Den DF"], 34.223, decimal=3)
    assert_almost_equal(r.stats.loc[1, "Den DF"], 30, decimal=2)
    assert_almost_equal(r.stats.loc[2, "Den DF"], 16, decimal=2)
    assert_almost_equal(r.stats.loc[0, "Pr > F"], 0.0635, decimal=4)
    assert_almost_equal(r.stats.loc[1, "Pr > F"], 0.9491, decimal=4)
    assert_almost_equal(r.stats.loc[2, "Pr > F"], 0.7748, decimal=4)

    text = r.summary().as_text()
    assert str(r) == text
    assert "Cancorr results" in text
    assert "Multivariate Statistics and F Approximations" in text
    # Both tables have float columns. Each of their rows is shown with the
    # degrees of freedom that are integers without decimals and the other
    # values with 4 decimals
    shown_df = {
        # (Num DF, Den DF) as shown, None if not an integer
        0: ("9", None),
        1: ("4", "30"),
        2: ("1", "16"),
        "Wilks' lambda": ("9", None),
        "Pillai's trace": ("9", "48"),
        "Hotelling-Lawley trace": ("9", None),
        "Roy's greatest root": ("3", "16"),
    }
    for df in (r.stats, r.stats_mv):
        assert (df.dtypes == "float64").all()
        for label, row in zip(df.index, df.to_dict("records"), strict=True):
            dfs = dict(zip(["Num DF", "Den DF"], shown_df[label], strict=True))
            expected = [dfs.get(col) or f"{val:.4f}" for col, val in row.items()]
            pattern = rf"^\s*{re.escape(str(label))} +(.+)$"
            shown = re.findall(pattern, text, flags=re.MULTILINE)
            assert [line.split() for line in shown] == [expected]


@pytest.mark.parametrize("swap", [False, True])
@pytest.mark.parametrize("case", ["6x4", "5x2", "3x4"])
def test_corr_test_unequal_sets_r(case, swap):
    # R 4.6.2: CCP::p.asym(cancor(x, y)$cor, nobs, p, q, tstat="Wilks")
    # tests/results/generate_results_multivariate.R
    path = Path(__file__).resolve().parent / "results"
    text = (path / "results_multivariate_r.json").read_text(encoding="utf-8")
    ref = json.loads(text)["corr_test"][case]
    if case == "3x4":
        data = pd.read_csv(path / "mvreg.csv")
        x = data[["read", "write", "science"]].to_numpy()
        y = data[["locus_of_control", "self_concept", "motivation"]].to_numpy()
        y = np.column_stack([y, data["prog"] == "general"])
    else:
        x, y = (
            pd.read_csv(path / "ridge_cca" / "classical" / name, header=None)
            for name in ("x.csv", "y.csv")
        )
        p, q = map(int, case.split("x"))
        x, y = x.to_numpy()[:, :p], y.to_numpy()[:, :q]
    stats = (CanCorr(x, y) if swap else CanCorr(y, x)).corr_test().stats
    assert_allclose(stats["Canonical Correlation"], ref["cancorr"], rtol=1e-10)
    assert_allclose(stats["Wilks' lambda"], ref["wilks"], rtol=1e-10)
    assert_allclose(stats["Num DF"], ref["df1"], rtol=1e-12)
    assert_allclose(stats["Den DF"], ref["df2"], rtol=1e-12)
    assert_allclose(stats["F Value"], ref["F"], rtol=1e-10)
    assert_allclose(stats["Pr > F"], ref["pvalue"], rtol=1e-9)
