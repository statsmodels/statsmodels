from numbers import Integral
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
    # every value from both underlying tables actually appears rendered
    for df in (r.stats, r.stats_mv):
        for col in df.columns:
            for val in df[col]:
                # integers are shown as integers, other values with 4 decimals;
                # match whole numbers only, so that "9" does not match "9.0000"
                shown = str(val) if isinstance(val, Integral) else f"{val:.4f}"
                assert re.search(rf"(?<![\d.]){re.escape(shown)}(?![\d.])", text)
