import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels.datasets import statecrime
from statsmodels.regression.linear_model import GLS, OLS, WLS
from statsmodels.stats.outliers_influence import (
    OLSInfluence,
    outlier_test,
    reset_ramsey,
    summary_table,
    variance_inflation_factor,
)
from statsmodels.tools import add_constant

# Data for the comparisons with R
R_ENDOG = np.array(
    [2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.5, 17.2, 21.9, 22.1, 24.6]
)
R_EXOG = np.column_stack(
    [np.ones(12), np.arange(1.0, 13.0), [1.0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0]]
)


def test_reset_stata():
    data = statecrime.load_pandas().data
    mod = OLS(data.violent, add_constant(data[["murder", "hs_grad"]]))
    res = mod.fit()
    stat = reset_ramsey(res, degree=4)
    assert_almost_equal(stat.fvalue, 1.52, decimal=2)
    assert_almost_equal(stat.pvalue, 0.2221, decimal=4)

    exog_idx = list(data.columns).index("urban")
    data_arr = np.asarray(data)
    vif = variance_inflation_factor(data_arr, exog_idx, standardize=False)
    assert_almost_equal(vif, 16.4394, decimal=4)

    exog_idx = list(data.columns).index("urban")
    vif_df = variance_inflation_factor(data, exog_idx, standardize=False)
    assert_almost_equal(vif_df, 16.4394, decimal=4)


@pytest.mark.parametrize(
    "degree, fvalue, df_num, df_denom, pvalue",
    [
        (3, 0.272007744948947, 2, 7, 0.76954521121271),
        (4, 0.245084531046962, 3, 6, 0.862066859220738),
    ],
)
def test_reset_ramsey_lmtest(degree, fvalue, df_num, df_denom, pvalue):
    # R 4.6.2, lmtest 0.9.40
    #   y <- c(2.1, 3.9, 6.2, 7.8, 10.1, 12.2, 13.8, 16.5, 17.2, 21.9, 22.1,
    #          24.6)
    #   x1 <- 1:12
    #   x2 <- c(1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0)
    #   resettest(y ~ x1 + x2, power = 2:3, type = "fitted")
    #   resettest(y ~ x1 + x2, power = 2:4, type = "fitted")
    res = reset_ramsey(OLS(R_ENDOG, R_EXOG).fit(), degree=degree)
    assert_allclose(res.fvalue, fvalue, rtol=1e-8)
    assert_allclose(res.pvalue, pvalue, rtol=1e-8)
    assert_equal((res.df_num, res.df_denom), (df_num, df_denom))


def test_reset_ramsey_degree_validation():
    # degrees below 2 have no powers to test and used to leak a bare numpy
    # error from the empty vander matrix
    rs = np.random.RandomState(12345)
    endog = rs.standard_normal(40)
    exog = np.column_stack([np.ones(40), rs.standard_normal((40, 2))])
    res = OLS(endog, exog).fit()
    with pytest.raises(ValueError, match="degree must be an integer >= 2"):
        reset_ramsey(res, degree=-1)
    with pytest.raises(ValueError, match="degree must be an integer >= 2"):
        reset_ramsey(res, degree=1)
    with pytest.raises(TypeError, match="degree"):
        reset_ramsey(res, degree=2.5)


# R 4.6.2, car 3.1.5, data as in test_reset_ramsey_lmtest
#   fit <- lm(y ~ x1 + x2)
#   outlierTest(fit, cutoff = Inf, n.max = Inf)
# The observations (1-based) ordered by the absolute studentized residuals,
# the studentized residuals and the unadjusted p-values. car reports the
# Bonferroni p-values n * p without truncation at one.
R_OUTLIER_ORDER = np.array([10, 9, 7, 4, 1, 8, 3, 11, 2, 5, 6, 12]) - 1
R_OUTLIER_RSTUDENT = np.array(
    [
        3.725739799264, -1.98910047677008, -0.96559593528341,
        -0.693802348843339, 0.652170054441289, 0.601147018072471,
        0.578597731106942, -0.358189917952445, -0.356055705931549,
        0.209912780151721, -0.192335706308342, -0.0944751989370382,
    ]
)  # fmt: skip
R_OUTLIER_P = np.array(
    [
        0.00582322726606596, 0.0818869706606235, 0.362524799601249,
        0.507447656854934, 0.532577885586137, 0.56438263148107,
        0.578781431876511, 0.72946869440789, 0.731005894028625,
        0.838983064978994, 0.852271897913629, 0.927055122076933,
    ]
)  # fmt: skip


def test_outlier_test_car_order_without_labels():
    # a model with ndarray data has no row labels, the result is an ndarray
    res = OLS(R_ENDOG, R_EXOG).fit()
    table = outlier_test(res, order=True)
    assert isinstance(table, np.ndarray)
    bonf = np.minimum(len(R_ENDOG) * R_OUTLIER_P, 1)
    expected = np.column_stack([R_OUTLIER_RSTUDENT, R_OUTLIER_P, bonf])
    assert_allclose(table, expected, rtol=1e-8)

    # in the original order of the observations
    table = outlier_test(res)
    assert_allclose(table[R_OUTLIER_ORDER], expected, rtol=1e-8)
    # the unadjusted p-value uses df_resid - 1 degrees of freedom
    assert_allclose(
        table[:, 1], 2 * stats.t.sf(np.abs(table[:, 0]), 12 - 3 - 1), rtol=1e-12
    )


@pytest.mark.parametrize("container", [list, tuple, pd.Series, np.asarray])
@pytest.mark.parametrize("method", ["bonf", "holm", "fdr_bh"])
def test_outlier_test_labels(container, method):
    res = OLS(R_ENDOG, R_EXOG).fit()
    names = [f"obs{i}" for i in range(12)]
    labels = container(names)
    table = outlier_test(res, method=method, labels=labels, order=True)
    assert isinstance(table, pd.DataFrame)
    assert_equal(list(table.columns), ["student_resid", "unadj_p", f"{method}(p)"])
    assert_equal(table.index.tolist(), [names[i] for i in R_OUTLIER_ORDER])
    assert_allclose(table["student_resid"], R_OUTLIER_RSTUDENT, rtol=1e-8)
    assert_allclose(table["unadj_p"], R_OUTLIER_P, rtol=1e-8)
    if method == "bonf":
        bonf = np.minimum(len(R_ENDOG) * R_OUTLIER_P, 1)
        assert_allclose(table.iloc[:, 2], bonf, rtol=1e-8)

    # only the observations with an adjusted p-value below the cutoff
    table = outlier_test(res, method=method, labels=labels, cutoff=0.1)
    assert_equal(table.index.tolist(), ["obs9"])


def test_outlier_test_requires_get_influence():
    # GLS results have no influence measures
    sigma = np.linspace(1, 2, 12)
    res = GLS(R_ENDOG, R_EXOG, sigma=sigma).fit()
    with pytest.raises(AttributeError, match="does not have a get_influence"):
        outlier_test(res)


# R 4.6.2, car 3.1.5, data as in test_reset_ramsey_lmtest
#   w <- c(1, 2, 1, 3, 1, 2, 1, 2, 3, 1, 2, 0.5)
#   fit <- lm(y ~ x1 + x2, weights = w)
#   outlierTest(fit, cutoff = Inf, n.max = Inf)
R_WLS_WEIGHTS = np.array([1, 2, 1, 3, 1, 2, 1, 2, 3, 1, 2, 0.5])
R_WLS_OUTLIER_ORDER = np.array([10, 9, 8, 4, 1, 3, 7, 5, 2, 12, 11, 6]) - 1
R_WLS_OUTLIER_RSTUDENT = np.array(
    [
        2.89765546253644857, -2.77114545308844029, 1.09878705666583221,
        -0.79850286491693190, 0.69095999599300983, 0.64566340252903898,
        -0.56161528441682684, 0.36488049176432297, -0.23737482027403992,
        0.12049141190451575, 0.03565489829699894, 0.00570232860041049,
    ]
)  # fmt: skip
R_WLS_OUTLIER_P = np.array(
    [
        0.0199633487668890, 0.0242537583473815, 0.3038257922688269,
        0.4476327944854955, 0.5091394404313183, 0.5365727969442449,
        0.5897606377831008, 0.7246581628390549, 0.8183320637235521,
        0.9070650925542332, 0.9724311427236181, 0.9955898571140205,
    ]
)  # fmt: skip


def test_outlier_test_wls():
    # WLS results have get_influence, outlier_test raised AttributeError
    res = WLS(R_ENDOG, R_EXOG, weights=R_WLS_WEIGHTS).fit()
    assert isinstance(res.get_influence(), OLSInfluence)
    table = outlier_test(res, order=True)
    bonf = np.minimum(len(R_ENDOG) * R_WLS_OUTLIER_P, 1)
    expected = np.column_stack([R_WLS_OUTLIER_RSTUDENT, R_WLS_OUTLIER_P, bonf])
    assert_allclose(table, expected, rtol=1e-8)
    table = outlier_test(res)
    assert_allclose(table[R_WLS_OUTLIER_ORDER], expected, rtol=1e-8)

    # the same as OLS on the whitened data
    sqrt_w = np.sqrt(R_WLS_WEIGHTS)
    res_ols = OLS(sqrt_w * R_ENDOG, sqrt_w[:, None] * R_EXOG).fit()
    assert_allclose(table, outlier_test(res_ols), rtol=1e-10)

    # pandas data, the row labels are the index of the result
    index = [f"obs{i}" for i in range(len(R_ENDOG))]
    endog = pd.Series(R_ENDOG, index=index)
    exog = pd.DataFrame(R_EXOG, index=index, columns=["const", "x1", "x2"])
    res = WLS(endog, exog, weights=R_WLS_WEIGHTS).fit()
    table = outlier_test(res, order=True)
    assert_equal(table.index.tolist(), [index[i] for i in R_WLS_OUTLIER_ORDER])
    assert_allclose(table, expected, rtol=1e-8)


@pytest.mark.parametrize("alpha", [0.05, 0.1])
def test_summary_table_prediction(alpha):
    # columns of the table against the prediction results and closed forms
    res = OLS(R_ENDOG, R_EXOG).fit()
    _, data, colnames = summary_table(res, alpha=alpha)
    assert data.shape == (12, len(colnames))
    frame = res.get_prediction().summary_frame(alpha=alpha)
    q, _ = np.linalg.qr(R_EXOG)
    hat = (q**2).sum(1)
    resid_se = np.sqrt(res.mse_resid * (1 - hat))
    expected = np.column_stack(
        [
            np.arange(1, 13),
            R_ENDOG,
            frame["mean"],
            frame["mean_se"],
            frame["mean_ci_lower"],
            frame["mean_ci_upper"],
            frame["obs_ci_lower"],
            frame["obs_ci_upper"],
            res.resid,
            resid_se,
            res.resid / resid_se,
            (res.resid / resid_se) ** 2 / 3 * hat / (1 - hat),
        ]
    )
    assert_allclose(data, expected, rtol=1e-10)


@pytest.mark.parametrize("exog_idx", [[2], (np.int64(2),)])
def test_variance_inflation_factor_one_element_deprecated(exog_idx):
    exog = np.random.default_rng(12345).standard_normal((30, 4))
    exog[:, 2] += exog[:, 1]
    with pytest.warns(FutureWarning, match="exog_idx with one element"):
        vif = variance_inflation_factor(exog, exog_idx)
    assert isinstance(vif, float)
    assert_allclose(vif, variance_inflation_factor(exog, 2), rtol=1e-13)


@pytest.mark.parametrize("exog_idx", [[-1], [4], [True], [2.0], [1, 2], []])
def test_variance_inflation_factor_list_raises(exog_idx):
    exog = np.random.default_rng(12345).standard_normal((30, 4))
    with pytest.raises((TypeError, ValueError), match="exog_idx"):
        variance_inflation_factor(exog, exog_idx)


def test_variance_inflation_factor_invalid_exog_idx_raises():
    # a negative exog_idx used Python wraparound and silently returned the
    # VIF of the LAST column under the caller's intended label
    rng = np.random.RandomState(987234)
    exog = np.column_stack([np.ones(50), rng.randn(50, 3)])
    with pytest.raises(ValueError, match="exog_idx must be in the range"):
        variance_inflation_factor(exog, -1)
    with pytest.raises(ValueError, match="exog_idx must be in the range"):
        variance_inflation_factor(exog, 4)

    # valid indices unchanged
    vif0 = variance_inflation_factor(exog, 0)
    assert np.isfinite(vif0)


@pytest.mark.parametrize("shift", [1e2, 1e4, 1e7])
@pytest.mark.parametrize("degree", [2, 5])
def test_reset_ramsey_shifted_endog(degree, shift):
    # the test does not depend on the mean of endog if there is a constant
    rng = np.random.default_rng(20270102)
    nobs = 60
    exog = add_constant(rng.standard_normal((nobs, 2)))
    endog = exog @ [1.0, 1.0, -0.5] + 0.3 * exog[:, 1] ** 2
    endog += rng.standard_normal(nobs)
    expected = reset_ramsey(OLS(endog, exog).fit(), degree=degree)
    actual = reset_ramsey(OLS(endog + shift, exog).fit(), degree=degree)
    assert actual.df_num == degree - 1
    assert_allclose(actual.fvalue, expected.fvalue, rtol=1e-5)
