# STATA adds a constant no matter if you want to or not,
# so I cannot test for having no intercept. This also would make
# no sense for Oaxaca. All of these stata_results
# are from using the oaxaca command in STATA.
# Variance from STATA is bootstrapped. Sometimes STATA
# does not converge correctly, so mulitple iterations
# must be done.

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import stats

from statsmodels.datasets.ccard.data import load_pandas
from statsmodels.stats.oaxaca import OaxacaBlinder, OaxacaResults
from statsmodels.tools.tools import add_constant

pandas_df = load_pandas()
endog = pandas_df.endog.values
exog = add_constant(pandas_df.exog.values, prepend=False)
pd_endog, pd_exog = pandas_df.endog, add_constant(pandas_df.exog, prepend=False)


def test_oaxaca_results():
    rs = np.random.RandomState(0)
    model = OaxacaBlinder(endog, exog, 3, rng=rs)

    stata_results = np.array([158.7504, 321.7482, 75.45371, -238.4515])
    stata_results_pooled = np.array([158.7504, 130.8095, 27.94091])
    # Not from Stata: the standard deviations (ddof=0) of the 5000 bootstrap
    # replications drawn with RandomState(0), recomputed with numpy's lstsq
    # as in test_variance_bootstrap_recomputed. The standard errors of the
    # other bootstrap tests below with RandomState(0) were recomputed in the
    # same way.
    stata_results_std = np.array([716.95384, 69.729289, 718.16627])
    endow, coef, inter, gap = model.three_fold().params
    unexp, exp, gap = model.two_fold().params
    endow_var, coef_var, inter_var = model.three_fold(True).std
    np.testing.assert_almost_equal(gap, stata_results[0], 3)
    np.testing.assert_almost_equal(endow, stata_results[1], 3)
    np.testing.assert_almost_equal(coef, stata_results[2], 3)
    np.testing.assert_almost_equal(inter, stata_results[3], 3)

    np.testing.assert_almost_equal(gap, stata_results_pooled[0], 3)
    np.testing.assert_almost_equal(exp, stata_results_pooled[1], 3)
    np.testing.assert_almost_equal(unexp, stata_results_pooled[2], 3)

    np.testing.assert_almost_equal(endow_var, stata_results_std[0], 3)
    np.testing.assert_almost_equal(coef_var, stata_results_std[1], 3)
    np.testing.assert_almost_equal(inter_var, stata_results_std[2], 3)


@pytest.mark.parametrize("convert", [list, tuple])
def test_oaxaca_exog_sequences(convert):
    # array_like exog: a list or tuple of rows raised TypeError
    model = OaxacaBlinder(endog.tolist(), convert(map(convert, exog)), 3)
    endow, coef, inter, gap = model.three_fold().params
    unexp, exp, _ = model.two_fold().params
    # Stata, see test_oaxaca_results
    np.testing.assert_allclose(
        [gap, endow, coef, inter], [158.7504, 321.7482, 75.45371, -238.4515], rtol=1e-6
    )
    np.testing.assert_allclose([exp, unexp], [130.8095, 27.94091], rtol=1e-6)


class TestOaxacaNoSwap:
    @classmethod
    def setup_class(cls):
        cls.model = OaxacaBlinder(endog, exog, 3, swap=False)

    def test_results(self):
        stata_results = np.array([-158.7504, -83.29674, 162.9978, -238.4515])
        stata_results_pooled = np.array([-158.7504, -130.8095, -27.94091])
        endow, coef, inter, gap = self.model.three_fold().params
        unexp, exp, gap = self.model.two_fold().params
        np.testing.assert_almost_equal(gap, stata_results[0], 3)
        np.testing.assert_almost_equal(endow, stata_results[1], 3)
        np.testing.assert_almost_equal(coef, stata_results[2], 3)
        np.testing.assert_almost_equal(inter, stata_results[3], 3)

        np.testing.assert_almost_equal(gap, stata_results_pooled[0], 3)
        np.testing.assert_almost_equal(exp, stata_results_pooled[1], 3)
        np.testing.assert_almost_equal(unexp, stata_results_pooled[2], 3)


@pytest.mark.parametrize("pandas", [True, False])
def test_oaxaca_bifurcate_nan_deprecated(pandas):
    rs = np.random.default_rng(54321)
    nobs = 100
    group = rs.integers(0, 2, size=nobs).astype(float)
    x = rs.standard_normal(nobs)
    y = 1 + x + group + rs.standard_normal(nobs)
    group[[3, 10]] = np.nan
    keep = ~np.isnan(group)
    data = pd.DataFrame({"x": x, "group": group})
    if pandas:
        full, dropped, endog_, col = data, data[keep], pd.Series(y), "group"
    else:
        full, dropped = data.to_numpy(), data.to_numpy()[keep]
        endog_, col = y, 1
    with pytest.warns(FutureWarning, match="nan in the bifurcate column"):
        res = OaxacaBlinder(endog_, full, col, hasconst=False)
    expected = OaxacaBlinder(endog_[keep], dropped, col, hasconst=False)
    assert_allclose(res.gap, expected.gap, rtol=1e-12)
    assert_allclose(res.three_fold().params, expected.three_fold().params)
    for kind in ["pooled", "neumark", "cotton", "reimers"]:
        assert_allclose(
            res.two_fold(two_fold_type=kind).params,
            expected.two_fold(two_fold_type=kind).params,
        )


@pytest.mark.parametrize("n_groups", [1, 3])
def test_oaxaca_bifurcate_needs_two_groups(n_groups):
    # A third group was left out of the group regressions but kept in the
    # pooled one, a silently wrong decomposition; one group raised IndexError.
    groups = exog.copy()
    if n_groups == 1:
        groups[:, 3] = 1
    else:
        groups[:5, 3] = 2
    with pytest.raises(ValueError, match="exactly two distinct values, found"):
        OaxacaBlinder(endog, groups, 3)


class TestOaxacaPandas:
    @classmethod
    def setup_class(cls):
        cls.model = OaxacaBlinder(pd_endog, pd_exog, "OWNRENT")

    def test_results(self):
        stata_results = np.array([158.7504, 321.7482, 75.45371, -238.4515])
        stata_results_pooled = np.array([158.7504, 130.8095, 27.94091])
        endow, coef, inter, gap = self.model.three_fold().params
        unexp, exp, gap = self.model.two_fold().params
        np.testing.assert_almost_equal(gap, stata_results[0], 3)
        np.testing.assert_almost_equal(endow, stata_results[1], 3)
        np.testing.assert_almost_equal(coef, stata_results[2], 3)
        np.testing.assert_almost_equal(inter, stata_results[3], 3)

        np.testing.assert_almost_equal(gap, stata_results_pooled[0], 3)
        np.testing.assert_almost_equal(exp, stata_results_pooled[1], 3)
        np.testing.assert_almost_equal(unexp, stata_results_pooled[2], 3)


class TestOaxacaPandasNoSwap:
    @classmethod
    def setup_class(cls):
        cls.model = OaxacaBlinder(pd_endog, pd_exog, "OWNRENT", swap=False)

    def test_results(self):
        stata_results = np.array([-158.7504, -83.29674, 162.9978, -238.4515])
        stata_results_pooled = np.array([-158.7504, -130.8095, -27.94091])
        endow, coef, inter, gap = self.model.three_fold().params
        unexp, exp, gap = self.model.two_fold().params
        np.testing.assert_almost_equal(gap, stata_results[0], 3)
        np.testing.assert_almost_equal(endow, stata_results[1], 3)
        np.testing.assert_almost_equal(coef, stata_results[2], 3)
        np.testing.assert_almost_equal(inter, stata_results[3], 3)

        np.testing.assert_almost_equal(gap, stata_results_pooled[0], 3)
        np.testing.assert_almost_equal(exp, stata_results_pooled[1], 3)
        np.testing.assert_almost_equal(unexp, stata_results_pooled[2], 3)


@pytest.mark.parametrize("hasconst", [0, np.False_])
def test_oaxaca_hasconst_false_values(hasconst):
    # Only hasconst=False added the constant, 0 or numpy.False_ fitted the
    # models without one. Stata, see TestOaxacaNoConstPassed.
    model = OaxacaBlinder(
        pandas_df.endog.values, pandas_df.exog.values, 3, hasconst=hasconst
    )
    endow, coef, inter, gap = model.three_fold().params
    unexp, exp, _ = model.two_fold().params
    np.testing.assert_allclose(
        [gap, endow, coef, inter], [158.7504, 321.7482, 75.45371, -238.4515], rtol=1e-6
    )
    np.testing.assert_allclose([exp, unexp], [130.8095, 27.94091], rtol=1e-6)


def test_oaxaca_hasconst_none():
    # None is still treated like True: no constant is added
    data = (pandas_df.endog.values, pandas_df.exog.values, 3)
    res_none = OaxacaBlinder(*data, hasconst=None).two_fold().params
    res_true = OaxacaBlinder(*data, hasconst=True).two_fold().params
    res_false = OaxacaBlinder(*data, hasconst=False).two_fold().params
    np.testing.assert_allclose(res_none, res_true, rtol=1e-13)
    assert not np.allclose(res_none[:2], res_false[:2], rtol=1e-3)


@pytest.fixture
def two_group_data():
    rng = np.random.default_rng(20270102)
    nobs = 120
    group = np.repeat([0.0, 1.0], [50, 70])
    x1 = rng.standard_normal(nobs) + group
    x2 = rng.standard_normal(nobs) + 2 * group
    y = 1 + x1 * (1 + group) + x2 + 2 * group + rng.standard_normal(nobs)
    return y, x1, x2, group


def _decompositions(model, std):
    kwds = {"std": std, "n": 30}
    res = [model.three_fold(**kwds)]
    for two_fold_type in ("pooled", "neumark", "cotton", "reimers"):
        res.append(model.two_fold(two_fold_type=two_fold_type, **kwds))
    return res


@pytest.mark.parametrize("std", [False, True])
def test_oaxaca_negative_bifurcate_without_const(two_group_data, std):
    # -2 is the group column of exog as given. It was counted in exog with the
    # constant appended, which is x2.
    y, x1, x2, group = two_group_data
    exog_g = np.column_stack((x1, group, x2))
    negative = OaxacaBlinder(y, exog_g, -2, hasconst=False, rng=5214)
    positive = OaxacaBlinder(y, exog_g, 1, hasconst=False, rng=5214)
    for res, res2 in zip(
        _decompositions(negative, std), _decompositions(positive, std), strict=True
    ):
        assert_allclose(res.params, res2.params, rtol=1e-12)
        if std:
            assert_allclose(res.std, res2.std, rtol=1e-12)


# the regression of the group with the constant column is rank deficient
@pytest.mark.filterwarnings(
    "ignore::statsmodels.tools.sm_exceptions.SingularMatrixWarning"
)
@pytest.mark.parametrize("std", [False, True])
def test_oaxaca_column_constant_in_one_group(two_group_data, std):
    # A dummy that is 1 for every member of the first group: the constant was
    # only added to the other group, which raised.
    y, x1, _, group = two_group_data
    rng = np.random.default_rng(84)
    dummy = np.where(group == 0, 1.0, rng.integers(0, 2, len(y)))
    exog_g = np.column_stack((x1, dummy, group))
    added = OaxacaBlinder(y, exog_g, 2, hasconst=False, rng=5214)
    given = OaxacaBlinder(y, add_constant(exog_g, prepend=False), 2, rng=5214)
    for res, res2 in zip(
        _decompositions(added, std), _decompositions(given, std), strict=True
    ):
        assert_allclose(res.params, res2.params, rtol=1e-12)
        if std:
            assert_allclose(res.std, res2.std, rtol=1e-12)


@pytest.mark.parametrize("std", [1, np.True_])
def test_oaxaca_std_true_values(std):
    # Only std=True computed the bootstrap standard errors, other true values
    # were ignored and std was None.
    seed = 4128
    model = OaxacaBlinder(endog, exog, 3, rng=np.random.default_rng(seed))
    res3 = model.three_fold(std=std, n=20)
    res2 = model.two_fold(std=std, n=20)
    model = OaxacaBlinder(endog, exog, 3, rng=np.random.default_rng(seed))
    np.testing.assert_allclose(res3.std, model.three_fold(std=True, n=20).std, rtol=1e-13)
    np.testing.assert_allclose(res2.std, model.two_fold(std=True, n=20).std, rtol=1e-13)


class TestOaxacaNoConstPassed:
    @classmethod
    def setup_class(cls):
        cls.model = OaxacaBlinder(
            pandas_df.endog.values, pandas_df.exog.values, 3, hasconst=False
        )

    def test_results(self):
        stata_results = np.array([158.7504, 321.7482, 75.45371, -238.4515])
        stata_results_pooled = np.array([158.7504, 130.8095, 27.94091])
        endow, coef, inter, gap = self.model.three_fold().params
        unexp, exp, gap = self.model.two_fold().params
        np.testing.assert_almost_equal(gap, stata_results[0], 3)
        np.testing.assert_almost_equal(endow, stata_results[1], 3)
        np.testing.assert_almost_equal(coef, stata_results[2], 3)
        np.testing.assert_almost_equal(inter, stata_results[3], 3)

        np.testing.assert_almost_equal(gap, stata_results_pooled[0], 3)
        np.testing.assert_almost_equal(exp, stata_results_pooled[1], 3)
        np.testing.assert_almost_equal(unexp, stata_results_pooled[2], 3)


class TestOaxacaNoSwapNoConstPassed:
    @classmethod
    def setup_class(cls):
        cls.model = OaxacaBlinder(
            pandas_df.endog.values,
            pandas_df.exog.values,
            3,
            hasconst=False,
            swap=False,
        )

    def test_results(self):
        stata_results = np.array([-158.7504, -83.29674, 162.9978, -238.4515])
        stata_results_pooled = np.array([-158.7504, -130.8095, -27.94091])
        endow, coef, inter, gap = self.model.three_fold().params
        unexp, exp, gap = self.model.two_fold().params
        np.testing.assert_almost_equal(gap, stata_results[0], 3)
        np.testing.assert_almost_equal(endow, stata_results[1], 3)
        np.testing.assert_almost_equal(coef, stata_results[2], 3)
        np.testing.assert_almost_equal(inter, stata_results[3], 3)

        np.testing.assert_almost_equal(gap, stata_results_pooled[0], 3)
        np.testing.assert_almost_equal(exp, stata_results_pooled[1], 3)
        np.testing.assert_almost_equal(unexp, stata_results_pooled[2], 3)


class TestOaxacaPandasNoConstPassed:
    @classmethod
    def setup_class(cls):
        cls.model = OaxacaBlinder(
            pandas_df.endog, pandas_df.exog, "OWNRENT", hasconst=False
        )

    def test_results(self):
        stata_results = np.array([158.7504, 321.7482, 75.45371, -238.4515])
        stata_results_pooled = np.array([158.7504, 130.8095, 27.94091])
        endow, coef, inter, gap = self.model.three_fold().params
        unexp, exp, gap = self.model.two_fold().params
        np.testing.assert_almost_equal(gap, stata_results[0], 3)
        np.testing.assert_almost_equal(endow, stata_results[1], 3)
        np.testing.assert_almost_equal(coef, stata_results[2], 3)
        np.testing.assert_almost_equal(inter, stata_results[3], 3)

        np.testing.assert_almost_equal(gap, stata_results_pooled[0], 3)
        np.testing.assert_almost_equal(exp, stata_results_pooled[1], 3)
        np.testing.assert_almost_equal(unexp, stata_results_pooled[2], 3)


@pytest.mark.parametrize(
    "n_boot, conf, low, high",
    [(50, 0.9, 5, 45), (25, 0.9, 2, 23), (30, None, 0, 30), (30, 1, 0, 30)],
)
def test_variance_trimming_rounds(n_boot, conf, low, high):
    # The bootstrap standard errors are the standard deviations (ddof=0) of
    # the sorted replications low to high - 1, with low = round(n (1 - conf))
    # and high = n - low, divided by the standard deviation of the standard
    # normal distribution truncated at its 1 - conf and conf quantiles. The
    # default and conf=1 keep all replications. Truncation gave low = 4 for
    # n=50, conf=0.9 (50 * (1 - 0.9) is 4.999999999999999); high =
    # round(n conf) was 22 for n=25, conf=0.9, which dropped 2 replications
    # at the lower end and 3 at the upper end; the default was conf=0.99; and
    # the standard deviation was not rescaled. The replications are
    # recomputed from the same draws of the Generator: the rows are resampled
    # with rng.integers(0, nobs, nobs) and each group (homeowners first, the
    # group with the larger mean) is fitted by least squares.
    seed = 2911
    model = OaxacaBlinder(endog, exog, 3, rng=np.random.default_rng(seed))
    res = model.three_fold(std=True, n=n_boot, conf=conf)

    rng = np.random.default_rng(seed)
    nobs = len(endog)
    reps = []
    for _ in range(n_boot):
        idx = rng.integers(0, nobs, size=nobs)
        y, x = endog[idx], exog[idx]
        owner = x[:, 3] == 1
        x1, x2 = np.delete(x[owner], 3, axis=1), np.delete(x[~owner], 3, axis=1)
        b1 = np.linalg.lstsq(x1, y[owner], rcond=None)[0]
        b2 = np.linalg.lstsq(x2, y[~owner], rcond=None)[0]
        m1, m2 = x1.mean(0), x2.mean(0)
        reps.append([(m1 - m2) @ b2, m2 @ (b1 - b2), (m1 - m2) @ (b1 - b2)])
    reps = np.sort(np.asarray(reps), axis=0)
    if conf in (None, 1):
        scale = 1.0
    else:
        z = stats.norm.ppf(conf)
        scale = stats.truncnorm(-z, z).std()
    np.testing.assert_allclose(res.std, reps[low:high].std(0) / scale, rtol=1e-8)


class TestOaxacaPandasNoSwapNoConstPassed:
    @classmethod
    def setup_class(cls):
        cls.model = OaxacaBlinder(
            pandas_df.endog,
            pandas_df.exog,
            "OWNRENT",
            hasconst=False,
            swap=False,
        )

    def test_results(self):
        stata_results = np.array([-158.7504, -83.29674, 162.9978, -238.4515])
        stata_results_pooled = np.array([-158.7504, -130.8095, -27.94091])
        endow, coef, inter, gap = self.model.three_fold().params
        unexp, exp, gap = self.model.two_fold().params
        np.testing.assert_almost_equal(gap, stata_results[0], 3)
        np.testing.assert_almost_equal(endow, stata_results[1], 3)
        np.testing.assert_almost_equal(coef, stata_results[2], 3)
        np.testing.assert_almost_equal(inter, stata_results[3], 3)

        np.testing.assert_almost_equal(gap, stata_results_pooled[0], 3)
        np.testing.assert_almost_equal(exp, stata_results_pooled[1], 3)
        np.testing.assert_almost_equal(unexp, stata_results_pooled[2], 3)


class TestOneModel:
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(0)
        cls.one_model = OaxacaBlinder(
            pandas_df.endog, pandas_df.exog, "OWNRENT", hasconst=False, rng=rs
        ).two_fold(True, two_fold_type="self_submitted", submitted_weight=1)

    def test_results(self):
        unexp, exp, gap = self.one_model.params
        unexp_std, exp_std = self.one_model.std
        one_params_stata_results = np.array([75.45370, 83.29673, 158.75044])
        one_std_stata_results = np.array([69.72929, 78.60551])

        np.testing.assert_almost_equal(unexp, one_params_stata_results[0], 3)
        np.testing.assert_almost_equal(exp, one_params_stata_results[1], 3)
        np.testing.assert_almost_equal(gap, one_params_stata_results[2], 3)

        np.testing.assert_almost_equal(unexp_std, one_std_stata_results[0], 3)
        np.testing.assert_almost_equal(exp_std, one_std_stata_results[1], 3)


class TestZeroModel:
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(0)
        cls.zero_model = OaxacaBlinder(
            pandas_df.endog, pandas_df.exog, "OWNRENT", hasconst=False, rng=rs
        ).two_fold(True, two_fold_type="self_submitted", submitted_weight=0)

    def test_results(self):
        unexp, exp, gap = self.zero_model.params
        unexp_std, exp_std = self.zero_model.std
        zero_params_stata_results = np.array([-162.9978, 321.7482, 158.75044])
        zero_std_stata_results = np.array([731.80685, 716.95384])

        np.testing.assert_almost_equal(unexp, zero_params_stata_results[0], 3)
        np.testing.assert_almost_equal(exp, zero_params_stata_results[1], 3)
        np.testing.assert_almost_equal(gap, zero_params_stata_results[2], 3)

        np.testing.assert_almost_equal(unexp_std, zero_std_stata_results[0], 3)
        np.testing.assert_almost_equal(exp_std, zero_std_stata_results[1], 3)


# Unexplained and explained effects of the Stata oaxaca two-fold decomposition
# with weight(1) and weight(0), see TestOneModel and TestZeroModel. Both
# effects are linear in the weight w of beta* = w * beta_1 + (1 - w) * beta_2,
# so for any other weight they are the same combination of these two rows.
# Group 1 is OWNRENT == 1 (27 homeowners, mean 361.75), the group with the
# larger mean, group 2 is OWNRENT == 0 (45 renters, mean 203.00).
STATA_WEIGHT_1 = np.array([75.45370, 83.29673])
STATA_WEIGHT_0 = np.array([-162.9978, 321.7482])


def test_two_fold_reimers():
    # Reimers (1983) uses the average of the coefficients of both groups.
    model = OaxacaBlinder(pd_endog, pd_exog, "OWNRENT")
    unexp, exp, gap = model.two_fold(two_fold_type="reimers").params
    expected = (STATA_WEIGHT_1 + STATA_WEIGHT_0) / 2
    assert_allclose([unexp, exp], expected, rtol=1e-6)
    assert_allclose(unexp + exp, gap, rtol=1e-12)


def test_two_fold_cotton_no_swap():
    # Cotton (1988) weights the coefficients of each group by its share of the
    # observations. Without the swap the renters come first, so the effects
    # are those with the homeowners first with the sign reversed, and the
    # weight of the homeowners is their share 27 / 72.
    model = OaxacaBlinder(pd_endog, pd_exog, "OWNRENT", swap=False)
    unexp, exp, gap = model.two_fold(two_fold_type="cotton").params
    w_owners = 27 / 72
    expected = -(w_owners * STATA_WEIGHT_1 + (1 - w_owners) * STATA_WEIGHT_0)
    assert_allclose([unexp, exp], expected, rtol=1e-6)
    assert_allclose(unexp + exp, gap, rtol=1e-12)


def test_two_fold_self_submitted_requires_weight():
    model = OaxacaBlinder(pd_endog, pd_exog, "OWNRENT")
    with pytest.raises(ValueError, match="Please submit weights"):
        model.two_fold(two_fold_type="self_submitted")


def _ols_params(y, x):
    return np.linalg.lstsq(x, y, rcond=None)[0]


@pytest.mark.parametrize(
    "decomp", ["three_fold", "pooled", "neumark", "cotton", "reimers"]
)
def test_variance_bootstrap_recomputed(decomp):
    # The bootstrap standard errors recomputed from the same draws of a
    # Generator: each replication resamples the rows with
    # rng.integers(0, nobs, nobs) and fits each group (homeowners first, the
    # group with the larger mean) by least squares. With n=40 and conf=0.75
    # the standard deviation (ddof=0) is taken over the sorted replications
    # 10 to 29, round(40 * 0.25) to 40 - round(40 * 0.25) - 1, and divided by
    # the standard deviation of the standard normal distribution truncated
    # at its 0.25 and 0.75 quantiles.
    n_boot = 40
    model = OaxacaBlinder(endog, exog, 3, rng=np.random.default_rng(7349))
    if decomp == "three_fold":
        res = model.three_fold(std=True, n=n_boot, conf=0.75)
    else:
        res = model.two_fold(std=True, two_fold_type=decomp, n=n_boot, conf=0.75)

    rng = np.random.default_rng(7349)
    nobs = len(endog)
    reps = []
    for _ in range(n_boot):
        idx = rng.integers(0, nobs, size=nobs)
        y, x = endog[idx], exog[idx]
        owner = x[:, 3] == 1
        x1, x2 = np.delete(x[owner], 3, axis=1), np.delete(x[~owner], 3, axis=1)
        b1, b2 = _ols_params(y[owner], x1), _ols_params(y[~owner], x2)
        m1, m2 = x1.mean(0), x2.mean(0)
        if decomp == "three_fold":
            reps.append(
                [(m1 - m2) @ b2, m2 @ (b1 - b2), (m1 - m2) @ (b1 - b2)]
            )
            continue
        if decomp == "pooled":
            b_star = np.delete(_ols_params(y, x), 3)
        elif decomp == "neumark":
            # the pooled regression without the group indicator
            b_star = _ols_params(y, np.delete(x, 3, axis=1))
        elif decomp == "cotton":
            w1 = owner.sum() / nobs
            b_star = w1 * b1 + (1 - w1) * b2
        else:
            b_star = (b1 + b2) / 2
        reps.append([m1 @ (b1 - b_star) + m2 @ (b_star - b2), (m1 - m2) @ b_star])
    reps = np.sort(np.asarray(reps), axis=0)[10:30]
    scale = stats.truncnorm(*stats.norm.ppf([0.25, 0.75])).std()
    assert_allclose(res.std, reps.std(0) / scale, rtol=1e-8)


@pytest.mark.slow
class TestOmegaModel:
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(0)
        cls.omega_model = OaxacaBlinder(
            pandas_df.endog, pandas_df.exog, "OWNRENT", hasconst=False, rng=rs
        ).two_fold(True, two_fold_type="neumark")

    def test_results(self):
        unexp, exp, gap = self.omega_model.params
        unexp_std, exp_std = self.omega_model.std
        nue_params_stata_results = np.array([19.52467, 139.22577, 158.75044])
        nue_std_stata_results = np.array([64.46488, 52.06164])

        np.testing.assert_almost_equal(unexp, nue_params_stata_results[0], 3)
        np.testing.assert_almost_equal(exp, nue_params_stata_results[1], 3)
        np.testing.assert_almost_equal(gap, nue_params_stata_results[2], 3)

        np.testing.assert_almost_equal(unexp_std, nue_std_stata_results[0], 3)
        np.testing.assert_almost_equal(exp_std, nue_std_stata_results[1], 3)


@pytest.mark.parametrize("two_fold_type", ["Pooled", "Neumark", None])
def test_two_fold_unknown_type_warns(two_fold_type):
    # A two_fold_type other than the five types ran the pooled decomposition
    # silently. It warns now and will raise in statsmodels 0.18.0. Stata
    # values of the pooled (test_oaxaca_results) and Neumark (TestOmegaModel)
    # decompositions.
    import warnings

    pooled_stata = [27.94091, 130.8095, 158.7504]
    model = OaxacaBlinder(endog, exog, 3)
    match = "It will raise a ValueError in statsmodels 0.18.0"
    with pytest.warns(FutureWarning, match=match):
        res = model.two_fold(two_fold_type=two_fold_type)
    np.testing.assert_allclose(res.params, pooled_stata, rtol=1e-6)

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        res_pooled = model.two_fold(two_fold_type="pooled")
        res_neumark = model.two_fold(two_fold_type="neumark")
    np.testing.assert_allclose(res_pooled.params, res.params, rtol=1e-13)
    np.testing.assert_allclose(
        res_neumark.params, [19.52467, 139.22577, 158.75044], rtol=1e-6
    )


def test_two_fold_neumark_spelling():
    # "neumark", the spelling of Neumark (1988), ran the pooled decomposition.
    # It selects the decomposition of Neumark, with the coefficients of the
    # pooled regression without the group indicator, and "nuemark" is a
    # deprecated alias. Stata values of the Neumark decomposition
    # (TestOmegaModel); the bootstrap of "neumark" is checked in
    # test_variance_bootstrap_recomputed.
    import warnings

    seed = 1508
    model = OaxacaBlinder(endog, exog, 3, rng=np.random.default_rng(seed))
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        res = model.two_fold(std=True, two_fold_type="neumark", n=20)
    assert_allclose(res.params, [19.52467, 139.22577, 158.75044], rtol=1e-6)

    model = OaxacaBlinder(endog, exog, 3, rng=np.random.default_rng(seed))
    with pytest.warns(FutureWarning, match='"nuemark" is deprecated and will be'):
        res_alias = model.two_fold(std=True, two_fold_type="nuemark", n=20)
    assert_allclose(res_alias.params, res.params, rtol=1e-13)
    assert_allclose(res_alias.std, res.std, rtol=1e-13)


@pytest.mark.slow
class TestPooledModel:
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(0)
        cls.pooled_model = OaxacaBlinder(
            pandas_df.endog, pandas_df.exog, "OWNRENT", hasconst=False, rng=rs
        ).two_fold(True)

    def test_results(self):
        unexp, exp, gap = self.pooled_model.params
        unexp_std, exp_std = self.pooled_model.std
        pool_params_stata_results = np.array([27.940908, 130.809536, 158.75044])
        pool_std_stata_results = np.array([96.345306, 63.947188])

        np.testing.assert_almost_equal(unexp, pool_params_stata_results[0], 3)
        np.testing.assert_almost_equal(exp, pool_params_stata_results[1], 3)
        np.testing.assert_almost_equal(gap, pool_params_stata_results[2], 3)

        np.testing.assert_almost_equal(unexp_std, pool_std_stata_results[0], 3)
        np.testing.assert_almost_equal(exp_std, pool_std_stata_results[1], 3)


@pytest.mark.parametrize("swap", [True, False])
def test_cotton_weights_follow_swapped_groups(swap):
    # The Cotton (1988) weights are the sample shares of the groups, which
    # are 27 owners and 45 renters in this data. By default the groups are
    # swapped so that the owners, with the higher mean, come first. Reference
    # values from R 4.5.2, with the group regressions fit by lm:
    # f1 <- lm(AVGEXP ~ AGE + INCOME + INCOMESQ, data=subset(d, OWNRENT == 1))
    # f0 <- lm(AVGEXP ~ AGE + INCOME + INCOMESQ, data=subset(d, OWNRENT == 0))
    # bstar <- (27 * coef(f1) + 45 * coef(f0)) / 72
    # x1 <- colMeans(model.matrix(f1)); x0 <- colMeans(model.matrix(f0))
    # explained <- sum((x1 - x0) * bstar)
    # unexplained <- sum(x1 * (coef(f1) - bstar)) + sum(x0 * (bstar - coef(f0)))
    # The decomposition of renters minus owners, without the swap, has the
    # opposite signs.
    sign = 1 if swap else -1
    res = OaxacaBlinder(endog, exog, 3, swap=swap).two_fold(two_fold_type="cotton")
    unexp, exp, gap = res.params
    np.testing.assert_allclose(unexp, sign * -73.5784839291, rtol=1e-9)
    np.testing.assert_allclose(exp, sign * 232.328928374, rtol=1e-9)
    np.testing.assert_allclose(gap, sign * 158.750444444, rtol=1e-9)


@pytest.mark.parametrize("decomp_type", [1, 4, "2"])
def test_variance_unknown_decomp_type_raises(decomp_type):
    # variance ran all bootstrap replications and returned None
    model = OaxacaBlinder(endog, exog, 3, rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match="decomp_type must be 2 or 3"):
        model.variance(decomp_type, n=3)


@pytest.mark.parametrize("decomp", ["two_fold", "three_fold"])
@pytest.mark.parametrize(
    "conf, error, match",
    [
        (0.5, ValueError, r"conf must be in \(0.5, 1\], got 0.5"),
        (0.2, ValueError, r"conf must be in \(0.5, 1\], got 0.2"),
        (-0.9, ValueError, r"conf must be in \(0.5, 1\], got -0.9"),
        (1.5, ValueError, r"conf must be in \(0.5, 1\], got 1.5"),
        ("0.95", TypeError, "conf must be float_like"),
    ],
)
def test_variance_conf_invalid_raises(decomp, conf, error, match):
    # A conf of at most 0.5 kept no replications and returned nan, one above
    # 1 kept only some of the largest replications, and a str raised only
    # after all replications
    model = OaxacaBlinder(endog, exog, 3, rng=np.random.default_rng(0))
    with pytest.raises(error, match=match):
        getattr(model, decomp)(std=True, n=100, conf=conf)


@pytest.mark.slow
def test_oaxaca_results_summary(capsys):
    # Check the returned summary against the same Stata-verified values
    # test_oaxaca_results checks the underlying params/std against above.
    rs = np.random.RandomState(0)
    model = OaxacaBlinder(endog, exog, 3, rng=rs)

    three_fold = model.three_fold()
    out = three_fold.summary()
    assert capsys.readouterr().out == ""
    assert "Oaxaca-Blinder Three-fold Effects" in out
    endow, coef, inter, gap = three_fold.params
    assert f"Endowment Effect: {endow:.5f}" in out
    assert f"Coefficient Effect: {coef:.5f}" in out
    assert f"Interaction Effect: {inter:.5f}" in out
    assert f"Gap: {gap:.5f}" in out
    assert "Standard Error" not in out

    three_fold_std = model.three_fold(True)
    out_std = three_fold_std.summary()
    assert capsys.readouterr().out == ""
    endow_var, coef_var, inter_var = three_fold_std.std
    assert f"Endowment Standard Error: {endow_var:.5f}" in out_std
    assert f"Coefficient Standard Error: {coef_var:.5f}" in out_std
    assert f"Interaction Standard Error: {inter_var:.5f}" in out_std

    two_fold = model.two_fold()
    out_two = two_fold.summary()
    assert capsys.readouterr().out == ""
    assert "Oaxaca-Blinder Two-fold Effects" in out_two
    unexp, exp, gap2 = two_fold.params
    assert f"Unexplained Effect: {unexp:.5f}" in out_two
    assert f"Explained Effect: {exp:.5f}" in out_two
    assert f"Gap: {gap2:.5f}" in out_two

    two_fold_std = model.two_fold(True)
    out_two_std = two_fold_std.summary()
    assert capsys.readouterr().out == ""
    unexp_std, exp_std = two_fold_std.std
    assert f"Unexplained Standard Error: {unexp_std:.5f}" in out_two_std
    assert f"Explained Standard Error: {exp_std:.5f}" in out_two_std


@pytest.mark.parametrize("model_type", [1, 4, "2"])
def test_oaxaca_results_unknown_model_type_raises(model_type):
    # summary() of a result with another model_type returned None
    with pytest.raises(ValueError, match="model_type must be 2 or 3"):
        OaxacaResults((1.0, 2.0, 3.0), model_type)


@pytest.mark.parametrize(
    "model_type, params, std, expected",
    [
        (
            2,
            (1.234567, -2.345678, 0.0),
            None,
            (
                "Oaxaca-Blinder Two-fold Effects\n"
                "Unexplained Effect: 1.23457\n"
                "Explained Effect: -2.34568\n"
                "Gap: 0.00000"
            ),
        ),
        (
            2,
            (1.234567, -2.345678, 0.0),
            (0.123456, 0.234567),
            (
                "Oaxaca-Blinder Two-fold Effects\n"
                "Unexplained Effect: 1.23457\n"
                "Unexplained Standard Error: 0.12346\n"
                "Explained Effect: -2.34568\n"
                "Explained Standard Error: 0.23457\n"
                "Gap: 0.00000"
            ),
        ),
        (
            3,
            (1.234567, -2.345678, 3.456789, 0.0),
            None,
            (
                "Oaxaca-Blinder Three-fold Effects\n"
                "Endowment Effect: 1.23457\n"
                "Coefficient Effect: -2.34568\n"
                "Interaction Effect: 3.45679\n"
                "Gap: 0.00000"
            ),
        ),
        (
            3,
            (1.234567, -2.345678, 3.456789, 0.0),
            (0.123456, 0.234567, 0.345678),
            (
                "Oaxaca-Blinder Three-fold Effects\n"
                "Endowment Effect: 1.23457\n"
                "Endowment Standard Error: 0.12346\n"
                "Coefficient Effect: -2.34568\n"
                "Coefficient Standard Error: 0.23457\n"
                "Interaction Effect: 3.45679\n"
                "Interaction Standard Error: 0.34568\n"
                "Gap: 0.00000"
            ),
        ),
    ],
    ids=["two-fold", "two-fold-std", "three-fold", "three-fold-std"],
)
def test_oaxaca_summary_returns_text(model_type, params, std, expected, capsys):
    # Literal values isolate the display contract from estimation accuracy.
    result = OaxacaResults(params, model_type, std_val=std)

    summary = result.summary()

    assert isinstance(summary, str)
    assert summary == expected
    assert capsys.readouterr().out == ""
    assert result.params == params
    assert result.std == std


class _FixedRows(np.random.RandomState):
    # returns given bootstrap rows, one replication for each call of randint
    def __init__(self, rows):
        super().__init__(0)
        self._rows = iter(rows)

    def randint(self, *args, **kwargs):
        return next(self._rows)


# R package oaxaca 0.1.5, see results/generate_results_oaxaca.R: the bootstrap
# standard errors of 40 replications and the effects. The two-fold results are
# (unexplained, explained). The effects of cotton are from R, too, but not its
# standard errors, which use the share of the other group.
@pytest.mark.parametrize(
    "decomposition, effects, std",
    [
        (
            "three_fold",
            [321.7482445900214, 75.4537097650215, -238.4515099105985],
            [766.8598559284547, 53.9427392990742, 771.5318483490504],
        ),
        (
            "reimers",
            [-43.7720451902778, 202.522489634722],
            [388.9994232499964, 383.3864248544702],
        ),
        (
            "neumark",
            [19.5246701363914, 139.225774308053],
            [55.3739266582116, 48.6891491875066],
        ),
        (
            "pooled",
            [27.9409083893084, 130.809536055136],
            [83.0123055477552, 52.4324434788315],
        ),
        (
            "self_submitted",
            [-91.4623471723973, 250.212791616842],
            [542.2374380080124, 536.3814149748717],
        ),
        ("cotton", [-73.5784839291025, 232.328928373547], None),
    ],
)
def test_bootstrap_std_r(decomposition, effects, std):
    path = Path(__file__).parent / "results" / "oaxaca_bootstrap_rows.csv"
    rows = np.loadtxt(path, delimiter=",", dtype=np.intp)
    n = len(rows)
    model = OaxacaBlinder(endog, exog, 3, rng=_FixedRows(rows))
    kwds = {"std": std is not None, "n": n}
    if decomposition == "three_fold":
        res = model.three_fold(**kwds)
    else:
        weight = 0.3 if decomposition == "self_submitted" else None
        res = model.two_fold(
            two_fold_type=decomposition, submitted_weight=weight, **kwds
        )
    assert_allclose(res.params[:-1], effects, rtol=1e-10)
    if std is not None:
        # R divides by n - 1 and statsmodels by n
        assert_allclose(res.std, np.array(std) * np.sqrt((n - 1) / n), rtol=1e-10)
