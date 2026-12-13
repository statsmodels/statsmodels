"""
Tests corresponding to sandbox.regression.predstd

wls_prediction_std and atleast_2dcol are deprecated. The tests check the
warnings, that wls_prediction_std agrees with its replacement
get_prediction, atleast_2dcol, and predstd's error-handling branches.
"""
import numpy as np
from numpy.testing import assert_allclose, assert_array_less
import pytest
from scipy import stats

from statsmodels.regression.linear_model import OLS, WLS
from statsmodels.sandbox.regression.predstd import atleast_2dcol, wls_prediction_std
from statsmodels.tools.tools import add_constant

pytestmark = pytest.mark.filterwarnings(
    "ignore:statsmodels.sandbox.regression.predstd.:FutureWarning"
)


class TestAtleast2dcol:
    def test_1d_becomes_column(self):
        result = atleast_2dcol(np.array([1.0, 2.0, 3.0]))
        assert result.shape == (3, 1)
        assert_allclose(result[:, 0], [1.0, 2.0, 3.0])

    def test_0d_becomes_2d(self):
        result = atleast_2dcol(np.array(5.0))
        assert result.shape == (1, 1)
        assert_allclose(result, [[5.0]])

    def test_2d_input_raises(self):
        # documented scope is converting *from* 1d or 0d; already-2d (or
        # higher) input is rejected rather than passed through
        with pytest.raises(ValueError, match="too many dimensions"):
            atleast_2dcol(np.ones((2, 2)))

    def test_accepts_plain_list(self):
        result = atleast_2dcol([1, 2, 3])
        assert result.shape == (3, 1)


class TestWlsPredictionStd:
    @classmethod
    def setup_class(cls):
        rs = np.random.RandomState(0)
        n = 50
        x = rs.normal(size=(n, 2))
        cls.exog = add_constant(x)
        beta = np.array([1.0, 2.0, -1.0])
        cls.endog = cls.exog @ beta + rs.normal(size=n)
        cls.res_ols = OLS(cls.endog, cls.exog).fit()
        weights = rs.uniform(0.5, 2.0, size=n)
        cls.res_wls = WLS(cls.endog, cls.exog, weights=weights).fit()

    def test_default_exog_matches_nobs(self):
        predstd, lo, hi = wls_prediction_std(self.res_ols)
        assert predstd.shape == (50,)
        assert_array_less(lo, self.res_ols.fittedvalues)
        assert_array_less(self.res_ols.fittedvalues, hi)

    def test_explicit_exog_matches_default_subset(self):
        predstd_all, _, _ = wls_prediction_std(self.res_ols)
        predstd_sub, lo_sub, hi_sub = wls_prediction_std(
            self.res_ols, exog=self.exog[:5]
        )
        assert_allclose(predstd_sub, predstd_all[:5])

    def test_wls_default_exog_matches_nobs(self):
        predstd, lo, hi = wls_prediction_std(self.res_wls)
        assert predstd.shape == (50,)
        assert_array_less(lo, self.res_wls.fittedvalues)
        assert_array_less(self.res_wls.fittedvalues, hi)

    def test_narrower_alpha_gives_wider_interval(self):
        # alpha=0.10 is a lower confidence level than alpha=0.05, so its
        # interval should be narrower
        _, lo_05, hi_05 = wls_prediction_std(self.res_ols, alpha=0.05)
        _, lo_10, hi_10 = wls_prediction_std(self.res_ols, alpha=0.10)
        assert np.all((hi_10 - lo_10) < (hi_05 - lo_05))

    def test_wrong_exog_shape_raises(self):
        with pytest.raises(ValueError, match="wrong shape of exog"):
            wls_prediction_std(self.res_ols, exog=np.ones((5, 2)))

    def test_weights_shape_mismatch_raises(self):
        with pytest.raises(
            ValueError, match="weights and exog do not have matching shape"
        ):
            wls_prediction_std(
                self.res_ols, exog=self.exog[:5], weights=np.ones(3)
            )

    def test_explicit_weights_with_explicit_exog(self):
        weights = np.full(5, 3.0)
        predstd, lo, hi = wls_prediction_std(
            self.res_wls, exog=self.exog[:5], weights=weights
        )
        assert predstd.shape == (5,)
        # larger weight (smaller variance contribution) should give a
        # tighter interval than a smaller weight, all else equal
        predstd_small_w, _, _ = wls_prediction_std(
            self.res_wls, exog=self.exog[:5], weights=np.full(5, 0.5)
        )
        assert np.all(predstd < predstd_small_w)

    def test_scalar_weight_with_explicit_exog(self):
        predstd, lo, hi = wls_prediction_std(
            self.res_wls, exog=self.exog[:5], weights=2.0
        )
        assert predstd.shape == (5,)


@pytest.mark.parametrize(
    "func, args",
    [(atleast_2dcol, ([1.0, 2.0],)), (wls_prediction_std, None)],
    ids=["atleast_2dcol", "wls_prediction_std"],
)
def test_deprecated(func, args):
    if args is None:
        rng = np.random.default_rng(0)
        x = add_constant(rng.standard_normal(20))
        args = (OLS(x[:, 1] + rng.standard_normal(20), x).fit(),)
    match = rf"predstd\.{func.__name__} is deprecated"
    with pytest.warns(FutureWarning, match=match) as record:
        func(*args)
    assert len(record) == 1
    # the warning points at the caller
    assert record[0].filename == __file__


@pytest.fixture(scope="module")
def ols_wls_data():
    rng = np.random.default_rng(1234)
    nobs = 40
    exog = add_constant(rng.standard_normal((nobs, 2)))
    weights = rng.uniform(0.3, 3, size=nobs)
    endog = exog @ [1.0, 0.5, -1.0] + rng.standard_normal(nobs) / np.sqrt(weights)
    exog_new = add_constant(rng.standard_normal((5, 2)), has_constant="add")
    weights_new = rng.uniform(0.3, 3, size=5)
    return endog, exog, weights, exog_new, weights_new


@pytest.mark.parametrize("model", ["ols", "wls"])
@pytest.mark.parametrize("new", ["none", "exog", "exog_weights", "exog_scalar_weight"])
@pytest.mark.parametrize("alpha", [0.05, 0.1])
def test_replacement_get_prediction(ols_wls_data, model, new, alpha):
    # the replacement named in the deprecation message gives the same values
    endog, exog, weights, exog_new, weights_new = ols_wls_data
    if model == "ols":
        res = OLS(endog, exog).fit()
    else:
        res = WLS(endog, exog, weights=weights).fit()
    kwds = {
        "none": {},
        "exog": {"exog": exog_new},
        "exog_weights": {"exog": exog_new, "weights": weights_new},
        "exog_scalar_weight": {"exog": exog_new, "weights": 2.0},
    }[new]
    with pytest.warns(FutureWarning, match="wls_prediction_std is deprecated"):
        predstd, lower, upper = wls_prediction_std(res, alpha=alpha, **kwds)
    pred = res.get_prediction(kwds.get("exog"), weights=kwds.get("weights"))
    frame = pred.summary_frame(alpha=alpha)
    assert_allclose(pred.se_obs, predstd, rtol=1e-13)
    # atol: a bound can be close to zero, and the t quantiles (isf against
    # ppf) can differ in the last bit
    assert_allclose(frame["obs_ci_lower"], lower, rtol=1e-13, atol=1e-13)
    assert_allclose(frame["obs_ci_upper"], upper, rtol=1e-13, atol=1e-13)


def test_t_distribution_without_use_t(ols_wls_data):
    # unlike get_prediction, the interval uses t(df_resid) also when use_t
    # is False, as the deprecation note says
    endog, exog = ols_wls_data[:2]
    res = OLS(endog, exog).fit(cov_type="HC1")
    assert not res.use_t
    with pytest.warns(FutureWarning, match="wls_prediction_std is deprecated"):
        predstd, lower, upper = wls_prediction_std(res)
    pred = res.get_prediction()
    q = stats.t.isf(0.025, res.df_resid)
    assert_allclose(predstd, pred.se_obs, rtol=1e-13)
    assert_allclose(lower, res.fittedvalues - q * pred.se_obs, rtol=1e-13)
    assert_allclose(upper, res.fittedvalues + q * pred.se_obs, rtol=1e-13)
