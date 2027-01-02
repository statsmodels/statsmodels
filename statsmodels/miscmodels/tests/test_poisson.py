"""Testing GenericLikelihoodModel variations on Poisson"""

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
import pytest
from scipy import stats

import statsmodels.api as sm
from statsmodels.discrete.count_model import ZeroInflatedPoisson
from statsmodels.discrete.discrete_model import Poisson
from statsmodels.miscmodels.count import (
    PoissonGMLE,
    PoissonGMLEResults,
    PoissonOffsetGMLE,
    PoissonZiGMLE,
    maxabs,
    maxabsrel,
)
from statsmodels.tools.sm_exceptions import ValueWarning

DEC = 4
DEC4 = 4
DEC5 = 5


def test_api():
    from statsmodels.miscmodels import api
    from statsmodels.miscmodels.tmodel import TLinearModel

    expected = {
        "PoissonGMLE": PoissonGMLE,
        "PoissonOffsetGMLE": PoissonOffsetGMLE,
        "PoissonZiGMLE": PoissonZiGMLE,
        "TLinearModel": TLinearModel,
    }
    assert sorted(api.__all__) == sorted(expected)
    for name, cls in expected.items():
        assert getattr(api, name) is cls


class CompareMixin:

    def test_params(self):
        assert_almost_equal(self.res.params, self.res_glm.params, DEC5)
        assert_almost_equal(self.res.params, self.res_discrete.params, DEC5)

    def test_cov_params(self):
        assert_almost_equal(self.res.bse, self.res_glm.bse, DEC5)
        assert_almost_equal(self.res.bse, self.res_discrete.bse, DEC5)
        # TODO check problem with the following, precision is low,
        # dof error? last t-value is 22, 23, error is around 1% for PoissonMLE
        # this was with constant=1,
        # now changed constant=0.1 to make it less significant and test passes
        # overall precision for tstat looks like 1%

        # assert_almost_equal(self.res.tval, self.res_glm.t(), DEC)
        assert_almost_equal(self.res.tvalues, self.res_discrete.tvalues, DEC4)
        # assert_almost_equal(self.res.params, self.res_discrete.params)
        assert_almost_equal(self.res.pvalues, self.res_discrete.pvalues, DEC)

    def test_ttest(self):
        tt = self.res.t_test(np.eye(len(self.res.params)))
        from scipy import stats

        pvalue = stats.norm.sf(np.abs(tt.tvalue)) * 2
        assert_almost_equal(tt.tvalue, self.res.tvalues, DEC)
        assert_almost_equal(pvalue, self.res.pvalues, DEC)

    def test_df(self):
        res = self.res
        k_extra = getattr(self, "k_extra", 0)
        nobs, k_vars = res.model.exog.shape
        assert res.df_resid == nobs - k_vars - k_extra
        assert res.df_model == k_vars - 1  # -1 for constant
        assert len(res.params) == k_vars + k_extra

    @pytest.mark.smoke
    def test_summary(self):
        self.res.summary()


class TestPoissonMLE(CompareMixin):

    @classmethod
    def setup_class(cls):

        # generate artificial data
        rs = np.random.RandomState(98765678)
        nobs = 200
        rvs = rs.randn(nobs, 6)
        data_exog = rvs
        data_exog = sm.add_constant(data_exog, prepend=False)
        xbeta = 0.1 + 0.1 * rvs.sum(1)
        data_endog = rs.poisson(np.exp(xbeta))

        # estimate discretemod.Poisson as benchmark
        cls.res_discrete = Poisson(data_endog, data_exog).fit(disp=0)

        mod_glm = sm.GLM(data_endog, data_exog, family=sm.families.Poisson())
        cls.res_glm = mod_glm.fit()

        # estimate generic MLE
        cls.mod = PoissonGMLE(data_endog, data_exog)
        cls.res = cls.mod.fit(
            start_params=0.9 * cls.res_discrete.params, method="bfgs", disp=0
        )


def test_predict_distribution_poisson_mle():
    # Moved out of class to avoid setting properties on objects for threaded testing
    from numpy.testing import assert_allclose

    rs = np.random.RandomState(98765678)
    nobs = 200
    rvs = rs.randn(nobs, 6)
    data_exog = rvs
    data_exog = sm.add_constant(data_exog, prepend=False)
    xbeta = 0.1 + 0.1 * rvs.sum(1)
    data_endog = rs.poisson(np.exp(xbeta))

    model = PoissonGMLE(data_endog, data_exog)
    res_discrete = Poisson(data_endog, data_exog).fit(disp=0)
    res = model.fit(start_params=0.9 * res_discrete.params, method="bfgs", disp=0)
    assert isinstance(res, PoissonGMLEResults)

    # the predictive distribution is Poisson with mean exp(exog @ params)
    exog_new = data_exog[:5] + 0.5
    mu = np.exp(data_exog @ res.params)
    mu_new = np.exp(exog_new @ res.params)
    cases = [
        (res.predict_distribution(), data_exog, mu),
        (res.predict_distribution(exog_new), exog_new, mu_new),
        (res.predict_distribution(exog_new[0]), exog_new[:1], mu_new[:1]),
        (model.predict_distribution(params=res.params[:, None]), data_exog, mu),
        (model.predict_distribution(exog_new.tolist(), res.params), exog_new, mu_new),
    ]
    for dist, exog, mu_expected in cases:
        assert isinstance(dist, stats._distn_infrastructure.rv_frozen)
        expected = stats.poisson(np.exp(exog @ res.params))
        assert_allclose(dist.mean(), mu_expected, rtol=1e-13)
        for k in [0, 1, 3]:
            assert_allclose(dist.pmf(k), expected.pmf(k), rtol=1e-13)

    with pytest.raises(ValueError, match="params is required"):
        # No "result" attribute
        model.predict_distribution(model.exog)
    with pytest.raises(ValueError, match="params is required to have ndim 1"):
        model.predict_distribution(params=np.column_stack([res.params] * 2))
    with pytest.warns(FutureWarning, match="exog with more than 2 dimensions"):
        dist = model.predict_distribution(exog_new[None], res.params)
    assert_allclose(dist.mean(), mu_new[None], rtol=1e-13)
    with pytest.raises(TypeError, match="transform must be a bool"):
        res.predict_distribution(transform=np.array([True, False]))

    try:
        # deprecated: parameters of a results instance attached by hand
        model.result = res
        msg = "attached to the model as result is deprecated"
        with pytest.warns(FutureWarning, match=msg):
            dist = model.predict_distribution(model.exog)
        assert isinstance(dist, stats._distn_infrastructure.rv_frozen)
        assert_allclose(dist.mean(), mu, rtol=1e-13)
    finally:
        # leave the model object how we found it
        model.__delattr__("result")


def test_predict_distribution_poisson_mle_formula():
    from numpy.testing import assert_allclose
    import pandas as pd

    rng = np.random.default_rng(2612)
    nobs = 100
    data = pd.DataFrame(
        {"x1": rng.standard_normal(nobs), "x2": rng.standard_normal(nobs)}
    )
    data["y"] = rng.poisson(np.exp(0.2 + 0.5 * data["x1"] - 0.3 * data["x2"]))
    res = PoissonGMLE.from_formula("y ~ x1 + x2", data).fit(method="bfgs", disp=0)

    # the variables of the formula are transformed to the design matrix
    new = data.iloc[:4]
    exog = np.column_stack([np.ones(4), new["x1"], new["x2"]])
    mu = np.exp(exog @ res.params)
    assert_allclose(res.predict_distribution(new).mean(), mu, rtol=1e-13)
    dist = res.predict_distribution(exog, transform=False)
    assert_allclose(dist.mean(), mu, rtol=1e-13)


class TestPoissonOffset(CompareMixin):
    # this uses the first exog to construct an offset variable
    @classmethod
    def setup_class(cls):
        # generate artificial data
        rs = np.random.RandomState(98765678)
        nobs = 200
        rvs = rs.randn(nobs, 6)
        data_exog = rvs
        data_exog = sm.add_constant(data_exog, prepend=False)
        xbeta = 1 + 0.1 * rvs.sum(1)
        data_endog = rs.poisson(np.exp(xbeta))

        mod_glm = sm.GLM(data_endog, data_exog, family=sm.families.Poisson())
        cls.res_glm = mod_glm.fit()

        # estimate generic MLE
        # cls.mod = PoissonGMLE(data_endog, data_exog)
        # res = cls.mod.fit()

        # create offset variable based on first exog
        cls.res_discrete = Poisson(data_endog, data_exog).fit(disp=0)
        offset = cls.res_discrete.params[0] * data_exog[:, 0]  # 1d ???

        # estimate discretemod.Poisson as benchmark, now has offset
        cls.res_discrete = Poisson(data_endog, data_exog[:, 1:], offset=offset).fit(
            disp=0
        )

        mod_glm = sm.GLM(data_endog, data_exog, family=sm.families.Poisson())
        cls.res_glm = mod_glm.fit()

        # cls.res = PoissonOffsetGMLE(data_endog, data_exog[:,1:], offset=offset).fit(start_params = np.ones(6)/2., method='nm')
        modo = PoissonOffsetGMLE(data_endog, data_exog[:, 1:], offset=offset)
        cls.res = modo.fit(
            start_params=0.9 * cls.res_discrete.params, method="bfgs", disp=0
        )

    def test_params(self):
        assert_almost_equal(self.res.params, self.res_glm.params[1:], DEC)
        assert_almost_equal(self.res.params, self.res_discrete.params, DEC)

    def test_cov_params(self):
        assert_almost_equal(self.res.bse, self.res_glm.bse[1:], DEC - 1)
        assert_almost_equal(self.res.bse, self.res_discrete.bse, DEC5)
        # precision of next is very low ???
        # assert_almost_equal(self.res.tval, self.res_glm.t()[1:], DEC)
        # assert_almost_equal(self.res.params, self.res_discrete.params)


@pytest.mark.parametrize("offset_kind", ["none", "1d", "column", "list"])
def test_poisson_offset_gmle_loglike(offset_kind):
    rng = np.random.default_rng(20261208)
    nobs = 100
    exog = sm.add_constant(rng.standard_normal((nobs, 2)), prepend=False)
    offset = 0.2 * rng.standard_normal(nobs)
    params = np.array([0.3, -0.2, 0.5])
    endog = rng.poisson(np.exp(offset + exog @ params))
    offset_arg = {
        "none": None,
        "1d": offset,
        "column": offset[:, None],
        "list": offset.tolist(),
    }[offset_kind]
    mod = PoissonOffsetGMLE(endog, exog, offset=offset_arg)

    # Poisson log-likelihood with mean exp(offset + exog @ params)
    lin = exog @ params if offset_arg is None else offset + exog @ params
    llobs = stats.poisson.logpmf(endog, np.exp(lin))
    assert_allclose(mod.nloglikeobs(params), -llobs, rtol=1e-12)
    assert_allclose(mod.loglike(params), llobs.sum(), rtol=1e-12)
    if offset_arg is None:
        mod_gmle = PoissonGMLE(endog, exog)
        assert_allclose(mod.loglike(params), mod_gmle.loglike(params), rtol=1e-13)


@pytest.mark.parametrize(
    "model_class", [PoissonGMLE, PoissonOffsetGMLE, PoissonZiGMLE]
)
def test_poisson_gmle_large_counts(model_class):
    # the factorial of counts above 170 overflows, so the loglike was -inf
    rng = np.random.default_rng(72813)
    exog = np.column_stack([np.ones(20), rng.standard_normal(20)])
    endog = rng.poisson(np.exp(exog @ [5.0, 0.3])).astype(float)
    endog[:3] = [171.0, 500.0, 0.0]
    params = np.array([5.0, 0.3])
    mean = np.exp(exog @ params)
    # reference: scipy.stats.poisson, which works in logs
    expected = stats.poisson.logpmf(endog, mean)
    model = model_class(endog, exog)
    if model_class is PoissonZiGMLE:
        # the excess zero probability is 1 / (1 + exp(zi))
        prob_infl = 1 / (1 + np.exp(1.0))
        expected = expected + np.log1p(-prob_infl)
        expected[endog == 0] = np.log(
            prob_infl + (1 - prob_infl) * np.exp(-mean[endog == 0])
        )
        params = np.append(params, 1.0)
    assert_allclose(model.loglikeobs(params), expected, rtol=1e-12)


def _zero_inflated_poisson_data(rng, nobs, beta, zi, offset=None):
    exog = sm.add_constant(rng.standard_normal((nobs, len(beta) - 1)), prepend=False)
    linpred = exog @ beta if offset is None else offset + exog @ beta
    # PoissonZiGMLE: probability of an excess zero is 1 / (1 + exp(zi))
    excess_zero = rng.random(nobs) < 1 / (1 + np.exp(zi))
    endog = np.where(excess_zero, 0, rng.poisson(np.exp(linpred)))
    return endog, exog


@pytest.mark.parametrize("use_offset", [False, True])
def test_poisson_zi_gmle_loglike(use_offset):
    # compare with ZeroInflatedPoisson, which models the probability of an
    # excess zero as 1 / (1 + exp(-gamma)), so gamma = -zi
    rng = np.random.default_rng(1208)
    nobs = 200
    beta = np.array([0.4, -0.3, 0.6])
    zi = 0.8
    offset = 0.2 * rng.standard_normal(nobs) if use_offset else None
    endog, exog = _zero_inflated_poisson_data(rng, nobs, beta, zi, offset=offset)

    mod = PoissonZiGMLE(endog, exog, offset=offset)
    mod_zip = ZeroInflatedPoisson(
        endog, exog, exog_infl=np.ones((nobs, 1)), offset=offset
    )
    params = np.r_[beta, zi]
    params_zip = np.r_[-zi, beta]
    assert_allclose(
        mod.nloglikeobs(params), -mod_zip.loglikeobs(params_zip), rtol=1e-12
    )
    assert_allclose(mod.loglike(params), mod_zip.loglike(params_zip), rtol=1e-12)


def test_poisson_zi_gmle_fit():
    rng = np.random.default_rng(81226)
    nobs = 300
    endog, exog = _zero_inflated_poisson_data(
        rng, nobs, np.array([0.4, -0.3, 0.6]), zi=0.5
    )
    mod = PoissonZiGMLE(endog, exog)
    assert mod.exog_names == ["x1", "x2", "const", "zi"]
    # default start values, no start_params given to fit
    assert_equal(mod.start_params, [1.0, 1.0, 1.0, 0.0])
    res = mod.fit(method="bfgs", gtol=1e-8, maxiter=1000, disp=0)

    mod_zip = ZeroInflatedPoisson(endog, exog, exog_infl=np.ones((nobs, 1)))
    res_zip = mod_zip.fit(method="bfgs", gtol=1e-8, maxiter=1000, disp=0)
    params_zip = np.asarray(res_zip.params)
    # agreement limited by the convergence tolerance of both optimizers
    assert_allclose(res.params, np.r_[params_zip[1:], -params_zip[0]], rtol=1e-5)
    assert_allclose(res.llf, res_zip.llf, rtol=1e-10)
    # numerical Hessian of PoissonZiGMLE, analytic in ZeroInflatedPoisson
    bse_zip = np.asarray(res_zip.bse)
    assert_allclose(res.bse, np.r_[bse_zip[1:], bse_zip[0]], rtol=1e-4)
    assert res.df_resid == nobs - 4


def test_maxabs_maxabsrel():
    arr1 = np.array([1.0, 2.0, 4.0])
    arr2 = np.array([1.5, 1.2, 5.0])
    # absolute differences 0.5, 0.8, 1.0; relative 0.5, 0.4, 0.25
    with pytest.warns(FutureWarning, match="maxabs is deprecated"):
        assert_allclose(maxabs(arr1, arr2), 1.0, rtol=1e-15)
    with pytest.warns(FutureWarning, match="maxabsrel is deprecated"):
        assert_allclose(maxabsrel(arr1, arr2), 0.5, rtol=1e-15)


# DEC = DEC - 1
class TestPoissonZi(CompareMixin):
    # this uses the first exog to construct an offset variable
    @classmethod
    def setup_class(cls):

        # generate artificial data
        rs = np.random.RandomState(98765678)
        nobs = 200
        rvs = rs.randn(nobs, 6)
        data_exog = rvs
        data_exog = sm.add_constant(data_exog, prepend=False)
        xbeta = 1 + 0.1 * rvs.sum(1)
        data_endog = rs.poisson(np.exp(xbeta))
        cls.k_extra = 1

        mod_glm = sm.GLM(data_endog, data_exog, family=sm.families.Poisson())
        cls.res_glm = mod_glm.fit()

        # estimate generic MLE
        # cls.mod = PoissonGMLE(data_endog, data_exog)
        # res = cls.mod.fit()

        # create offset variable based on first exog
        cls.res_discrete = Poisson(data_endog, data_exog).fit(disp=0)
        offset = cls.res_discrete.params[0] * data_exog[:, 0]  # 1d ???

        # estimate discretemod.Poisson as benchmark, now has offset
        cls.res_discrete = Poisson(data_endog, data_exog[:, 1:], offset=offset).fit(
            disp=0
        )

        # Note : ZI has one extra parameter
        cls.mod = PoissonZiGMLE(data_endog, data_exog[:, 1:], offset=offset)
        cls.res = cls.mod.fit(
            start_params=np.r_[0.9 * cls.res_discrete.params, 10], method="bfgs", disp=0
        )

        cls.decimal = 4

    def test_params(self):
        assert_almost_equal(self.res.params[:-1], self.res_glm.params[1:], self.decimal)
        assert_almost_equal(
            self.res.params[:-1], self.res_discrete.params, self.decimal
        )

    def test_cov_params(self):
        # skip until I have test with zero-inflated data
        # use bsejac for now since it seems to work
        assert_almost_equal(
            self.res.bsejac[:-1], self.res_glm.bse[1:], self.decimal - 2
        )
        assert_almost_equal(
            self.res.bsejac[:-1], self.res_discrete.bse, self.decimal - 2
        )
        # assert_almost_equal(self.res.tval[:-1], self.res_glm.t()[1:], self.decimal)

    def test_no_exog(self):
        from numpy.testing import assert_allclose
        from scipy import optimize

        from statsmodels.discrete.count_model import ZeroInflatedPoisson

        # without exog the model has a constant only
        rng = np.random.default_rng(2024)
        nobs = 400
        endog = np.where(rng.random(nobs) < 0.3, 0, rng.poisson(2.0, nobs))
        mod = PoissonZiGMLE(endog)
        assert mod.exog_names == ["const", "zi"]
        assert_allclose(mod.exog, np.ones((nobs, 1)), rtol=1e-15)
        assert mod.df_model == 0
        assert mod.df_resid == nobs - 2
        res = mod.fit(method="bfgs", gtol=1e-8, disp=0)

        # MLE of the zero-inflated Poisson without regressors: the mean and
        # the share of zeros are matched, lam * (1 - p0) = ybar * (1 - exp(-lam))
        ybar = endog.mean()
        p0 = (endog == 0).mean()
        lam = optimize.brentq(
            lambda lam: lam * (1 - p0) - ybar * (1 - np.exp(-lam)), 0.1, 10
        )
        prob_zero = 1 - ybar / lam
        params = [np.log(lam), np.log((1 - prob_zero) / prob_zero)]
        # agreement limited by the convergence tolerance of the optimizer
        assert_allclose(res.params, params, rtol=1e-6)

        mod_zip = ZeroInflatedPoisson(endog, np.ones((nobs, 1)))
        res_zip = mod_zip.fit(method="bfgs", gtol=1e-8, disp=0)
        assert_allclose(res.llf, res_zip.llf, rtol=1e-10)
        # numerical Hessian of PoissonZiGMLE, analytic in ZeroInflatedPoisson
        assert_allclose(res.bse, np.asarray(res_zip.bse)[::-1], rtol=1e-4)

    def test_exog_names_warning(self):
        mod = self.res.model
        mod1 = PoissonOffsetGMLE(mod.endog, mod.exog, offset=mod.offset)
        mod1.data.xnames = mod1.data.xnames * 2
        with pytest.warns(ValueWarning):
            mod1.fit(disp=0)

    def test_offset_array_like(self):
        offset = list(self.mod.offset)
        # Check that like works for offset
        _ = PoissonZiGMLE(self.mod.endog, self.mod.endog, offset=offset)
        # Check that like works for offset
        rng = np.random.default_rng(12121)
        offset = rng.standard_normal((self.mod.endog.shape[0], 2)).tolist()
        with pytest.raises(ValueError, match="offset is required to have ndim 1"):
            _ = PoissonZiGMLE(self.mod.endog, self.mod.endog, offset=offset)


@pytest.mark.parametrize("model_class", [PoissonOffsetGMLE, PoissonZiGMLE])
@pytest.mark.parametrize("how", ["drop", "formula"])
@pytest.mark.parametrize("offset_kind", ["none", "1d", "column"])
def test_offset_missing(model_class, how, offset_kind):
    # rows with missing values are also dropped from the offset
    from numpy.testing import assert_allclose
    import pandas as pd

    rng = np.random.default_rng(1208)
    nobs = 100
    x = rng.standard_normal((nobs, 2))
    offset = 0.2 * rng.standard_normal(nobs)
    # excess zeros with probability 1 / (1 + exp(1)) for PoissonZiGMLE
    excess_zero = rng.random(nobs) < 1 / (1 + np.exp(1))
    mu_true = np.exp(offset + 0.3 + x @ [0.5, -0.4])
    endog = np.where(excess_zero, 0, rng.poisson(mu_true))
    data = pd.DataFrame({"y": endog, "x1": x[:, 0], "x2": x[:, 1]})
    data.loc[[3, 10, 50], "x1"] = np.nan
    keep = data["x1"].notna().to_numpy()
    exog = np.column_stack([np.ones(nobs), data[["x1", "x2"]]])
    offset_arg = {"none": None, "1d": offset, "column": offset[:, None]}[offset_kind]
    offset_keep = 0.0 if offset_arg is None else offset[keep]

    mod_cc = model_class(
        endog[keep],
        exog[keep],
        offset=None if offset_arg is None else offset_arg[keep],
    )
    if how == "drop":
        mod = model_class(endog, exog, offset=offset_arg, missing="drop")
    else:
        mod = model_class.from_formula("y ~ x1 + x2", data, offset=offset_arg)
    assert mod.endog.shape[0] == keep.sum()
    assert_allclose(mod.offset, offset_keep, rtol=1e-15)

    # Poisson, or zero-inflated Poisson, log-likelihood of the complete cases
    params = np.array([0.3, 0.5, -0.4])
    mu = np.exp(offset_keep + exog[keep] @ params)
    llf = stats.poisson.logpmf(endog[keep], mu)
    if model_class is PoissonZiGMLE:
        params = np.r_[params, 1.0]
        prob_zero = 1 / (1 + np.exp(1.0))
        llf = np.log(prob_zero * (endog[keep] == 0) + (1 - prob_zero) * np.exp(llf))
    assert_allclose(mod.loglike(params), llf.sum(), rtol=1e-13)

    res = mod.fit(start_params=params, method="bfgs", disp=0)
    res_cc = mod_cc.fit(start_params=params, method="bfgs", disp=0)
    # same data and starting values, agreement limited by the convergence
    # tolerance because pandas data are summed in a different order
    assert_allclose(res.params, res_cc.params, rtol=1e-6)
    assert_allclose(res.llf, res_cc.llf, rtol=1e-10)
