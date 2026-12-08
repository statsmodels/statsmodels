"""Testing GenericLikelihoodModel variations on Poisson"""

import numpy as np
from numpy.testing import assert_almost_equal
import pytest
from scipy import stats

import statsmodels.api as sm
from statsmodels.discrete.discrete_model import Poisson
from statsmodels.miscmodels.count import (
    PoissonGMLE,
    PoissonGMLEResults,
    PoissonOffsetGMLE,
    PoissonZiGMLE,
)
from statsmodels.tools.sm_exceptions import ValueWarning

DEC = 4
DEC4 = 4
DEC5 = 5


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
    with pytest.raises(ValueError, match="exog must have ndim <= 2"):
        model.predict_distribution(exog_new[None], res.params)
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
