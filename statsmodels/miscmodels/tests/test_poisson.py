"""Testing GenericLikelihoodModel variations on Poisson"""

import numpy as np
from numpy.testing import assert_almost_equal
import pytest
from scipy import stats

import statsmodels.api as sm
from statsmodels.discrete.discrete_model import Poisson
from statsmodels.miscmodels.count import (
    PoissonGMLE,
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

    with pytest.raises(ValueError):
        # No "result" attribute
        model.predict_distribution(model.exog)

    try:
        model.result = res
        dist = model.predict_distribution(model.exog)
        assert isinstance(dist, stats._distn_infrastructure.rv_frozen)
        assert_almost_equal(dist.mean(), np.exp(model.exog.dot(res.params)), 15)
    finally:
        # leave the model object how we found it
        model.__delattr__("result")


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
