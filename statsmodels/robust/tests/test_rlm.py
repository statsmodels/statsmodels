"""
Test functions for sm.rlm
"""
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_almost_equal
import pandas as pd
import pytest
from scipy import stats

from statsmodels import option_context
import statsmodels.api as sm
from statsmodels.iolib.summary import Summary
from statsmodels.robust import norms
from statsmodels.robust.robust_linear_model import RLM
from statsmodels.robust.scale import HuberScale, iqr, mad
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    LabelMatchingWarning,
    SingularMatrixWarning,
)

from .results.results_robust_r import results_r

DECIMAL_4 = 4
DECIMAL_3 = 3
DECIMAL_2 = 2
DECIMAL_1 = 1


def load_stackloss():
    from statsmodels.datasets.stackloss import load
    data = load()
    data.endog = np.asarray(data.endog)
    data.exog = np.asarray(data.exog)
    return data


class CheckRlmResultsMixin:
    """
    res2 contains  results from Rmodelwrap or were obtained from a statistical
    packages such as R, Stata, or SAS and written to results.results_rlm

    Covariance matrices were obtained from SAS and are imported from
    results.results_rlm
    """
    def test_params(self):
        assert_almost_equal(self.res1.params, self.res2.params, DECIMAL_4)

    decimal_standarderrors = DECIMAL_4

    def test_standarderrors(self):
        assert_almost_equal(self.res1.bse, self.res2.bse,
                            self.decimal_standarderrors)

    # TODO: get other results from SAS, though if it works for one...
    def test_confidenceintervals(self):
        if not hasattr(self.res2, "conf_int"):
            pytest.skip("Results from R")

        assert_almost_equal(self.res1.conf_int(), self.res2.conf_int(),
                            DECIMAL_4)

    decimal_scale = DECIMAL_4

    def test_scale(self):
        assert_almost_equal(self.res1.scale, self.res2.scale,
                            self.decimal_scale)

    def test_weights(self):
        assert_almost_equal(self.res1.weights, self.res2.weights, DECIMAL_4)

    def test_residuals(self):
        assert_almost_equal(self.res1.resid, self.res2.resid, DECIMAL_4)

    def test_degrees(self):
        assert_almost_equal(self.res1.model.df_model, self.res2.df_model,
                            DECIMAL_4)
        assert_almost_equal(self.res1.model.df_resid, self.res2.df_resid,
                            DECIMAL_4)

    def test_bcov_unscaled(self):
        if not hasattr(self.res2, "bcov_unscaled"):
            pytest.skip("No unscaled cov matrix from SAS")

        assert_almost_equal(self.res1.bcov_unscaled,
                            self.res2.bcov_unscaled, DECIMAL_4)

    decimal_bcov_scaled = DECIMAL_4

    def test_bcov_scaled(self):
        assert_almost_equal(self.res1.bcov_scaled, self.res2.h1,
                            self.decimal_bcov_scaled)
        assert_almost_equal(self.res1.h2, self.res2.h2,
                            self.decimal_bcov_scaled)
        assert_almost_equal(self.res1.h3, self.res2.h3,
                            self.decimal_bcov_scaled)

    def test_tvalues(self):
        if not hasattr(self.res2, "tvalues"):
            pytest.skip("No tvalues in benchmark")

        assert_allclose(self.res1.tvalues, self.res2.tvalues, rtol=0.003)

    def test_tpvalues(self):
        # test comparing tvalues and pvalues with normal implementation
        # make sure they use normal distribution (inherited in results class)
        params = self.res1.params
        tvalues = params / self.res1.bse
        pvalues = stats.norm.sf(np.abs(tvalues)) * 2
        half_width = stats.norm.isf(0.025) * self.res1.bse
        conf_int = np.column_stack((params - half_width, params + half_width))

        assert_almost_equal(self.res1.tvalues, tvalues)
        assert_almost_equal(self.res1.pvalues, pvalues)
        assert_almost_equal(self.res1.conf_int(), conf_int)


class TestRlm(CheckRlmResultsMixin):
    @classmethod
    def setup_class(cls):
        cls.data = load_stackloss()  # class attributes for subclasses
        cls.data.exog = sm.add_constant(cls.data.exog, prepend=False)
        # Test precisions
        cls.decimal_standarderrors = DECIMAL_1
        cls.decimal_scale = DECIMAL_3

        model = RLM(cls.data.endog, cls.data.exog, M=norms.HuberT())
        cls.model = model
        results = model.fit()
        h2 = model.fit(cov="H2").bcov_scaled
        h3 = model.fit(cov="H3").bcov_scaled
        cls.res1 = results
        cls.res1.h2 = h2
        cls.res1.h3 = h3

    def setup_method(self):
        from .results.results_rlm import Huber
        self.res2 = Huber()

    @pytest.mark.smoke
    def test_summary(self):
        self.res1.summary()

    @pytest.mark.smoke
    def test_summary2(self):
        self.res1.summary2()

    def test_chisq(self):
        # chisq is the square of the z statistic, so its chi2(1) tail
        # probability is the two-sided normal p-value
        chisq = self.res1.chisq
        assert isinstance(chisq, np.ndarray)
        assert_allclose(chisq, self.res1.tvalues**2, rtol=1e-12)
        assert_allclose(stats.chi2.sf(chisq, 1), self.res1.pvalues, rtol=1e-10)

    def test_predict(self):
        model = self.res1.model
        params = self.res1.params
        fitted = model.predict(params)
        assert isinstance(fitted, np.ndarray)
        # the reference fitted values are endog minus the reference residuals
        assert_almost_equal(fitted, model.endog - self.res2.resid, DECIMAL_4)
        # a new design: the rows of exog, as array, list and DataFrame
        exog_new = model.exog[[2, 5, 11]]
        expected = exog_new @ params
        for exog in (exog_new, exog_new.tolist(), pd.DataFrame(exog_new)):
            pred = model.predict(params, exog=exog)
            assert isinstance(pred, np.ndarray)
            assert_allclose(pred, expected, rtol=1e-13)
            assert_allclose(pred, fitted[[2, 5, 11]], rtol=1e-13)


class TestHampel(TestRlm):
    @classmethod
    def setup_class(cls):
        super().setup_class()
        # Test precisions
        cls.decimal_standarderrors = DECIMAL_2
        cls.decimal_scale = DECIMAL_3
        cls.decimal_bcov_scaled = DECIMAL_3

        model = RLM(cls.data.endog, cls.data.exog, M=norms.Hampel())
        results = model.fit()
        h2 = model.fit(cov="H2").bcov_scaled
        h3 = model.fit(cov="H3").bcov_scaled
        cls.res1 = results
        cls.res1.h2 = h2
        cls.res1.h3 = h3

    def setup_method(self):
        from .results.results_rlm import Hampel
        self.res2 = Hampel()


class TestRlmBisquare(TestRlm):
    @classmethod
    def setup_class(cls):
        super().setup_class()
        # Test precisions
        cls.decimal_standarderrors = DECIMAL_1

        model = RLM(cls.data.endog, cls.data.exog, M=norms.TukeyBiweight())
        results = model.fit()
        h2 = model.fit(cov="H2").bcov_scaled
        h3 = model.fit(cov="H3").bcov_scaled
        cls.res1 = results
        cls.res1.h2 = h2
        cls.res1.h3 = h3

    def setup_method(self):
        from .results.results_rlm import BiSquare
        self.res2 = BiSquare()


class TestRlmAndrews(TestRlm):
    @classmethod
    def setup_class(cls):
        super().setup_class()

        model = RLM(cls.data.endog, cls.data.exog, M=norms.AndrewWave())
        results = model.fit()
        h2 = model.fit(cov="H2").bcov_scaled
        h3 = model.fit(cov="H3").bcov_scaled
        cls.res1 = results
        cls.res1.h2 = h2
        cls.res1.h3 = h3

    def setup_method(self):
        from .results.results_rlm import Andrews
        self.res2 = Andrews()


# --------------------------------------------------------------------
# tests with Huber scaling

class TestRlmHuber(CheckRlmResultsMixin):
    @classmethod
    def setup_class(cls):
        cls.data = load_stackloss()
        cls.data.exog = sm.add_constant(cls.data.exog, prepend=False)

        model = RLM(cls.data.endog, cls.data.exog, M=norms.HuberT())
        results = model.fit(scale_est=HuberScale())
        h2 = model.fit(cov="H2", scale_est=HuberScale()).bcov_scaled
        h3 = model.fit(cov="H3", scale_est=HuberScale()).bcov_scaled
        cls.res1 = results
        cls.res1.h2 = h2
        cls.res1.h3 = h3

    def setup_method(self):
        from .results.results_rlm import HuberHuber
        self.res2 = HuberHuber()


class TestHampelHuber(TestRlm):
    @classmethod
    def setup_class(cls):
        super().setup_class()

        model = RLM(cls.data.endog, cls.data.exog, M=norms.Hampel())
        results = model.fit(scale_est=HuberScale())
        h2 = model.fit(cov="H2", scale_est=HuberScale()).bcov_scaled
        h3 = model.fit(cov="H3", scale_est=HuberScale()).bcov_scaled
        cls.res1 = results
        cls.res1.h2 = h2
        cls.res1.h3 = h3

    def setup_method(self):
        from .results.results_rlm import HampelHuber
        self.res2 = HampelHuber()


class TestRlmBisquareHuber(TestRlm):
    @classmethod
    def setup_class(cls):
        super().setup_class()

        model = RLM(cls.data.endog, cls.data.exog, M=norms.TukeyBiweight())
        results = model.fit(scale_est=HuberScale())
        h2 = model.fit(cov="H2", scale_est=HuberScale()).bcov_scaled
        h3 = model.fit(cov="H3", scale_est=HuberScale()).bcov_scaled
        cls.res1 = results
        cls.res1.h2 = h2
        cls.res1.h3 = h3

    def setup_method(self):
        from .results.results_rlm import BisquareHuber
        self.res2 = BisquareHuber()


class TestRlmAndrewsHuber(TestRlm):
    @classmethod
    def setup_class(cls):
        super().setup_class()

        model = RLM(cls.data.endog, cls.data.exog, M=norms.AndrewWave())
        results = model.fit(scale_est=HuberScale())
        h2 = model.fit(cov="H2", scale_est=HuberScale()).bcov_scaled
        h3 = model.fit(cov="H3", scale_est=HuberScale()).bcov_scaled
        cls.res1 = results
        cls.res1.h2 = h2
        cls.res1.h3 = h3

    def setup_method(self):
        from .results.results_rlm import AndrewsHuber
        self.res2 = AndrewsHuber()


class TestRlmSresid(CheckRlmResultsMixin):
    # Check GH#187
    @classmethod
    def setup_class(cls):
        cls.data = load_stackloss()  # class attributes for subclasses
        cls.data.exog = sm.add_constant(cls.data.exog, prepend=False)
        # Test precisions
        cls.decimal_standarderrors = DECIMAL_1
        cls.decimal_scale = DECIMAL_3

        model = RLM(cls.data.endog, cls.data.exog, M=norms.HuberT())
        results = model.fit(conv="sresid")
        h2 = model.fit(cov="H2").bcov_scaled
        h3 = model.fit(cov="H3").bcov_scaled
        cls.res1 = results
        cls.res1.h2 = h2
        cls.res1.h3 = h3

    def setup_method(self):
        from .results.results_rlm import Huber
        self.res2 = Huber()


@pytest.mark.smoke
def test_missing():
    # see GH#2083
    import statsmodels.formula.api as smf

    d = pd.DataFrame({"Foo": [1, 2, 10, 149], "Bar": [1, 2, 3, np.nan]})
    smf.rlm("Foo ~ Bar", data=d)


def test_rlm_start_values():
    data = sm.datasets.stackloss.load_pandas()
    exog = sm.add_constant(data.exog, prepend=False)
    model = RLM(data.endog, exog, M=norms.HuberT())
    results = model.fit()
    start_params = [0.7156402, 1.29528612, -0.15212252, -39.91967442]
    result_sv = model.fit(start_params=start_params)
    assert_allclose(results.params, result_sv.params)


def test_rlm_start_values_errors():
    data = sm.datasets.stackloss.load_pandas()
    exog = sm.add_constant(data.exog, prepend=False)
    model = RLM(data.endog, exog, M=norms.HuberT())
    start_params = [0.7156402, 1.29528612, -0.15212252]
    with pytest.raises(ValueError):
        model.fit(start_params=start_params)

    start_params = np.array([start_params, start_params]).T
    with pytest.raises(ValueError):
        model.fit(start_params=start_params)


def test_init_keys_norm():
    # The models that are made from the init keywords, for example by
    # Mediation, used the default norm
    data = load_stackloss()
    norm = norms.TukeyBiweight(c=3.5)
    mod = RLM(data.endog, sm.add_constant(data.exog), M=norm)
    kwds = mod._get_init_kwds()
    assert kwds["M"] is norm
    res = RLM(mod.endog, mod.exog, **kwds).fit()
    assert_allclose(res.params, mod.fit().params, rtol=1e-12)


@pytest.mark.parametrize("update_scale", [True, False])
def test_rlm_start_scale(update_scale):
    data = load_stackloss()
    exog = sm.add_constant(data.exog, prepend=False)
    model = RLM(data.endog, exog, M=norms.HuberT())
    start_scale = 3.5
    res = model.fit(start_scale=start_scale, update_scale=update_scale, tol=1e-12)
    resid = data.endog - exog @ res.params
    if update_scale:
        # the start scale only enters the first weights; the scale is then
        # reestimated, and HuberT has a unique solution
        res_default = model.fit(tol=1e-12)
        assert_allclose(res.params, res_default.params, rtol=1e-7)
        assert_allclose(res.scale, mad(resid, center=0), rtol=1e-12)
        assert res.fit_options["scale_est"] == "mad"
    else:
        assert_allclose(res.scale, start_scale, rtol=1e-15)
        assert res.fit_options["scale_est"] == "fixed"
    # the weighted normal equations hold at the reported scale; the score is
    # zero, so atol, after dividing by the size of the terms of each sum
    weights = norms.HuberT().weights(resid / res.scale)
    score = exog.T @ (weights * resid)
    assert_allclose(score / (np.abs(exog.T) @ np.abs(resid)), 0, atol=1e-10)


def test_rlm_scale_est_callback_receives_model():
    data = sm.datasets.stackloss.load_pandas()
    exog = sm.add_constant(data.exog, prepend=False)
    model = RLM(data.endog, exog, M=norms.HuberT())

    class ScaleEstimator:
        def __init__(self):
            self.calls = []

        def __call__(self, rlm_model, resid):
            self.calls.append((rlm_model, resid.copy()))
            return mad(resid, center=0)

    scale_est = ScaleEstimator()
    result = model.fit(scale_est=scale_est)

    assert scale_est.calls
    assert all(call[0] is model for call in scale_est.calls)
    assert_allclose(result.scale, mad(result.resid, center=0))


def test_rlm_scale_est_one_and_two_inputs():
    data = sm.datasets.stackloss.load_pandas()
    exog = sm.add_constant(data.exog, prepend=False)
    model = RLM(data.endog, exog, M=norms.HuberT())

    def one_input(resid):
        median = np.median(resid)
        c = np.sqrt(np.pi / 2)
        return c * np.mean(np.abs(resid - median))

    def two_inputs(model, resid):
        median = np.median(resid)
        c = np.sqrt(np.pi / 2)
        return c * np.mean(np.abs(resid - median)) * np.sqrt(model.nobs / model.df_resid)

    result_1 = model.fit(scale_est=one_input)
    result_2 = model.fit(scale_est=two_inputs)
    assert_allclose(result_1.scale, result_2.scale)


def test_rlm_scale_est_resid_callable_df_correction():
    data = sm.datasets.stackloss.load_pandas()
    exog = sm.add_constant(data.exog, prepend=False)
    model = RLM(data.endog, exog, M=norms.HuberT())

    result = model.fit(scale_est=lambda resid: mad(resid, center=0))

    expected = mad(result.resid, center=0) * np.sqrt(model.nobs / model.df_resid)
    assert_allclose(result.scale, expected)


@pytest.fixture(scope="module",
                params=[norms.AndrewWave, norms.LeastSquares, norms.HuberT,
                        norms.TrimmedMean, norms.TukeyBiweight, norms.Hampel,
                        norms.RamsayE])
def norm(request):
    return request.param()


@pytest.fixture(scope="module")
def perfect_fit_data(request):
    from statsmodels.tools.tools import Bunch
    rs = np.random.RandomState(1249328932)
    exog = rs.standard_normal((1000, 1))
    endog = exog + exog ** 2
    exog = sm.add_constant(np.c_[exog, exog ** 2])
    return Bunch(endog=endog, exog=exog, const=(3.2 * np.ones_like(endog)))


def test_perfect_fit(perfect_fit_data, norm):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = RLM(perfect_fit_data.endog, perfect_fit_data.exog, M=norm).fit()
    assert_allclose(res.params, np.array([0, 1, 1]), atol=1e-8)


def test_perfect_const(perfect_fit_data, norm):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = RLM(perfect_fit_data.const, perfect_fit_data.exog, M=norm).fit()
    assert_allclose(res.params, np.array([3.2, 0, 0]), atol=1e-8)


@pytest.mark.parametrize("conv", ["weights", "coefs", "sresid"])
def test_alt_criterion(conv):
    data = load_stackloss()
    data.exog = sm.add_constant(data.exog, prepend=False)
    base = RLM(data.endog, data.exog, M=norms.HuberT()).fit()
    alt = RLM(data.endog, data.exog, M=norms.HuberT()).fit(conv=conv)
    assert_allclose(base.params, alt.params)


def test_bad_criterion():
    data = load_stackloss()
    data.exog = np.asarray(data.exog)
    data.endog = np.asarray(data.endog)
    data.exog = sm.add_constant(data.exog, prepend=False)
    mod = RLM(data.endog, data.exog, M=norms.HuberT())
    with pytest.raises(ValueError, match="conv"):
        mod.fit(conv="unknown")


def test_fit_history_scale():
    # GH#9219 fit_history["scale"] recorded the inner WLS fit's scale rather
    # than the robust scale estimate, so the recorded series did not match the
    # robust scale recomputed from each iteration's parameters.
    data = load_stackloss()
    data.exog = sm.add_constant(np.asarray(data.exog), prepend=False)
    res = RLM(np.asarray(data.endog), data.exog, M=norms.HuberT()).fit()
    # Cross-checked against R MASS::rlm(stack.loss ~ ., data=stackloss,
    # psi=psi.huber, k=1.345, scale.est="MAD"): robust scale s = 2.4407
    # (statsmodels: 2.44054, agreeing to 4 significant figures).
    assert_allclose(res.scale, 2.4405, atol=1e-3)
    # Verify the full history, not just the last entry. fit_history["params"]
    # is seeded with a convergence sentinel, so its tail aligns with
    # fit_history["scale"]. At every iteration the recorded scale must equal the
    # robust MAD scale recomputed from that iteration's parameters; the pre-fix
    # code stored the inner WLS scale (~6.80) instead, so the whole series was
    # wrong, not only the final entry.
    endog, exog = res.model.endog, res.model.exog
    hist_scale = res.fit_history["scale"]
    hist_params = res.fit_history["params"][1:]
    assert len(hist_scale) == len(hist_params)
    for recorded, params in zip(hist_scale, hist_params, strict=True):
        assert_allclose(recorded, mad(endog - exog @ params, center=0))
    assert_allclose(hist_scale[-1], res.scale)


def test_summary_fit_options_note():
    # the text summary notes that the fit options are those of the last fit
    data = load_stackloss()
    data.exog = sm.add_constant(data.exog, prepend=False)
    res = RLM(data.endog, data.exog, M=norms.HuberT()).fit()
    text = str(res.summary())
    assert text.count("If the model instance has been used for another fit") == 1


def test_summary_after_remove_data():
    # summary() must still work after remove_data() has been called
    data = load_stackloss()
    data.exog = sm.add_constant(data.exog, prepend=False)
    res = RLM(data.endog, data.exog, M=norms.HuberT()).fit()

    assert isinstance(res.summary(), Summary)
    res.remove_data()
    assert isinstance(res.summary(), Summary)


def test_summary_title():
    # GH: summary()'s `if title is not None:` always overwrote any
    # explicitly-provided title with the default, since the sentinel
    # default is 0 (not None), so only an explicit title=None ever
    # survived -- the exact opposite of the documented behavior.
    data = load_stackloss()
    data.exog = sm.add_constant(data.exog, prepend=False)
    res = RLM(data.endog, data.exog, M=norms.HuberT()).fit()

    default_title = "Robust Linear Model Regression Results"
    assert default_title in str(res.summary())
    assert default_title in str(res.summary(title=None))

    custom_title = "My Custom Title"
    smry = res.summary(title=custom_title)
    assert custom_title in str(smry)
    assert default_title not in str(smry)


@pytest.mark.parametrize("d", [2.5, 1.345])
def test_summary_huber_scale_name(d):
    # The summaries showed the default object repr of HuberScale, with its
    # memory address, which also widened the summary table.
    data = load_stackloss()
    data.exog = sm.add_constant(data.exog, prepend=False)
    res = RLM(data.endog, data.exog, M=norms.HuberT()).fit(scale_est=HuberScale(d=d))
    text = str(res.summary())
    rows = [row for row in text.splitlines() if row.startswith("Scale Est.:")]
    assert rows[0].split() == ["Scale", "Est.:", f"HuberScale(d={d})"]
    assert "object at" not in text
    # the object repr widened the top table to 126 characters
    rule_widths = [len(row) for row in text.splitlines() if set(row) == {"="}]
    assert max(rule_widths) <= 80
    text2 = str(res.summary2())
    assert f"HuberScale(d={d})" in text2
    assert "object at" not in text2
    assert repr(HuberScale(d=d)) == f"HuberScale(d={d})"


def _scale_aad(resid):
    return np.sqrt(np.pi / 2) * np.mean(np.abs(resid - np.median(resid)))


@pytest.mark.parametrize(
    "kwds",
    [
        {},
        {"scale_est": HuberScale()},
        {"scale_est": lambda model, resid: np.array(np.std(resid))},
        {"start_scale": np.float64(1.0), "update_scale": False},
    ],
)
def test_scale_is_python_float(kwds):
    rng = np.random.default_rng(0)
    x = sm.add_constant(rng.normal(size=50))
    mod = RLM(x.sum(1) + rng.normal(size=50), x)
    res = mod.fit(conv="dev", **kwds)
    assert type(res.scale) is float
    assert type(mod.deviance(res)) is float
    assert {type(v) for v in res.fit_history["scale"]} == {float}


def _scale_aad_model(model, resid):
    return _scale_aad(resid)


def _statecrime():
    data = sm.datasets.statecrime.load_pandas()
    exog = data.data[["urban", "poverty", "hs_grad", "single"]]
    return data.data["murder"].to_numpy(), sm.add_constant(exog).to_numpy()


def _mad_rlm(model, resid):
    # MASS::rlm rounds the constant of the mad, norm.ppf(0.75)
    return np.median(np.abs(resid)) / 0.6745


def _bse_rlm(res):
    # The correction factor k of H1 has the variance of psi_deriv with divisor
    # nobs in RLM and nobs - 1 in MASS::summary.rlm
    psi_deriv = res.model.M.psi_deriv(res.sresid)
    ratio = len(res.params) / res.nobs / np.mean(psi_deriv) ** 2
    k = 1 + ratio * np.var(psi_deriv)
    k_rlm = 1 + ratio * np.var(psi_deriv, ddof=1)
    return res.bse * k_rlm / k


FIT_KWDS = {"conv": "coefs", "tol": 1e-11, "maxiter": 1000}


@pytest.mark.parametrize(
    "norm, case",
    [
        (norms.HuberT(), "huber"),
        (norms.Hampel(), "hampel"),
        (norms.TukeyBiweight(), "biweight"),
        (norms.AndrewWave(), "andrew"),
        (norms.RamsayE(), "ramsay"),
        (norms.TukeyQuartic(), "quartic"),
        (norms.StudentT(df=1), "t1"),
        (norms.StudentT(c=1.5, df=4), "t4"),
        (norms.TrimmedMean(), "trimmed"),
        (norms.LeastSquares(), "ls"),
    ],
)
def test_norms_mass_rlm(norm, case):
    endog, exog = _statecrime()
    expected = results_r[f"rlm_{case}"]
    mod = RLM(endog, exog, M=norm)
    res = mod.fit(scale_est=_mad_rlm, **FIT_KWDS)
    assert_allclose(res.params, expected["params"], rtol=1e-8)
    assert_allclose(res.scale, expected["scale"], rtol=1e-9)
    if case != "trimmed":
        # psi_deriv leaves out the jumps of psi of TrimmedMean
        assert_allclose(_bse_rlm(res), expected["bse"], rtol=1e-9)

    # the default scale differs in the fifth digit of the constant of the mad
    res = mod.fit(**FIT_KWDS)
    assert_allclose(res.params, expected["params"], rtol=2e-4)
    assert_allclose(res.scale, expected["scale"], rtol=2e-5)


@pytest.mark.parametrize("d", [1.345, 2])
def test_huber_scale_mass_rlm(d):
    # scale.est = "proposal 2"
    endog, exog = _statecrime()
    expected = results_r[f"rlm_huber_prop2_{d}"]
    scale_est = HuberScale(d=d, tol=1e-12, maxiter=500)
    res = RLM(endog, exog).fit(scale_est=scale_est, **FIT_KWDS)
    assert_allclose(res.params, expected["params"], rtol=1e-9)
    assert_allclose(res.scale, expected["scale"], rtol=1e-9)
    assert_allclose(_bse_rlm(res), expected["bse"], rtol=1e-9)


@pytest.mark.parametrize(
    "norm, case",
    [(norms.TukeyBiweight(c=4.685), "bisquare"), (norms.Hampel(), "hampel")],
)
def test_fixed_scale_robustbase(norm, case):
    # second stage of lmrob, M-estimation with a given scale
    endog, exog = _statecrime()
    res = RLM(endog, exog, M=norm).fit(
        start_scale=1.5, update_scale=False, **FIT_KWDS
    )
    assert res.scale == 1.5
    expected = results_r[f"fixed_scale_{case}"]["params"]
    assert_allclose(res.params, expected, rtol=1e-9)


@pytest.mark.parametrize("q", [0.2, 0.7])
@pytest.mark.parametrize(
    "base_norm, case", [(norms.HuberT(t=1.345), "mq"), (norms.LeastSquares(), "ex")]
)
def test_mquantiles_r(q, base_norm, case):
    # M-quantiles (Huber) and expectiles (least squares) of expectreg, and with
    # standard errors of MASS::rlm
    endog, exog = _statecrime()
    res = RLM(endog, exog, M=norms.MQuantileNorm(q, base_norm)).fit(
        scale_est=_mad_rlm, **FIT_KWDS
    )
    name = f"{case}{100 * q:.0f}"
    assert_allclose(res.params, results_r[f"expectreg_{name}"]["params"], rtol=1e-9)
    expected = results_r[f"rlm_{name}"]
    assert_allclose(res.params, expected["params"], rtol=1e-9)
    assert_allclose(res.scale, expected["scale"], rtol=1e-9)
    assert_allclose(_bse_rlm(res), expected["bse"], rtol=1e-9)


@pytest.mark.parametrize("two_args", [False, True])
def test_summary_scale_est_function_name(two_args):
    # The summaries showed the repr of a function given as scale_est,
    # "<function _scale_aad at 0x...>", which also widened the
    # summary table.
    data = load_stackloss()
    data.exog = sm.add_constant(data.exog, prepend=False)
    func = _scale_aad_model if two_args else _scale_aad
    res = RLM(data.endog, data.exog, M=norms.HuberT()).fit(scale_est=func)
    assert res.fit_options["scale_est"] == func.__name__
    text = str(res.summary())
    rows = [row for row in text.splitlines() if row.startswith("Scale Est.:")]
    assert rows[0].split() == ["Scale", "Est.:", func.__name__]
    assert "<function" not in text
    rule_widths = [len(row) for row in text.splitlines() if set(row) == {"="}]
    assert max(rule_widths) <= 80
    text2 = str(res.summary2())
    rows2 = [row for row in text2.splitlines() if "Scale Est.:" in row]
    assert rows2[0].split()[-3:] == ["Scale", "Est.:", func.__name__]
    assert "<function" not in text2
    # the function estimated the scale from the final residuals; a function
    # of the residuals alone is corrected by sqrt(nobs / df_resid)
    expected = _scale_aad(res.resid)
    if not two_args:
        expected *= np.sqrt(res.nobs / res.df_resid)
    assert_allclose(res.scale, expected, rtol=1e-12)


def test_fit_invalid_options_raise():
    data = load_stackloss()
    data.exog = sm.add_constant(data.exog, prepend=False)
    mod = RLM(data.endog, data.exog, M=norms.HuberT())

    with pytest.raises(ValueError, match="cov"):
        mod.fit(cov="not-a-cov")
    with pytest.raises(ValueError, match="conv"):
        mod.fit(conv="not-a-conv")
    with pytest.raises(ValueError, match="scale_est"):
        mod.fit(scale_est="not-a-scale-est")

    # cov is upper-cased regardless of input case, unlike most other
    # string options in this codebase, which are lower-cased
    res_lower = mod.fit(cov="h2")
    res_upper = mod.fit(cov="H2")
    assert res_lower.cov == res_upper.cov == "H2"

    # scale_est="mad" (string form) matches the HuberScale-free default
    res_mad = mod.fit(scale_est="mad")
    res_default = mod.fit()
    assert_allclose(res_mad.params, res_default.params)


def test_rlm_results_direct_construction_validates_cov():
    # RLMResults.cov is a public constructor argument, independently
    # reachable without going through RLM.fit's validation
    from statsmodels.robust.robust_linear_model import RLMResults

    data = load_stackloss()
    data.exog = sm.add_constant(data.exog, prepend=False)
    mod = RLM(data.endog, data.exog, M=norms.HuberT())
    res = mod.fit()

    # lower-case input is accepted and stored upper-cased, same as fit()
    direct = RLMResults(
        mod, res.params, res.normalized_cov_params, res.scale, cov="h2"
    )
    assert direct.cov == "H2"
    assert_allclose(direct.bcov_scaled, mod.fit(cov="H2").bcov_scaled)

    with pytest.raises(ValueError, match="cov"):
        RLMResults(mod, res.params, res.normalized_cov_params, res.scale, cov="H4")


@pytest.mark.parametrize("return_fmt", ["text", "html"])
def test_summary_return_fmt_deprecated(return_fmt):
    # return_fmt has never changed the output; passing it warns
    data = load_stackloss()
    data.exog = sm.add_constant(data.exog, prepend=False)
    res = RLM(data.endog, data.exog, M=norms.HuberT()).fit()

    def without_clock(smry):
        # the Date and Time rows change between two calls
        lines = smry.as_text().splitlines()
        return [line for line in lines if not line.startswith(("Date:", "Time:"))]

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        expected = without_clock(res.summary())

    with pytest.warns(FutureWarning, match="return_fmt of RLMResults") as record:
        smry = res.summary(return_fmt=return_fmt)
    assert record[0].filename == __file__
    assert isinstance(smry, Summary)
    assert without_clock(smry) == expected


def test_mad_iqr_nonpositive_c_raises():
    # c <= 0 previously returned a silently negative scale (mad) or
    # negative spread (iqr) instead of a normalized scale estimate
    x = np.array([-2.0, -0.5, 0.1, 0.4, 1.7])
    with pytest.raises(ValueError, match="c must be positive"):
        mad(x, c=-1.0)
    with pytest.raises(ValueError, match="c must be positive"):
        mad(x, c=0.0)
    with pytest.raises(ValueError, match="c must be positive"):
        iqr(x, c=-1.349)
    with pytest.raises(ValueError, match="c must be positive"):
        iqr(x, c=0.0)

    # valid normalization constants unchanged
    assert np.isfinite(mad(x)).all()
    assert np.isfinite(iqr(x)).all()


class TestInfoCriteria:
    @classmethod
    def setup_class(cls):
        data = load_stackloss()
        cls.endog = data.endog
        cls.exog = sm.add_constant(data.exog)

    @pytest.mark.parametrize("crit, expected", [("aicr", 29.5231), ("bicr", 36.3361)])
    def test_sas(self, crit, expected):
        # SAS/STAT 14.1 User's Guide, The ROBUSTREG Procedure, Figure 98.8,
        # https://support.sas.com/documentation/onlinedoc/stat/141/rreg.pdf
        # proc robustreg data=stack; model y = x1 x2 x3; run;
        # The default is M estimation with the bisquare norm, c=4.685, and the
        # median scale, which are TukeyBiweight() and "mad" here.
        res = RLM(self.endog, self.exog, M=norms.TukeyBiweight()).fit(tol=1e-10)
        # SAS prints 4 decimals
        assert_allclose(getattr(res, crit), expected, rtol=2e-6)

    @pytest.mark.parametrize("scale", [1.0, 3.2])
    def test_least_squares(self, scale):
        # With rho = z**2 / 2 and a fixed scale the criteria are the Gaussian
        # aic and bic with known variance, without the constant of the llf
        res = RLM(self.endog, self.exog, M=norms.LeastSquares()).fit(
            start_scale=scale, update_scale=False
        )
        resid = self.endog - self.exog @ np.linalg.lstsq(self.exog, self.endog)[0]
        ssr = np.sum(resid**2) / scale**2
        nobs, k_params = self.exog.shape
        # psi_deriv is 1, so alpha is 2 * ssr / nobs, which estimates 2
        assert_allclose(
            res.aicr, ssr + 2 * ssr / nobs * k_params, rtol=1e-10
        )
        assert_allclose(
            res.bicr, ssr + np.log(nobs) * k_params, rtol=1e-10
        )

    @pytest.mark.parametrize("crit", ["aicr", "bicr"])
    def test_rank_deficient(self, crit):
        # a redundant column is not counted as a parameter
        exog = np.column_stack((self.exog, self.exog[:, 1] + self.exog[:, 2]))
        res = RLM(self.endog, self.exog).fit(tol=1e-10)
        with pytest.warns(SingularMatrixWarning, match="rank-deficient"):
            res_deficient = RLM(self.endog, exog).fit(tol=1e-10)
        assert_allclose(
            getattr(res_deficient, crit), getattr(res, crit), rtol=1e-7
        )

    @pytest.mark.parametrize("crit", ["aicr", "bicr"])
    def test_common_scale(self, crit):
        # Dropping a strong regressor is only penalized at a common scale
        rng = np.random.default_rng(12345)
        nobs = 200
        exog = sm.add_constant(rng.standard_normal(nobs))
        endog = exog @ [1.0, 2.0] + rng.standard_normal(nobs)
        full = RLM(endog, exog).fit()
        small_model = RLM(endog, exog[:, :1])
        small = small_model.fit(start_scale=full.scale, update_scale=False)
        assert small.scale == full.scale
        assert getattr(small, crit) > getattr(full, crit) + 100
        # at its own scale the loss of the small model does not show the bad fit
        small_own = small_model.fit()
        assert getattr(small_own, crit) < getattr(small, crit) - 100

    @pytest.mark.parametrize("crit", ["aicr", "bicr"])
    def test_zero_scale(self, crit):
        # a perfect fit
        with pytest.warns(ConvergenceWarning, match="Estimated scale is 0.0"):
            res = RLM(np.zeros(10), np.ones(10)).fit()
        assert res.scale == 0
        assert np.isnan(getattr(res, crit))

    def test_nonpositive_psi_deriv(self):
        # all scaled residuals are -3 or 3, where psi of the norm decreases
        endog = np.tile([-1.0, 1.0], 10)
        res = RLM(endog, np.ones(20), M=norms.TukeyBiweight()).fit(
            start_scale=1 / 3, update_scale=False
        )
        assert_allclose(np.abs(res.sresid), 3, rtol=1e-10)
        assert np.isnan(res.aicr)
        assert np.isfinite(res.bicr)


class TestGetPrediction:
    # GH 8304

    @classmethod
    def setup_class(cls):
        data = sm.datasets.stackloss.load_pandas()
        cls.endog = data.endog
        cls.exog = sm.add_constant(data.exog, prepend=False)
        cls.exog_new = cls.exog.iloc[[2, 5, 11]] + 0.5

    @pytest.mark.parametrize("cov", ["H1", "H2", "H3"])
    def test_sas_cov(self, cov):
        # Standard errors from the covariance matrices of SAS. These are rounded
        # to 4 or 5 decimals, which matters for large exog, so use small exog.
        from .results.results_rlm import Huber

        cov_sas = getattr(Huber(), cov.lower())
        res = RLM(self.endog, self.exog).fit(cov=cov)
        exog = np.vstack((np.eye(4), [[1, 1, 1, 0], [1, -1, 2, 0], [1, 1, 1, 1]]))
        se = np.sqrt(np.diag(exog @ cov_sas @ exog.T))
        assert_allclose(res.get_prediction(exog).se_mean, se, rtol=1e-3)

    def test_least_squares(self):
        # with the least squares norm, RLM is OLS
        res = RLM(self.endog, self.exog, M=norms.LeastSquares()).fit()
        res_ols = sm.OLS(self.endog, self.exog).fit(use_t=False)
        frame = res.get_prediction(self.exog_new).summary_frame(alpha=0.1)
        expected = res_ols.get_prediction(self.exog_new).summary_frame(alpha=0.1)
        # no prediction interval for new observations
        columns = ["mean", "mean_se", "mean_ci_lower", "mean_ci_upper"]
        pd.testing.assert_frame_equal(frame, expected[columns], rtol=1e-8)

    @pytest.mark.parametrize("cov", ["H1", "H2", "H3"])
    def test_t_test(self, cov):
        res = RLM(self.endog, self.exog, M=norms.TukeyBiweight()).fit(cov=cov)
        pred = res.get_prediction(self.exog_new)
        tt = res.t_test(self.exog_new.to_numpy())
        assert_allclose(pred.predicted_mean, tt.effect, rtol=1e-10)
        assert_allclose(pred.se_mean, np.squeeze(tt.sd), rtol=1e-10)
        assert_allclose(pred.conf_int(alpha=0.1), tt.conf_int(alpha=0.1), rtol=1e-10)
        assert_allclose(pred.t_test()[1], tt.pvalue, rtol=1e-8)

    def test_in_sample(self):
        res = RLM(self.endog, self.exog).fit()
        frame = res.get_prediction().summary_frame()
        assert_allclose(frame["mean"], res.fittedvalues, rtol=1e-12)
        pd.testing.assert_index_equal(frame.index, self.exog.index)

    def test_one_row(self):
        res = RLM(self.endog, self.exog).fit()
        expected = res.get_prediction(self.exog_new).summary_frame().iloc[:1]
        row = self.exog_new.iloc[0]
        frame = res.get_prediction(row).summary_frame()
        pd.testing.assert_frame_equal(frame, expected)
        frame = res.get_prediction(row.to_numpy()).summary_frame()
        assert_allclose(frame, expected, rtol=1e-12)

    def test_one_column(self):
        res = RLM(self.endog, np.ones(len(self.endog))).fit()
        pred = res.get_prediction([1.0, 2.0])
        assert_allclose(pred.predicted_mean, res.params.iloc[0] * np.array([1, 2]))
        assert_allclose(pred.se_mean, res.bse.iloc[0] * np.array([1, 2]))

    def test_formula(self):
        data = self.exog.assign(STACKLOSS=self.endog)
        res = RLM.from_formula("STACKLOSS ~ np.log(AIRFLOW) + WATERTEMP", data).fit()
        new = data.iloc[[2, 5, 11]]
        exog = np.column_stack((np.ones(3), np.log(new["AIRFLOW"]), new["WATERTEMP"]))
        frame = res.get_prediction(new).summary_frame()
        pd.testing.assert_index_equal(frame.index, new.index)
        assert_allclose(frame["mean"], res.predict(new), rtol=1e-12)
        expected = res.get_prediction(exog, transform=False).summary_frame()
        assert_allclose(frame, expected, rtol=1e-12)

    def test_row_labels(self):
        res = RLM(self.endog, self.exog).fit()
        labels = ["a", "b", "c"]
        pred = res.get_prediction(self.exog_new, row_labels=labels)
        assert list(pred.summary_frame().index) == labels

    def test_remove_data(self):
        res = RLM(self.endog, self.exog).fit()
        expected = res.get_prediction(self.exog_new).summary_frame()
        res.remove_data()
        frame = res.get_prediction(self.exog_new).summary_frame()
        pd.testing.assert_frame_equal(frame, expected)

    @pytest.mark.parametrize("dtype", ["int8", "uint8", "intp", "float32"])
    def test_exog_dtypes(self, dtype):
        # all values of exog are small integers, which each dtype holds exactly
        res = RLM(self.endog, self.exog).fit()
        new = self.exog.iloc[[2, 5, 11]]
        expected = res.get_prediction(new).summary_frame()
        frame = res.get_prediction(new.astype(dtype)).summary_frame()
        pd.testing.assert_frame_equal(frame, expected)

    def test_exog_nullable_dtype(self, nullable_dtype):
        # a missing value is NaN in the row of the results, as for float64
        res = RLM(self.endog, self.exog).fit()
        new = self.exog.iloc[[2, 5, 11]].copy()
        new.iloc[1, 0] = np.nan
        expected = res.get_prediction(new).summary_frame()
        assert expected.iloc[1].isna().all()
        assert expected.iloc[[0, 2]].notna().all(axis=None)
        frame = res.get_prediction(new.astype(nullable_dtype)).summary_frame()
        pd.testing.assert_frame_equal(frame, expected)

    def test_exog_columns_reordered(self):
        res = RLM(self.endog, self.exog).fit()
        expected = res.get_prediction(self.exog_new).summary_frame()
        reordered = self.exog_new[self.exog_new.columns[::-1]]
        # the columns are matched by name with the option, by position without
        with option_context("future.match_labels", True):
            frame = res.get_prediction(reordered).summary_frame()
        pd.testing.assert_frame_equal(frame, expected)
        with option_context("future.match_labels", False):
            with pytest.warns(LabelMatchingWarning):
                res.get_prediction(reordered)

    def test_exog_columns_different_names(self):
        res = RLM(self.endog, self.exog).fit()
        other = self.exog_new.rename(columns={"AIRFLOW": "AIR"})
        with option_context("future.match_labels", True):
            with pytest.raises(ValueError, match="different labels"):
                res.get_prediction(other)


@pytest.mark.parametrize("cov", ["H1", "H2", "H3"])
@pytest.mark.parametrize("c", [2.0, 2.795])
def test_bse_trimmed_mean_normal(c, cov):
    # The asymptotic variance of the trimmed mean M-estimator of location with
    # standard normal errors is 1 / (P - 2 c pdf(c)), P = Prob(|z| <= c). The
    # data are the quantiles of the normal distribution.
    nobs = 20001
    endog = stats.norm.ppf((np.arange(nobs) + 0.5) / nobs)
    res = RLM(endog, np.ones(nobs), M=norms.TrimmedMean(c)).fit(cov=cov)
    denom = 2 * stats.norm.cdf(c) - 1 - 2 * c * stats.norm.pdf(c)
    expected = res.scale * np.sqrt(1 / denom / nobs)
    # rtol: the scale and the fraction of observations within c are estimates
    assert_allclose(res.bse, [expected], rtol=1e-3)


@pytest.mark.parametrize("cov", ["H1", "H2", "H3"])
@pytest.mark.parametrize("c", [2.0, 2.795])
def test_bse_trimmed_mean_kernel(c, cov):
    # The asymptotic standard error for t(4) errors, with the density of the
    # errors. The data are the quantiles of the t distribution.
    nobs = 20001
    dist = stats.t(4)
    endog = dist.ppf((np.arange(nobs) + 0.5) / nobs)
    mad = dist.ppf(0.75) / stats.norm.ppf(0.75)
    dist = stats.t(4, scale=1 / mad)
    denom = dist.cdf(c) - dist.cdf(-c) - 2 * c * dist.pdf(c)
    var_psi = dist.expect(lambda z: z**2, lb=-c, ub=c)
    expected = mad * np.sqrt(var_psi / nobs) / denom

    mod = RLM(endog, np.ones(nobs), M=norms.TrimmedMean(c))
    res = mod.fit(cov=cov, jump_density="kernel")
    # rtol: the bias of the kernel density estimate
    assert_allclose(res.bse, [expected], rtol=1e-2)
    # the normal density is too small in the tails
    assert mod.fit(cov=cov).bse[0] < 0.99 * expected


def test_jump_density_no_jumps():
    data = sm.datasets.stackloss.load()
    mod = RLM(data.endog, sm.add_constant(data.exog))
    res = mod.fit(jump_density="kernel")
    assert_allclose(res.bse, mod.fit().bse, rtol=1e-13)
    with pytest.raises(ValueError, match="jump_density"):
        mod.fit(jump_density="uniform")


def test_bse_trimmed_mean_kernel_nan():
    # Two groups of residuals next to the cutoffs
    x = np.linspace(-0.05, 0.05, 80)
    endog = np.concatenate([x, 1.59 + x[::8] / 10, -1.59 - x[::8] / 10])
    mod = RLM(endog, np.ones(100), M=norms.TrimmedMean(1.6))
    res = mod.fit(start_scale=1.0, update_scale=False, jump_density="kernel")
    assert np.isnan(res.bse).all()


@pytest.mark.parametrize("jump_density", ["normal", "kernel"])
@pytest.mark.parametrize("c", [2.0, 2.795])
def test_aicr_trimmed_mean(c, jump_density):
    # With normal errors, E(psi**2) = E(psi') = P(|z| <= c) - 2 c pdf(c) if the
    # jumps of psi are included, so the penalty is 2 for each parameter. The
    # data are the quantiles of the normal distribution.
    nobs = 20001
    endog = stats.norm.ppf((np.arange(nobs) + 0.5) / nobs)
    mod = RLM(endog, np.ones(nobs), M=norms.TrimmedMean(c))
    res = mod.fit(jump_density=jump_density)
    penalty = res.aicr - 2 * mod.M.rho(res.sresid).sum()
    # rtol: the bias of the kernel density estimate
    assert_allclose(penalty, 2, rtol=1e-2)
