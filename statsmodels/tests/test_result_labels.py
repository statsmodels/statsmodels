"""Results of a model with pandas data have the labels of the data"""

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
from pandas.testing import assert_index_equal
import pytest

from statsmodels.gam.api import BSplines, GLMGam
from statsmodels.genmod import families
from statsmodels.genmod.generalized_estimating_equations import (
    GEE,
    NominalGEE,
    OrdinalGEE,
)
from statsmodels.genmod.generalized_linear_model import GLM
from statsmodels.robust.robust_linear_model import RLM

NOBS = 120
RNG = np.random.default_rng(0)
INDEX = pd.Index([f"r{i}" for i in range(NOBS)])
EXOG = pd.DataFrame(
    {"const": 1.0, "x1": RNG.normal(size=NOBS), "x2": RNG.normal(size=NOBS)},
    index=INDEX,
)
ENDOG = pd.Series(RNG.poisson(np.exp(0.3 + 0.3 * EXOG["x1"])), index=INDEX, name="y")
# the rows of a group are not next to each other
GROUPS = pd.Series(np.tile(np.arange(20), 6), index=INDEX)
POISSON = families.Poisson()

GLM_ROWS = [
    "mu",
    "null",
    "resid_anscombe",
    "resid_anscombe_scaled",
    "resid_anscombe_unscaled",
    "resid_deviance",
    "resid_pearson",
    "resid_response",
    "resid_working",
]
GEE_ROWS = [*GLM_ROWS, "centered_resid", "resid_centered"]
GEE_COV = ["cov_params_default", "cov_naive", "cov_robust"]
GEE_CORRECTED = {
    "bias_reduced": "cov_robust_bc",
    "kauermann_carroll": "cov_robust_kc",
    "fay_graubard": "cov_robust_fg",
    "morel_bokossa_neerchal": "cov_robust_mbn",
}


def _glm(pandas=True, **kwds):
    endog, exog = (ENDOG, EXOG) if pandas else (ENDOG.to_numpy(), EXOG.to_numpy())
    return GLM(endog, exog, family=POISSON).fit(**kwds)


def _gee(pandas=True, **kwds):
    data = (ENDOG, EXOG, GROUPS)
    if not pandas:
        data = tuple(d.to_numpy() for d in data)
    return GEE(*data, family=POISSON).fit(**kwds)


def _multicategory(cls, pandas=True):
    data = (ENDOG.clip(upper=2), EXOG[["x1", "x2"]], GROUPS)
    if not pandas:
        data = tuple(d.to_numpy() for d in data)
    return cls(*data).fit()


def _gam():
    smoother = BSplines(EXOG[["x1"]], df=[6], degree=[3])
    exog = EXOG[["const", "x2"]]
    return GLMGam(ENDOG, exog, smoother=smoother, alpha=1.0, family=POISSON).fit()


def _check_rows(res, name):
    # the labels are those of fittedvalues, the values are not reordered
    value = getattr(res, name)
    assert isinstance(value, pd.Series)
    assert_index_equal(value.index, res.fittedvalues.index)
    assert_allclose(value, getattr(res._results, name), rtol=1e-12)


def _check_cov(res, name):
    value = getattr(res, name)
    assert isinstance(value, pd.DataFrame)
    assert_index_equal(value.index, res.params.index)
    assert_index_equal(value.columns, res.params.index)
    assert_allclose(value, getattr(res._results, name), rtol=1e-12)


@pytest.mark.parametrize("name", GLM_ROWS)
@pytest.mark.parametrize("fit", [_glm, _gam])
def test_glm_rows(fit, name):
    res = fit()
    _check_rows(res, name)
    assert_index_equal(getattr(res, name).index, INDEX)


def test_glm_cov_params_default():
    res = _glm(cov_type="HC0")
    _check_cov(res, "cov_params_default")
    assert_allclose(res.cov_params_default, res.cov_params(), rtol=1e-12)

    res = GLM(ENDOG, EXOG, family=POISSON).fit_constrained("x1 = 0.3")
    _check_cov(res, "cov_params_default")
    # not available, as with arrays
    assert res.normalized_cov_params is None


def test_gam_effective_degrees_of_freedom():
    res = _gam()
    assert_index_equal(res.edf.index, res.params.index)
    assert_allclose(res.edf, res._results.edf, rtol=1e-12)
    _check_rows(res, "hat_matrix_diag")
    assert_allclose(res.edf.sum(), res.hat_matrix_diag.sum(), rtol=1e-8)


@pytest.mark.parametrize("name", GEE_ROWS)
def test_gee_rows(name):
    res = _gee()
    _check_rows(res, name)
    assert_index_equal(getattr(res, name).index, INDEX)


def test_gee_rows_order():
    # the model sorts the rows by group, the labels are in the given order
    res = _gee()
    assert_allclose(res.resid_response, ENDOG - res.predict(EXOG), rtol=1e-10)
    assert_allclose(res.mu.loc[INDEX[::-1]], res.predict(EXOG.iloc[::-1]), rtol=1e-10)


@pytest.mark.parametrize("cls", [OrdinalGEE, NominalGEE])
def test_multicategory_gee(cls):
    res = _multicategory(cls)
    names = GEE_ROWS
    if cls is NominalGEE:
        # not implemented for the family of NominalGEE
        names = [n for n in names if "anscombe" not in n and n != "resid_deviance"]
    for name in names:
        _check_rows(res, name)
    for name in GEE_COV:
        _check_cov(res, name)
    assert_index_equal(res.standard_errors().index, res.params.index)


@pytest.mark.parametrize("cov_type", ["robust", "naive", *GEE_CORRECTED])
def test_gee_cov(cov_type):
    res = _gee(cov_type=cov_type)
    for name in GEE_COV:
        _check_cov(res, name)
    for key, name in GEE_CORRECTED.items():
        if key == cov_type:
            _check_cov(res, name)
        else:
            # not computed
            assert getattr(res, name) is None
    se = res.standard_errors(cov_type)
    assert isinstance(se, pd.Series)
    assert_index_equal(se.index, res.params.index)
    assert_allclose(se, res.bse, rtol=1e-12)


def test_rlm_cov_params_default():
    res = RLM(ENDOG, EXOG).fit()
    _check_cov(res, "cov_params_default")
    assert_allclose(res.cov_params_default, res.cov_params(), rtol=1e-12)


def test_arrays_stay_arrays():
    res = _glm(pandas=False, cov_type="HC0")
    for name in [*GLM_ROWS, "cov_params_default"]:
        assert type(getattr(res, name)) is np.ndarray
    res = _gee(pandas=False)
    for name in GEE_ROWS + GEE_COV:
        assert type(getattr(res, name)) is np.ndarray
    assert type(res.standard_errors()) is np.ndarray
    assert res.cov_robust_bc is None
