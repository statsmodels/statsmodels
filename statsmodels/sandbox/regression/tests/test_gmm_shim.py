"""
Tests of the moved and deprecated names in statsmodels.sandbox.regression.gmm
"""

import importlib
import re
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pytest
from scipy import stats

from statsmodels.base import gmm as base_gmm
from statsmodels.regression import gmm as regression_gmm
from statsmodels.sandbox.regression import gmm as sandbox_gmm


def _data():
    rng = np.random.default_rng(0)
    nobs = 100
    instrument = np.column_stack((np.ones(nobs), rng.standard_normal((nobs, 2))))
    exog = instrument[:, :2] + np.column_stack(
        (np.zeros(nobs), rng.standard_normal(nobs))
    )
    endog = exog @ np.array([1.0, 0.5]) + rng.standard_normal(nobs)
    return endog, exog, instrument


def test_import_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        importlib.reload(sandbox_gmm)


@pytest.mark.parametrize(
    "name, module",
    [
        ("GMM", base_gmm),
        ("GMMResults", base_gmm),
        ("IVGMM", regression_gmm),
        ("IVGMMResults", regression_gmm),
        ("NonlinearIVGMM", regression_gmm),
    ],
)
def test_moved(name, module):
    message = (
        f"statsmodels.sandbox.regression.gmm.{name} has moved to "
        f"{module.__name__}.{name}. The old location is deprecated and will be "
        "removed in statsmodels 0.18.0."
    )
    with pytest.warns(FutureWarning, match=f"^{re.escape(message)}$") as record:
        obj = getattr(sandbox_gmm, name)
    assert obj is getattr(module, name)
    # the warning points to the caller
    assert record[0].filename == __file__


def test_moved_from_import():
    message = (
        "statsmodels.sandbox.regression.gmm.IVGMM has moved to "
        "statsmodels.regression.gmm.IVGMM. The old location is deprecated and "
        "will be removed in statsmodels 0.18.0."
    )
    with pytest.warns(FutureWarning, match=f"^{re.escape(message)}$"):
        from statsmodels.sandbox.regression.gmm import IVGMM
    assert IVGMM is regression_gmm.IVGMM


@pytest.mark.parametrize(
    "name, private",
    [
        ("IV2SLS", "_IV2SLS"),
        ("IVRegressionResults", "_IVRegressionResults"),
        ("LinearIVGMM", "_LinearIVGMM"),
        ("spec_hausman", "_spec_hausman"),
        ("DistQuantilesGMM", "_DistQuantilesGMM"),
    ],
)
def test_deprecated_names(name, private):
    # access does not warn, use does
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        obj = getattr(sandbox_gmm, name)
    # the deprecated code is in the sandbox module, removed with it; the
    # promoted module has no private copy
    assert obj.__module__ == sandbox_gmm.__name__
    assert obj.__name__ == name
    assert not hasattr(regression_gmm, private)


@pytest.mark.parametrize("name", ["IV2SLS", "LinearIVGMM"])
def test_deprecated(name):
    match = f"statsmodels.sandbox.regression.gmm.{name} is deprecated"
    endog, exog, instrument = _data()
    with pytest.warns(FutureWarning, match=match) as record:
        getattr(sandbox_gmm, name)(endog, exog, instrument)
    assert len(record) == 1
    # the warning points to the caller
    assert record[0].filename == __file__


def test_deprecated_iv2sls_results():
    # IVRegressionResults is deprecated with IV2SLS
    endog, exog, instrument = _data()
    with pytest.warns(FutureWarning, match="gmm.IV2SLS is deprecated"):
        res = sandbox_gmm.IV2SLS(endog, exog, instrument).fit()
    assert isinstance(res._results, sandbox_gmm.IVRegressionResults)
    # 2SLS in closed form
    xhat = instrument @ np.linalg.lstsq(instrument, exog, rcond=None)[0]
    params = np.linalg.lstsq(xhat, endog, rcond=None)[0]
    assert_allclose(res.params, params, rtol=1e-10)


def test_deprecated_spec_hausman():
    match = "statsmodels.sandbox.regression.gmm.spec_hausman is deprecated"
    params = np.array([1.0, 0.5])
    with pytest.warns(FutureWarning, match=match) as record:
        res = sandbox_gmm.spec_hausman(
            params, params + 0.1, np.eye(2), 2 * np.eye(2)
        )
    assert record[0].filename == __file__
    # (0.1, 0.1) with covariance difference I: H = 0.02, two degrees of freedom
    assert_allclose(res[:3], [0.02, stats.chi2.sf(0.02, 2), 2], rtol=1e-10)


def test_deprecated_distquantilesgmm():
    # known to fail after the warning, test_gmm.py has a strict xfail test of
    # the construction
    match = "statsmodels.sandbox.regression.gmm.DistQuantilesGMM is not used"
    endog, exog, instrument = _data()
    with pytest.warns(FutureWarning, match=match), pytest.raises(AttributeError):
        sandbox_gmm.DistQuantilesGMM(endog, exog, instrument, distfn=stats.norm)


def test_maxabs():
    match = "statsmodels.sandbox.regression.gmm.maxabs is deprecated"
    with pytest.warns(FutureWarning, match=match) as record:
        value = sandbox_gmm.maxabs(np.array([1.0, -3.0, 2.0]))
    assert_allclose(value, 3.0, rtol=1e-15)
    assert record[0].filename == __file__


def test_results_class_dict():
    match = "statsmodels.sandbox.regression.gmm.results_class_dict is not used"
    with pytest.warns(FutureWarning, match=match) as record:
        obj = sandbox_gmm.results_class_dict
    assert obj is base_gmm._results_class_dict
    assert obj["GMMResults"] is base_gmm.GMMResults
    assert obj["IVGMMResults"] is regression_gmm.IVGMMResults
    assert record[0].filename == __file__


def test_unknown_name_raises():
    with pytest.raises(AttributeError, match="has no attribute 'OLS2'"):
        _ = sandbox_gmm.OLS2
