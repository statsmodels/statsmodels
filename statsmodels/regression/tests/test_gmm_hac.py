"""
GMM with HAC, truncated-kernel, robust and iid weight matrices against R

The reference values are from the R packages gmm, sandwich and AER, see
results/generate_results_gmm_hac.R.
"""

from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy import stats

from statsmodels.datasets import macrodata
from statsmodels.regression.gmm import IVGMM, NonlinearIVGMM
from statsmodels.tools.sm_exceptions import ConvergenceWarning

RESULTS = pd.read_csv(Path(__file__).parent / "results" / "results_gmm_hac.csv")
MAXLAG = 4
# precision of the BFGS solutions with numerical derivatives
RTOL = 5e-6


def reference(case):
    # rows are params, standard errors and J
    values = RESULTS.loc[RESULTS["case"] == case, "value"].to_numpy()
    k = (len(values) - 1) // 2
    return values[:k], values[k:-1], values[-1]


def get_data():
    macro = macrodata.load_pandas().data
    dc = 100 * np.diff(np.log(macro["realcons"]))
    dy = 100 * np.diff(np.log(macro["realdpi"]))
    rr = macro["realint"].to_numpy()[1:]
    return {
        "dc": dc[2:],
        "dy": dy[2:],
        "rr": rr[2:],
        "dc1": dc[1:-1],
        "dc2": dc[:-2],
        "dy1": dy[1:-1],
        "dy2": dy[:-2],
        "rr1": rr[1:-1],
        "rr2": rr[:-2],
        "const": np.ones(len(dc) - 2),
    }


DATA = get_data()
NOBS = len(DATA["dc"])


def columns(names):
    return np.column_stack([DATA[name] for name in names.split()])


def linear_model(instrument="const dc1 dy1 dy2 rr1 rr2"):
    return IVGMM(DATA["dc"], columns("const dy rr"), columns(instrument))


def params_2sls():
    x, z = columns("const dy rr"), columns("const dc1 dy1 dy2 rr1 rr2")
    xhat = z @ np.linalg.lstsq(z, x, rcond=None)[0]
    return np.linalg.lstsq(xhat, DATA["dc"], rcond=None)[0]


def fit(mod, start_params, **kwds):
    # started near the solution, BFGS reaches a gradient of about 1e-8. In some
    # steps it stops there with a precision loss flag, which is a warning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return mod.fit(start_params, optim_args={"disp": 0, "gtol": 1e-8}, **kwds)


WEIGHTS = {
    "cov": ("cov", {}),
    "iid": ("iid", {}),
    "hac": ("hac", {"maxlag": MAXLAG}),
    "truncated": ("hac", {"maxlag": 1, "kernel": lambda nlags: np.ones(nlags + 1)}),
}


@pytest.mark.parametrize("maxiter", [2, 200, "cue"])
@pytest.mark.parametrize(
    "weights, centered",
    # iid weights of R gmm are always centered
    [(w, c) for w in WEIGHTS for c in (True, False) if c or w != "iid"],
)
def test_ivgmm(weights, centered, maxiter):
    weights_method, wargs = WEIGHTS[weights]
    mod = linear_model()
    mod.epsilon_iter = 1e-9
    res = fit(
        mod,
        params_2sls(),
        maxiter=maxiter,
        weights_method=weights_method,
        wargs={"centered": centered, **wargs},
    )
    step = {2: "twoStep", 200: "iterative", "cue": "cue"}[maxiter]
    case = f"{weights}_{'centered' if centered else 'uncentered'}_{step}"
    params, bse, jval = reference(case)
    # the numerical derivatives of CUE resolve the parameters to a small
    # fraction of the standard errors, one of them is close to zero
    assert_allclose(res.params, params, rtol=RTOL, atol=1e-5 * bse.min())
    assert_allclose(res.bse, bse, rtol=RTOL)
    assert_allclose(res.jtest(), (jval, stats.chi2.sf(jval, 3), 3), rtol=RTOL)


@pytest.mark.parametrize(
    "case, options",
    [
        # sandwich covariance with the 2SLS weight matrix
        (
            "hac_centered_onestep",
            {"weights_method": "hac", "wargs": {"maxlag": MAXLAG}},
        ),
        (
            "ivreg_NeweyWest",
            {"weights_method": "hac", "wargs": {"maxlag": MAXLAG, "centered": False}},
        ),
        ("ivreg_HC1", {"wargs": {"ddof": "k_params", "centered": False}}),
        ("ivreg_HC1", {"wargs": {"ddof": 3, "centered": False}}),
        # the 2SLS weight matrix is taken as the inverse of the covariance of
        # the moment conditions
        ("onestep_use_weights", {"use_weights": True, "has_optimal_weights": True}),
    ],
)
def test_onestep_bse(case, options):
    res = fit(linear_model(), params_2sls(), maxiter=1, has_optimal_weights=False)
    params, bse, jval = reference(case)
    assert_allclose(res.params, params, rtol=RTOL)
    assert_allclose(res.get_bse(**options), bse, rtol=RTOL)
    if not np.isnan(jval):
        assert_allclose(res.jval, jval, rtol=RTOL)


def test_compare_j():
    kwds = {"weights_method": "hac", "wargs": {"maxlag": MAXLAG}}
    res = fit(linear_model(), params_2sls(), **kwds, maxiter=2)
    fewer = linear_model("const dc1 dy1 dy2")
    res_fewer = fit(fewer, params_2sls(), **kwds, maxiter=2)
    # each model has its own weight matrix, so the statistic is the difference
    # of the J statistics of two separate fits in R
    jdiff = (
        reference("hac_centered_twoStep")[2]
        - reference("hac_centered_twoStep_fewer")[2]
    )
    expected = (jdiff, stats.chi2.sf(jdiff, 2), 2)
    assert_allclose(res.compare_j(res_fewer), expected, rtol=RTOL)
    assert_allclose(res_fewer.compare_j(res), expected, rtol=RTOL)


def parzen(nlags):
    x = np.arange(nlags + 1) / (nlags + 1)
    return np.where(x <= 0.5, 1 - 6 * x**2 + 6 * x**3, 2 * (1 - x) ** 3)


@pytest.mark.parametrize(
    "case, weights_method, wargs",
    [
        ("S_bartlett", "hac", {}),
        ("S_parzen", "hac", {"kernel": parzen}),
        # flatkernel divides the autocovariance at lag i by nobs - i, HAC
        # estimators divide by nobs. The reference has the lag weights
        # nobs / (nobs - i) for that reason
        ("S_flat", "flatkernel", {}),
    ],
)
def test_calc_weightmatrix(case, weights_method, wargs):
    mod = linear_model()
    moms = mod.momcond(params_2sls())
    wargs = {"maxlag": MAXLAG, "centered": False, **wargs}
    w = mod.calc_weightmatrix(moms, weights_method=weights_method, wargs=wargs)
    # the lower triangle in column-major order
    expected = RESULTS.loc[RESULTS["case"] == case, "value"]
    assert_allclose(w.T[np.triu_indices(6)], expected, rtol=1e-9)


@pytest.mark.parametrize(
    "case, weights_method, maxiter",
    [
        ("nonlinear_hac_onestep", "hac", 1),
        ("nonlinear_hac_twoStep", "hac", 2),
        ("nonlinear_hac_iterative", "hac", 200),
        ("nonlinear_hac_cue", "hac", "cue"),
        ("nonlinear_iid_twoStep", "iid", 2),
    ],
)
def test_nonlinear_ivgmm(case, weights_method, maxiter):
    # Euler equation with CRRA utility and yearly rates
    exog = np.column_stack((DATA["dc"] * 4 / 100, 1 + DATA["rr"] / 100))
    mod = NonlinearIVGMM(
        np.ones(NOBS),
        exog,
        columns("const dc1 dc2 rr1"),
        lambda params, x: params[0] * np.exp(-params[1] * x[:, 0]) * x[:, 1],
    )
    mod.epsilon_iter = 1e-9
    params, bse, jval = reference(case)
    res = fit(
        mod,
        np.array([1.0, 0.5]),
        maxiter=maxiter,
        weights_method=weights_method,
        wargs={"maxlag": MAXLAG} if weights_method == "hac" else {},
        has_optimal_weights=maxiter != 1,
    )
    assert_allclose(res.params, params, rtol=RTOL)
    assert_allclose(res.bse, bse, rtol=RTOL)
    assert_allclose(res.jval, jval, rtol=RTOL)
