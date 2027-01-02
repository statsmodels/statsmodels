"""Tests for dimension reduction regression models."""

from pathlib import Path
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest

from statsmodels.datasets.star98 import load as load_star98
from statsmodels.regression.dimred import CORE, PHD, SAVE, SlicedInverseReg
from statsmodels.tools.numdiff import approx_fprime
from statsmodels.tools.sm_exceptions import ConvergenceWarning, MissingDataError


def test_poisson():

    rs = np.random.RandomState(43242)

    # Generate a non-orthogonal design matrix
    xmat = rs.normal(size=(500, 5))
    xmat[:, 1] = 0.5 * xmat[:, 0] + np.sqrt(1 - 0.5**2) * xmat[:, 1]
    xmat[:, 3] = 0.5 * xmat[:, 2] + np.sqrt(1 - 0.5**2) * xmat[:, 3]

    b = np.r_[0, 1, -1, 0, 0.5]
    lpr = np.dot(xmat, b)
    ev = np.exp(lpr)
    y = rs.poisson(ev)

    for method in range(6):

        if method == 0:
            model = SlicedInverseReg(y, xmat)
            rslt = model.fit()
        elif method == 1:
            model = SAVE(y, xmat)
            rslt = model.fit(slice_n=100)
        elif method == 2:
            model = SAVE(y, xmat, bc=True)
            rslt = model.fit(slice_n=100)
        elif method == 3:
            df = pd.DataFrame(
                {
                    "y": y,
                    "x0": xmat[:, 0],
                    "x1": xmat[:, 1],
                    "x2": xmat[:, 2],
                    "x3": xmat[:, 3],
                    "x4": xmat[:, 4],
                }
            )
            model = SlicedInverseReg.from_formula(
                "y ~ 0 + x0 + x1 + x2 + x3 + x4", data=df
            )
            rslt = model.fit()
        elif method == 4:
            model = PHD(y, xmat)
            rslt = model.fit()
        elif method == 5:
            model = PHD(y, xmat)
            rslt = model.fit(resid=True)

        # Check for concentration in one direction (this is
        # a single index model)
        assert_equal(np.abs(rslt.eigs[0] / rslt.eigs[1]) > 5, True)

        # Check that the estimated direction aligns with the true
        # direction
        params = np.asarray(rslt.params)
        # NumPy 2.5 and later return complex arrays from eig for real eigenvalues
        assert not np.iscomplexobj(params)
        q = np.dot(params[:, 0], b)
        q /= np.sqrt(np.sum(params[:, 0] ** 2))
        q /= np.sqrt(np.sum(b**2))
        assert_equal(np.abs(q) > 0.95, True)


def _single_index_data(n=300, p=4, seed=20261129):
    rng = np.random.default_rng(seed)
    xmat = rng.standard_normal((n, p))
    y = xmat[:, 0] + 0.5 * xmat[:, 1] ** 2 + 0.3 * rng.standard_normal(n)
    return y, xmat


@pytest.mark.parametrize("form", ["list", "pandas", "column_endog"])
@pytest.mark.parametrize("model", ["SIR", "PHD", "SAVE"])
def test_input_forms(model, form):
    # Lists and an (n, 1) endog give the same estimates as 1-d arrays;
    # pandas input gives params with the exog column names as index
    y, xmat = _single_index_data()
    cls = {"SIR": SlicedInverseReg, "PHD": PHD, "SAVE": SAVE}[model]
    expected = cls(y, xmat).fit()
    names = ["a", "b", "c", "d"]
    if form == "list":
        endog, exog = y.tolist(), xmat.tolist()
    elif form == "pandas":
        index = pd.date_range("2000-01-01", periods=y.shape[0], freq="D")
        endog = pd.Series(y, index=index)
        exog = pd.DataFrame(xmat, index=index, columns=names)
    else:
        endog, exog = y[:, None], xmat
    res = cls(endog, exog).fit()
    assert_allclose(np.asarray(res.params), expected.params, rtol=1e-10)
    assert_allclose(res.eigs, expected.eigs, rtol=1e-10)
    assert isinstance(res.eigs, np.ndarray)
    if form == "pandas":
        assert isinstance(res.params, pd.DataFrame)
        assert list(res.params.index) == names
    else:
        assert isinstance(res.params, np.ndarray)


@pytest.mark.parametrize("where", ["endog", "exog"])
@pytest.mark.parametrize("model", ["SIR", "PHD", "SAVE"])
def test_missing_values_raise(model, where):
    # With the default missing="none", nan in endog was used: SIR gave
    # params and eigenvalues without an error. missing="drop" gives the
    # estimates of the data without the rows that contain them.
    y, xmat = _single_index_data()
    y, xmat = y.copy(), xmat.copy()
    if where == "endog":
        y[[3, 50]] = np.nan
    else:
        xmat[3, 1] = np.nan
        xmat[50, 0] = np.nan
    cls = {"SIR": SlicedInverseReg, "PHD": PHD, "SAVE": SAVE}[model]
    # nan in exog already raised in the base model
    match = 'missing="drop"' if where == "endog" else "exog contains inf or nans"
    with pytest.raises(MissingDataError, match=match):
        cls(y, xmat)
    with pytest.raises(MissingDataError, match=match):
        cls(y, xmat, missing="none")
    keep = np.ones(y.shape[0], dtype=bool)
    keep[[3, 50]] = False
    res = cls(y, xmat, missing="drop").fit()
    expected = cls(y[keep], xmat[keep]).fit()
    assert_allclose(res.params, expected.params, rtol=1e-12)
    assert_allclose(res.eigs, expected.eigs, rtol=1e-12)


@pytest.mark.parametrize("where", ["endog", "exog"])
def test_covreduce_missing_values_raise(where):
    endog, exog = _core_data()
    endog = endog.astype(float)
    if where == "endog":
        endog[10] = np.nan
    else:
        exog[10, 2] = np.nan
    match = "endog contains missing" if where == "endog" else "exog contains inf"
    with pytest.raises(MissingDataError, match=match):
        CORE(endog, exog, 2)


def test_covreduce_string_groups():
    # The group labels of CORE can be strings: the check for missing values
    # must not fail on them
    endog, exog = _core_data()
    labels = np.array(["a", "b", "c"])[endog]
    res = CORE(labels, exog, 2).fit()
    expected = CORE(endog, exog, 2).fit()
    assert_allclose(res.llf, expected.llf, rtol=1e-10)


def test_sir_fit_extra_keywords_warn():
    y, xmat = _single_index_data()
    model = SlicedInverseReg(y, xmat)
    expected = model.fit(slice_n=30)
    with pytest.warns(RuntimeWarning, match="does not take any extra keyword"):
        res = model.fit(slice_n=30, unknown=1)
    assert_allclose(res.params, expected.params, rtol=1e-12)
    assert_allclose(res.eigs, expected.eigs, rtol=1e-12)


def test_phd_save_fit_positional():
    # resid (PHD) and slice_n (SAVE) are parameters of fit
    y, xmat = _single_index_data()
    phd = PHD(y, xmat)
    assert_allclose(phd.fit(True).params, phd.fit(resid=True).params, rtol=1e-12)
    assert_allclose(phd.fit(False).eigs, phd.fit().eigs, rtol=1e-12)
    # resid=True removes the linear part of y first, so it changes the result
    assert not np.allclose(phd.fit(True).eigs, phd.fit().eigs, rtol=1e-3)
    save = SAVE(y, xmat)
    assert_allclose(save.fit(100).params, save.fit(slice_n=100).params, rtol=1e-12)
    assert_allclose(save.fit(50).eigs, save.fit().eigs, rtol=1e-12)
    assert not np.allclose(save.fit(100).eigs, save.fit().eigs, rtol=1e-3)


def test_sir_fit_regularized_errors():
    y, xmat = _single_index_data()
    model = SlicedInverseReg(y, xmat)
    with pytest.raises(ValueError, match="pen_mat is a required argument"):
        model.fit_regularized(1)
    pen = np.zeros((1, xmat.shape[1]))
    expected = model.fit_regularized(1, pen)
    with pytest.warns(RuntimeWarning, match="does not take keyword arguments"):
        res = model.fit_regularized(1, pen, unknown=1)
    assert_allclose(res.params, expected.params, rtol=1e-12)


def test_sir_regularized_numdiff():
    # Use numeric gradients to check the analytic gradient
    # for the regularized SIRobjective function.

    rs = np.random.RandomState(93482)

    n = 1000
    p = 10
    xmat = rs.normal(size=(n, p))
    y1 = np.dot(xmat, np.linspace(-1, 1, p))
    y2 = xmat.sum(1)
    y = y2 / (1 + y1**2) + rs.normal(size=n)
    model = SlicedInverseReg(y, xmat)
    _ = model.fit()

    # Second difference penalty matrix.
    fmat = np.zeros((p - 2, p))
    for i in range(p - 2):
        fmat[i, i : i + 3] = [1, -2, 1]

    with pytest.warns(UserWarning, match="SIR.fit_regularized did not"):
        # from the coordinate axes, it does not converge in 100 iterations
        model.fit_regularized(2, 3 * fmat, start_params=np.eye(p, 2))

    # Compare the gradients to the numerical derivatives
    for _ in range(5):
        pa = rs.normal(size=(p, 2))
        pa, _, _ = np.linalg.svd(pa, 0)
        gn = approx_fprime(pa.ravel(), model._regularized_objective, 1e-7)
        gr = model._regularized_grad(pa.ravel())
        assert_allclose(gn, gr, atol=1e-5, rtol=1e-4)


def test_sir_regularized_start_params():
    # start_params warned "does not take keyword arguments", and a list
    # raised AttributeError
    rng = np.random.default_rng(20261129)
    n, p = 400, 5
    xmat = rng.standard_normal((n, p))
    y = xmat[:, :2].sum(1) + 0.5 * rng.standard_normal(n)
    model = SlicedInverseReg(y, xmat)
    fmat = np.zeros((1, p))
    fmat[0, :2] = [1, -1]
    default = model.fit_regularized(1, fmat)
    start = np.asarray(default.params)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Starting at the converged directions, there is nothing to do
        res = model.fit_regularized(1, fmat, start_params=start)
        assert_allclose(res.params, start, rtol=1e-12)
        res = model.fit_regularized(1, fmat, start_params=start.tolist())
        assert_allclose(res.params, start, rtol=1e-12)
        # A different start reaches the same direction
        other = np.ones((p, 1)) / np.sqrt(p)
        res = model.fit_regularized(1, fmat, start_params=other)
    lead = np.asarray(res.params)[:, 0]
    cos = np.abs(lead @ start[:, 0]) / np.linalg.norm(lead) / np.linalg.norm(start)
    assert cos > 1 - 1e-4
    with pytest.raises(ValueError, match=r"must be \(5, 1\)"):
        model.fit_regularized(1, fmat, start_params=np.ones((p, 2)))
    with pytest.raises(ValueError, match=r"must be \(5, 1\)"):
        model.fit_regularized(1, fmat, start_params=np.ones((p - 1, 1)))


@pytest.mark.parametrize("form", ["2d", "flat", "list"])
def test_covreduce_start_params(form):
    # The documented flattened start_params raised ValueError (and a list
    # AttributeError)
    rng = np.random.default_rng(20261129)
    p = 4
    groups = np.repeat(np.arange(3), 200)
    scales = np.ones((3, p))
    scales[:, 0] = [0.5, 1.0, 2.0]
    exog = rng.standard_normal((600, p)) * scales[groups]
    model = CORE(groups, exog, 1)
    start = np.zeros((p, 1))
    start[1] = 1.0
    expected = model.fit(start_params=start)
    if form == "flat":
        start = start.ravel()
    elif form == "list":
        start = start.tolist()
    res = model.fit(start_params=start)
    assert_allclose(res.params, expected.params, rtol=1e-12)
    assert_allclose(res.llf, expected.llf, rtol=1e-12)
    # The covariances differ only in the first coordinate
    lead = np.asarray(res.params)[:, 0]
    assert np.abs(lead[0]) / np.linalg.norm(lead) > 0.99


# results/generate_results_core.R: maximized log-likelihood and projection matrix
# for the iris data. The likelihood in R package ldr has the additional term
# -746.984715944, which does not depend on the subspace.
RESULTS_CORE_R = {
    1: (
        32.5770978401,
        [
            [0.127073394558, -0.0925722617197, 0.297888348402, -0.116698993998],
            [-0.0925722617197, 0.0674383781884, -0.217010006283, 0.085014568568],
            [0.297888348402, -0.217010006283, 0.698316657252, -0.273568442105],
            [-0.116698993998, 0.085014568568, -0.273568442105, 0.107171570001],
        ],
    ),
    2: (
        60.5043728896,
        [
            [0.0869967145434, -0.0676382152544, 0.268635537937, 0.0518488745928],
            [-0.0676382152544, 0.0545283696631, -0.200046992026, -0.0834344016795],
            [0.268635537937, -0.200046992026, 0.869518621507, -0.035667030966],
            [0.0518488745928, -0.0834344016795, -0.035667030966, 0.988956294286],
        ],
    ),
    3: (
        67.2040596781,
        [
            [0.270968946543, 0.316531618792, 0.30244247602, 0.0766880665849],
            [0.316531618792, 0.862567904042, -0.131314854247, -0.0332965211057],
            [0.30244247602, -0.131314854247, 0.874530102843, -0.0318144592458],
            [0.0766880665849, -0.0332965211057, -0.0318144592458, 0.991933046571],
        ],
    ),
}


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_covreduce_r(dim):
    path = Path(__file__).parents[2] / "genmod" / "tests" / "results" / "iris.csv"
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    llf, proj = RESULTS_CORE_R[dim]
    # The likelihood has several local maxima. The default start_params, the first
    # columns of the identity matrix, lead to one with llf=39.13 for dim=2.
    start_params = np.eye(4)[:, {1: [0], 2: [0, 2], 3: [0, 1, 2]}[dim]]
    res = CORE(data[:, 4], data[:, :4], dim).fit(start_params=start_params)
    assert_allclose(res.llf, llf, rtol=1e-9)
    # atol: the gradient at convergence is up to 1e-4
    params = np.asarray(res.params)
    assert_allclose(params @ params.T, proj, atol=2e-5)


def test_sir_regularized_1d():
    # Compare regularized SIR to traditional SIR, in a setting where the
    # regularization is compatible with the true parameters (i.e., there
    # is no regularization bias).

    rs = np.random.RandomState(93482)

    n = 1000
    p = 10
    xmat = rs.normal(size=(n, p))
    y = np.dot(xmat[:, 0:4], np.r_[1, 1, -1, -1]) + rs.normal(size=n)
    model = SlicedInverseReg(y, xmat)
    rslt = model.fit()

    # The penalty drives p[0] ~ p[1] and p[2] ~ p[3]]
    fmat = np.zeros((2, p))
    fmat[0, 0:2] = [1, -1]
    fmat[1, 2:4] = [1, -1]

    rslt2 = model.fit_regularized(1, 3 * fmat)

    pa0 = np.zeros(p)
    pa0[0:4] = [1, 1, -1, -1]
    pa1 = rslt.params[:, 0]
    pa2 = rslt2.params[:, 0:2]

    # Compare two 1d subspaces
    def sim(x, y):
        x = x / np.sqrt(np.sum(x * x))
        y = y / np.sqrt(np.sum(y * y))
        return 1 - np.abs(np.dot(x, y))

    # Regularized SIRshould be closer to the truth than traditional SIR
    assert_equal(sim(pa0, pa1) > sim(pa0, pa2), True)

    # Regularized SIR should be close to the truth
    assert_equal(sim(pa0, pa2) < 1e-3, True)

    # Regularized SIR should have a smaller penalty value than traditional SIR
    assert_equal(np.sum(np.dot(fmat, pa1) ** 2) > np.sum(np.dot(fmat, pa2) ** 2), True)


# Written by results/generate_results_dimred.R: R package dr, and the formulas
# of Li and Zhu (2007) for SAVE
DIMRED_R = pd.read_csv(
    Path(__file__).parent / "results" / "dimred_r.csv", index_col="method"
)


def _star98_shares():
    data = load_star98().data
    x = data[["LOWINC", "PERASIAN", "PERBLACK", "PERHISP"]].to_numpy()
    y = (data["NABOVE"] / (data["NABOVE"] + data["NBELOW"])).to_numpy()
    # The slices are not defined with ties, keep the first of tied values
    keep = np.sort(np.unique(y, return_index=True)[1])
    return y[keep], x[keep]


def _unit_columns(params):
    # The length and the sign of a direction are not identified
    params = params / np.linalg.norm(params, axis=0)
    largest = np.abs(params).argmax(0)
    return params * np.sign(params[largest, np.arange(params.shape[1])])


@pytest.mark.parametrize(
    "method, model, fit_kwds",
    [
        ("sir", SlicedInverseReg, {"slice_n": 45}),
        ("save", SAVE, {"slice_n": 45}),
        ("csave", SAVE, {"slice_n": 50}),
        ("phdy", PHD, {"resid": False}),
        ("phdres", PHD, {"resid": True}),
    ],
)
def test_dimred_matches_r(method, model, fit_kwds):
    y, x = _star98_shares()
    init_kwds = {}
    if method == "csave":
        # 5 slices of 50, the formulas of the paper have slices of equal size
        keep = np.sort(np.argsort(y)[:250])
        y, x = y[keep], x[keep]
        init_kwds["bc"] = True
    res = model(y, x, **init_kwds).fit(**fit_kwds)
    expected = DIMRED_R.loc[method].to_numpy()
    assert_allclose(_unit_columns(res.params), expected[:, 1:].T, atol=1e-9)
    if method == "save":
        # The eigenvalues of fit are not divided by nobs, and not compared
        return
    eigs = res.eigs
    if model is PHD:
        # dr uses the divisor n for the covariance of exog, PHD uses n - 1
        eigs = eigs * len(y) / (len(y) - 1)
    assert_allclose(eigs, expected[:, 0], rtol=1e-9)


@pytest.mark.parametrize("penalty", [0, 1])
def test_sir_regularized_matches_r_optim(penalty):
    # Global minimum over unit vectors found by optim in R
    y, x = _star98_shares()
    x = (x - x.mean(0)) / x.std(0, ddof=1)
    pen_mat = penalty * 0.5 * np.array([[1, -2, 1, 0], [0, 1, -2, 1]])
    mod = SlicedInverseReg(y, x)
    # The objective has a local minimum near the default start with penalty=1
    start = np.array([[0.0], [0], [0], [1]])
    res = mod.fit_regularized(
        1, pen_mat, slice_n=45, maxiter=2000, gtol=1e-7, start_params=start
    )
    expected = DIMRED_R.loc[f"sir_penalty{penalty}"].to_numpy()
    # The objective is flat at the minimum, optim limits the precision
    assert_allclose(_unit_columns(res.params)[:, 0], expected[1:], atol=1e-6)
    assert_allclose(
        mod._regularized_objective(res.params.ravel()), expected[0], rtol=1e-10
    )


@pytest.mark.parametrize("model", ["SIR", "SAVE"])
def test_integer_exog(model):
    # exog was centered in place, which raised UFuncTypeError for integers
    rng = np.random.default_rng(20261129)
    xmat = rng.integers(-5, 6, size=(300, 4))
    y = xmat[:, 0] + 0.1 * xmat[:, 1] ** 2 + rng.standard_normal(300)
    cls = {"SIR": SlicedInverseReg, "SAVE": SAVE}[model]
    res = cls(y, xmat).fit()
    expected = cls(y, xmat.astype(float)).fit()
    assert_allclose(res.params, expected.params, rtol=1e-10)
    assert_allclose(res.eigs, expected.eigs, rtol=1e-10)
    # The leading direction is the first covariate
    lead = np.asarray(res.params)[:, 0]
    assert np.abs(lead[0]) / np.linalg.norm(lead) > 0.95
    # fit leaves the model's exog unchanged
    assert_equal(cls(y, xmat).exog, xmat)


def test_sir_regularized_integer_exog_and_list_pen_mat():
    # Integer exog raised UFuncTypeError, a pen_mat list AttributeError
    rng = np.random.default_rng(20261129)
    p = 5
    xmat = rng.integers(-5, 6, size=(300, p))
    y = xmat[:, :2].sum(1) + rng.standard_normal(300)
    fmat = np.zeros((1, p))
    fmat[0, :2] = [10, -10]
    expected = SlicedInverseReg(y, xmat.astype(float)).fit_regularized(1, fmat)
    res = SlicedInverseReg(y, xmat).fit_regularized(1, fmat.tolist())
    assert_allclose(res.params, expected.params, rtol=1e-10)
    # The penalty makes the first two coefficients equal, the true direction
    lead = np.asarray(res.params)[:, 0]
    assert_allclose(lead[0], lead[1], rtol=1e-2)
    assert np.linalg.norm(lead[:2]) / np.linalg.norm(lead) > 0.95


def test_sir_regularized_2d():
    # Compare regularized SIR to traditional SIR when there is no penalty.
    # The two procedures should agree exactly.

    rs = np.random.RandomState(93482)

    n = 1000
    p = 10
    xmat = rs.normal(size=(n, p))
    y1 = np.dot(xmat[:, 0:4], np.r_[1, 1, -1, -1])
    y2 = np.dot(xmat[:, 4:8], np.r_[1, 1, -1, -1])
    y = y1 + np.arctan(y2) + rs.normal(size=n)
    model = SlicedInverseReg(y, xmat)
    rslt1 = model.fit()

    fmat = np.zeros((1, p))

    for d in 1, 2, 3, 4:
        if d > 2:
            # from the coordinate axes, it does not converge in 100 iterations
            with pytest.warns(UserWarning, match="SIR.fit_regularized did"):
                model.fit_regularized(d, fmat, start_params=np.eye(p, d))
        rslt2 = model.fit_regularized(d, fmat)
        pa1 = rslt1.params[:, 0:d]
        pa1, _, _ = np.linalg.svd(pa1, 0)
        pa2 = rslt2.params
        _, s, _ = np.linalg.svd(np.dot(pa1.T, pa2))
        assert_allclose(np.sum(s), d, atol=1e-1, rtol=1e-1)


def _sir_star98(penalty):
    data = load_star98().data
    exog = data[["LOWINC", "PERASIAN", "PERBLACK", "PERHISP"]].to_numpy()
    endog = (data["NABOVE"] / (data["NABOVE"] + data["NBELOW"])).to_numpy()
    # the slices are not defined with ties, keep the first of tied values
    keep = np.sort(np.unique(endog, return_index=True)[1])
    endog, exog = endog[keep], exog[keep]
    exog = (exog - exog.mean(0)) / exog.std(0, ddof=1)
    pen_mat = penalty * 0.5 * np.array([[1, -2, 1, 0], [0, 1, -2, 1]])
    return SlicedInverseReg(endog, exog), pen_mat


@pytest.mark.parametrize(
    "penalty, value, projection",
    [
        (
            0.3,
            0.071001426774505,
            [
                [0.99104842271, -0.08992439692, 0.02799806154, 0.00107607559],
                [-0.08992439692, 0.02756823438, 0.05497747589, 0.12529687471],
                [0.02799806154, 0.05497747589, 0.17124521049, 0.37163675016],
                [0.00107607559, 0.12529687471, 0.37163675016, 0.81013813242],
            ],
        ),
    ],
)
@pytest.mark.parametrize("scale", [1.0, 3.0])
def test_sir_regularized_2d_orthonormal(penalty, value, projection, scale):
    # R optim over orthonormal matrices, 20 starts, of the objective function
    model, pen_mat = _sir_star98(penalty)
    # the start is replaced by an orthonormal basis, its length does not matter
    start = scale * np.eye(4)[:, :2]
    res = model.fit_regularized(
        2, pen_mat, slice_n=45, maxiter=5000, gtol=1e-6, start_params=start
    )
    params = np.asarray(res.params)
    assert_allclose(params.T @ params, np.eye(2), atol=1e-10)
    assert_allclose(model._regularized_objective(params.ravel()), value, rtol=1e-9)
    # atol: the gradient at convergence is up to 1e-6
    assert_allclose(params @ params.T, projection, atol=1e-4)


@pytest.mark.parametrize(
    "ndim, value, projection",
    [
        (
            1,
            0.1633862222199,
            [
                [0.01412924631, 0.00991419120, -0.03800966819, -0.11129503425],
                [0.00991419120, 0.00695657680, -0.02667057460, -0.07809335504],
                [-0.03800966819, -0.02667057460, 0.10225137591, 0.29939936140],
                [-0.11129503425, -0.07809335504, 0.29939936140, 0.87666280098],
            ],
        ),
        (
            2,
            0.150863881129,
            [
                [0.61523147214, 0.43717664790, 0.19938999938, -0.07643241791],
                [0.43717664790, 0.31065503409, 0.14115341828, -0.05568460220],
                [0.19938999938, 0.14115341828, 0.19475760988, 0.31168321086],
                [-0.07643241791, -0.05568460220, 0.31168321086, 0.87935588389],
            ],
        ),
    ],
)
def test_sir_regularized_two_minima(ndim, value, projection):
    # R optim over orthonormal matrices, 40 starts, of the objective function.
    # It has a second minimum, where the start from the coordinate axes ends.
    model, pen_mat = _sir_star98(1.0)
    kwds = {"slice_n": 45, "maxiter": 5000, "gtol": 1e-6}
    params = np.asarray(model.fit_regularized(ndim, pen_mat, **kwds).params)
    assert_allclose(model._regularized_objective(params.ravel()), value, rtol=1e-9)
    # atol: the gradient at convergence is up to 1e-6
    assert_allclose(params @ params.T, projection, atol=1e-4)

    axes = np.eye(4, ndim)
    res = model.fit_regularized(ndim, pen_mat, start_params=axes, **kwds)
    params = np.asarray(res.params)
    assert model._regularized_objective(params.ravel()) > 1.3 * value


def test_sir_regularized_same_minimum():
    # Both starts lead to the same minimum, and the result from the axes is kept
    model, pen_mat = _sir_star98(0.3)
    kwds = {"slice_n": 45, "maxiter": 5000, "gtol": 1e-6}
    res = model.fit_regularized(2, pen_mat, **kwds)
    expected = model.fit_regularized(2, pen_mat, start_params=np.eye(4, 2), **kwds)
    assert_allclose(res.params, expected.params, rtol=1e-12)


@pytest.mark.parametrize("bc", [True, np.True_, 1, False, np.False_, 0])
def test_save_bc_bool_like(bc):
    # Only bc=True selected the bias-corrected method; np.True_ and 1 were
    # silently treated as False
    rng = np.random.default_rng(20261129)
    xmat = rng.standard_normal((400, 4))
    y = xmat[:, 0] + 0.5 * xmat[:, 1] ** 2 + 0.3 * rng.standard_normal(400)
    corrected = SAVE(y, xmat, bc=True).fit(slice_n=50)
    cook = SAVE(y, xmat).fit(slice_n=50)
    # The two methods differ on these data
    assert not np.allclose(corrected.eigs, cook.eigs, rtol=1e-2)
    model = SAVE(y, xmat, bc=bc)
    assert model.bc is bool(bc)
    assert model._get_init_kwds()["bc"] is bool(bc)
    expected = corrected if bc else cook
    res = model.fit(slice_n=50)
    assert_allclose(res.eigs, expected.eigs, rtol=1e-12)
    assert_allclose(res.params, expected.params, rtol=1e-12)


def test_save_eigs_scale():
    # R: eigenvalues of sum_h n_h / n (I - V_h)^2, V_h the covariance, with
    # the divisor n_h - 1, of the whitened exog in slice h
    data = load_star98().data
    exog = data[["LOWINC", "PERASIAN", "PERBLACK", "PERHISP"]].to_numpy()
    endog = (data["NABOVE"] / (data["NABOVE"] + data["NBELOW"])).to_numpy()
    # the slices are not defined with ties, keep the first of tied values
    keep = np.sort(np.unique(endog, return_index=True)[1])
    res = SAVE(endog[keep], exog[keep]).fit(slice_n=45)
    expected = [
        0.952334408787999,
        0.741237524556421,
        0.512811410333991,
        0.215620764568163,
    ]
    assert_allclose(res.eigs, expected, rtol=1e-9)


def test_covreduce():

    rs = np.random.RandomState(34324)

    p = 4
    endog = []
    exog = []
    for k in range(3):
        c = np.eye(p)
        x = rs.normal(size=(2, 2))
        # The differences between the covariance matrices
        # are all in the first 2 rows/columns.
        c[0:2, 0:2] = np.dot(x.T, x)

        cr = np.linalg.cholesky(c)
        m = 1000 * k + 50 * k
        x = rs.normal(size=(m, p))
        x = np.dot(x, cr.T)
        exog.append(x)
        endog.append(k * np.ones(m))

    endog = np.concatenate(endog)
    exog = np.concatenate(exog, axis=0)

    for dim in 1, 2, 3:

        cr = CORE(endog, exog, dim)

        pt = rs.normal(size=(p, dim))
        pt, _, _ = np.linalg.svd(pt, 0)
        gn = approx_fprime(pt.ravel(), cr.loglike, 1e-7)
        g = cr.score(pt.ravel())

        assert_allclose(g, gn, 1e-5, 1e-5)

        if dim < 3:
            rslt = cr.fit()
        else:
            # dim 3 is larger than the 2 dimensional truth, no convergence
            with pytest.warns(ConvergenceWarning, match="CovReduce optimization did"):
                rslt = cr.fit()
        proj = rslt.params
        assert_equal(proj.shape[0], p)
        assert_equal(proj.shape[1], dim)
        assert_allclose(np.dot(proj.T, proj), np.eye(dim), 1e-8, 1e-8)

        if dim == 2:
            # Here we know the approximate truth
            projt = np.zeros((p, 2))
            projt[0:2, 0:2] = np.eye(2)
            assert_allclose(np.trace(np.dot(proj.T, projt)), 2, rtol=1e-3, atol=1e-3)


def _core_data():
    rng = np.random.default_rng(20261129)
    p = 4
    endog, exog = [], []
    for k in range(3):
        c = np.eye(p)
        x = rng.normal(size=(2, 2))
        c[0:2, 0:2] = np.dot(x.T, x)
        m = 200 + 100 * k
        exog.append(rng.normal(size=(m, p)) @ np.linalg.cholesky(c).T)
        endog.append(np.full(m, k))
    return np.concatenate(endog), np.concatenate(exog, axis=0)


def test_covreduce_no_convergence():
    # With gtol=0 the optimizer cannot meet the convergence criterion and
    # stops when no downhill step along the geodesic is found any more
    endog, exog = _core_data()
    model = CORE(endog, exog, 2)
    default = model.fit()
    with pytest.warns(ConvergenceWarning, match="CovReduce optimization did not"):
        res = model.fit(maxiter=100, gtol=0)
    proj = np.asarray(res.params)
    assert_allclose(proj.T @ proj, np.eye(2), rtol=1e-8, atol=1e-8)
    assert_allclose(res.llf, model.loglike(proj.ravel()), rtol=1e-12)
    # Starts from the same point and takes more downhill steps
    assert res.llf >= default.llf
    assert_allclose(res.llf, default.llf, rtol=1e-6)


def test_sir_regularized_slice_n():
    # GH: fit_regularized re-read slice_n from kwargs.get("slice_n", 20),
    # but slice_n is a named parameter so it never ends up in kwargs -- an
    # explicitly passed slice_n was silently discarded and 20 always used.
    rs = np.random.RandomState(93482)
    n = 300
    p = 5
    xmat = rs.normal(size=(n, p))
    y = xmat.sum(1) + rs.normal(size=n)
    model = SlicedInverseReg(y, xmat)
    fmat = np.eye(p)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_regularized(1, fmat, slice_n=30, maxiter=1)

    # n_slice is the *count* of slices, i.e., nobs // slice_n
    assert model.n_slice == n // 30
    assert len(model._slice_props) == n // 30


@pytest.mark.parametrize("int_type", [np.int8, np.uint8, np.int64])
@pytest.mark.parametrize(
    "model_class, method, kwargs",
    [
        (SlicedInverseReg, "fit", {}),
        (
            SlicedInverseReg,
            "fit_regularized",
            {"ndim": 1, "pen_mat": np.eye(3), "maxiter": 20},
        ),
        (SAVE, "fit", {}),
    ],
    ids=["sir", "sir_regularized", "save"],
)
def test_slice_n_numpy_int_scalar(model_class, method, kwargs, int_type):
    # A NumPy integer slice_n kept its dtype when the number of observations
    # was divided by it. With 300 observations int8 and uint8 overflowed
    rng = np.random.default_rng(5)
    exog = rng.standard_normal((300, 3))
    endog = exog[:, 0] + 0.5 * exog[:, 1] ** 2 + 0.1 * rng.standard_normal(300)
    expected = getattr(model_class(endog, exog), method)(slice_n=20, **kwargs)
    res = getattr(model_class(endog, exog), method)(slice_n=int_type(20), **kwargs)
    assert_allclose(res.params, expected.params, rtol=1e-12)
    if method == "fit":
        assert_allclose(res.eigs, expected.eigs, rtol=1e-12)
