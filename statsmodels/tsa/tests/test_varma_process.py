"""
Tests for statsmodels.tsa.varma_process.VarmaPoly and _Var

VarmaPoly is documented in tsa.rst but had no test coverage at all and no
references anywhere else in the repository. These tests independently
verify its stationarity/invertibility checks against textbook AR/MA root
conditions rather than merely asserting the methods run.

_Var is deprecated and will be removed after statsmodels 0.17. Until then
it is checked against statsmodels.tsa.api.VAR without a trend.

varfilter is checked against explicit loops over its documented formula.

varfilter, varinversefilter, vargenerate, padone, trimone, ar2full and ar2lhs
are deprecated and will be removed after statsmodels 0.18. Until then they
are checked as before, with the FutureWarning.
"""

from statsmodels.compat.python import PYTHON_IMPL_WASM

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pandas as pd
import pytest

from statsmodels.tsa.api import VAR
from statsmodels.tsa.varma_process import (
    VarmaPoly,
    _Var,
    ar2full,
    ar2lhs,
    padone,
    trimone,
    varfilter,
    vargenerate,
    varinversefilter,
)
from statsmodels.tsa.vector_ar.var_model import VARProcess

VAR_DEPRECATED = "_Var is deprecated"


def warns_deprecated(name):
    match = f"{name} in statsmodels.tsa.varma_process is not used by statsmodels"
    return pytest.warns(FutureWarning, match=match)

ar23 = np.array(
    [
        [[1.0, 0.0], [0.0, 1.0]],
        [[-0.6, 0.0], [0.2, -0.6]],
        [[-0.1, 0.0], [0.1, -0.1]],
    ]
)
ma22 = np.array([[[1.0, 0.0], [0.0, 1.0]], [[0.4, 0.0], [0.2, 0.3]]])


def test_init_defaults():
    vp = VarmaPoly(ar23, ma22)
    assert vp.nlags == 3
    assert vp.nvarall == 2
    assert vp.nvars == 2
    assert vp.hasexog is False
    assert_array_equal(vp.arm1, -ar23[1:])

    # Without an explicit ma, an identity is substituted and marked
    # independent.
    vp_no_ma = VarmaPoly(ar23)
    assert vp_no_ma.isindependent is True
    assert_array_equal(vp_no_ma.ma, np.eye(2)[None, ...])


def test_vstack_hstack_are_reshapes_of_the_source_array():
    vp = VarmaPoly(ar23, ma22)
    assert_array_equal(vp.vstack(), ar23.reshape(-1, 2))
    assert_array_equal(vp.hstack(name="ma"), ma22.transpose(1, 0, 2).reshape(2, -1))

    # An explicit `a` is used as-is; `name` is only consulted when `a` is
    # None, so an invalid `name` alongside an explicit `a` must not raise.
    assert_array_equal(vp.vstack(a=ma22, name="invalid"), ma22.reshape(-1, 2))


def test_vstack_hstack_stacksquare_invalid_name_raises():
    import pytest

    vp = VarmaPoly(ar23, ma22)
    with pytest.raises(ValueError, match="name"):
        vp.vstack(name="invalid")
    with pytest.raises(ValueError, match="name"):
        vp.hstack(name="invalid")
    with pytest.raises(ValueError, match="name"):
        vp.stacksquare(name="invalid")


def test_stacksquare_is_companion_form():
    # stacksquare builds a companion matrix: the first `nvars` columns hold
    # the full vertically-stacked lag polynomial, and the remaining columns
    # are an identity shifted by `nvars` (the sub-diagonal blocks that shift
    # lagged states forward by one period).
    vp = VarmaPoly(ar23, ma22)
    lenpk = ar23.shape[0] * vp.nvars
    sq = vp.stacksquare()

    assert sq.shape == (lenpk, lenpk)
    assert_array_equal(sq[:, : vp.nvars], vp.vstack())
    assert_array_equal(sq[:, vp.nvars :], np.eye(lenpk, k=vp.nvars)[:, vp.nvars :])


def test_getisstationary_matches_ar1_boundary():
    # y_t = phi * y_{t-1} + e_t is stationary iff |phi| < 1.
    for phi, expected in [(0.5, True), (0.9, True), (1.01, False), (1.5, False)]:
        ar = np.array([[[1.0]], [[-phi]]])
        vp = VarmaPoly(ar)
        assert bool(vp.getisstationary()) == expected
        assert_allclose(vp.areigenvalues, [phi])


@pytest.mark.parametrize("stationary_root", [-0.5, 0.25, 0.9])
def test_unit_root_eigenvalue_rounding(stationary_root):
    # Coefficient matrices with the eigenvalues 1 and stationary_root. The
    # computed unit eigenvalue is on either side of one
    rng = np.random.default_rng(20270102)
    eye = np.eye(2)
    for _ in range(20):
        basis = rng.uniform(-1, 1, (2, 2)) + 2 * eye
        coef = basis @ np.diag([1, stationary_root]) @ np.linalg.inv(basis)
        lags = np.array([eye, -coef])
        assert not VarmaPoly(lags).getisstationary()
        assert not VarmaPoly(eye[None], lags).getisinvertible()


def test_getisstationary_matches_independent_root_computation():
    # For a univariate AR(2), the reciprocals of the companion-matrix
    # eigenvalues used by getisstationary must equal the roots of the
    # characteristic polynomial 1 - phi_1 L - phi_2 L^2, computed via an
    # entirely independent method (numpy.roots).
    phi1, phi2 = 0.5, 0.3
    roots = np.roots([-phi2, -phi1, 1.0])
    ar = np.array([[[1.0]], [[-phi1]], [[-phi2]]])
    vp = VarmaPoly(ar)
    is_stationary = vp.getisstationary()

    assert is_stationary == bool((np.abs(roots) > 1).all())
    assert_allclose(np.sort(1 / vp.areigenvalues), np.sort(roots), rtol=1e-10)


def test_getisinvertible_matches_ma1_boundary():
    # y_t = e_t + theta * e_{t-1} is invertible iff |theta| < 1.
    for theta, expected in [(0.5, True), (0.9, True), (1.01, False), (1.5, False)]:
        ma = np.array([[[1.0]], [[theta]]])
        vp = VarmaPoly(np.array([[[1.0]]]), ma)
        assert bool(vp.getisinvertible()) == expected
        assert_allclose(vp.maeigenvalues, [-theta])


@pytest.mark.parametrize(
    "theta", [(1.5, 0.6), (0.2, -0.9), (-1.5, 0.6), (0.4, 0.3, -0.2), (0.9, 0.9, 0.9)]
)
def test_getisinvertible_matches_roots(theta):
    # The sign of the lag polynomial was wrong, which matters with 2 or more lags
    roots = np.roots(np.r_[theta[::-1], 1])
    ma = np.r_[1, theta][:, None, None]
    vp = VarmaPoly(np.array([[[1.0]]]), ma)
    assert vp.getisinvertible() == bool((np.abs(roots) > 1).all())
    assert_allclose(
        np.sort(np.abs(vp.maeigenvalues)), np.sort(1 / np.abs(roots)), rtol=1e-8
    )
    # the same lag polynomial with -ma as the AR part
    vp_ar = VarmaPoly(ma)
    assert vp_ar.getisstationary() == vp.getisinvertible()


def test_getisinvertible_structural():
    # the lag 0 matrix is not the identity, the reduced form has the lags
    # (1.5, 0.6), which are invertible, and (0.2, -0.9), which are not
    lag0 = np.array([[2.0, 0.5], [0.0, 1.0]])
    for theta2, expected in [((0.3, 0.2), True), ((0.2, -0.9), False)]:
        lags = np.array([np.diag([1.5, theta2[0]]), np.diag([0.6, theta2[1]])])
        ma = np.concatenate([lag0[None], lags @ lag0])
        vp = VarmaPoly(np.eye(2)[None], ma)
        assert vp.isindependent
        reduced = vp.reduceform(ma)
        companion = np.block([[-reduced[1], -reduced[2]], [np.eye(2), np.zeros((2, 2))]])
        assert vp.getisinvertible() == (np.abs(np.linalg.eigvals(companion)).max() < 1)
        assert vp.getisinvertible() == expected


def test_malags():
    # malags was the number of lags of ar
    ar = np.stack([np.eye(2)] * 3)
    assert VarmaPoly(ar, np.stack([np.eye(2)] * 2)).malags == 2
    assert VarmaPoly(ar).malags == 1


def test_vstackarma_minus1_and_hstackarma_minus1_reshape_lags():
    # Both methods concatenate the ar and ma blocks excluding lag 0 (shape
    # (nlags-1 + malags-1, nvarall, nvars)) and reshape it to 2d.
    # vstackarma_minus1 flattens the lag and row axes together; verify
    # against a hand-built array following that documented layout.
    vp = VarmaPoly(ar23, ma22)

    expected_v = np.array(
        [
            [-0.6, 0.0],
            [0.2, -0.6],
            [-0.1, 0.0],
            [0.1, -0.1],
            [0.4, 0.0],
            [0.2, 0.3],
        ]
    )
    assert_array_equal(vp.vstackarma_minus1(), expected_v)

    # hstackarma_minus1 additionally transposes each (nvarall, nvars) block
    # before flattening (the "Kalman filter representation").
    expected_h = np.array(
        [
            [-0.6, 0.2],
            [0.0, -0.6],
            [-0.1, 0.1],
            [0.0, -0.1],
            [0.4, 0.2],
            [0.0, 0.3],
        ]
    )
    assert_array_equal(vp.hstackarma_minus1(), expected_h)


def test_reduceform_normalizes_lag_zero_to_identity():
    # reduceform left-multiplies every lag by inv(apoly[0]); check against
    # that definition directly for a non-trivial (non-identity) lag-zero
    # block, and confirm the reduced lag-zero block becomes the identity,
    # as required for a "reduced form" representation.
    vp = VarmaPoly(ar23, ma22)
    apoly = np.array([[[2.0, 0.0], [0.0, 1.0]], [[1.0, 2.0], [3.0, 4.0]]])

    reduced = vp.reduceform(apoly)

    a0inv = np.linalg.inv(apoly[0])
    expected = np.stack([a0inv @ apoly[0], a0inv @ apoly[1]])
    assert_allclose(reduced, expected)
    assert_allclose(reduced[0], np.eye(2))


def test_reduceform_errors():
    vp = VarmaPoly(ar23, ma22)
    with pytest.raises(ValueError, match="apoly needs to be 3d"):
        vp.reduceform(np.eye(2))


@pytest.mark.skipif(PYTHON_IMPL_WASM, reason="linalg error not raised on WASM")
def test_reduceform_linalg_error():
    vp = VarmaPoly(ar23, ma22)

    singular = np.array([[[0.0, 0.0], [0.0, 0.0]], [[1.0, 2.0], [3.0, 4.0]]])
    with pytest.raises(ValueError, match="matrix not invertible"):
        vp.reduceform(singular)


def _varfilter_loop(x, a):
    # The filter documented in varfilter, y[t] = a(L) x[t] for
    # t = nlags - 1, ..., nobs - 1, by explicit loops
    x = np.asarray(x, dtype=float)
    a = np.asarray(a, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    nobs, nvars = x.shape
    nlags = a.shape[0]
    if a.ndim == 3:
        # Case 3: y[t, i] = sum_p sum_j a[p, j, i] x[t - p, j]
        out = np.zeros((nobs - nlags + 1, a.shape[2]))
        for t in range(nlags - 1, nobs):
            for i in range(a.shape[2]):
                for p in range(nlags):
                    for j in range(nvars):
                        out[t - nlags + 1, i] += a[p, j, i] * x[t - p, j]
        return out
    # Case 2: y[t, j] = sum_p a[p, j] x[t - p, j]. In case 1, a 1-d or
    # (nlags, 1) a is the same lag polynomial for every variable.
    coef = np.broadcast_to(a.reshape(nlags, -1), (nlags, nvars))
    out = np.zeros((nobs - nlags + 1, nvars))
    for t in range(nlags - 1, nobs):
        for j in range(nvars):
            for p in range(nlags):
                out[t - nlags + 1, j] += coef[p, j] * x[t - p, j]
    return out


def test_varfilter_3d_example():
    # y[t] = x[t] + 0.5 * x[t - 1, 0] e_0 for t = 1, ..., 4
    x = np.arange(10.0).reshape(5, 2)
    a = [[[1.0, 0.0], [0.0, 1.0]], [[0.5, 0.0], [0.0, 0.0]]]
    expected = x[1:] + np.c_[0.5 * x[:-1, 0], np.zeros(4)]
    with warns_deprecated("varfilter"):
        y = varfilter(x, a)
    assert_allclose(y, expected, rtol=1e-12)


@pytest.mark.parametrize("nvars", [1, 2, 3])
@pytest.mark.parametrize("nlags", [1, 2, 3])
@pytest.mark.parametrize("case", ["1d", "2d_column", "2d", "3d", "3d_npoly"])
def test_varfilter(case, nlags, nvars):
    # case "2d" with nlags == 1 and nvars > 1: a 2-d a of shape (1, nvars)
    # used to be taken as one lag polynomial (case 1) and gave one column
    rng = np.random.default_rng(20261121)
    nobs = 20
    x = rng.standard_normal((nobs, nvars))
    shape = {
        "1d": (nlags,),
        "2d_column": (nlags, 1),
        "2d": (nlags, nvars),
        "3d": (nlags, nvars, nvars),
        "3d_npoly": (nlags, nvars, nvars + 1),
    }[case]
    a = rng.standard_normal(shape)
    expected = _varfilter_loop(x, a)
    with warns_deprecated("varfilter"):
        y = varfilter(x, a)
    assert y.shape == expected.shape
    assert_allclose(y, expected, rtol=1e-10)


@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_varfilter_lists_and_1d_x(ndim):
    # x and a are array_like, and a 1-d x is a single variable
    rng = np.random.default_rng(20261122)
    x = rng.standard_normal(15)
    a = rng.standard_normal((3,) + (1,) * (ndim - 1))
    expected = _varfilter_loop(x, a)
    with warns_deprecated("varfilter"):
        y = varfilter(x.tolist(), a.tolist())
    assert y.shape == (13, 1)
    assert_allclose(y, expected, rtol=1e-10)


@pytest.mark.parametrize("convert", [pd.Series, pd.DataFrame])
def test_varfilter_pandas_x(convert):
    rng = np.random.default_rng(20261126)
    x = rng.standard_normal(15)
    a = rng.standard_normal(3)
    with warns_deprecated("varfilter"):
        y = varfilter(convert(x), a)
    assert y.shape == (13, 1)
    assert_allclose(y, _varfilter_loop(x, a), rtol=1e-10)


def test_varfilter_integer_x_converted():
    # integer x is converted to double: the first differences of t**2 are
    # 2t - 1
    with warns_deprecated("varfilter"):
        y = varfilter(np.arange(10) ** 2, np.array([1, -1]))
    assert y.dtype == np.float64
    assert_allclose(y[:, 0], 2 * np.arange(1, 10) - 1, rtol=1e-12)


@pytest.mark.parametrize("shape", [(10, 2, 1), (10, 1, 1)], ids=["3d", "3d-column"])
def test_varfilter_x_not_1d_or_2d_raises(shape):
    with (
        warns_deprecated("varfilter"),
        pytest.raises(ValueError, match="x must have ndim <= 2"),
    ):
        varfilter(np.ones(shape), np.array([1.0, -0.5]))


def test_varfilter_scalar_x_raises():
    # a scalar is not taken as a series with one observation
    with (
        warns_deprecated("varfilter"),
        pytest.raises(ValueError, match="not enough values to unpack"),
    ):
        varfilter(1.0, np.array([1.0, -0.5]))


@pytest.fixture
def var_data():
    # Stationary VAR(2): y_t = A1 y_{t-1} + A2 y_{t-2} + e_t
    rng = np.random.default_rng(20261119)
    a1 = np.array([[0.5, 0.1], [0.2, 0.4]])
    a2 = np.array([[-0.2, 0.0], [0.1, -0.1]])
    eps = rng.standard_normal((400, 2))
    y = np.zeros((400, 2))
    for t in range(2, 400):
        y[t] = a1 @ y[t - 1] + a2 @ y[t - 2] + eps[t]
    return y[100:]


def make_var(y):
    with pytest.warns(FutureWarning, match=VAR_DEPRECATED):
        return _Var(y)


@pytest.mark.parametrize("as_frame", [False, True])
@pytest.mark.parametrize("nlags", [1, 2, 3])
def test_var_fit(var_data, nlags, as_frame):
    nobs, nvars = var_data.shape
    y = var_data
    if as_frame:
        index = pd.date_range("2000-01-01", periods=nobs, freq="D")
        y = pd.DataFrame(var_data, index=index, columns=["a", "b"])
    v = make_var(y)
    assert v.fit(nlags) is None
    res = VAR(var_data).fit(nlags, trend="n")

    assert (v.nobs, v.nvars, v.nlags) == (nobs, nvars, nlags)
    # arlhs[i] is the transpose of the coefficient matrix of lag i + 1
    coefs_t = res.coefs.transpose(0, 2, 1)
    assert_allclose(v.arlhs, coefs_t, rtol=1e-10)
    assert_array_equal(v.arhat[0], np.eye(nvars))
    assert_allclose(v.arhat[1:], -coefs_t, rtol=1e-10)
    assert_allclose(v.rss, (np.asarray(res.resid) ** 2).sum(0), rtol=1e-10)
    assert v.xredrank == nlags * nvars
    # The regression of y_t on (y_{t-1}, ..., y_{t-nlags})
    assert_allclose(v.yred, var_data[nlags:], rtol=1e-12)
    lags = [var_data[nlags - i : nobs - i] for i in range(1, nlags + 1)]
    assert_allclose(v.xred, np.hstack(lags), rtol=1e-12)


@pytest.mark.parametrize("horiz", [None, 5])
@pytest.mark.parametrize("nlags", [1, 2, 3])
def test_var_forecast(var_data, nlags, horiz):
    nobs, nvars = var_data.shape
    v = make_var(var_data)
    v.fit(nlags)
    res = VAR(var_data).fit(nlags, trend="n")
    if horiz is None:
        fcast, horiz = v.forecast(), 1
    else:
        fcast = v.forecast(horiz)

    assert fcast.shape == (nobs + horiz, nvars)
    assert_allclose(fcast[:nobs], var_data, rtol=1e-12)
    expected = res.forecast(var_data[-nlags:], horiz)
    assert_allclose(fcast[nobs:], expected, rtol=1e-10)


def test_var_forecast_with_errors(var_data):
    nobs, nvars = var_data.shape
    v = make_var(var_data)
    v.fit(2)
    res = VAR(var_data).fit(2, trend="n")
    u = np.random.default_rng(20261120).standard_normal((6, nvars))
    # horiz is ignored when u is given; the horizon is len(u)
    fcast = v.forecast(horiz=1, u=u)

    assert fcast.shape == (nobs + 6, nvars)
    assert_allclose(fcast[:nobs], var_data, rtol=1e-12)
    # The errors enter through the MA representation of the VAR
    psi = res.ma_rep(5)
    shocks = [sum(psi[k] @ u[h - k] for k in range(h + 1)) for h in range(6)]
    expected = res.forecast(var_data[-2:], 6) + np.array(shocks)
    assert_allclose(fcast[nobs:], expected, rtol=1e-10)


@pytest.mark.parametrize("as_frame", [False, True])
@pytest.mark.parametrize("nlags", [1, 2, 3])
def test_var_predict(var_data, nlags, as_frame):
    nobs, nvars = var_data.shape
    y = var_data
    if as_frame:
        index = pd.date_range("2000-01-01", periods=nobs, freq="D")
        y = pd.DataFrame(var_data, index=index, columns=["a", "b"])
    v = make_var(y)
    v.fit(nlags)
    res = VAR(var_data).fit(nlags, trend="n")
    yhat = v.predict()
    assert v.predict() is yhat
    assert v.yhat is yhat
    assert isinstance(yhat, np.ndarray)
    assert yhat.shape == (nobs - nlags, nvars)
    assert_allclose(yhat, res.fittedvalues, rtol=1e-10)


def test_var_predict_after_refit(var_data):
    # predict caches its result, and a new fit must replace it
    v = make_var(var_data)
    v.fit(1)
    v.predict()
    v.fit(2)
    res = VAR(var_data).fit(2, trend="n")
    assert_allclose(v.predict(), res.fittedvalues, rtol=1e-10)


@pytest.mark.parametrize("nlags", [1, 2, 3])
def test_var_covmat(var_data, nlags):
    nvars = var_data.shape[1]
    v = make_var(var_data)
    v.fit(nlags)
    res = VAR(var_data).fit(nlags, trend="n")
    assert v.covmat() is None
    k = nlags * nvars
    assert v.paramcov.shape == (k, k, nvars)
    # VAR orders its parameters regressor by regressor, equation within
    cov = np.asarray(res.cov_params())
    for eq in range(nvars):
        assert_allclose(v.paramcov[:, :, eq], cov[eq::nvars, eq::nvars], rtol=1e-8)


@pytest.mark.parametrize("fillvalue", [0.0, np.nan])
@pytest.mark.parametrize("axis", [0, 1, -1, -2])
def test_padone_trimone_axis(axis, fillvalue):
    # Both used to raise a TypeError for every input (float slice bounds)
    x = np.arange(6.0).reshape(2, 3)
    pad_width = [(0, 0), (0, 0)]
    pad_width[axis] = (1, 3)
    expected = np.pad(x, pad_width, constant_values=fillvalue)
    with warns_deprecated("padone"):
        padded = padone(x, 1, 3, axis=axis, fillvalue=fillvalue)
    assert_array_equal(padded, expected)
    with warns_deprecated("trimone"):
        trimmed = trimone(padded, 1, 3, axis=axis)
    assert_array_equal(trimmed, x)


@pytest.mark.parametrize(
    "func, args",
    [
        (varfilter, (np.ones((5, 2)), np.array([1.0, -0.5]))),
        (varinversefilter, (ar23, 4)),
        (vargenerate, (ar23, np.ones((4, 2)))),
        (padone, (np.ones((2, 3)), 1, 1)),
        (trimone, (np.ones((4, 3)), 1, 1)),
        (ar2full, (-ar23[1:],)),
        (ar2lhs, (ar23,)),
    ],
    ids=lambda v: getattr(v, "__name__", None),
)
def test_helpers_deprecated(func, args):
    with warns_deprecated(func.__name__) as rec:
        func(*args)
    assert len(rec) == 1
    assert "removed after statsmodels 0.18 is released" in str(rec[0].message)
    # the warning points at the caller
    assert rec[0].filename == __file__


@pytest.mark.parametrize("nobs", [2, 3, 6])
def test_varinversefilter_is_ma_rep(nobs):
    # ar(L) y_t = u_t with ar[0] = I, so y_t = A_1 y_{t-1} + A_2 y_{t-2} + u_t
    # with A_p = -ar[p], and the inverse filter is the MA representation of
    # this VAR
    with warns_deprecated("varinversefilter"):
        arinv = varinversefilter(ar23, nobs)
    expected = VARProcess(-ar23[1:], None, None).ma_rep(nobs)
    assert arinv.shape == (nobs + 1, 2, 2)
    assert_allclose(arinv, expected, rtol=1e-12)


def test_varinversefilter_version_0_raises():
    # the alternative implementation is not finished
    with (
        warns_deprecated("varinversefilter"),
        pytest.raises(NotImplementedError, match="waiting for generalized"),
    ):
        varinversefilter(ar23, 6, version=0)


@pytest.mark.parametrize("ninit", [None, 1, 3])
def test_vargenerate(ninit):
    # vargenerate uses observations in rows,
    # y_t = y_{t-1} @ A_1 + y_{t-2} @ A_2 + u_t with A_p = -ar[p], and starts
    # at zeros or the initial values before the first error
    rng = np.random.default_rng(20261220)
    u = rng.standard_normal((8, 2))
    a1, a2 = -ar23[1], -ar23[2]
    if ninit is None:
        initvalues, init = None, np.zeros((2, 2))
    else:
        initvalues = rng.standard_normal((ninit, 2))
        # at least nlags - 1 = 2 rows, the first zeros
        init = np.vstack([np.zeros((max(2 - ninit, 0), 2)), initvalues])
    with warns_deprecated("vargenerate"):
        sar = vargenerate(ar23, u, initvalues=initvalues)
    start = init.shape[0]
    expected = np.vstack([init, np.zeros((8, 2))])
    for t in range(start, start + 8):
        expected[t] = u[t - start] + expected[t - 1] @ a1 + expected[t - 2] @ a2
    assert sar.shape == (start + 8, 2)
    assert_allclose(sar, expected, rtol=1e-12)
    if ninit is None:
        # From zeros, the process is the errors filtered by the MA
        # representation of the VAR with the transposed coefficients
        psi = VARProcess(np.stack([a1.T, a2.T]), None, None).ma_rep(7)
        ma = [sum(psi[k] @ u[t - k] for k in range(t + 1)) for t in range(8)]
        assert_allclose(sar[2:], np.array(ma), rtol=1e-12)


def test_vargenerate_wrong_errors_raises():
    with (
        warns_deprecated("vargenerate"),
        pytest.raises(ValueError, match="u needs to have nvars columns"),
    ):
        vargenerate(ar23, np.ones((4, 3)))


@pytest.mark.parametrize("nvarex", [2, 3])
def test_ar2full_ar2lhs(nvarex):
    # ar2full prepends the identity to minus the reduced form lags, and
    # ar2lhs is its inverse
    arlhs = np.random.default_rng(20261221).standard_normal((3, 2, nvarex))
    with warns_deprecated("ar2full"):
        full = ar2full(arlhs)
    expected = np.concatenate((np.eye(2, nvarex)[None], -arlhs))
    assert_array_equal(full, expected)
    with warns_deprecated("ar2lhs"):
        lhs = ar2lhs(full)
    assert_array_equal(lhs, arlhs)
