"""
unit test for spline and other smoother classes

Author: Luca Puggini

"""

from itertools import pairwise

import numpy as np
from numpy.testing import assert_allclose, assert_equal
import pandas as pd
import pytest
from scipy.interpolate import BSpline

from statsmodels.gam.smooth_basis import (
    BSplines,
    CubicSplines,
    PolynomialSmoother,
    UnivariateBSplines,
    UnivariateCubicCyclicSplines,
    UnivariateCubicSplines,
    UnivariatePolynomialSmoother,
    get_knots_bsplines,
)


def _bspline_der2_penalty(knots, degree):
    # Integral of the cross products of the second derivatives of all
    # B-spline basis functions, computed with scipy's BSpline and a
    # 3-point Gauss-Legendre rule on each knot interval. The products are
    # piecewise polynomials of degree 2 * (degree - 2) <= 5, so the rule is
    # exact for degree <= 4.
    n_bases = len(knots) - degree - 1
    nodes, wts = np.polynomial.legendre.leggauss(3)
    unique_knots = np.unique(knots)
    penalty = np.zeros((n_bases, n_bases))
    for low, upp in pairwise(unique_knots):
        points = (upp - low) / 2 * nodes + (low + upp) / 2
        der2 = BSpline(knots, np.eye(n_bases), degree)(points, nu=2)
        penalty += der2.T @ (der2 * ((upp - low) / 2 * wts)[:, None])
    return penalty


def _cubic_rk(x, z):
    # Reproducing kernel of the cubic spline on [0, 1], Wood (2006),
    # Generalized Additive Models, section 3.2.1
    p1 = ((z - 0.5) ** 2 - 1 / 12) * ((x - 0.5) ** 2 - 1 / 12) / 4
    d = np.abs(x - z) - 0.5
    p2 = (d**4 - d**2 / 2 + 7 / 240) / 24
    return p1 - p2


def test_get_knots_bsplines_spacing():
    rs = np.random.RandomState(0)
    x = rs.uniform(size=100)

    # df=8, degree=3 -> n_inner_knots=4
    knots_q = get_knots_bsplines(x, df=8, degree=3, spacing="quantile")
    knots_e = get_knots_bsplines(x, df=8, degree=3, spacing="equal")
    assert knots_q.ndim == 1
    assert knots_e.ndim == 1

    with pytest.raises(ValueError, match="spacing"):
        get_knots_bsplines(x, df=8, degree=3, spacing="not-a-spacing")

    # previously silent: an invalid `spacing` was never checked at all when
    # `knots` was given directly instead of `df`, so this used to succeed
    # (identically to spacing="quantile") instead of raising.
    with pytest.raises(ValueError, match="spacing"):
        get_knots_bsplines(x, knots=[0.25, 0.5, 0.75], degree=3, spacing="bogus")


@pytest.mark.parametrize(
    "df,degree,n_inner_knots",
    [
        (4, 3, 0),  # cubic spline, no inner knots at all
        (5, 3, 1),  # cubic spline, exactly one inner knot
        (3, 2, 0),  # quadratic spline, no inner knots
        (4, 2, 1),  # quadratic spline, exactly one inner knot
    ],
)
def test_get_knots_bsplines_spacing_equal_few_inner_knots(df, degree, n_inner_knots):
    # GH: spacing="equal" raised IndexError ("index 1 is out of bounds")
    # whenever n_inner_knots = df - (degree + 1) was 0 or 1, because
    # diff_knots was computed as inner_knots[1] - inner_knots[0], which
    # needs at least 2 inner knots to exist.
    rs = np.random.RandomState(0)
    x = rs.uniform(size=100)
    x_min, x_max = x.min(), x.max()
    order = degree + 1

    all_knots = get_knots_bsplines(x, df=df, degree=degree, spacing="equal")

    assert all_knots.ndim == 1
    assert len(all_knots) == n_inner_knots + 2 * order
    assert np.all(np.diff(all_knots) > 0)

    # Independent check, not just "it didn't raise": spacing="equal" means
    # every gap between consecutive knots equals the width of one of the
    # n_inner_knots + 1 equal segments spanning [x_min, x_max].
    expected_step = (x_max - x_min) / (n_inner_knots + 1)
    assert_allclose(np.diff(all_knots), expected_step)

    expected_inner = x_min + expected_step * np.arange(1, n_inner_knots + 1)
    assert_allclose(all_knots[order:order + n_inner_knots], expected_inner)


def test_get_knots_bsplines_spacing_equal_unchanged_for_multiple_inner_knots():
    # regression check for the fix above: n_inner_knots >= 2 must still
    # match the pre-fix inner_knots[1] - inner_knots[0] formula, since that
    # difference is well-defined there and was never broken.
    rs = np.random.RandomState(0)
    x = rs.uniform(size=100)
    x_min, x_max = x.min(), x.max()

    for df, degree in [(6, 3), (12, 3), (9, 2)]:
        order = degree + 1
        n_inner_knots = df - order
        grid = np.linspace(0, 1, n_inner_knots + 2)[1:-1]
        inner_knots = x_min + grid * (x_max - x_min)
        diff_knots = inner_knots[1] - inner_knots[0]
        diffs = np.arange(1, order + 1) * diff_knots
        expected = np.sort(np.concatenate((
            inner_knots[0] - diffs[::-1], inner_knots, inner_knots[-1] + diffs,
        )))

        actual = get_knots_bsplines(x, df=df, degree=degree, spacing="equal")
        assert_allclose(actual, expected)


@pytest.mark.parametrize("df", [None, 7])
@pytest.mark.parametrize("bounds", [None, (-0.5, 1.5)])
def test_get_knots_bsplines_given_knots(df, bounds):
    # Given interior knots are used as they are, with the boundary knots
    # repeated degree + 1 times at the bounds (the range of x by default)
    rng = np.random.default_rng(20261214)
    x = rng.uniform(size=50)
    knots = np.array([0.6, 0.2, 0.4])
    kwds = {}
    if bounds is None:
        lower, upper = x.min(), x.max()
    else:
        lower, upper = bounds
        kwds = {"lower_bound": lower, "upper_bound": upper}
    all_knots = get_knots_bsplines(x, df=df, knots=knots, degree=3, **kwds)
    expected = np.r_[[lower] * 4, 0.2, 0.4, 0.6, [upper] * 4]
    assert_allclose(all_knots, expected, rtol=1e-15)


@pytest.mark.parametrize("degree, df", [(3, 8), (2, 4), (3, 4)])
@pytest.mark.parametrize("bounds", [(None, None), (-5, 15), (-5, None), (None, 15)])
def test_get_knots_bsplines_spacing_equal_bounds(bounds, degree, df):
    # With spacing="equal", the interior knots split [lower_bound,
    # upper_bound] into n_inner + 1 equal parts, and degree more knots with
    # the same spacing follow beyond each bound. The bounds were ignored
    # before. Without bounds, they are the range of x as before.
    rng = np.random.default_rng(20261219)
    x = rng.uniform(0.5, 9.5, size=80)
    lower = x.min() if bounds[0] is None else bounds[0]
    upper = x.max() if bounds[1] is None else bounds[1]
    kwds = {"lower_bound": bounds[0], "upper_bound": bounds[1]}
    n_inner = df - degree - 1
    grid = np.linspace(lower, upper, n_inner + 2)
    step = (upper - lower) / (n_inner + 1)
    extend = step * np.arange(1, degree + 1)
    expected = np.r_[lower - extend[::-1], grid, upper + extend]
    all_knots = get_knots_bsplines(x, df=df, degree=degree, spacing="equal", **kwds)
    # atol: a knot near zero is a difference of numbers of the size of the
    # bounds
    assert_allclose(all_knots, expected, rtol=1e-13, atol=1e-13 * (upper - lower))


def test_get_knots_bsplines_all_knots():
    # all_knots are returned as given, all other options are ignored
    all_knots = np.array([0.0, 0.0, 0.0, 0.3, 1.0, 1.0, 1.0])
    res = get_knots_bsplines(np.linspace(0, 1, 20), df=3, all_knots=all_knots)
    assert res is all_knots


# 20 values with two missing, and the knots of splines::bs(x, df = 6,
# intercept = TRUE) of R 4.6.2, which leaves out the missing values: the
# boundary knots are the range of the 18 valid values, and the interior knots
# their quantiles 1/3 and 2/3
X_MISSING = [6.05, 5.56, 9.23, np.nan, 4.75, 7.07, 6.89, 4.55, 8.78, 6.05]
X_MISSING += [5.22, np.nan, 0.08, 5.91, 0.87, 6.07, 1.44, 8.51, 0.75, 8.41]
R_BS_KNOTS = [0.08] * 4 + [5.0633333333333326, 6.3433333333333319] + [9.23] * 4


@pytest.mark.parametrize("spacing", ["quantile", "equal"])
def test_get_knots_bsplines_missing(spacing):
    # missing values are left out. The bounds and the knots were NaN.
    x = np.array(X_MISSING)
    knots = get_knots_bsplines(x, df=6, degree=3, spacing=spacing)
    expected = get_knots_bsplines(x[~np.isnan(x)], df=6, degree=3, spacing=spacing)
    assert_allclose(knots, expected, rtol=1e-15)
    if spacing == "quantile":
        assert_allclose(knots, R_BS_KNOTS, rtol=1e-14)


@pytest.mark.parametrize(
    "kwds, match",
    [
        ({"df": 7, "degree": -1}, "degree must be an integer"),
        ({"df": 7, "degree": 2.5}, "degree must be an integer"),
        ({"degree": 3}, "must specify either df or knots"),
        ({"df": 3, "degree": 3}, "df=3 is too small for degree=3; must be >= 4"),
        ({"df": 7, "degree": 3, "knots": [0.3, 0.5]}, "implies 3 knots"),
        (
            {"knots": [0.4], "lower_bound": 0.8, "upper_bound": 0.2},
            "lower_bound > upper_bound",
        ),
        ({"knots": [[0.3, 0.5]]}, "knots must be 1 dimensional"),
        ({"knots": [-0.5, 0.5]}, "fall below lower bound"),
        ({"knots": [0.5, 1.5]}, "fall above upper bound"),
        # knots with spacing="equal" never worked (UnboundLocalError)
        ({"knots": [0.3, 0.5], "spacing": "equal"}, "Use all_knots to give all"),
        (
            {"df": 6, "degree": 3, "knots": [0.3, 0.5], "spacing": "equal"},
            'knots cannot be used with spacing="equal"',
        ),
    ],
)
def test_get_knots_bsplines_invalid(kwds, match):
    x = np.linspace(0, 1, 20)
    with pytest.raises(ValueError, match=match):
        get_knots_bsplines(x, **kwds)


@pytest.mark.parametrize("name", ["lower_bound", "upper_bound"])
@pytest.mark.parametrize("value", ["0.5", [0.0, 1.0]])
def test_get_knots_bsplines_bound_type(name, value):
    x = np.linspace(0, 1, 20)
    with pytest.raises(TypeError, match=f"{name} must be float_like"):
        get_knots_bsplines(x, df=6, spacing="equal", **{name: value})


def test_univariate_polynomial_smoother():
    x = np.linspace(0, 1, 5)
    pol = UnivariatePolynomialSmoother(x, degree=3)
    assert_equal(pol.basis.shape, (5, 3))
    assert_allclose(pol.basis[:, 2], x.ravel() ** 3)


@pytest.mark.parametrize("intercept", [True, False])
def test_make_poly_basis_deprecated(intercept):
    from statsmodels.gam.smooth_basis import make_poly_basis

    x = np.linspace(0.5, 2, 7)
    with pytest.warns(FutureWarning, match="make_poly_basis is not used"):
        basis, der_basis, der2_basis = make_poly_basis(x, 3, intercept=intercept)
    powers = np.arange(0 if intercept else 1, 4)
    assert_allclose(basis, x[:, None] ** powers, rtol=1e-14)
    assert_allclose(der_basis, powers * x[:, None] ** (powers - 1.0), rtol=1e-14)
    expected = powers * (powers - 1) * x[:, None] ** (powers - 2.0)
    assert_allclose(der2_basis, expected, rtol=1e-14)


def test_multivariate_polynomial_basis():
    rs = np.random.RandomState(1)
    x = rs.normal(0, 1, (10, 2))
    degrees = [3, 4]
    mps = PolynomialSmoother(x, degrees)
    for i, deg in enumerate(degrees):
        uv_basis = UnivariatePolynomialSmoother(x[:, i], degree=deg).basis
        assert_allclose(mps.smoothers[i].basis, uv_basis)


@pytest.mark.parametrize(
    "x, df, degree",
    [
        (np.c_[np.linspace(0, 1, 100), np.linspace(0, 10, 100)], [5, 6], [3, 5]),
        (np.linspace(0, 1, 100), 6, 3),
    ],
)
def test_bsplines(x, df, degree):
    bspline = BSplines(x, df, degree)
    bspline.transform(x)


@pytest.mark.parametrize("include_intercept", [True, False])
@pytest.mark.parametrize("spacing", ["quantile", "equal"])
def test_univariate_bsplines_basis_penalty(include_intercept, spacing):
    # The basis is the B-spline design matrix of scipy, without its first
    # column if include_intercept is False. The penalty is the integral of
    # the cross products of the second derivatives of the basis functions.
    # For cubic splines these products are quadratic between knots, so the
    # Simpson rule on points that include the knots is exact.
    degree = 3
    rng = np.random.default_rng(20261214)
    x = rng.uniform(1, 3, size=60)
    ub = UnivariateBSplines(
        x, df=8, degree=degree, include_intercept=include_intercept, spacing=spacing
    )
    knots = get_knots_bsplines(x, df=8, degree=degree, spacing=spacing)
    assert_allclose(ub.knots, knots, rtol=1e-15)
    k_const = 0 if include_intercept else 1
    design = BSpline.design_matrix(x, knots, degree).toarray()
    assert_allclose(ub.basis, design[:, k_const:], rtol=1e-12, atol=1e-15)
    penalty = _bspline_der2_penalty(knots, degree)[k_const:, k_const:]
    assert_allclose(ub.cov_der2, penalty, rtol=1e-10, atol=1e-10 * penalty.max())

    # Integration points that include the knots and are equally spaced within
    # each knot interval give the same penalty
    unique_knots = np.unique(knots)
    points = np.unique(
        np.concatenate(
            [np.linspace(lo, up, 7) for lo, up in pairwise(unique_knots)]
        )
    )
    ub2 = UnivariateBSplines(
        x,
        df=8,
        degree=degree,
        include_intercept=include_intercept,
        spacing=spacing,
        covder2_kwds={"integration_points": points},
    )
    assert_allclose(ub2.cov_der2, penalty, rtol=1e-10, atol=1e-10 * penalty.max())


def test_univariate_bsplines_column_input():
    # A single column, shape (nobs, 1), gives the same basis as a 1-D x, and
    # transform without new data returns the basis at x
    rng = np.random.default_rng(20261214)
    x = rng.uniform(size=40)
    ub = UnivariateBSplines(x, df=6)
    ub_col = UnivariateBSplines(x[:, None], df=6)
    design = BSpline.design_matrix(x, ub.knots, 3).toarray()[:, 1:]
    assert_allclose(ub_col.basis, design, rtol=1e-12, atol=1e-15)
    assert_allclose(ub_col.cov_der2, ub.cov_der2, rtol=1e-12)
    assert_allclose(ub.transform(None), design, rtol=1e-12, atol=1e-15)
    assert_allclose(ub.transform(x[:5, None]), design[:5], rtol=1e-12, atol=1e-15)


def test_bsplines_bounds_per_variable():
    # GH-7484, GH-7808: widen the first range and keep the second unchanged.
    x = np.column_stack((np.linspace(1, 3, 40), np.linspace(10, 20, 40)))
    bounds = [{"lower_bound": -1, "upper_bound": 4}, {}]
    bs = BSplines(x, df=[5, 4], degree=[3, 3], knot_kwds=bounds)
    new = np.array([[-1, 10], [0.5, 12], [3.5, 18], [4, 20]])

    # The interior knot is the sample median, not the midpoint of the bounds.
    knots1 = [-1] * 4 + [2] + [4] * 4
    knots2 = [10] * 4 + [20] * 4
    first = BSpline.design_matrix(new[:, 0], knots1, 3).toarray()[:, 1:]
    second = BSpline.design_matrix(new[:, 1], knots2, 3).toarray()[:, 1:]
    assert_allclose(bs.transform(new), np.column_stack((first, second)), rtol=1e-12)

    for point in ([-1.5, 15], [4.5, 15], [2, 21]):
        with pytest.raises(NotImplementedError, match="outermost knots"):
            bs.transform(np.array([point]))


def test_bsplines_bounds_equal_spacing():
    # With spacing="equal" the knots are equally spaced over the bounds, here
    # 2 interior knots in [-1, 4] (spacing 5 / 3) and 1 interior knot in the
    # range [10, 20] of the second column (spacing 5), with 3 more knots
    # beyond each bound
    x = np.column_stack((np.linspace(1, 3, 40), np.linspace(10, 20, 40)))
    knot_kwds = [
        {"spacing": "equal", "lower_bound": -1, "upper_bound": 4},
        {"spacing": "equal"},
    ]
    bs = BSplines(x, df=[6, 5], degree=[3, 3], knot_kwds=knot_kwds)
    knots1 = np.linspace(-6, 9, 10)
    knots2 = np.linspace(-5, 35, 9)
    assert_allclose(bs.smoothers[0].knots, knots1, rtol=1e-14)
    assert_allclose(bs.smoothers[1].knots, knots2, rtol=1e-14)

    # predictions inside the bounds use the B-splines on these knots
    new = np.array([[-1, 10], [0.5, 12], [3.5, 18], [4, 20]])
    first = BSpline.design_matrix(new[:, 0], knots1, 3).toarray()[:, 1:]
    second = BSpline.design_matrix(new[:, 1], knots2, 3).toarray()[:, 1:]
    assert_allclose(bs.transform(new), np.column_stack((first, second)), rtol=1e-12)

    # interior knots and spacing="equal" never worked
    knot_kwds[0] = {"spacing": "equal", "knots": [2.0]}
    with pytest.raises(ValueError, match='knots cannot be used with spacing="equal"'):
        BSplines(x, df=[5, 5], degree=[3, 3], knot_kwds=knot_kwds)


def test_bsplines_all_knots():
    x = np.linspace(1, 3, 40)
    all_knots = np.r_[[1.0] * 4, 1.5, 2.0, 2.5, [3.0] * 4]
    bs = BSplines(x, df=7, degree=3, knot_kwds=[{"all_knots": all_knots}])
    design = BSpline.design_matrix(x, all_knots, 3).toarray()
    assert_allclose(bs.basis, design[:, 1:], rtol=1e-12, atol=1e-15)


def test_bsplines_missing():
    # NaN is a missing value, as in R's splines::bs. The knots of a variable
    # are those of its valid values, and its basis is NaN only in the rows
    # where it is NaN. The knots were NaN, and with them the whole basis.
    rng = np.random.default_rng(12267)
    x = rng.uniform(0, 10, size=(60, 2))
    x[[4, 9], 0] = np.nan
    x[17, 1] = np.nan
    bs = BSplines(x, df=[6, 5], degree=[3, 2])
    for j, (df, degree) in enumerate([(6, 3), (5, 2)]):
        valid = ~np.isnan(x[:, j])
        expected = BSplines(x[valid, j], df=df, degree=degree)
        basis = bs.basis[:, bs.mask[j]]
        assert_equal(np.isnan(basis).any(axis=1), ~valid)
        assert np.isnan(basis[~valid]).all()
        assert_allclose(basis[valid], expected.basis, rtol=1e-13)
        assert_allclose(bs.smoothers[j].knots, expected.smoothers[0].knots, rtol=1e-15)
        assert_allclose(
            bs.penalty_matrices[j], expected.penalty_matrices[0], rtol=1e-13
        )
    # the first row of splines::bs(x, df = 6, intercept = TRUE) of R 4.6.2,
    # and its NaN rows; atol for the basis functions that are 0 at x[0]
    bs = BSplines(np.array(X_MISSING), df=6, degree=3, include_intercept=True)
    row = [0, 0.00050264715859433065, 0.29060314251560154, 0.66567031699247081]
    row += [0.043223893333333416, 0]
    assert_allclose(bs.basis[0], row, rtol=1e-12, atol=1e-15)
    assert_equal(np.isnan(bs.basis).all(axis=1), np.isnan(X_MISSING))


@pytest.mark.parametrize("kind", ["frame", "series", "array"])
def test_bsplines_variable_names_from_pandas(kind):
    rng = np.random.default_rng(20261214)
    data = pd.DataFrame(rng.uniform(size=(40, 2)), columns=["weight", "hp"])
    if kind == "frame":
        x, df, degree, names = data, [5, 6], [3, 3], ["weight", "hp"]
    elif kind == "series":
        x, df, degree, names = data["hp"], 6, 3, ["hp"]
    else:
        x, df, degree, names = data.to_numpy(), [5, 6], [3, 3], ["x0", "x1"]
    bs = BSplines(x, df=df, degree=degree)
    assert bs.variable_names == names
    # without the intercept, a smooth term has df - 1 basis columns
    dims = np.atleast_1d(df) - 1
    col_names = [
        f"{name}_s{i}" for name, k in zip(names, dims, strict=True) for i in range(k)
    ]
    assert bs.col_names == col_names
    expected = BSplines(np.asarray(x), df=df, degree=degree)
    assert_allclose(bs.basis, expected.basis, rtol=1e-15)


@pytest.mark.parametrize("kind", ["unnamed_series", "int_name_series", "int_frame"])
def test_bsplines_variable_names_unnamed_and_int_labels(kind):
    # an unnamed Series gets the name of an ndarray, x0, and integer labels
    # are used as str, as the same labels given as str. Both raised a
    # TypeError when the names of the basis columns were created.
    rng = np.random.default_rng(12267)
    arr = rng.uniform(size=(40, 2))
    if kind == "unnamed_series":
        x, x_expected, names = pd.Series(arr[:, 0]), arr[:, 0], ["x0"]
    elif kind == "int_name_series":
        # a column of a DataFrame with integer labels
        x, x_expected = pd.DataFrame(arr)[1], pd.Series(arr[:, 1], name="1")
        names = ["1"]
    else:
        x, x_expected = pd.DataFrame(arr), pd.DataFrame(arr, columns=["0", "1"])
        names = ["0", "1"]
    df = [5, 6][: len(names)]
    degree = [3] * len(names)
    bs = BSplines(x, df=df, degree=degree)
    expected = BSplines(x_expected, df=df, degree=degree)
    assert bs.variable_names == names
    assert bs.col_names == expected.col_names
    assert_allclose(bs.basis, expected.basis, rtol=1e-15)


@pytest.mark.parametrize(
    "df, degree",
    [(6, 3), (np.int64(6), np.int64(3)), (np.int32(6), np.int16(3)), (6.0, 3.0)],
    ids=["int", "int64", "int32-int16", "float"],
)
def test_bsplines_int_like_df_degree(df, degree):
    # NumPy integers and integral floats are integers. The sequence form,
    # which takes the other branch, is the reference.
    x = np.linspace(0, 1, 100)
    expected = BSplines(x, [6], [3])
    bspline = BSplines(x, df, degree)
    assert_equal(bspline.dfs, [6])
    assert_equal(bspline.degrees, [3])
    assert_allclose(bspline.basis, expected.basis, rtol=1e-12)
    x_new = np.linspace(0.1, 0.9, 7)
    assert_allclose(bspline.transform(x_new), expected.transform(x_new), rtol=1e-12)


@pytest.mark.parametrize("name", ["df", "degree"])
def test_bsplines_bool_df_degree(name):
    # A bool is not an integer: True was taken as 1
    x = np.linspace(0, 1, 100)
    kwargs = {"df": 6, "degree": 3, name: True}
    with pytest.raises(TypeError):
        BSplines(x, **kwargs)


def test_bsplines_basis_helpers_deprecated():
    from scipy.interpolate import BSpline

    from statsmodels.gam.smooth_basis import compute_all_knots, make_bsplines_basis

    rng = np.random.default_rng(20261214)
    x = np.sort(rng.uniform(1, 3, size=40))
    df, degree = 8, 3
    with pytest.warns(FutureWarning, match="compute_all_knots is not used"):
        all_knots, lower, upper, inner = compute_all_knots(x, df, degree)
    # the inner knots are the quantiles of x, the boundary knots its range
    inner_expected = np.quantile(x, np.linspace(0, 1, df - degree + 1)[1:-1])
    assert_allclose(inner, inner_expected, rtol=1e-14)
    assert_allclose([lower, upper], [x.min(), x.max()], rtol=1e-14)
    expected = np.r_[[x.min(), x.max()] * (degree + 1), inner_expected]
    assert_allclose(all_knots, expected, rtol=1e-14)

    with pytest.warns(FutureWarning, match="make_bsplines_basis is not used") as rec:
        basis, der_basis, der2_basis = make_bsplines_basis(x, df, degree)
    # only the function that is called warns
    assert len(rec) == 1
    knots = np.sort(expected)
    splines = BSpline(knots, np.eye(df), degree)
    assert_allclose(basis, splines(x), rtol=1e-10, atol=1e-14)
    assert_allclose(der_basis, splines(x, nu=1), rtol=1e-10, atol=1e-12)
    assert_allclose(der2_basis, splines(x, nu=2), rtol=1e-10, atol=1e-10)


def test_cubic_splines_transform_not_shadowed():
    # GH: CubicSplines.__init__ stored its `transform` constructor argument
    # (a string like "domain") as `self.transform`, shadowing the inherited
    # AdditiveGamSmoother.transform(x_new) method needed for out-of-sample
    # basis construction (e.g., GAM prediction on new data). Before the fix,
    # `cs.transform` was the literal string "domain", not callable.
    x = np.linspace(0, 1, 50)
    cs = CubicSplines(x, df=[5], transform="domain")
    assert cs.transform_arg == "domain"
    assert callable(cs.transform)


@pytest.mark.parametrize("transform", [None, "domain", (2.0, 8.0)])
def test_univariate_cubic_splines_transform_data(transform):
    # x is rescaled to the unit interval by its range ("domain"), by given
    # bounds (a tuple) or not at all (None). The basis has a constant, the
    # rescaled x and the reproducing kernel at all knots except the last.
    rng = np.random.default_rng(20261214)
    x = rng.uniform(3, 7, size=30)
    if transform is None:
        x_unit = x
    elif transform == "domain":
        x_unit = (x - x.min()) / (x.max() - x.min())
    else:
        x_unit = (x - 2.0) / 6.0
    cs = UnivariateCubicSplines(x, df=6, transform=transform)
    assert_allclose(cs.x, x_unit, rtol=1e-13)
    knots = np.linspace(x_unit.min(), x_unit.max(), 4)
    assert_allclose(cs.knots, knots, rtol=1e-13)
    expected = np.column_stack(
        [np.ones_like(x), x_unit] + [_cubic_rk(x_unit, k) for k in knots[:-1]]
    )
    assert_allclose(cs.basis, expected, rtol=1e-12)
    expected_penalty = np.zeros((5, 5))
    expected_penalty[2:, 2:] = _cubic_rk(knots[:-1, None], knots[None, :-1])
    assert_allclose(cs.cov_der2, expected_penalty, rtol=1e-12)


def test_univariate_cubic_splines_invalid_transform():
    with pytest.raises(ValueError, match="transform should be None, 'domain'"):
        UnivariateCubicSplines(np.linspace(0, 1, 20), df=5, transform="unit")


@pytest.mark.parametrize(
    "smoother_class", [UnivariateBSplines, UnivariateCubicCyclicSplines]
)
def test_univariate_transform_list(smoother_class):
    # transform accepts a list; at the data used for the basis it returns
    # the rows of the basis
    rng = np.random.default_rng(20261214)
    x = rng.uniform(size=40)
    smoother = smoother_class(x, df=6)
    assert_allclose(
        smoother.transform(x[:5].tolist()), smoother.basis[:5], rtol=1e-12, atol=1e-15
    )


def test_bsplines_include_intercept_list():
    # One include_intercept value for each smooth term; without the
    # intercept, the first B-spline is dropped
    rng = np.random.default_rng(20261214)
    x = rng.uniform(size=(50, 2))
    bs = BSplines(x, df=[5, 6], degree=[3, 3], include_intercept=[True, False])
    assert bs.include_intercept == [True, False]
    expected = []
    for smoother, k_const in zip(bs.smoothers, [0, 1], strict=True):
        design = BSpline.design_matrix(smoother.x, smoother.knots, 3).toarray()
        expected.append(design[:, k_const:])
    assert_allclose(bs.basis, np.hstack(expected), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize(
    "include_intercept, expected",
    [(np.True_, True), (np.False_, False), (np.array(True), True)],
    ids=["np.True_", "np.False_", "0-d True"],
)
def test_bsplines_include_intercept_numpy_bool(include_intercept, expected):
    # A NumPy bool was not recognised as a bool and was used as the list of
    # per-variable flags, which failed
    rng = np.random.default_rng(20261126)
    x = rng.uniform(size=(50, 2))
    bs = BSplines(x, df=[5, 6], degree=[3, 3], include_intercept=include_intercept)
    ref = BSplines(x, df=[5, 6], degree=[3, 3], include_intercept=expected)
    assert bs.include_intercept == [expected, expected]
    assert_allclose(bs.basis, ref.basis, rtol=1e-12)


def test_get_knots_bsplines_bool_bound_deprecated():
    # a bool bound is the number that it converts to, as other bools
    x = np.linspace(0.2, 1.0, 50)
    expected = get_knots_bsplines(x, df=6, degree=3, spacing="equal", lower_bound=0.0)
    with pytest.warns(FutureWarning, match="lower_bound of type bool"):
        knots = get_knots_bsplines(
            x, df=6, degree=3, spacing="equal", lower_bound=False
        )
    assert_allclose(knots, expected, rtol=1e-13)
