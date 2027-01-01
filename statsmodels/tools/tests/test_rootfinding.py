"""
Created on Sat Mar 23 13:34:19 2013

Author: Josef Perktold
"""

import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_less, assert_equal
import pytest

from statsmodels.tools.rootfinding import brentq_expanding


def func(x, a):
    f = (x - a) ** 3
    return f


def func_nan(x, a, b):
    x = np.atleast_1d(x)
    f = (x - 1.0 * a) ** 3
    f[x < b] = np.nan
    return f


def funcn(x, a):
    f = -((x - a) ** 3)
    return f


def test_brentq_expanding():
    cases = [
        (0, {}),
        (50, {}),
        (-50, {}),
        (500000, dict(low=10000)),
        (-50000, dict(upp=-1000)),
        (500000, dict(low=300000, upp=700000)),
        (-50000, dict(low=-70000, upp=-1000)),
    ]

    funcs = [(func, None), (func, True), (funcn, None), (funcn, False)]

    for f, inc in funcs:
        for a, kwds in cases:
            kw = {"increasing": inc}
            kw.update(kwds)
            res = brentq_expanding(f, args=(a,), **kw)
            # print '%10d'%a, ['dec', 'inc'][f is func], res - a
            assert_allclose(res, a, rtol=1e-5)

    # wrong sign for start bounds
    # does not raise yet during development TODO: activate this
    # it kind of works in some cases, but not correctly or in a useful way
    # with pytest.raises(ValueError): brentq_expanding(func, args=(-500,), start_upp=-1000)
    # with pytest.raises(ValueError): brentq_expanding(func, args=(500,), start_low=1000)

    # low upp given, but does not bound root, leave brentq exception
    # ValueError: f(a) and f(b) must have different signs
    with pytest.raises(ValueError):
        brentq_expanding(funcn, args=(-50000,), low=-40000, upp=-10000)

    # max_it too low to find root bounds
    # ValueError: f(a) and f(b) must have different signs
    with pytest.raises(ValueError):
        brentq_expanding(func, args=(-50000,), max_it=2)

    # maxiter_bq too low
    # RuntimeError: Failed to converge after 3 iterations.
    with pytest.raises(RuntimeError):
        brentq_expanding(func, args=(-50000,), maxiter_bq=3)

    # cannot determine whether increasing, all 4 low trial points return nan
    with pytest.raises(ValueError):
        brentq_expanding(func_nan, args=(-20, 0.6))

    # test for full_output
    a = 500
    val, info = brentq_expanding(func, args=(a,), full_output=True)
    assert_allclose(val, a, rtol=1e-5)
    info1 = {
        "iterations": 63,
        "start_bounds": (-1, 1),
        "brentq_bounds": (100, 1000),
        "flag": "converged",
        "function_calls": 64,
        "iterations_expand": 3,
        "converged": True,
    }

    assert_array_less(info.iterations, 70)
    assert_array_less(info.function_calls, 70)
    for k, val in info1.items():
        if k in ["iterations", "function_calls"]:
            continue
        assert_equal(val, getattr(info, k))

    assert_allclose(info.root, a, rtol=1e-5)


def test_brentq_expanding_both_bounds_full_output():
    # With both bounds there is no expansion and no check of the direction
    root, info = brentq_expanding(
        lambda x: x - 50.0, low=10.0, upp=100.0, full_output=True
    )
    assert_allclose(root, 50.0, rtol=1e-12)
    assert info.increasing is None
    assert info.iterations_expand == 0


@pytest.mark.parametrize("sign", [1, -1], ids=["increasing", "decreasing"])
def test_brentq_expanding_symmetric(sign):
    # f(-1) == f(1) gives no direction, so the lower start bound moves to
    # 1e-8 and the positive root is found
    def f(x):
        return sign * (x**2 - 4)

    root, info = brentq_expanding(f, xtol=1e-12, full_output=True)
    assert_allclose(root, 2.0, rtol=1e-10)
    assert info.increasing == (sign == 1)
    # the start bounds are swapped for a decreasing function
    assert info.start_bounds == (1e-8, 1.0)[::sign]


def test_brentq_expanding_nan_at_start_low():
    # f(-1) is NaN, the first point at a quarter of the start interval is not
    def f(x):
        return np.nan if x < -0.6 else x - 5.0

    root, info = brentq_expanding(f, full_output=True)
    assert_allclose(root, 5.0, rtol=1e-12)
    assert info.increasing


def test_brentq_expanding_nan_at_start_upp():
    # f(1) is NaN and the function is defined on both sides of it
    def f(x):
        return np.nan if 0.9 < x < 1.1 else x + 5.0

    root, info = brentq_expanding(f, full_output=True)
    assert_allclose(root, -5.0, rtol=1e-12)
    assert info.increasing


def test_brentq_expanding_nan_above_start_interval():
    # The function is only defined up to 0.6, inside the starting interval,
    # so the direction comes from a point below the upper start bound 1
    def f(x):
        return np.nan if x > 0.6 else x + 5.0

    root, info = brentq_expanding(f, full_output=True)
    assert_allclose(root, -5.0, rtol=1e-12)
    assert info.increasing


def test_brentq_expanding_nan_upp_no_direction():
    # Only the lower start bound has a value, so the direction is unknown
    def f(x):
        return np.nan if x > -0.9 else x + 5.0

    with pytest.raises(ValueError, match="could not determine whether"):
        brentq_expanding(f)


@pytest.mark.parametrize(
    "kwds",
    [{"increasing": True}, {"low": -1.0, "upp": 1.0}],
    ids=["increasing", "bounds"],
)
def test_brentq_expanding_max_it_nan(kwds):
    # Without expansion steps the function is only checked at the bounds
    with pytest.raises(ValueError, match="max_it reached"):
        brentq_expanding(lambda x: np.nan, max_it=0, **kwds)


@pytest.mark.parametrize(
    "root, max_it, brentq_bounds",
    [
        (5000.0, 4, (1000.0, 10000.0)),
        (-5000.0, 4, (-10000.0, -1000.0)),
        (5.0, 1, (1.0, 10.0)),
    ],
)
def test_brentq_expanding_max_it(root, max_it, brentq_bounds):
    # The expansion from -1 or 1 by the factor 10 needs 4 steps to bracket
    # -5000 or 5000 and one step to bracket 5, and max_it is the largest
    # number of steps
    def f(x):
        return x - root

    found, info = brentq_expanding(f, max_it=max_it, full_output=True)
    assert_allclose(found, root, rtol=1e-12)
    assert info.iterations_expand == max_it
    assert info.brentq_bounds == brentq_bounds
    # one step less does not bracket the root
    with pytest.raises(ValueError, match="different signs"):
        brentq_expanding(f, max_it=max_it - 1)


@pytest.mark.parametrize("start_upp", [2, np.int64(2), 2.0])
def test_brentq_expanding_int_start_no_root(start_upp):
    # The function is increasing and negative everywhere, so the expansion
    # runs up to max_it. An int start bound would grow beyond int64, and
    # np.sqrt fails for the object array that np.asarray makes of it.
    def func_no_root(x):
        return -1.0 / (1.0 + np.sqrt(np.asarray(x)))

    with pytest.raises(ValueError, match="different signs"):
        brentq_expanding(func_no_root, low=1e-8, start_upp=start_upp)


@pytest.mark.parametrize(
    "start_upp",
    [1, np.int64(1), np.int32(1), 1.0, True],
    ids=["int", "int64", "int32", "float", "True"],
)
def test_brentq_expanding_start_upp_types(start_upp):
    # An integer start bound becomes a float before the expansion. A bool is
    # not an integer and is kept as given, which finds the same root.
    root, info = brentq_expanding(
        func, args=(5,), start_upp=start_upp, full_output=True
    )
    assert info.converged
    # The same bounds give the same root as the float start bound
    expected = brentq_expanding(func, args=(5,), start_upp=1.0)
    assert_allclose(root, expected, rtol=1e-12)
    # 5 is a triple root, which brentq finds to about 1e-6
    assert_allclose(root, 5, rtol=1e-5)


@pytest.mark.parametrize(
    "sign, start_bounds, brentq_bounds",
    [(1, (-2.0, 1.0), (-200.0, -20.0)), (-1, (1.0, -2.0), (-20.0, -200.0))],
    ids=["increasing", "decreasing"],
)
def test_brentq_expanding_start_low(sign, start_bounds, brentq_bounds):
    # The expansion from -2 by the factor 10 brackets the root -50 by
    # -20 and -200. The bounds are swapped for a decreasing function.
    root, info = brentq_expanding(
        lambda x: sign * (x + 50.0), start_low=-2.0, full_output=True
    )
    assert_allclose(root, -50.0, rtol=1e-12)
    assert info.start_bounds == start_bounds
    assert info.brentq_bounds == brentq_bounds
    assert info.iterations_expand == 2


@pytest.mark.parametrize(
    "kwds, match",
    [
        ({"start_upp": -1.0}, "start_upp needs to be positive"),
        ({"start_low": 1.0}, "start_low needs to be negative"),
        ({"start_upp": 0.0}, "start_upp needs to be positive"),
    ],
    ids=["start_upp", "start_low", "start_upp_zero"],
)
def test_brentq_expanding_start_bound_sign(kwds, match):
    # The expansion multiplies the start bound, so it cannot move a zero
    with pytest.raises(ValueError, match=match):
        brentq_expanding(func, args=(5,), **kwds)



@pytest.mark.parametrize("increasing", [None, True])
@pytest.mark.parametrize(
    "name, root, sign",
    [
        ("start_low", 5.0, 1),
        ("start_low", 500.0, 1),
        ("start_low", 5.0, -1),
        ("start_upp", -5.0, 1),
        ("start_upp", -500.0, -1),
    ],
)
def test_brentq_expanding_zero_start_deprecated(name, root, sign, increasing):
    # The root is found by expanding the other bound
    def linear(x):
        return sign * (x - root)

    increasing = None if increasing is None else sign > 0
    expected = brentq_expanding(linear, increasing=increasing)
    with pytest.warns(FutureWarning, match=f"{name}=0 is deprecated") as record:
        result = brentq_expanding(linear, increasing=increasing, **{name: 0})
    assert record[0].filename == __file__
    assert_allclose(result, expected, rtol=1e-12)
    assert_allclose(result, root, rtol=1e-12)


@pytest.mark.parametrize(
    "kwds, root",
    [
        # the root is on the side of the zero bound, or between it and the
        # other start bound, so it is not found by expanding the other one
        ({"start_low": 0.0}, -5.0),
        ({"start_low": 0.0}, 0.5),
        ({"start_upp": 0.0}, 5.0),
        ({"start_low": 0.0, "upp": 10.0}, 5.0),
    ],
)
def test_brentq_expanding_zero_start_raises(kwds, root):
    name = "start_low" if "start_low" in kwds else "start_upp"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=f"{name} needs to be"):
            brentq_expanding(lambda x: x - root, **kwds)
