import json
from pathlib import Path
import unittest

import numpy as np
from numpy.testing import assert_allclose
import pandas as pd
import pytest
from scipy.linalg import orthogonal_procrustes

from statsmodels.multivariate.factor_rotation._analytic_rotation import (
    procrustes,
    target_rotation,
)
from statsmodels.multivariate.factor_rotation._gpa_rotation import (
    GPA,
    CF_objective,
    ff_partial_target,
    ff_target,
    oblimin_objective,
    orthomax_objective,
    rotateA,
    vgQ_partial_target,
    vgQ_target,
)
from statsmodels.multivariate.factor_rotation._wrappers import rotate_factors

# Unrotated loadings, rotation target and weights of the examples at
# http://www.stat.ucla.edu/research/gpa (the classes below use them too)
A_GPA = np.array(
    [
        [0.830, -0.396],
        [0.818, -0.469],
        [0.777, -0.470],
        [0.798, -0.401],
        [0.786, 0.500],
        [0.672, 0.458],
        [0.594, 0.444],
        [0.647, 0.333],
    ]
)
H_GPA = np.array(
    [
        [0.8, -0.3],
        [0.8, -0.4],
        [0.7, -0.4],
        [0.9, -0.4],
        [0.8, 0.5],
        [0.6, 0.4],
        [0.5, 0.4],
        [0.6, 0.3],
    ]
)
W_GPA = np.array(
    [[1, 0], [0, 1], [0, 0], [1, 1], [1, 0], [1, 0], [0, 1], [1, 0]],
    dtype=float,
)

# Unrotated maximum likelihood loadings of 12 of the 24 psychological tests
# of Harman (1976) (tests 1-8 and 10-13 of R's datasets::Harman74.cor),
# R 4.6.2: factanal(covmat = cor12, factors = 3, rotation = "none",
# n.obs = 145), rounded to 6 decimals. The references below were computed in
# R from these rounded values.
A_HARMAN = np.array(
    [
        [0.533920, 0.021689, 0.515228],
        [0.311498, -0.040654, 0.290004],
        [0.371682, -0.170958, 0.477645],
        [0.448598, -0.106962, 0.325092],
        [0.735752, -0.180715, -0.146433],
        [0.737169, -0.341571, -0.125117],
        [0.780252, -0.333125, -0.205189],
        [0.714238, -0.138575, 0.000351],
        [0.502391, 0.605858, -0.307984],
        [0.530734, 0.371486, 0.002790],
        [0.471127, 0.592617, 0.082140],
        [0.632183, 0.327187, 0.285625],
    ]
)
# stats::varimax(A_HARMAN, normalize = FALSE, eps = 1e-14)$loadings
VARIMAX_HARMAN = np.array(
    [
        [0.2460894353, 0.1763292885, 0.6777527890],
        [0.1741013886, 0.0589022554, 0.3860120497],
        [0.2268800024, -0.0594666249, 0.5835307001],
        [0.3055721592, 0.0601806533, 0.4704995090],
        [0.7260683334, 0.2194382001, 0.1417857252],
        [0.8019012704, 0.0776056136, 0.1633244242],
        [0.8581330132, 0.1200278320, 0.1052094392],
        [0.6395312647, 0.2185016989, 0.2694361586],
        [0.1935136602, 0.8164172522, -0.1016371532],
        [0.2334927553, 0.5706310980, 0.1988705464],
        [0.0477610691, 0.7182984457, 0.2483319585],
        [0.2443685667, 0.5283291332, 0.4994403365],
    ]
)
# Orthomax with gamma = 0 (quartimax) and gamma = 1/2 (biquartimax) by
# Kaiser's pairwise planar rotations, an algorithm other than GPA, in R:
# for columns x, y with u = x^2 - y^2, v = 2xy, A = sum(u), B = sum(v),
# C = sum(u^2 - v^2), D = 2 sum(uv), rotate by
# phi = atan2(D - 2 gamma A B / p, C - gamma (A^2 - B^2) / p) / 4
# (Harman 1976, ch. 14), sweeping over all pairs until every |phi| < 1e-15.
# With gamma = 1 this reproduces stats::varimax to 6e-9.
QUARTIMAX_HARMAN = np.array(
    [
        [0.3211404567, 0.1857362085, 0.6429399187],
        [0.2148008460, 0.0627099930, 0.3642994991],
        [0.2820580723, -0.0517366886, 0.5597190830],
        [0.3540921794, 0.0603903403, 0.4351293817],
        [0.7457002121, 0.1889513481, 0.0604989420],
        [0.8169778162, 0.0444171003, 0.0794827994],
        [0.8688446833, 0.0822522215, 0.0145417747],
        [0.6726043441, 0.1961768619, 0.1961048433],
        [0.2181310692, 0.8026432293, -0.1499915343],
        [0.2774793919, 0.5648538335, 0.1537320554],
        [0.1044398062, 0.7226964563, 0.2161126959],
        [0.3169116382, 0.5316047405, 0.4530471636],
    ]
)
BIQUARTIMAX_HARMAN = np.array(
    [
        [0.2778155181, 0.1810157353, 0.6641179960],
        [0.1913861230, 0.0609503368, 0.3774155271],
        [0.2503708003, -0.0556545023, 0.5742263767],
        [0.3263311193, 0.0609411121, 0.4562455753],
        [0.7352767087, 0.2078048916, 0.1077813941],
        [0.8093875909, 0.0648939589, 0.1281547817],
        [0.8638537323, 0.1054585105, 0.0671059358],
        [0.6542412202, 0.2102353357, 0.2389740654],
        [0.2037040294, 0.8111968415, -0.1215694457],
        [0.2519838129, 0.5688631106, 0.1805190587],
        [0.0712146455, 0.7206302728, 0.2356332376],
        [0.2748620998, 0.5305019653, 0.4809436661],
    ]
)


def _planar_rotation(angle, k=2, i=0, j=1):
    # orthogonal rotation by ``angle`` in the plane of axes i and j
    T = np.eye(k)
    T[i, i] = T[j, j] = np.cos(angle)
    T[i, j] = -np.sin(angle)
    T[j, i] = np.sin(angle)
    return T


def test_rotate_factors_named_method_algorithm():
    import pytest

    A = np.array(
        [
            [0.830, -0.396],
            [0.818, -0.469],
            [0.777, -0.470],
            [0.798, -0.401],
            [0.786, 0.500],
            [0.672, 0.458],
            [0.594, 0.444],
            [0.647, 0.333],
        ]
    )
    p, k = A.shape
    families = {
        "quartimax": ("orthomax", 0),
        "biquartimax": ("orthomax", 0.5),
        "varimax": ("orthomax", 1),
        "parsimax": ("CF", (k - 1) / (p + k - 2), "orthogonal"),
        "parsimony": ("CF", 1, "orthogonal"),
        "quartimin": ("oblimin", 0, "oblique"),
        "biquartimin": ("oblimin", 0.5, "oblique"),
    }
    for method, family in families.items():
        # a named method is its family with the same algorithm; the
        # derivative free and the gradient algorithm stop at different
        # iterates, so only the same algorithm gives the same rotation
        L, T = rotate_factors(A, method, algorithm="gpa_der_free")
        L_family, T_family = rotate_factors(A, *family, algorithm="gpa_der_free")
        np.testing.assert_allclose(T, T_family, rtol=1e-12)
        np.testing.assert_allclose(L, L_family, rtol=1e-12)
    for method in [*families, "equamax"]:
        # an algorithm the method does not have is ignored with a warning
        with pytest.warns(FutureWarning, match="Algorithm analytic is not"):
            L, T = rotate_factors(A, method, algorithm="analytic")
        L_gpa, T_gpa = rotate_factors(A, method, algorithm="gpa")
        np.testing.assert_allclose(T, T_gpa, rtol=1e-12)
        np.testing.assert_allclose(L, L_gpa, rtol=1e-12)


def test_rotateA_invalid_rotation_method_raises():
    import pytest

    A = np.eye(3)
    T = np.eye(3)
    with pytest.raises(ValueError, match="rotation_method"):
        rotateA(A, T, rotation_method="not-a-rotation-method")
    with pytest.raises(ValueError, match="rotation_method"):
        GPA(A, ff=lambda L: 0.0, rotation_method="not-a-rotation-method")


def test_gpa_requires_criterion():
    with pytest.raises(ValueError, match="ff should be provided if vgQ is not"):
        GPA(A_GPA)


def test_gpa_max_tries():
    # the first three rows of the published quartimax table; after three
    # updates the criterion is the one in the fourth row
    _, table_required, _ = TestGPARotation.get_quartimax_example_derivative_free()

    def vgQ(L=None, A=None, T=None):
        return orthomax_objective(L=L, A=A, T=T, gamma=0)

    L, phi, T, table = GPA(A_GPA, vgQ=vgQ, max_tries=3)
    # the published values have 5 decimals
    assert_allclose(table, table_required[:3], atol=1e-5)
    phi_L = orthomax_objective(L=L, gamma=0, return_gradient=False)
    assert_allclose(phi_L, table_required[3, 1], atol=1e-5)
    assert_allclose(L, A_GPA @ T, rtol=1e-12)
    # factor correlations of an orthogonal rotation; atol for the zeros
    assert_allclose(phi, np.eye(2), atol=1e-14)


# Oblique rotation matrices have columns of unit length
_T_OBLIQUE_2 = np.array([[np.cos(0.3), np.cos(1.2)], [np.sin(0.3), np.sin(1.2)]])
_T_OBLIQUE_3 = np.array([[1.0, 0.3, 0.1], [0.2, 1.0, -0.2], [0.0, 0.1, 1.0]])
_T_OBLIQUE_3 /= np.sqrt(np.sum(_T_OBLIQUE_3**2, axis=0))


def _rotate(A, T, rotation_method):
    # L = A T for orthogonal and L = A inv(T)' for oblique rotations
    if rotation_method == "orthogonal":
        return A @ T
    return np.linalg.solve(T, A.T).T


def _oblimin_by_sums(L, gamma):
    # 1/4 sum_{j != l} [sum_i L_ij^2 L_il^2 - gamma / p sum_i L_ij^2 sum_i L_il^2]
    p, k = L.shape
    L2 = L**2
    total = 0.0
    for j in range(k):
        for m in range(k):
            if j != m:
                total += L2[:, j] @ L2[:, m]
                total -= gamma / p * L2[:, j].sum() * L2[:, m].sum()
    return total / 4


def _orthomax_by_sums(L, gamma):
    # -1/4 sum_j [sum_i L_ij^4 - gamma / p (sum_i L_ij^2)^2]
    p = L.shape[0]
    L2 = L**2
    return -np.sum(np.sum(L2**2, axis=0) - gamma / p * np.sum(L2, axis=0) ** 2) / 4


def _cf_by_sums(L, kappa):
    # (1 - kappa) / 4 sum_i sum_{j != l} L_ij^2 L_il^2
    # + kappa / 4 sum_j sum_{i != m} L_ij^2 L_mj^2
    L2 = L**2
    rows = np.sum(np.sum(L2, axis=1) ** 2 - np.sum(L2**2, axis=1))
    columns = np.sum(np.sum(L2, axis=0) ** 2 - np.sum(L2**2, axis=0))
    return (1 - kappa) / 4 * rows + kappa / 4 * columns


def _numerical_gradient(f, L, h=1e-6):
    grad = np.zeros_like(L)
    for idx in np.ndindex(*L.shape):
        step = np.zeros_like(L)
        step[idx] = h
        grad[idx] = (f(L + step) - f(L - step)) / (2 * h)
    return grad


@pytest.mark.parametrize(
    "criterion, by_sums, name, value, oblique",
    [
        (oblimin_objective, _oblimin_by_sums, "gamma", 0.0, True),
        (oblimin_objective, _oblimin_by_sums, "gamma", 0.5, True),
        (orthomax_objective, _orthomax_by_sums, "gamma", 0.0, False),
        (orthomax_objective, _orthomax_by_sums, "gamma", 1.0, False),
        (CF_objective, _cf_by_sums, "kappa", 0.0, True),
        (CF_objective, _cf_by_sums, "kappa", 0.25, True),
        (CF_objective, _cf_by_sums, "kappa", 1.0, True),
    ],
)
def test_criterion_value_and_gradient(criterion, by_sums, name, value, oblique):
    L = A_HARMAN
    expected = by_sums(L, value)
    phi, grad = criterion(L=L, **{name: value})
    assert_allclose(phi, expected, rtol=1e-12)
    assert_allclose(
        criterion(L=L, return_gradient=False, **{name: value}), expected, rtol=1e-12
    )
    # central differences of the definition are accurate to about 1e-10
    # (rounding); atol for gradient entries near zero
    numerical = _numerical_gradient(lambda X: by_sums(X, value), L)
    assert_allclose(grad, numerical, rtol=1e-6, atol=1e-8)
    # the criterion of A rotated by T
    T = _planar_rotation(0.3, k=3)
    expected = by_sums(_rotate(A_HARMAN, T, "orthogonal"), value)
    phi = criterion(A=A_HARMAN, T=T, return_gradient=False, **{name: value})
    assert_allclose(phi, expected, rtol=1e-12)
    if oblique:
        expected = by_sums(_rotate(A_HARMAN, _T_OBLIQUE_3, "oblique"), value)
        phi = criterion(
            A=A_HARMAN,
            T=_T_OBLIQUE_3,
            rotation_method="oblique",
            return_gradient=False,
            **{name: value},
        )
        assert_allclose(phi, expected, rtol=1e-12)


@pytest.mark.parametrize("rotation_method", ["orthogonal", "oblique"])
def test_target_criteria(rotation_method):
    T = _T_OBLIQUE_2 if rotation_method == "oblique" else _planar_rotation(0.4)
    resid = _rotate(A_GPA, T, rotation_method) - H_GPA
    expected = np.sum(resid**2)
    # atol: the residuals computed through two different inverses of T
    # differ by rounding
    q, grad = vgQ_target(H_GPA, A=A_GPA, T=T, rotation_method=rotation_method)
    assert_allclose(q, expected, rtol=1e-12)
    assert_allclose(grad, 2 * resid, rtol=1e-12, atol=1e-14)
    q, grad = vgQ_target(H_GPA, L=resid + H_GPA)
    assert_allclose(q, expected, rtol=1e-12)
    assert_allclose(grad, 2 * resid, rtol=1e-12, atol=1e-14)
    q = ff_target(H_GPA, A=A_GPA, T=T, rotation_method=rotation_method)
    assert_allclose(q, expected, rtol=1e-12)
    assert_allclose(ff_target(H_GPA, L=resid + H_GPA), expected, rtol=1e-12)


def test_partial_target_criteria():
    T = _planar_rotation(0.4)
    L = A_GPA @ T
    resid = L - H_GPA
    expected = np.sum((W_GPA * resid) ** 2)
    q, grad = vgQ_partial_target(H_GPA, W_GPA, A=A_GPA, T=T)
    assert_allclose(q, expected, rtol=1e-12)
    # atol for the entries with weight zero
    assert_allclose(grad, 2 * W_GPA * resid, rtol=1e-12, atol=1e-14)
    assert_allclose(ff_partial_target(H_GPA, W_GPA, L=L), expected, rtol=1e-12)
    q = ff_partial_target(H_GPA, W_GPA, A=A_GPA, T=T)
    assert_allclose(q, expected, rtol=1e-12)
    # without weights, the criteria of the full target
    q, grad = vgQ_partial_target(H_GPA, L=L)
    assert_allclose(q, np.sum(resid**2), rtol=1e-12)
    assert_allclose(grad, 2 * resid, rtol=1e-12)
    q = ff_partial_target(H_GPA, A=A_GPA, T=T)
    assert_allclose(q, np.sum(resid**2), rtol=1e-12)


@pytest.mark.parametrize("full_rank", [False, True])
@pytest.mark.parametrize("as_list", [False, True])
def test_target_rotation_orthogonal_procrustes(full_rank, as_list):
    # the orthogonal Procrustes solution computed by scipy
    H = H_GPA.tolist() if as_list else H_GPA
    T = target_rotation(A_GPA, H, full_rank=full_rank)
    expected, _ = orthogonal_procrustes(A_GPA, H_GPA)
    assert_allclose(T, expected, rtol=1e-10)


def test_target_rotation_rank_deficient_target():
    # with a zero column in the target, A'H has rank 1; the first column of
    # T is then A'h / ||A'h|| and the second column is orthogonal to it
    H = np.column_stack([H_GPA[:, 0], np.zeros(8)])
    T = target_rotation(A_GPA, H)
    g = A_GPA.T @ H_GPA[:, 0]
    assert_allclose(T[:, 0], g / np.linalg.norm(g), rtol=1e-12)
    # atol for the zeros
    assert_allclose(T.T @ T, np.eye(2), atol=1e-14)
    expected, _ = orthogonal_procrustes(A_GPA, H)
    assert_allclose(
        np.sum((A_GPA @ T - H) ** 2), np.sum((A_GPA @ expected - H) ** 2), rtol=1e-12
    )


def test_procrustes_least_squares():
    # the unconstrained least squares solution of A T = H
    expected = np.linalg.lstsq(A_GPA, H_GPA, rcond=None)[0]
    assert_allclose(procrustes(A_GPA, H_GPA), expected, rtol=1e-10)
    assert_allclose(procrustes(A_GPA, H_GPA.tolist()), expected, rtol=1e-10)


@pytest.mark.parametrize("algorithm", ["gpa", "gpa_der_free"])
@pytest.mark.parametrize(
    "method, method_args, expected",
    [
        ("orthomax", (0,), QUARTIMAX_HARMAN),
        ("orthomax", (0.5,), BIQUARTIMAX_HARMAN),
        ("orthomax", (1,), VARIMAX_HARMAN),
        # for orthogonal rotations, oblimin with gamma is orthomax with gamma
        # and Crawford-Ferguson with kappa = gamma / p
        ("oblimin", (0, "orthogonal"), QUARTIMAX_HARMAN),
        ("oblimin", (1, "orthogonal"), VARIMAX_HARMAN),
        ("CF", (0, "orthogonal"), QUARTIMAX_HARMAN),
        ("CF", (0.5 / 12, "orthogonal"), BIQUARTIMAX_HARMAN),
        ("CF", (1 / 12, "orthogonal"), VARIMAX_HARMAN),
    ],
)
def test_rotate_factors_orthogonal(method, method_args, expected, algorithm):
    L, T = rotate_factors(
        A_HARMAN, method, *method_args, algorithm=algorithm, tol=1e-7
    )
    # GPA stops at a projected gradient norm of 1e-7, so the loadings, some
    # of them near zero, are accurate to about 1e-7
    assert_allclose(L, expected, atol=1e-6)
    # T is orthogonal up to rounding
    assert_allclose(T.T @ T, np.eye(3), atol=1e-12)
    assert_allclose(L, A_HARMAN @ T, rtol=1e-12)


@pytest.mark.parametrize(
    "method, expected",
    [
        ("quartimax", QUARTIMAX_HARMAN),
        ("biquartimax", BIQUARTIMAX_HARMAN),
        ("varimax", VARIMAX_HARMAN),
    ],
)
def test_rotate_factors_orthogonal_named(method, expected):
    L, T = rotate_factors(A_HARMAN, method, tol=1e-7)
    # accuracy of GPA at tol=1e-7, see test_rotate_factors_orthogonal
    assert_allclose(L, expected, atol=1e-6)
    assert_allclose(L, A_HARMAN @ T, rtol=1e-12)


@pytest.mark.parametrize("algorithm", ["gpa", "gpa_der_free"])
@pytest.mark.parametrize(
    "method, method_args, example",
    [
        ("oblimin", (0, "oblique"), "quartimin"),
        ("oblimin", (0.5, "oblique"), "biquartimin"),
        # Crawford-Ferguson with kappa = 0 is the quartimin criterion
        ("CF", (0, "oblique"), "quartimin"),
    ],
)
def test_rotate_factors_oblique(method, method_args, example, algorithm):
    examples = {
        "quartimin": TestGPARotation.get_quartimin_example,
        "biquartimin": TestGPARotation.get_biquartimin_example,
    }
    A, _, expected = examples[example]()
    L, T = rotate_factors(A, method, *method_args, algorithm=algorithm, tol=1e-7)
    # the published loadings have 5 or 6 decimals
    assert_allclose(L, expected, atol=1e-5)
    # the columns of T have unit length, so that T'T is a correlation matrix
    assert_allclose(np.sum(T**2, axis=0), np.ones(2), rtol=1e-12)
    assert_allclose(L, _rotate(A, T, "oblique"), rtol=1e-10)


@pytest.mark.parametrize(
    "method, example",
    [("quartimin", "quartimin"), ("biquartimin", "biquartimin")],
)
def test_rotate_factors_oblique_named(method, example):
    examples = {
        "quartimin": TestGPARotation.get_quartimin_example,
        "biquartimin": TestGPARotation.get_biquartimin_example,
    }
    A, _, expected = examples[example]()
    L, T = rotate_factors(A, method, tol=1e-7)
    # the published loadings have 5 or 6 decimals
    assert_allclose(L, expected, atol=1e-5)
    assert_allclose(L, _rotate(A, T, "oblique"), rtol=1e-10)


@pytest.mark.parametrize(
    "rotation_method, algorithm, kwargs",
    [
        ("orthogonal", "gpa", {"tol": 1e-7}),
        ("orthogonal", "gpa_der_free", {"tol": 1e-7}),
        ("orthogonal", "analytic", {}),
        ("orthogonal", "analytic", {"full_rank": True}),
        ("oblique", "gpa", {"tol": 1e-7}),
        ("oblique", "gpa_der_free", {"tol": 1e-7}),
    ],
)
def test_rotate_factors_target_recovers_rotation(rotation_method, algorithm, kwargs):
    # a target that is a rotation of A is reached by that rotation
    T0 = _T_OBLIQUE_2 if rotation_method == "oblique" else _planar_rotation(0.4)
    H = _rotate(A_GPA, T0, rotation_method)
    L, T = rotate_factors(
        A_GPA, "target", H, rotation_method, algorithm=algorithm, **kwargs
    )
    # GPA stops at a projected gradient norm of 1e-7
    assert_allclose(T, T0, atol=1e-6)
    assert_allclose(L, H, atol=1e-6)
    assert_allclose(L, _rotate(A_GPA, T, rotation_method), rtol=1e-10)


@pytest.mark.parametrize("algorithm", ["gpa", "gpa_der_free"])
@pytest.mark.parametrize(
    "case, method, method_args",
    [
        ("parsimax", "parsimax", ()),
        ("parsimony", "parsimony", ()),
        ("cf_oblique_varimax", "CF", (1 / 12, "oblique")),
        ("cf_oblique_0.3", "CF", (0.3, "oblique")),
        ("oblimin_oblique_m0.5", "oblimin", (-0.5, "oblique")),
        ("oblimin_oblique_0.3", "oblimin", (0.3, "oblique")),
        ("target_oblique", "target", (H_GPA, "oblique")),
    ],
)
def test_rotate_factors_against_gparotation(case, method, method_args, algorithm):
    # R GPArotation 2026.8-2 parsimax, cfT, cfQ, oblimin and targetQ, without
    # row normalization: multivariate/tests/results/generate_results_factor.R
    path = Path(__file__).resolve().parents[2] / "tests" / "results"
    results = json.loads((path / "results_factor_r.json").read_text(encoding="utf-8"))
    ref = results["rotate_factors"][case]
    A = A_GPA if method == "target" else A_HARMAN
    L, T = rotate_factors(A, method, *method_args, algorithm=algorithm, tol=1e-7)
    # the reference has columns with positive sums
    signs = np.sign(L.sum(0))
    # accuracy of GPA at tol=1e-7, see test_rotate_factors_orthogonal
    assert_allclose(L * signs, ref["L"], atol=1e-6)
    assert_allclose(T * signs, ref["T"], atol=1e-6)


@pytest.mark.parametrize("algorithm", ["gpa", "gpa_der_free"])
def test_rotate_factors_partial_target(algorithm):
    # without weights, the orthogonal Procrustes rotation towards the target
    L, T = rotate_factors(
        A_GPA, "partial_target", H_GPA, None, algorithm=algorithm, tol=1e-7
    )
    expected, _ = orthogonal_procrustes(A_GPA, H_GPA)
    # GPA stops at a projected gradient norm of 1e-7
    assert_allclose(T, expected, atol=1e-6)
    assert_allclose(L, A_GPA @ T, rtol=1e-12)
    # entries with weight zero do not matter: a target that equals a rotation
    # of A where the weight is one is reached by that rotation
    T0 = _planar_rotation(0.4)
    H = np.where(W_GPA == 1, A_GPA @ T0, 9.0)
    L, T = rotate_factors(
        A_GPA, "partial_target", H, W_GPA, algorithm=algorithm, tol=1e-7
    )
    assert_allclose(T, T0, atol=1e-6)


def test_rotate_factors_initial_rotation():
    # started from another rotation, GPA reaches the same varimax solution
    T0 = _planar_rotation(0.2, k=3)
    L, T = rotate_factors(A_HARMAN, "varimax", T=T0, tol=1e-7)
    # accuracy of GPA at tol=1e-7, see test_rotate_factors_orthogonal
    assert_allclose(L, VARIMAX_HARMAN, atol=1e-6)
    # started at the solution, one iteration does not move it
    T_solution = np.linalg.lstsq(A_HARMAN, VARIMAX_HARMAN, rcond=None)[0]
    L, T = rotate_factors(A_HARMAN, "varimax", T=T_solution, max_tries=1)
    assert_allclose(L, VARIMAX_HARMAN, atol=1e-6)


def test_rotate_factors_max_tries_zero():
    # without iterations, the initial rotation (the identity) is returned
    L, T = rotate_factors(A_GPA, "varimax", max_tries=0)
    # atol for the zeros
    assert_allclose(T, np.eye(2), rtol=1e-12, atol=1e-14)
    assert_allclose(L, A_GPA, rtol=1e-12)


def test_rotate_factors_unattainable_tol():
    # the line search cannot resolve a projected gradient norm of 1e-10 in
    # double precision; GPA then runs all max_tries iterations and stays at
    # the solution
    L, T = rotate_factors(A_HARMAN, "varimax", tol=1e-10)
    # accuracy of GPA at tol=1e-7, see test_rotate_factors_orthogonal
    assert_allclose(L, VARIMAX_HARMAN, atol=1e-6)
    assert_allclose(T.T @ T, np.eye(3), atol=1e-12)


@pytest.mark.parametrize(
    "method, method_args",
    [
        ("orthomax", (1,)),
        ("oblimin", (0, "oblique")),
        ("CF", (0, "orthogonal")),
        ("target", (H_GPA, "oblique")),
        ("partial_target", (H_GPA, W_GPA)),
    ],
)
def test_rotate_factors_unknown_algorithm(method, method_args):
    match = f"Algorithm gpa-der-free is not possible for {method} rotation"
    with pytest.raises(ValueError, match=match):
        rotate_factors(A_GPA, method, *method_args, algorithm="gpa-der-free")


@pytest.mark.parametrize("form", ["DataFrame", "Float64", "list"])
@pytest.mark.parametrize("method", ["varimax", "quartimin"])
def test_rotate_factors_array_like(method, form):
    # A DataFrame A gave a DataFrame L with the columns 0, ..., k - 1 (and a
    # DataFrame T for oblique rotations); Float64 and a list raised
    frame = pd.DataFrame(A_GPA, index=list("abcdefgh"), columns=["f1", "f2"])
    A = {
        "DataFrame": frame,
        "Float64": frame.astype("Float64"),
        "list": A_GPA.tolist(),
    }[form]
    expected_L, expected_T = rotate_factors(A_GPA, method)
    L, T = rotate_factors(A, method)
    assert type(L) is np.ndarray
    assert type(T) is np.ndarray
    assert_allclose(L, expected_L, rtol=1e-13)
    assert_allclose(T, expected_T, rtol=1e-13)


def test_rotate_factors_unknown_method():
    # promax is a method of FactorResults.rotate, not of rotate_factors
    with pytest.raises(ValueError, match="Invalid method"):
        rotate_factors(A_GPA, "promax")


class TestAnalyticRotation(unittest.TestCase):
    @staticmethod
    def str2matrix(A):
        A = A.lstrip().rstrip().split("\n")
        A = np.array([row.split() for row in A]).astype(float)
        return A

    def test_target_rotation(self):
        """
        Rotation towards target matrix example
        http://www.stat.ucla.edu/research/gpa
        """
        A = self.str2matrix("""
         .830 -.396
         .818 -.469
         .777 -.470
         .798 -.401
         .786  .500
         .672  .458
         .594  .444
         .647  .333
        """)
        H = self.str2matrix("""
          .8 -.3
          .8 -.4
          .7 -.4
          .9 -.4
          .8  .5
          .6  .4
          .5  .4
          .6  .3
        """)
        T = target_rotation(A, H)
        L = A.dot(T)
        L_required = self.str2matrix("""
        0.84168  -0.37053
        0.83191  -0.44386
        0.79096  -0.44611
        0.80985  -0.37650
        0.77040   0.52371
        0.65774   0.47826
        0.58020   0.46189
        0.63656   0.35255
        """)
        assert (np.allclose(L, L_required, atol=1e-05))
        T = target_rotation(A, H, full_rank=True)
        L = A.dot(T)
        assert (np.allclose(L, L_required, atol=1e-05))

    def test_orthogonal_target(self):
        """
        Rotation towards target matrix example
        http://www.stat.ucla.edu/research/gpa
        """
        A = self.str2matrix("""
         .830 -.396
         .818 -.469
         .777 -.470
         .798 -.401
         .786  .500
         .672  .458
         .594  .444
         .647  .333
        """)
        H = self.str2matrix("""
          .8 -.3
          .8 -.4
          .7 -.4
          .9 -.4
          .8  .5
          .6  .4
          .5  .4
          .6  .3
        """)

        def vgQ(L=None, A=None, T=None):
            return vgQ_target(H, L=L, A=A, T=T)

        L, phi, T, table = GPA(A, vgQ=vgQ, rotation_method="orthogonal")
        T_analytic = target_rotation(A, H)
        assert (np.allclose(T, T_analytic, atol=1e-05))


def test_promax():
    from statsmodels.multivariate.factor_rotation import promax

    A = np.array(
        [
            [0.830, -0.396],
            [0.818, -0.469],
            [0.777, -0.470],
            [0.798, -0.401],
            [0.786, 0.500],
            [0.672, 0.458],
            [0.594, 0.444],
            [0.647, 0.333],
        ]
    )
    # R 4.6.2: the body of stats::promax(A, m = k) with
    # varimax(x, normalize = FALSE, eps = 1e-14) in place of varimax(x).
    # T = t(solve(rotmat)) is the rotation matrix in the convention
    # L = A inv(T)' of rotate_factors, and pattern is the loadings matrix.
    expected = {
        4: (
            [[0.8787873659, 0.8380690291], [-0.4772135429, 0.5455642056]],
            [
                [0.8923332707, 0.0546837957],
                [0.9544596718, -0.0247797020],
                [0.9299762412, -0.0480287064],
                [0.8772455751, 0.0323215283],
                [0.0111203699, 0.9262095752],
                [-0.0195781229, 0.8223726007],
                [-0.0546270133, 0.7660532806],
                [0.0840406395, 0.6838889493],
            ],
        ),
        3: (
            [[0.8736146785, 0.8305512581], [-0.4866183243, 0.5569421941]],
            [
                [0.8882312613, 0.0650509306],
                [0.9487971838, -0.0131035220],
                [0.9240933279, -0.0364835947],
                [0.8728847093, 0.0426645616],
                [0.0252392204, 0.9198115578],
                [-0.0068791099, 0.8163369626],
                [-0.0425962553, 0.7599924841],
                [0.0940458990, 0.6800785823],
            ],
        ),
        2: (
            [[0.8531948393, 0.8014276744], [-0.5215923372, 0.5980917009]],
            [
                [0.8766294122, 0.1023976488],
                [0.9319205002, 0.0285618270],
                [0.9063682586, 0.0046058795],
                [0.8603289950, 0.0798222265],
                [0.0747449047, 0.9011768074],
                [0.0375562581, 0.7985214571],
                [-0.0006112385, 0.7418280208],
                [0.1293643997, 0.6695887588],
            ],
        ),
    }
    for k, (T_expected, pattern) in expected.items():
        L, T = promax(A, k)
        # promax starts from varimax at the default tol of 1e-5 of GPA
        np.testing.assert_allclose(T, T_expected, atol=1e-5)
        np.testing.assert_allclose(L, pattern, atol=1e-5)
        # L = A inv(T)', and L T'T = A T is the structure matrix
        np.testing.assert_allclose(L, A @ np.linalg.inv(T).T, rtol=1e-10)
        np.testing.assert_allclose(L @ T.T @ T, A @ T, rtol=1e-10)
    # the default power is 4
    L, T = promax(A)
    np.testing.assert_allclose(T, expected[4][0], atol=1e-5)
    # the columns of T have unit length: T'T is the factor correlation matrix
    np.testing.assert_allclose(np.sum(T**2, axis=0), np.ones(2), rtol=1e-12)
    # A is array_like
    L_list, T_list = promax(A.tolist())
    np.testing.assert_allclose(T_list, T, rtol=1e-12)
    with np.testing.assert_raises_regex(ValueError, "k must be positive"):
        promax(A, 0)
    with pytest.warns(FutureWarning, match="Passing k of type bool") as record:
        L_bool, T_bool = promax(A, True)
    assert record[0].filename == __file__
    L_one, T_one = promax(A, 1)
    np.testing.assert_allclose(L_bool, L_one, rtol=1e-12)
    np.testing.assert_allclose(T_bool, T_one, rtol=1e-12)


class TestGPARotation(unittest.TestCase):

    @staticmethod
    def str2matrix(A):
        A = A.lstrip().rstrip().split("\n")
        A = np.array([row.split() for row in A]).astype(float)
        return A

    @classmethod
    def get_A(cls):
        return cls.str2matrix("""
         .830 -.396
         .818 -.469
         .777 -.470
         .798 -.401
         .786  .500
         .672  .458
         .594  .444
         .647  .333
        """)

    @classmethod
    def get_quartimin_example(cls):
        A = cls.get_A()
        table_required = cls.str2matrix("""
          0.00000    0.42806   -0.46393    1.00000
        1.00000    0.41311   -0.57313    0.25000
        2.00000    0.38238   -0.36652    0.50000
        3.00000    0.31850   -0.21011    0.50000
        4.00000    0.20937   -0.13838    0.50000
        5.00000    0.12379   -0.35583    0.25000
        6.00000    0.04289   -0.53244    0.50000
        7.00000    0.01098   -0.86649    0.50000
        8.00000    0.00566   -1.65798    0.50000
        9.00000    0.00558   -2.13212    0.25000
       10.00000    0.00557   -2.49020    0.25000
       11.00000    0.00557   -2.84585    0.25000
       12.00000    0.00557   -3.20320    0.25000
       13.00000    0.00557   -3.56143    0.25000
       14.00000    0.00557   -3.92005    0.25000
       15.00000    0.00557   -4.27885    0.25000
       16.00000    0.00557   -4.63772    0.25000
       17.00000    0.00557   -4.99663    0.25000
       18.00000    0.00557   -5.35555    0.25000
        """)
        L_required = cls.str2matrix("""
       0.891822   0.056015
       0.953680  -0.023246
       0.929150  -0.046503
       0.876683   0.033658
       0.013701   0.925000
      -0.017265   0.821253
      -0.052445   0.764953
       0.085890   0.683115
        """)
        return A, table_required, L_required

    @classmethod
    def get_biquartimin_example(cls):
        A = cls.get_A()
        table_required = cls.str2matrix("""
            0.00000    0.21632   -0.54955    1.00000
            1.00000    0.19519   -0.46174    0.50000
            2.00000    0.09479   -0.16365    1.00000
            3.00000   -0.06302   -0.32096    0.50000
            4.00000   -0.21304   -0.46562    1.00000
            5.00000   -0.33199   -0.33287    1.00000
            6.00000   -0.35108   -0.63990    0.12500
            7.00000   -0.35543   -1.20916    0.12500
            8.00000   -0.35568   -2.61213    0.12500
            9.00000   -0.35568   -2.97910    0.06250
           10.00000   -0.35568   -3.32645    0.06250
           11.00000   -0.35568   -3.66021    0.06250
           12.00000   -0.35568   -3.98564    0.06250
           13.00000   -0.35568   -4.30635    0.06250
           14.00000   -0.35568   -4.62451    0.06250
           15.00000   -0.35568   -4.94133    0.06250
           16.00000   -0.35568   -5.25745    0.06250
        """)
        L_required = cls.str2matrix("""
           1.01753  -0.13657
           1.11338  -0.24643
           1.09200  -0.26890
           1.00676  -0.16010
          -0.26534   1.11371
          -0.26972   0.99553
          -0.29341   0.93561
          -0.10806   0.80513
        """)
        return A, table_required, L_required

    @classmethod
    def get_biquartimin_example_derivative_free(cls):
        A = cls.get_A()
        table_required = cls.str2matrix("""
            0.00000    0.21632   -0.54955    1.00000
            1.00000    0.19519   -0.46174    0.50000
            2.00000    0.09479   -0.16365    1.00000
            3.00000   -0.06302   -0.32096    0.50000
            4.00000   -0.21304   -0.46562    1.00000
            5.00000   -0.33199   -0.33287    1.00000
            6.00000   -0.35108   -0.63990    0.12500
            7.00000   -0.35543   -1.20916    0.12500
            8.00000   -0.35568   -2.61213    0.12500
            9.00000   -0.35568   -2.97910    0.06250
           10.00000   -0.35568   -3.32645    0.06250
           11.00000   -0.35568   -3.66021    0.06250
           12.00000   -0.35568   -3.98564    0.06250
           13.00000   -0.35568   -4.30634    0.06250
           14.00000   -0.35568   -4.62451    0.06250
           15.00000   -0.35568   -4.94133    0.06250
           16.00000   -0.35568   -6.32435    0.12500
        """)
        L_required = cls.str2matrix("""
           1.01753  -0.13657
           1.11338  -0.24643
           1.09200  -0.26890
           1.00676  -0.16010
          -0.26534   1.11371
          -0.26972   0.99553
          -0.29342   0.93561
          -0.10806   0.80513
        """)
        return A, table_required, L_required

    @classmethod
    def get_quartimax_example_derivative_free(cls):
        A = cls.get_A()
        table_required = cls.str2matrix("""
        0.00000   -0.72073   -0.65498    1.00000
        1.00000   -0.88561   -0.34614    2.00000
        2.00000   -1.01992   -1.07152    1.00000
        3.00000   -1.02237   -1.51373    0.50000
        4.00000   -1.02269   -1.96205    0.50000
        5.00000   -1.02273   -2.41116    0.50000
        6.00000   -1.02273   -2.86037    0.50000
        7.00000   -1.02273   -3.30959    0.50000
        8.00000   -1.02273   -3.75881    0.50000
        9.00000   -1.02273   -4.20804    0.50000
       10.00000   -1.02273   -4.65726    0.50000
       11.00000   -1.02273   -5.10648    0.50000
        """)
        L_required = cls.str2matrix("""
       0.89876   0.19482
       0.93394   0.12974
       0.90213   0.10386
       0.87651   0.17128
       0.31558   0.87647
       0.25113   0.77349
       0.19801   0.71468
       0.30786   0.65933
        """)
        return A, table_required, L_required

    def test_orthomax(self):
        """
        Quartimax example
        http://www.stat.ucla.edu/research/gpa
        """
        A = self.get_A()

        def vgQ(L=None, A=None, T=None):
            return orthomax_objective(L=L, A=A, T=T, gamma=0, return_gradient=True)

        L, phi, T, table = GPA(A, vgQ=vgQ, rotation_method="orthogonal")
        table_required = self.str2matrix("""
         0.00000   -0.72073   -0.65498    1.00000
         1.00000   -0.88561   -0.34614    2.00000
         2.00000   -1.01992   -1.07152    1.00000
         3.00000   -1.02237   -1.51373    0.50000
         4.00000   -1.02269   -1.96205    0.50000
         5.00000   -1.02273   -2.41116    0.50000
         6.00000   -1.02273   -2.86037    0.50000
         7.00000   -1.02273   -3.30959    0.50000
         8.00000   -1.02273   -3.75881    0.50000
         9.00000   -1.02273   -4.20804    0.50000
        10.00000   -1.02273   -4.65726    0.50000
        11.00000   -1.02273   -5.10648    0.50000
        """)
        L_required = self.str2matrix("""
        0.89876   0.19482
        0.93394   0.12974
        0.90213   0.10386
        0.87651   0.17128
        0.31558   0.87647
        0.25113   0.77349
        0.19801   0.71468
        0.30786   0.65933
        """)
        assert (np.allclose(table, table_required, atol=1e-05))
        assert (np.allclose(L, L_required, atol=1e-05))
        # oblimin criterion gives same result

        def vgQ(L=None, A=None, T=None):
            return oblimin_objective(L=L, A=A, T=T, gamma=0, rotation_method="orthogonal", return_gradient=True)

        L_oblimin, phi2, T2, table2 = GPA(A, vgQ=vgQ,
                                          rotation_method="orthogonal")
        assert (np.allclose(L, L_oblimin, atol=1e-05))
        # derivative free quartimax
        out = self.get_quartimax_example_derivative_free()
        A, table_required, L_required = out

        def ff(L=None, A=None, T=None):
            return orthomax_objective(L=L, A=A, T=T, gamma=0, return_gradient=False)

        L, phi, T, table = GPA(A, ff=ff, rotation_method="orthogonal")
        assert (np.allclose(table, table_required, atol=1e-05))
        assert (np.allclose(L, L_required, atol=1e-05))

    def test_equivalence_orthomax_oblimin(self):
        """
        These criteria should be equivalent when restricted to orthogonal
        rotation.
        See Hartman 1976 page 299.
        """
        A = self.get_A()
        gamma = 0  # quartimax

        def vgQ(L=None, A=None, T=None):
            return orthomax_objective(L=L, A=A, T=T, gamma=gamma, return_gradient=True)

        L_orthomax, phi, T, table = GPA(
            A, vgQ=vgQ, rotation_method="orthogonal")

        def vgQ(L=None, A=None, T=None):
            return oblimin_objective(L=L, A=A, T=T, gamma=gamma, rotation_method="orthogonal", return_gradient=True)

        L_oblimin, phi2, T2, table2 = GPA(A, vgQ=vgQ,
                                          rotation_method="orthogonal")
        assert (np.allclose(L_orthomax, L_oblimin, atol=1e-05))
        gamma = 1  # varimax

        def vgQ(L=None, A=None, T=None):
            return orthomax_objective(L=L, A=A, T=T, gamma=gamma, return_gradient=True)

        L_orthomax, phi, T, table = GPA(
            A, vgQ=vgQ, rotation_method="orthogonal")

        def vgQ(L=None, A=None, T=None):
            return oblimin_objective(L=L, A=A, T=T, gamma=gamma, rotation_method="orthogonal", return_gradient=True)

        L_oblimin, phi2, T2, table2 = GPA(
            A, vgQ=vgQ, rotation_method="orthogonal")
        assert (np.allclose(L_orthomax, L_oblimin, atol=1e-05))

    def test_orthogonal_target(self):
        """
        Rotation towards target matrix example
        http://www.stat.ucla.edu/research/gpa
        """
        A = self.get_A()
        H = self.str2matrix("""
          .8 -.3
          .8 -.4
          .7 -.4
          .9 -.4
          .8  .5
          .6  .4
          .5  .4
          .6  .3
        """)

        def vgQ(L=None, A=None, T=None):
            return vgQ_target(H, L=L, A=A, T=T)

        L, phi, T, table = GPA(A, vgQ=vgQ, rotation_method="orthogonal")
        table_required = self.str2matrix("""
        0.00000   0.05925  -0.61244   1.00000
        1.00000   0.05444  -1.14701   0.12500
        2.00000   0.05403  -1.68194   0.12500
        3.00000   0.05399  -2.21689   0.12500
        4.00000   0.05399  -2.75185   0.12500
        5.00000   0.05399  -3.28681   0.12500
        6.00000   0.05399  -3.82176   0.12500
        7.00000   0.05399  -4.35672   0.12500
        8.00000   0.05399  -4.89168   0.12500
        9.00000   0.05399  -5.42664   0.12500
        """)
        L_required = self.str2matrix("""
        0.84168  -0.37053
        0.83191  -0.44386
        0.79096  -0.44611
        0.80985  -0.37650
        0.77040   0.52371
        0.65774   0.47826
        0.58020   0.46189
        0.63656   0.35255
        """)
        assert (np.allclose(table, table_required, atol=1e-05))
        assert (np.allclose(L, L_required, atol=1e-05))

        def ff(L=None, A=None, T=None):
            return ff_target(H, L=L, A=A, T=T)

        L2, phi, T2, table = GPA(A, ff=ff, rotation_method="orthogonal")
        assert (np.allclose(L, L2, atol=1e-05))
        assert (np.allclose(T, T2, atol=1e-05))

        def vgQ(L=None, A=None, T=None):
            return vgQ_target(H, L=L, A=A, T=T, rotation_method="oblique")

        L, phi, T, table = GPA(A, vgQ=vgQ, rotation_method="oblique")

        def ff(L=None, A=None, T=None):
            return ff_target(H, L=L, A=A, T=T, rotation_method="oblique")

        L2, phi, T2, table = GPA(A, ff=ff, rotation_method="oblique")
        assert (np.allclose(L, L2, atol=1e-05))
        assert (np.allclose(T, T2, atol=1e-05))

    def test_orthogonal_partial_target(self):
        """
        Rotation towards target matrix example
        http://www.stat.ucla.edu/research/gpa
        """
        A = self.get_A()
        H = self.str2matrix("""
          .8 -.3
          .8 -.4
          .7 -.4
          .9 -.4
          .8  .5
          .6  .4
          .5  .4
          .6  .3
        """)
        W = self.str2matrix("""
        1 0
        0 1
        0 0
        1 1
        1 0
        1 0
        0 1
        1 0
        """)

        def vgQ(L=None, A=None, T=None):
            return vgQ_partial_target(H, W, L=L, A=A, T=T)

        L, phi, T, table = GPA(A, vgQ=vgQ, rotation_method="orthogonal")
        table_required = self.str2matrix("""
         0.00000    0.02559   -0.84194    1.00000
         1.00000    0.02203   -1.27116    0.25000
         2.00000    0.02154   -1.71198    0.25000
         3.00000    0.02148   -2.15713    0.25000
         4.00000    0.02147   -2.60385    0.25000
         5.00000    0.02147   -3.05114    0.25000
         6.00000    0.02147   -3.49863    0.25000
         7.00000    0.02147   -3.94619    0.25000
         8.00000    0.02147   -4.39377    0.25000
         9.00000    0.02147   -4.84137    0.25000
        10.00000    0.02147   -5.28897    0.25000
        """)
        L_required = self.str2matrix("""
        0.84526  -0.36228
        0.83621  -0.43571
        0.79528  -0.43836
        0.81349  -0.36857
        0.76525   0.53122
        0.65303   0.48467
        0.57565   0.46754
        0.63308   0.35876
        """)
        assert (np.allclose(table, table_required, atol=1e-05))
        assert (np.allclose(L, L_required, atol=1e-05))

        def ff(L=None, A=None, T=None):
            return ff_partial_target(H, W, L=L, A=A, T=T)

        L2, phi, T2, table = GPA(A, ff=ff, rotation_method="orthogonal")
        assert (np.allclose(L, L2, atol=1e-05))
        assert (np.allclose(T, T2, atol=1e-05))

    def test_oblimin(self):
        # quartimin
        A, table_required, L_required = self.get_quartimin_example()

        def vgQ(L=None, A=None, T=None):
            return oblimin_objective(L=L, A=A, T=T, gamma=0, rotation_method="oblique")

        L, phi, T, table = GPA(A, vgQ=vgQ, rotation_method="oblique")
        assert (np.allclose(table, table_required, atol=1e-05))
        assert (np.allclose(L, L_required, atol=1e-05))
        # quartimin derivative free

        def ff(L=None, A=None, T=None):
            return oblimin_objective(L=L, A=A, T=T, gamma=0, rotation_method="oblique", return_gradient=False)

        L, phi, T, table = GPA(A, ff=ff, rotation_method="oblique")
        assert (np.allclose(L, L_required, atol=1e-05))
        assert (np.allclose(table, table_required, atol=1e-05))
        # biquartimin
        A, table_required, L_required = self.get_biquartimin_example()

        def vgQ(L=None, A=None, T=None):
            return oblimin_objective(L=L, A=A, T=T, gamma=1 / 2, rotation_method="oblique")

        L, phi, T, table = GPA(A, vgQ=vgQ, rotation_method="oblique")
        assert (np.allclose(table, table_required, atol=1e-05))
        assert (np.allclose(L, L_required, atol=1e-05))
        # quartimin derivative free
        out = self.get_biquartimin_example_derivative_free()
        A, table_required, L_required = out

        def ff(L=None, A=None, T=None):
            return oblimin_objective(L=L, A=A, T=T, gamma=1 / 2, rotation_method="oblique", return_gradient=False)

        L, phi, T, table = GPA(A, ff=ff, rotation_method="oblique")
        assert (np.allclose(L, L_required, atol=1e-05))
        assert (np.allclose(table, table_required, atol=1e-05))

    def test_CF(self):
        # quartimax
        out = self.get_quartimax_example_derivative_free()
        A, table_required, L_required = out

        def vgQ(L=None, A=None, T=None):
            return CF_objective(L=L, A=A, T=T, kappa=0, rotation_method="orthogonal", return_gradient=True)

        L, phi, T, table = GPA(A, vgQ=vgQ, rotation_method="orthogonal")
        assert (np.allclose(L, L_required, atol=1e-05))
        # quartimax derivative free

        def ff(L=None, A=None, T=None):
            return CF_objective(L=L, A=A, T=T, kappa=0, rotation_method="orthogonal", return_gradient=False)

        L, phi, T, table = GPA(A, ff=ff, rotation_method="orthogonal")
        assert (np.allclose(L, L_required, atol=1e-05))
        # varimax
        p, k = A.shape

        def vgQ(L=None, A=None, T=None):
            return orthomax_objective(L=L, A=A, T=T, gamma=1, return_gradient=True)

        L_vm, phi, T, table = GPA(A, vgQ=vgQ, rotation_method="orthogonal")

        def vgQ(L=None, A=None, T=None):
            return CF_objective(L=L, A=A, T=T, kappa=1 / p, rotation_method="orthogonal", return_gradient=True)

        L_CF, phi, T, table = GPA(A, vgQ=vgQ, rotation_method="orthogonal")

        def ff(L=None, A=None, T=None):
            return CF_objective(L=L, A=A, T=T, kappa=1 / p, rotation_method="orthogonal", return_gradient=False)

        L_CF_df, phi, T, table = GPA(A, ff=ff, rotation_method="orthogonal")
        assert (np.allclose(L_vm, L_CF, atol=1e-05))
        assert (np.allclose(L_CF, L_CF_df, atol=1e-05))


def test_rotate_factors_equamax():
    # equamax is orthomax with gamma = k / 2 (Crawford-Ferguson with
    # kappa = k / (2 p)); with k = 2 it is varimax
    A = np.array(
        [
            [0.830, -0.396],
            [0.818, -0.469],
            [0.777, -0.470],
            [0.798, -0.401],
            [0.786, 0.500],
            [0.672, 0.458],
            [0.594, 0.444],
            [0.647, 0.333],
        ]
    )
    # R 4.6.2: stats::varimax(A, normalize = FALSE, eps = 1e-14)$loadings
    varimax = np.array(
        [
            [0.8860607244, 0.2461958421],
            [0.9249343029, 0.1832526543],
            [0.8946638715, 0.1555813518],
            [0.8652051817, 0.2214158837],
            [0.2646361952, 0.8931761776],
            [0.2062177053, 0.7866525650],
            [0.1565722477, 0.7248842192],
            [0.2694237972, 0.6759503070],
        ]
    )
    L, T = rotate_factors(A, "equamax", tol=1e-7)
    # GPA stops at a projected gradient norm of 1e-7, so the loadings are
    # accurate to about 1e-7
    np.testing.assert_allclose(L, varimax, atol=1e-6)
    # k = 3: unrotated maximum likelihood loadings of 12 of the 24
    # psychological tests of Harman (1976), R 4.6.2:
    # factanal(covmat = Harman74.cor$cov[c(1:8, 10:13), c(1:8, 10:13)],
    # factors = 3, rotation = "none", n.obs = 145), rounded to 6 decimals
    A = np.array(
        [
            [0.533920, 0.021689, 0.515228],
            [0.311498, -0.040654, 0.290004],
            [0.371682, -0.170958, 0.477645],
            [0.448598, -0.106962, 0.325092],
            [0.735752, -0.180715, -0.146433],
            [0.737169, -0.341571, -0.125117],
            [0.780252, -0.333125, -0.205189],
            [0.714238, -0.138575, 0.000351],
            [0.502391, 0.605858, -0.307984],
            [0.530734, 0.371486, 0.002790],
            [0.471127, 0.592617, 0.082140],
            [0.632183, 0.327187, 0.285625],
        ]
    )
    # orthomax with gamma = 3 / 2 by Kaiser's pairwise planar rotations in R,
    # an algorithm other than GPA: for columns x, y with u = x^2 - y^2,
    # v = 2xy, A = sum(u), B = sum(v), C = sum(u^2 - v^2), D = 2 sum(uv),
    # rotate by phi = atan2(D - 2 gamma A B / p, C - gamma (A^2 - B^2) / p) / 4
    # (Harman 1976, ch. 14), sweeping until every |phi| < 1e-15
    equamax = np.array(
        [
            [0.2232028921, 0.1736719062, 0.6863085378],
            [0.1615830149, 0.0578222615, 0.3915783282],
            [0.2098886969, -0.0615406419, 0.5896425843],
            [0.2904130625, 0.0600448720, 0.4800215724],
            [0.7185648503, 0.2273815673, 0.1655104799],
            [0.7955329408, 0.0863406233, 0.1881908157],
            [0.8529441638, 0.1299608063, 0.1321530062],
            [0.6282288359, 0.2242700842, 0.2904660626],
            [0.1859641648, 0.8196285460, -0.0891131489],
            [0.2200061246, 0.5718284199, 0.2104703647],
            [0.0309777528, 0.7167135065, 0.2554695029],
            [0.2223374672, 0.5271208223, 0.5108796418],
        ]
    )
    L, T = rotate_factors(A, "equamax", tol=1e-7)
    np.testing.assert_allclose(L, equamax, atol=1e-6)
    np.testing.assert_allclose(L, A @ T, rtol=1e-12)
    # stationarity: with the gradient G = -L o (L^2 - gamma / p colsum(L^2))
    # of the orthomax criterion at gamma = k / 2, T' A' G is symmetric
    p, k = A.shape
    grad = -L * (L**2 - k / 2 / p * np.sum(L**2, axis=0))
    M = T.T @ A.T @ grad
    np.testing.assert_allclose(M, M.T, atol=1e-6)


class TestWrappers(unittest.TestCase):
    @staticmethod
    def str2matrix(A):
        A = A.lstrip().rstrip().split("\n")
        A = np.array([row.split() for row in A]).astype(float)
        return A

    def get_A(self):
        return self.str2matrix("""
         .830 -.396
         .818 -.469
         .777 -.470
         .798 -.401
         .786  .500
         .672  .458
         .594  .444
         .647  .333
        """)

    def get_H(self):
        return self.str2matrix("""
          .8 -.3
          .8 -.4
          .7 -.4
          .9 -.4
          .8  .5
          .6  .4
          .5  .4
          .6  .3
        """)

    def get_W(self):
        return self.str2matrix("""
        1 0
        0 1
        0 0
        1 1
        1 0
        1 0
        0 1
        1 0
        """)

    def _test_template(self, method, *method_args, **algorithms):
        A = self.get_A()
        algorithm1 = algorithms.get("algorithm1", "gpa")
        algorithm2 = algorithms.get("algorithm2", "gpa_der_free")
        L1, T1 = rotate_factors(A, method, *method_args, algorithm=algorithm1)
        L2, T2 = rotate_factors(A, method, *method_args, algorithm=algorithm2)
        assert (np.allclose(L1, L2, atol=1e-5))
        assert (np.allclose(T1, T2, atol=1e-5))

    def test_methods(self):
        """
        Quartimax derivative free example
        http://www.stat.ucla.edu/research/gpa
        """
        # orthomax, oblimin and CF are tested indirectly
        methods = ["quartimin", "biquartimin",
                   "quartimax", "biquartimax", "varimax", "equamax",
                   "parsimax", "parsimony",
                   "target", "partial_target"]
        for method in methods:
            method_args = []
            if method == "target":
                method_args = [self.get_H(), "orthogonal"]
                self._test_template(method, *method_args)
                method_args = [self.get_H(), "oblique"]
                self._test_template(method, *method_args)
                method_args = [self.get_H(), "orthogonal"]
                self._test_template(method, *method_args,
                                    algorithm2="analytic")
            elif method == "partial_target":
                method_args = [self.get_H(), self.get_W()]
            self._test_template(method, *method_args)
